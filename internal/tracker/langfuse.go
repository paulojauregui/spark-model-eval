package tracker

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// langfuseObservationsLimit is the page size requested from the Langfuse
// observations endpoint.
//
// Pre-conditions: None; it is a compile-time constant.
//
// Post-conditions: Every GET /api/public/observations request carries
// limit=50, matching the short-page termination rule in FetchGenerations.
const langfuseObservationsLimit = 50

// GenerationRecord is a single Langfuse GENERATION observation reduced to the
// fields required for throughput and cost analytics.
//
// Pre-conditions: constructed only by LangfuseClient.FetchGenerations from a
// decoded observation payload; ID and TraceID must be non-empty and Model must
// be the raw model name reported by Langfuse. Token counts must be non-negative
// and LatencySec must be >= 0.
//
// Post-conditions: the value is immutable once returned to callers.
// EffectiveTokPerSec is CompletionTokens/LatencySec when LatencySec > 0 and 0
// otherwise; no other field is derived or normalised.
type GenerationRecord struct {
	ID                 string
	TraceID            string
	Model              string
	PromptTokens       int
	CompletionTokens   int
	LatencySec         float64
	EffectiveTokPerSec float64
}

// LangfuseClient is a thin, immutable HTTP client over the Langfuse public
// REST API (observations and scores endpoints).
//
// Pre-conditions: instances must be built by NewLangfuseClient so that
// baseURL is a trailing-slash-trimmed absolute http/https URL, basicAuthB64 is
// a CR/LF-free header value, and httpClient is non-nil.
//
// Post-conditions: the struct holds no mutable state, so a single client is
// safe for concurrent use by multiple goroutines. All requests carry
// Authorization: Basic <basicAuthB64> when basicAuthB64 is non-empty.
type LangfuseClient struct {
	baseURL      string
	basicAuthB64 string
	httpClient   *http.Client
}

// langfuseUsage mirrors Langfuse's nested usage object, accepting both the
// input/output and promptTokens/completionTokens spellings.
//
// Pre-conditions: populated only by json.Unmarshal from an observations page.
//
// Post-conditions: unset numeric fields are 0; absence of the whole object is
// represented by a nil pointer on langfuseObservation.Usage.
type langfuseUsage struct {
	Input            int `json:"input"`
	Output           int `json:"output"`
	PromptTokens     int `json:"promptTokens"`
	CompletionTokens int `json:"completionTokens"`
}

// langfuseObservation mirrors one element of the observations data array.
//
// Pre-conditions: populated only by json.Unmarshal from an observations page.
//
// Post-conditions: raw wire values are preserved verbatim; token and latency
// normalisation happens in FetchGenerations, never here.
type langfuseObservation struct {
	ID               string         `json:"id"`
	TraceID          string         `json:"traceId"`
	Model            string         `json:"model"`
	PromptTokens     int            `json:"promptTokens"`
	CompletionTokens int            `json:"completionTokens"`
	Latency          float64        `json:"latency"`
	StartTime        string         `json:"startTime"`
	EndTime          string         `json:"endTime"`
	Usage            *langfuseUsage `json:"usage"`
}

// langfusePageMeta mirrors the observations pagination metadata.
//
// Pre-conditions: populated only by json.Unmarshal from an observations page.
//
// Post-conditions: TotalPages <= 0 means the server omitted usable metadata, so
// FetchGenerations falls back to the short-page termination rule.
type langfusePageMeta struct {
	Page       int `json:"page"`
	Limit      int `json:"limit"`
	TotalItems int `json:"totalItems"`
	TotalPages int `json:"totalPages"`
}

// langfuseObservationsResponse mirrors the observations list envelope.
//
// Pre-conditions: populated only by json.Unmarshal from a 2xx response body.
//
// Post-conditions: Data may be empty (terminal page) and Meta may be nil when
// the server omits the meta object.
type langfuseObservationsResponse struct {
	Data []langfuseObservation `json:"data"`
	Meta *langfusePageMeta     `json:"meta"`
}

// langfuseScoreRequest is the POST /api/public/scores JSON payload.
//
// Pre-conditions: TraceID and Name are non-empty and Value is finite, as
// enforced by PostScore before marshalling.
//
// Post-conditions: Comment is omitted entirely when empty.
type langfuseScoreRequest struct {
	TraceID string  `json:"traceId"`
	Name    string  `json:"name"`
	Value   float64 `json:"value"`
	Comment string  `json:"comment,omitempty"`
}

// langfuseAPIError describes a failed Langfuse REST call: a non-2xx status or
// an undecodable response body.
//
// Pre-conditions: produced only by LangfuseClient methods after a response was
// received; op is non-empty.
//
// Post-conditions: errors.Is(err, ErrAPIError) is always true, and additionally
// errors.Is(err, cause) holds when a decode failure was recorded in err.
type langfuseAPIError struct {
	op         string
	statusCode int
	body       string
	err        error
}

// Error renders the Langfuse fault with its operation, status, and a bounded
// body excerpt.
//
// Pre-conditions: e is non-nil.
//
// Post-conditions: the message always starts with
// "tracker: langfuse api error: <op>: status <N>", appends a truncated body
// when present, and appends the decode cause when present.
func (e *langfuseAPIError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "tracker: langfuse api error: %s: status %d", e.op, e.statusCode)
	if e.body != "" {
		b.WriteString(": body=")
		b.WriteString(truncate(e.body, 256))
	}
	if e.err != nil {
		b.WriteString(": ")
		b.WriteString(e.err.Error())
	}
	return b.String()
}

// Unwrap exposes ErrAPIError plus the optional decode cause, so errors.Is
// matches ErrAPIError for status and decode faults alike.
//
// Pre-conditions: e is non-nil.
//
// Post-conditions: the returned slice always contains ErrAPIError as its first
// element, followed by the recorded cause when non-nil.
func (e *langfuseAPIError) Unwrap() []error {
	if e.err != nil {
		return []error{ErrAPIError, e.err}
	}
	return []error{ErrAPIError}
}

// NewLangfuseClient validates its inputs and returns a ready-to-use client.
//
// Pre-conditions: baseURL must be a valid absolute http or https URL with a
// non-empty host; basicAuthB64 must not contain CR or LF characters (empty
// omits Authorization). If httpClient is nil, a default 30-second timeout
// client is allocated.
//
// Post-conditions: Returns an immutable *LangfuseClient with trailing slashes
// trimmed from baseURL, or wraps ErrInvalidInput on validation failure.
func NewLangfuseClient(baseURL, basicAuthB64 string, httpClient *http.Client) (*LangfuseClient, error) {
	trimmed := strings.TrimSpace(baseURL)
	u, err := url.Parse(trimmed)
	if err != nil {
		return nil, fmt.Errorf("%w: parse base URL %q: %v", ErrInvalidInput, baseURL, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("%w: base URL %q must be an absolute http or https URL", ErrInvalidInput, baseURL)
	}
	// Reject header-injectable tokens before trimming, so a CR/LF hidden in
	// trailing whitespace still fails.
	if strings.ContainsAny(basicAuthB64, "\r\n") {
		return nil, fmt.Errorf("%w: basic auth token must not contain CR or LF", ErrInvalidInput)
	}
	auth := strings.TrimSpace(basicAuthB64)
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}
	return &LangfuseClient{baseURL: strings.TrimRight(trimmed, "/"), basicAuthB64: auth, httpClient: httpClient}, nil
}

// do executes one HTTP request against the Langfuse server and returns the
// response status and bounded body.
//
// Pre-conditions: ctx must be non-nil; method and endpoint must be valid; body
// may be nil (no request body is then sent). contentType may be empty to omit
// the Content-Type header.
//
// Post-conditions: Response bodies are read with io.LimitReader and always
// closed. Authorization is set only when basicAuthB64 is non-empty. Transport
// and context errors are wrapped with %w so errors.Is(err, context.Canceled)
// stays observable.
func (c *LangfuseClient) do(ctx context.Context, method, endpoint string, body []byte, contentType string) (int, []byte, error) {
	var reader io.Reader
	if body != nil {
		reader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, reader)
	if err != nil {
		return 0, nil, fmt.Errorf("%w: build %s request for %q: %v", ErrInvalidInput, method, endpoint, err)
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if c.basicAuthB64 != "" {
		req.Header.Set("Authorization", "Basic "+c.basicAuthB64)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return 0, nil, fmt.Errorf("tracker: %s %s: %w", method, endpoint, err)
	}
	defer func() { _ = resp.Body.Close() }()

	payload, readErr := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if readErr != nil {
		return resp.StatusCode, nil, fmt.Errorf("tracker: read response from %s: %w", endpoint, readErr)
	}
	return resp.StatusCode, payload, nil
}

// FetchGenerations pages through Langfuse observations of type GENERATION.
//
// Pre-conditions: c must be non-nil; ctx must be non-nil; maxPages must be >= 1.
//
// Post-conditions: Queries GET /api/public/observations?type=GENERATION&limit=50&page=P
// from P=1 up to maxPages, stopping early on empty pages, meta.totalPages
// exhaustion, or short pages (< 50) without pagination metadata. Parses both
// top-level promptTokens/completionTokens and nested usage.{input,output},
// computes EffectiveTokPerSec = float64(CompletionTokens)/LatencySec when
// LatencySec > 0 (otherwise 0), filters to exact matches when modelFilter is
// non-empty, and returns records or a wrapped ErrInvalidInput / ErrAPIError /
// transport error.
func (c *LangfuseClient) FetchGenerations(ctx context.Context, modelFilter string, maxPages int) ([]GenerationRecord, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: langfuse client must not be nil", ErrInvalidInput)
	}
	if err := requireContext(ctx); err != nil {
		return nil, err
	}
	if maxPages < 1 {
		return nil, fmt.Errorf("%w: maxPages %d must be >= 1", ErrInvalidInput, maxPages)
	}

	var records []GenerationRecord
	for page := 1; page <= maxPages; page++ {
		endpoint := fmt.Sprintf("%s/api/public/observations?type=GENERATION&limit=%d&page=%d",
			c.baseURL, langfuseObservationsLimit, page)
		status, body, err := c.do(ctx, http.MethodGet, endpoint, nil, "")
		if err != nil {
			return nil, err
		}
		if !statusOK(status) {
			return nil, &langfuseAPIError{op: "fetch generations", statusCode: status, body: string(body)}
		}

		var decoded langfuseObservationsResponse
		if decodeErr := json.Unmarshal(body, &decoded); decodeErr != nil {
			return nil, &langfuseAPIError{op: "decode observations response", statusCode: status, body: string(body), err: decodeErr}
		}
		if len(decoded.Data) == 0 {
			break
		}
		for _, obs := range decoded.Data {
			if modelFilter != "" && obs.Model != modelFilter {
				continue
			}
			prompt, completion := resolveLangfuseTokens(obs)
			latency := resolveLangfuseLatency(obs)

			var effective float64
			if latency > 0 && !math.IsNaN(latency) && !math.IsInf(latency, 0) {
				effective = float64(completion) / latency
			}
			records = append(records, GenerationRecord{
				ID:                 obs.ID,
				TraceID:            obs.TraceID,
				Model:              obs.Model,
				PromptTokens:       prompt,
				CompletionTokens:   completion,
				LatencySec:         latency,
				EffectiveTokPerSec: effective,
			})
		}

		if decoded.Meta != nil && decoded.Meta.TotalPages > 0 {
			if page >= decoded.Meta.TotalPages {
				break
			}
			continue
		}
		if len(decoded.Data) < langfuseObservationsLimit {
			break
		}
	}
	return records, nil
}

// PostScore writes a numeric score against an existing Langfuse trace.
//
// Pre-conditions: c must be non-nil; ctx must be non-nil;
// strings.TrimSpace(traceID) and strings.TrimSpace(name) must be non-empty;
// value must be finite (not NaN or Inf).
//
// Post-conditions: Issues POST /api/public/scores with JSON payload {traceId,
// name, value, comment} (omitting empty comment) and returns nil on 2xx or a
// wrapped ErrInvalidInput / ErrAPIError / transport error.
func (c *LangfuseClient) PostScore(ctx context.Context, traceID, name string, value float64, comment string) error {
	if c == nil {
		return fmt.Errorf("%w: langfuse client must not be nil", ErrInvalidInput)
	}
	if err := requireContext(ctx); err != nil {
		return err
	}
	if strings.TrimSpace(traceID) == "" {
		return fmt.Errorf("%w: trace ID must not be empty", ErrInvalidInput)
	}
	if strings.TrimSpace(name) == "" {
		return fmt.Errorf("%w: score name must not be empty", ErrInvalidInput)
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return fmt.Errorf("%w: score value %v must be finite", ErrInvalidInput, value)
	}

	payload, err := json.Marshal(langfuseScoreRequest{TraceID: traceID, Name: name, Value: value, Comment: comment})
	if err != nil {
		return fmt.Errorf("%w: encode score request: %v", ErrInvalidInput, err)
	}

	status, body, err := c.do(ctx, http.MethodPost, c.baseURL+"/api/public/scores", payload, jsonContentType)
	if err != nil {
		return err
	}
	if !statusOK(status) {
		return &langfuseAPIError{op: "post score", statusCode: status, body: string(body)}
	}
	return nil
}

// resolveLangfuseTokens returns the prompt and completion token counts for obs,
// preferring top-level fields and falling back to the nested usage object.
//
// Pre-conditions: obs is a decoded observation; obs.Usage may be nil.
//
// Post-conditions: each count is the first non-zero value among the top-level
// field, the preferred usage alias, and the secondary usage alias; a count with
// no non-zero source is 0.
func resolveLangfuseTokens(obs langfuseObservation) (prompt, completion int) {
	prompt = obs.PromptTokens
	completion = obs.CompletionTokens
	if prompt == 0 && obs.Usage != nil {
		switch {
		case obs.Usage.Input > 0:
			prompt = obs.Usage.Input
		case obs.Usage.PromptTokens > 0:
			prompt = obs.Usage.PromptTokens
		}
	}
	if completion == 0 && obs.Usage != nil {
		switch {
		case obs.Usage.Output > 0:
			completion = obs.Usage.Output
		case obs.Usage.CompletionTokens > 0:
			completion = obs.Usage.CompletionTokens
		}
	}
	return prompt, completion
}

// resolveLangfuseLatency returns a safe, non-negative latency in seconds for
// obs, deriving it from startTime/endTime when the reported latency is absent.
//
// Pre-conditions: obs is a decoded observation; StartTime and EndTime, when
// non-empty, are expected in RFC3339 (nanosecond precision) form.
//
// Post-conditions: returns the reported latency when it is > 0, else the
// positive end-minus-start delta when both timestamps parse, else 0. NaN and
// infinite values never escape this function.
func resolveLangfuseLatency(obs langfuseObservation) float64 {
	latency := obs.Latency
	if latency <= 0 && obs.StartTime != "" && obs.EndTime != "" {
		start, startErr := time.Parse(time.RFC3339Nano, obs.StartTime)
		end, endErr := time.Parse(time.RFC3339Nano, obs.EndTime)
		if startErr == nil && endErr == nil {
			if diff := end.Sub(start).Seconds(); diff > 0 {
				latency = diff
			}
		}
	}
	if latency < 0 || math.IsNaN(latency) || math.IsInf(latency, 0) {
		return 0
	}
	return latency
}
