// Package tracker provides a pure-Go client for the MLflow v3.18.2 Tracking
// API and its proxied artifact REST endpoints, using only the Go standard
// library. Failures wrap either ErrInvalidInput (caller mistakes rejected
// before any HTTP request is issued) or ErrAPIError (upstream HTTP status or
// protocol faults).
package tracker

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"time"
)

const (
	maxResponseBytes            = 4 << 20 // Bound on bytes read from any response body.
	jsonContentType             = "application/json"
	octetStreamContentType      = "application/octet-stream"
	artifactURIPrefix           = "mlflow-artifacts:/"
	errCodeResourceDoesNotExist = "RESOURCE_DOES_NOT_EXIST"
	tagRunName                  = "mlflow.runName"
	tagParentRunID              = "mlflow.parentRunId"
)

var (
	// ErrInvalidInput signals that a caller supplied an invalid argument
	// (malformed base URL, nil context, empty required identifier, non-finite
	// metric value, invalid run status, or malformed artifact URI).
	//
	// Pre-conditions: Returned by NewMLflowClient and MLflowClient methods
	// when argument validation fails prior to issuing an HTTP request.
	// Post-conditions: Immutable sentinel comparable via errors.Is.
	ErrInvalidInput = errors.New("tracker: invalid input")

	// ErrAPIError signals that the MLflow REST server returned a non-2xx HTTP
	// status or an unreadable/incomplete API payload.
	//
	// Pre-conditions: Returned by MLflowClient methods when an upstream MLflow
	// REST request fails at the HTTP status or protocol layer.
	// Post-conditions: Immutable sentinel comparable via errors.Is.
	ErrAPIError = errors.New("tracker: mlflow api error")

	// validRunStatuses enumerates statuses accepted by POST /runs/update.
	validRunStatuses = map[string]bool{
		"FINISHED": true, "FAILED": true, "KILLED": true, "RUNNING": true, "SCHEDULED": true,
	}
)

// MLflowMetric represents a single scalar metric sample for MLflow's
// log-batch REST endpoint.
//
// Pre-conditions: Key must be non-empty and Value must be finite (not NaN or
// Inf) when passed to MLflowClient.LogBatch.
// Post-conditions: Serializes directly to MLflow's Metric JSON schema (key,
// value, timestamp, step).
type MLflowMetric struct {
	Key         string  `json:"key"`
	Value       float64 `json:"value"`
	TimestampMs int64   `json:"timestamp"`
	Step        int64   `json:"step"`
}

// MLflowRunInfo holds the canonical identifiers returned when creating an
// MLflow tracking run.
//
// Pre-conditions: Produced by MLflowClient.CreateRun from a successful
// /api/2.0/mlflow/runs/create response.
// Post-conditions: RunID is non-empty; ExperimentID and ArtifactURI match the
// run metadata returned by the MLflow server.
type MLflowRunInfo struct {
	RunID        string
	ExperimentID string
	ArtifactURI  string
}

// MLflowClient is a concurrency-safe pure-Go HTTP client for MLflow v3.18.2
// Tracking and Proxied Artifact REST endpoints.
//
// Pre-conditions: Constructed via NewMLflowClient with a valid http or https
// base URL.
// Post-conditions: Immutable after construction; all methods are safe for
// concurrent invocation from multiple goroutines.
type MLflowClient struct {
	baseURL    string
	username   string
	password   string
	httpClient *http.Client
}

// kvPair is MLflow's {key, value} wire shape for parameters and tags.
type kvPair struct {
	Key   string `json:"key"`
	Value string `json:"value"`
}

// errorPayload mirrors MLflow's error body: {"error_code":...,"message":...}.
type errorPayload struct {
	ErrorCode string `json:"error_code"`
	Message   string `json:"message"`
}

// experimentResponse mirrors get-by-name: {"experiment":{"experiment_id":...}}.
type experimentResponse struct {
	Experiment struct {
		ExperimentID string `json:"experiment_id"`
	} `json:"experiment"`
}

// experimentIDResponse mirrors the experiments/create payload.
type experimentIDResponse struct {
	ExperimentID string `json:"experiment_id"`
}

// createRunResponse mirrors runs/create with run metadata nested under
// run.info.
type createRunResponse struct {
	Run struct {
		Info struct {
			RunID        string `json:"run_id"`
			RunUUID      string `json:"run_uuid"`
			ExperimentID string `json:"experiment_id"`
			ArtifactURI  string `json:"artifact_uri"`
		} `json:"info"`
	} `json:"run"`
}

// createRunRequest, logBatchRequest, and updateRunRequest are the JSON
// payloads for runs/create, runs/log-batch, and runs/update.
type (
	createRunRequest struct {
		ExperimentID string   `json:"experiment_id"`
		RunName      string   `json:"run_name,omitempty"`
		StartTimeMs  int64    `json:"start_time"`
		Tags         []kvPair `json:"tags,omitempty"`
	}
	logBatchRequest struct {
		RunID   string         `json:"run_id"`
		Params  []kvPair       `json:"params,omitempty"`
		Metrics []MLflowMetric `json:"metrics,omitempty"`
		Tags    []kvPair       `json:"tags,omitempty"`
	}
	updateRunRequest struct {
		RunID     string `json:"run_id"`
		Status    string `json:"status"`
		EndTimeMs int64  `json:"end_time"`
	}
)

// apiError describes a failed MLflow REST call: non-2xx status, MLflow
// error_code/message payload, or an undecodable response body.
//
// Pre-conditions: Produced only by newAPIError.
// Post-conditions: errors.Is(err, ErrAPIError) is always true.
type apiError struct {
	Op         string
	StatusCode int
	ErrorCode  string
	Message    string
	Body       string
	Err        error
}

// Error renders the API fault with its status, error code, and message.
func (e *apiError) Error() string {
	parts := []string{"tracker: mlflow api error", e.Op, fmt.Sprintf("status %d", e.StatusCode)}
	if e.ErrorCode != "" {
		parts = append(parts, "error_code="+e.ErrorCode)
	}
	switch {
	case e.Message != "":
		parts = append(parts, e.Message)
	case e.Body != "":
		parts = append(parts, "body="+truncate(e.Body, 256))
	}
	if e.Err != nil {
		parts = append(parts, e.Err.Error())
	}
	return strings.Join(parts, ": ")
}

// Unwrap exposes ErrAPIError plus the optional decode cause, so errors.Is
// matches ErrAPIError for status, decode, and empty-field faults alike.
func (e *apiError) Unwrap() []error {
	if e.Err != nil {
		return []error{ErrAPIError, e.Err}
	}
	return []error{ErrAPIError}
}

// NewMLflowClient constructs an MLflowClient targeting baseURL with optional
// HTTP Basic Auth credentials and an optional custom http.Client.
//
// Pre-conditions: baseURL must be a valid http or https URL with a non-empty
// host. If httpClient is nil, a default client with a 30-second timeout is
// allocated.
// Post-conditions: Returns a configured *MLflowClient with trailing slashes
// trimmed from baseURL, attaching HTTP Basic Auth on requests whenever
// username != "", or wraps ErrInvalidInput on validation failure.
func NewMLflowClient(baseURL, username, password string, httpClient *http.Client) (*MLflowClient, error) {
	trimmed := strings.TrimSpace(baseURL)
	u, err := url.Parse(trimmed)
	if err != nil {
		return nil, fmt.Errorf("%w: parse base URL %q: %v", ErrInvalidInput, baseURL, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("%w: base URL %q must be an absolute http or https URL", ErrInvalidInput, baseURL)
	}
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}
	return &MLflowClient{baseURL: strings.TrimRight(trimmed, "/"), username: username, password: password, httpClient: httpClient}, nil
}

// EnsureExperiment resolves the experiment ID for name, creating the
// experiment if it does not yet exist.
//
// Pre-conditions: ctx must be non-nil; strings.TrimSpace(name) must be
// non-empty.
// Post-conditions: Queries GET /api/2.0/mlflow/experiments/get-by-name and, on
// HTTP 404 or MLflow RESOURCE_DOES_NOT_EXIST, issues
// POST /api/2.0/mlflow/experiments/create. Returns a non-empty experiment ID
// or a wrapped ErrInvalidInput / ErrAPIError / transport error.
func (c *MLflowClient) EnsureExperiment(ctx context.Context, name string) (string, error) {
	if err := requireContext(ctx); err != nil {
		return "", err
	}
	if strings.TrimSpace(name) == "" {
		return "", fmt.Errorf("%w: experiment name must not be empty", ErrInvalidInput)
	}

	endpoint := c.baseURL + "/api/2.0/mlflow/experiments/get-by-name?experiment_name=" + url.QueryEscape(name)
	status, body, err := c.do(ctx, http.MethodGet, endpoint, nil, "")
	if err != nil {
		return "", err
	}
	if statusOK(status) {
		var payload experimentResponse
		if decodeErr := json.Unmarshal(body, &payload); decodeErr != nil {
			return "", newAPIError(status, body, "decode experiment get-by-name response", decodeErr)
		}
		if payload.Experiment.ExperimentID == "" {
			return "", newAPIError(status, body, "experiment get-by-name returned an empty experiment_id", nil)
		}
		return payload.Experiment.ExperimentID, nil
	}
	if status == http.StatusNotFound || parseErrorPayload(body).ErrorCode == errCodeResourceDoesNotExist {
		return c.createExperiment(ctx, name)
	}
	return "", newAPIError(status, body, "get experiment by name", nil)
}

// createExperiment creates the experiment named name and returns its ID.
//
// Pre-conditions: ctx is non-nil and name is non-empty.
// Post-conditions: Returns a non-empty experiment ID, or wraps ErrAPIError on
// a non-2xx status or undecodable/empty payload.
func (c *MLflowClient) createExperiment(ctx context.Context, name string) (string, error) {
	payload, err := json.Marshal(map[string]string{"name": name})
	if err != nil {
		return "", fmt.Errorf("%w: encode experiment create request: %v", ErrInvalidInput, err)
	}
	status, body, err := c.do(ctx, http.MethodPost, c.baseURL+"/api/2.0/mlflow/experiments/create", payload, jsonContentType)
	if err != nil {
		return "", err
	}
	if !statusOK(status) {
		return "", newAPIError(status, body, "create experiment", nil)
	}
	var created experimentIDResponse
	if decodeErr := json.Unmarshal(body, &created); decodeErr != nil {
		return "", newAPIError(status, body, "decode experiment create response", decodeErr)
	}
	if created.ExperimentID == "" {
		return "", newAPIError(status, body, "experiment create returned an empty experiment_id", nil)
	}
	return created.ExperimentID, nil
}

// CreateRun creates a new MLflow tracking run under experimentID with optional
// runName, parentRunID, and custom tags.
//
// Pre-conditions: ctx must be non-nil; strings.TrimSpace(experimentID) must be
// non-empty. The caller's tags map is never mutated.
// Post-conditions: Issues POST /api/2.0/mlflow/runs/create with mlflow.runName
// (when runName != "") and mlflow.parentRunId (when parentRunID != "") tags,
// returning populated MLflowRunInfo with non-empty RunID or an error.
func (c *MLflowClient) CreateRun(ctx context.Context, experimentID, runName, parentRunID string, tags map[string]string) (MLflowRunInfo, error) {
	if err := requireContext(ctx); err != nil {
		return MLflowRunInfo{}, err
	}
	if strings.TrimSpace(experimentID) == "" {
		return MLflowRunInfo{}, fmt.Errorf("%w: experiment ID must not be empty", ErrInvalidInput)
	}

	merged := make(map[string]string, len(tags)+2)
	for k, v := range tags {
		merged[k] = v
	}
	if runName != "" {
		merged[tagRunName] = runName
	}
	if parentRunID != "" {
		merged[tagParentRunID] = parentRunID
	}

	reqBody, err := json.Marshal(createRunRequest{
		ExperimentID: experimentID,
		RunName:      runName,
		StartTimeMs:  time.Now().UnixMilli(),
		Tags:         sortedKV(merged),
	})
	if err != nil {
		return MLflowRunInfo{}, fmt.Errorf("%w: encode run create request: %v", ErrInvalidInput, err)
	}

	status, body, err := c.do(ctx, http.MethodPost, c.baseURL+"/api/2.0/mlflow/runs/create", reqBody, jsonContentType)
	if err != nil {
		return MLflowRunInfo{}, err
	}
	if !statusOK(status) {
		return MLflowRunInfo{}, newAPIError(status, body, "create run", nil)
	}
	var decoded createRunResponse
	if decodeErr := json.Unmarshal(body, &decoded); decodeErr != nil {
		return MLflowRunInfo{}, newAPIError(status, body, "decode run create response", decodeErr)
	}
	runID := decoded.Run.Info.RunID
	if runID == "" {
		runID = decoded.Run.Info.RunUUID
	}
	if runID == "" {
		return MLflowRunInfo{}, newAPIError(status, body, "run create returned an empty run_id", nil)
	}
	return MLflowRunInfo{
		RunID:        runID,
		ExperimentID: decoded.Run.Info.ExperimentID,
		ArtifactURI:  decoded.Run.Info.ArtifactURI,
	}, nil
}

// LogBatch logs parameters, metrics, and tags to an existing MLflow run in a
// single atomic REST call.
//
// Pre-conditions: ctx must be non-nil; strings.TrimSpace(runID) must be
// non-empty; every metric must have a non-empty Key and finite Value.
// Post-conditions: Issues POST /api/2.0/mlflow/runs/log-batch with
// deterministically ordered params and tags, returning nil on 2xx or a wrapped
// error.
func (c *MLflowClient) LogBatch(ctx context.Context, runID string, params map[string]string, metrics []MLflowMetric, tags map[string]string) error {
	if err := requireContext(ctx); err != nil {
		return err
	}
	if strings.TrimSpace(runID) == "" {
		return fmt.Errorf("%w: run ID must not be empty", ErrInvalidInput)
	}
	for i, m := range metrics {
		if strings.TrimSpace(m.Key) == "" {
			return fmt.Errorf("%w: metric at index %d has an empty key", ErrInvalidInput, i)
		}
		if math.IsNaN(m.Value) || math.IsInf(m.Value, 0) {
			return fmt.Errorf("%w: metric %q has non-finite value %v", ErrInvalidInput, m.Key, m.Value)
		}
	}

	reqBody, err := json.Marshal(logBatchRequest{
		RunID:   runID,
		Params:  sortedKV(params),
		Metrics: metrics,
		Tags:    sortedKV(tags),
	})
	if err != nil {
		return fmt.Errorf("%w: encode log-batch request: %v", ErrInvalidInput, err)
	}

	status, body, err := c.do(ctx, http.MethodPost, c.baseURL+"/api/2.0/mlflow/runs/log-batch", reqBody, jsonContentType)
	if err != nil {
		return err
	}
	if !statusOK(status) {
		return newAPIError(status, body, "log batch", nil)
	}
	return nil
}

// FinishRun updates an MLflow run's status and end timestamp.
//
// Pre-conditions: ctx must be non-nil; strings.TrimSpace(runID) must be
// non-empty; status must be FINISHED, FAILED, KILLED, RUNNING, or SCHEDULED;
// endTimeMs must be >= 0 (0 defaults to the current epoch milliseconds).
// Post-conditions: Issues POST /api/2.0/mlflow/runs/update and returns nil on
// 2xx or a wrapped error.
func (c *MLflowClient) FinishRun(ctx context.Context, runID, status string, endTimeMs int64) error {
	if err := requireContext(ctx); err != nil {
		return err
	}
	if strings.TrimSpace(runID) == "" {
		return fmt.Errorf("%w: run ID must not be empty", ErrInvalidInput)
	}
	if !validRunStatuses[status] {
		return fmt.Errorf("%w: run status %q is not one of FINISHED, FAILED, KILLED, RUNNING, SCHEDULED", ErrInvalidInput, status)
	}
	if endTimeMs < 0 {
		return fmt.Errorf("%w: end time %d must not be negative", ErrInvalidInput, endTimeMs)
	}
	if endTimeMs == 0 {
		endTimeMs = time.Now().UnixMilli()
	}

	reqBody, err := json.Marshal(updateRunRequest{RunID: runID, Status: status, EndTimeMs: endTimeMs})
	if err != nil {
		return fmt.Errorf("%w: encode run update request: %v", ErrInvalidInput, err)
	}

	respStatus, body, err := c.do(ctx, http.MethodPost, c.baseURL+"/api/2.0/mlflow/runs/update", reqBody, jsonContentType)
	if err != nil {
		return err
	}
	if !statusOK(respStatus) {
		return newAPIError(respStatus, body, "update run", nil)
	}
	return nil
}

// UploadProxiedArtifact uploads raw bytes to the MLflow proxied artifact
// endpoint derived from artifactURI and relPath.
//
// Pre-conditions: ctx must be non-nil; artifactURI must begin with
// "mlflow-artifacts:/"; relPath must be non-empty and free of "." and ".."
// traversal segments.
// Post-conditions: Strips the "mlflow-artifacts:/" prefix from artifactURI and
// sends HTTP PUT to
// <baseURL>/api/2.0/mlflow-artifacts/artifacts/<stripped>/<relPath> with
// Content-Type: application/octet-stream, returning nil on 2xx or an error.
func (c *MLflowClient) UploadProxiedArtifact(ctx context.Context, artifactURI, relPath string, payload []byte) error {
	if err := requireContext(ctx); err != nil {
		return err
	}
	if !strings.HasPrefix(artifactURI, artifactURIPrefix) {
		return fmt.Errorf("%w: artifact URI %q must start with %q", ErrInvalidInput, artifactURI, artifactURIPrefix)
	}
	stripped := strings.Trim(strings.TrimPrefix(artifactURI, artifactURIPrefix), "/")
	if stripped != "" {
		if err := validateRelPath("artifact URI", stripped, false); err != nil {
			return err
		}
	}

	rel := strings.TrimPrefix(strings.TrimSpace(relPath), "/")
	if rel == "" {
		return fmt.Errorf("%w: artifact relative path must not be empty", ErrInvalidInput)
	}
	if err := validateRelPath("artifact relative path", rel, true); err != nil {
		return err
	}

	endpoint := c.baseURL + "/api/2.0/mlflow-artifacts/artifacts/"
	if stripped != "" {
		endpoint += escapePath(stripped) + "/"
	}
	endpoint += escapePath(rel)

	status, body, err := c.do(ctx, http.MethodPut, endpoint, payload, octetStreamContentType)
	if err != nil {
		return err
	}
	if !statusOK(status) {
		return newAPIError(status, body, "upload proxied artifact", nil)
	}
	return nil
}

// do executes one HTTP request against the MLflow server and returns the
// response status and bounded body.
//
// Pre-conditions: ctx must be non-nil; method and endpoint must be valid; body
// may be nil.
// Post-conditions: Response bodies are read with io.LimitReader and always
// closed; transport and context errors are wrapped with %w so
// errors.Is(err, context.Canceled) stays observable. Authorization is set only
// when a username is configured.
func (c *MLflowClient) do(ctx context.Context, method, endpoint string, body []byte, contentType string) (int, []byte, error) {
	if ctx == nil {
		return 0, nil, fmt.Errorf("%w: context must not be nil", ErrInvalidInput)
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, bytes.NewReader(body))
	if err != nil {
		return 0, nil, fmt.Errorf("%w: build %s request for %q: %v", ErrInvalidInput, method, endpoint, err)
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if c.username != "" {
		req.SetBasicAuth(c.username, c.password)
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

// requireContext rejects a nil context before any network work happens.
func requireContext(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: context must not be nil", ErrInvalidInput)
	}
	return nil
}

// statusOK reports whether status is in the 2xx range.
func statusOK(status int) bool {
	return status >= http.StatusOK && status < http.StatusMultipleChoices
}

// newAPIError builds an ErrAPIError-wrapping fault for a failed MLflow call,
// embedding MLflow's error_code/message when the body carries them.
func newAPIError(status int, body []byte, op string, cause error) error {
	payload := parseErrorPayload(body)
	return &apiError{
		Op:         op,
		StatusCode: status,
		ErrorCode:  payload.ErrorCode,
		Message:    payload.Message,
		Body:       string(body),
		Err:        cause,
	}
}

// parseErrorPayload extracts MLflow's error_code/message, returning a zero
// payload when the body is absent or not a valid error object.
func parseErrorPayload(body []byte) errorPayload {
	var payload errorPayload
	if len(body) > 0 {
		_ = json.Unmarshal(body, &payload)
	}
	return payload
}

// sortedKV converts m into a key-sorted slice of MLflow {key, value} pairs, so
// request bodies are byte-deterministic. nil or empty m yields nil.
func sortedKV(m map[string]string) []kvPair {
	if len(m) == 0 {
		return nil
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]kvPair, 0, len(keys))
	for _, k := range keys {
		out = append(out, kvPair{Key: k, Value: m[k]})
	}
	return out
}

// validateRelPath rejects traversal segments and, when requireNonEmpty is set,
// empty segments in a slash-separated relative path.
func validateRelPath(label, path string, requireNonEmpty bool) error {
	for _, segment := range strings.Split(path, "/") {
		switch segment {
		case "..", ".":
			return fmt.Errorf("%w: %s %q must not contain %q segments", ErrInvalidInput, label, path, segment)
		case "":
			if requireNonEmpty {
				return fmt.Errorf("%w: %s %q must not contain empty segments", ErrInvalidInput, label, path)
			}
		}
	}
	return nil
}

// escapePath percent-encodes every segment of a slash-separated path.
func escapePath(path string) string {
	segments := strings.Split(path, "/")
	for i, segment := range segments {
		segments[i] = url.PathEscape(segment)
	}
	return strings.Join(segments, "/")
}

// truncate returns at most n leading bytes of s, appending an ellipsis.
func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
