// Package bridge implements the command bridge that executes individual
// benchmark trials by spawning an external agent subprocess.
//
// The bridge owns the boundary between the spark-eval orchestrator and the
// agent under test: it constructs trial payloads, propagates W3C trace
// context, runs the configured command, and normalizes the JSON result into a
// TrialExecution record. Per the W3C Trace Context spec, trace IDs are 32
// lowercase hex characters and span IDs are 16, and neither may be all zeroes.
package bridge

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

// Sentinel errors reported by the command bridge. Callers should classify
// failures with errors.Is rather than string comparison.
var (
	// ErrInvalidTraceID reports a trace ID that is not 32 non-zero lowercase hex characters.
	//
	// Pre-conditions: Observed whenever a trace ID is parsed or validated.
	// Post-conditions: The value is rejected; no traceparent is produced.
	ErrInvalidTraceID = errors.New("invalid W3C trace ID")

	// ErrInvalidSpanID reports a span ID that is not 16 non-zero lowercase hex characters.
	//
	// Pre-conditions: Observed whenever a span ID is parsed or validated.
	// Post-conditions: The value is rejected; no traceparent is produced.
	ErrInvalidSpanID = errors.New("invalid W3C span ID")

	// ErrInvalidDriverConfig reports a driver configuration that cannot launch
	// a subprocess, such as a blank command.
	//
	// Pre-conditions: Observed during construction or trial dispatch when the
	// driver's command, arguments, environment, or working directory are unusable.
	// Post-conditions: No subprocess is spawned and the trial is not executed.
	ErrInvalidDriverConfig = errors.New("invalid command bridge driver configuration")

	// ErrInvalidTrialRequest reports a request missing required fields or
	// carrying identifiers that violate the W3C trace context contract.
	//
	// Pre-conditions: Observed when a request lacks a trial ID or carries
	// malformed trace or span identifiers.
	// Post-conditions: No subprocess is spawned; the caller must correct the request.
	ErrInvalidTrialRequest = errors.New("invalid trial request")

	// ErrSubprocessFailed reports a subprocess that exited non-zero, could not
	// start, or was interrupted by context cancellation or deadline expiry.
	//
	// Pre-conditions: Observed after a subprocess has been launched.
	// Post-conditions: The trial is unexecuted; on cancellation or deadline
	// expiry the error additionally unwraps to ctx.Err().
	ErrSubprocessFailed = errors.New("bridge subprocess execution failed")

	// ErrMalformedOutput reports stdout that is not a decodable TrialExecution
	// JSON document, including empty stdout.
	//
	// Pre-conditions: Observed after a subprocess exited successfully.
	// Post-conditions: No TrialExecution is returned; treat the trial as inconclusive.
	ErrMalformedOutput = errors.New("malformed bridge subprocess JSON output")
)

// TrialRequest is the JSON payload written to the bridge subprocess stdin.
//
// Pre-conditions: Populated by the orchestrator with a unique TrialID, W3C
// compliant TraceID and SpanID, a deterministic Seed, an existing
// WorktreePath, and fully resolved Profile and Task values.
// Post-conditions: The payload is self-contained and marshalling it is
// deterministic for a given set of field values.
type TrialRequest struct {
	TrialID      string                 `json:"trial_id"`
	TraceID      string                 `json:"trace_id"`
	SpanID       string                 `json:"span_id"`
	Seed         int                    `json:"seed"`
	WorktreePath string                 `json:"worktree_path"`
	Profile      manifest.ModelProfile  `json:"profile"`
	Task         manifest.BenchmarkTask `json:"task"`
}

// TrialExecution is the JSON result decoded from bridge subprocess stdout.
//
// Pre-conditions: Populated by the subprocess or normalized by the bridge;
// token counters and WallClockSec are non-negative.
// Post-conditions: The record is sufficient to score a trial, and
// ReasoningOverheadRatio is consistent with ReasoningTokens and
// TotalOutputTokens.
type TrialExecution struct {
	Status                 string  `json:"status"`
	FailureCode            string  `json:"failure_code"`
	Summary                string  `json:"summary"`
	WallClockSec           float64 `json:"wall_clock_sec"`
	InputTokens            int     `json:"input_tokens"`
	ReasoningTokens        int     `json:"reasoning_tokens"`
	OutputCodeTokens       int     `json:"output_code_tokens"`
	TotalOutputTokens      int     `json:"total_output_tokens"`
	ReasoningOverheadRatio float64 `json:"reasoning_overhead_ratio"`
	Turns                  int     `json:"turns"`
}

// AgentDriver abstracts the execution of a single benchmark trial so the
// orchestrator can swap in-process and out-of-process agent harnesses.
//
// Pre-conditions: Implementations receive a non-nil live context and a
// validated TrialRequest; they may block until ctx is done.
// Post-conditions: Implementations return a fully populated TrialExecution on
// success, or the zero TrialExecution with an error classifiable through this
// package's sentinels on failure, honouring ctx cancellation and deadlines.
type AgentDriver interface {
	ExecuteTrial(ctx context.Context, req TrialRequest) (TrialExecution, error)
}

// CommandBridgeDriver executes trials by spawning an external command and
// exchanging JSON over its standard streams.
//
// Pre-conditions: Command is a non-blank executable resolvable on PATH or as
// an absolute path; Args is passed verbatim; Env holds additional "KEY=VALUE"
// entries; WorkDir is blank (inherit) or an existing directory.
// Post-conditions: A value is safe for concurrent use by multiple goroutines
// because no field is mutated after construction.
type CommandBridgeDriver struct {
	Command string
	Args    []string
	Env     []string
	WorkDir string
}

// Compile-time assertion that *CommandBridgeDriver satisfies AgentDriver.
var _ AgentDriver = (*CommandBridgeDriver)(nil)

// traceparentPrefix is the environment variable name used to hand the W3C
// traceparent header to the agent subprocess; any inherited or configured
// entry with this prefix is dropped before the bridge injects its own value.
const traceparentPrefix = "TRACEPARENT="

// isLowerHex reports whether c is a lowercase hexadecimal digit.
func isLowerHex(c byte) bool {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')
}

// validW3CHexID reports whether id is exactly length lowercase hex characters
// and is not the all-zeroes value reserved by the W3C Trace Context spec.
//
// Pre-conditions: id may be any string, including empty or non-hex content;
// length is the required width (32 for trace IDs, 16 for span IDs).
// Post-conditions: Returns true only when len(id) == length, every byte is
// lowercase hex, and at least one byte is not '0'; pure in both arguments.
func validW3CHexID(id string, length int) bool {
	if len(id) != length {
		return false
	}
	allZero := true
	for i := 0; i < len(id); i++ {
		if !isLowerHex(id[i]) {
			return false
		}
		if id[i] != '0' {
			allZero = false
		}
	}
	return !allZero
}

// NewW3CTraceparent validates a W3C trace ID and span ID and formats them into
// a version-00 traceparent header of the form "00-<traceID>-<spanID>-01".
// Validation failures wrap ErrInvalidTraceID for traceID and ErrInvalidSpanID
// for spanID.
//
// Pre-conditions: traceID and spanID may originate from GenerateTraceIDs or an
// upstream carrier and may be malformed, in which case an error is returned.
// Post-conditions: On success the returned string is a well-formed traceparent
// header with version "00" and flags "01" (sampled) embedding traceID and
// spanID. On failure the string is empty and the error wraps the sentinel.
func NewW3CTraceparent(traceID, spanID string) (string, error) {
	if !validW3CHexID(traceID, 32) {
		return "", fmt.Errorf("%w: must be 32 non-zero lowercase hex characters", ErrInvalidTraceID)
	}
	if !validW3CHexID(spanID, 16) {
		return "", fmt.Errorf("%w: must be 16 non-zero lowercase hex characters", ErrInvalidSpanID)
	}
	return fmt.Sprintf("00-%s-%s-01", traceID, spanID), nil
}

// readRandomNonZeroBytes returns n bytes from the cryptographically secure
// random source, re-drawing whenever the sample is all zeroes.
//
// Pre-conditions: n is a small positive byte count and a functioning
// crypto/rand reader is available.
// Post-conditions: On success the slice has length n and is not all zeroes; on
// failure it is nil and the randomness error is propagated unchanged.
func readRandomNonZeroBytes(n int) ([]byte, error) {
	for {
		buf := make([]byte, n)
		if _, err := rand.Read(buf); err != nil {
			return nil, err
		}
		nonZero := false
		for _, b := range buf {
			if b != 0 {
				nonZero = true
				break
			}
		}
		if nonZero {
			return buf, nil
		}
	}
}

// GenerateTraceIDs produces cryptographically random W3C identifiers suitable
// for correlating a trial across the orchestrator and the agent subprocess.
//
// Pre-conditions: A functioning crypto/rand reader is available; no inputs.
// Post-conditions: On success traceID is 32 lowercase hex characters, spanID
// is 16, neither is the all-zeroes value, and the pair is accepted by
// NewW3CTraceparent. On failure both strings are empty and the randomness
// error is returned.
func GenerateTraceIDs() (traceID, spanID string, err error) {
	traceBytes, err := readRandomNonZeroBytes(16)
	if err != nil {
		return "", "", err
	}
	spanBytes, err := readRandomNonZeroBytes(8)
	if err != nil {
		return "", "", err
	}
	return hex.EncodeToString(traceBytes), hex.EncodeToString(spanBytes), nil
}

// BuildSaltedSpec prepends a deterministic, machine-parseable trial marker to
// a benchmark task specification. The marker is exactly
// "<!-- spark-eval-trial: <trialID> seed: <seed> -->\n" followed by
// specMarkdown unchanged, so the spec body is never rewritten.
//
// Pre-conditions: specMarkdown is the verbatim task specification; trialID
// identifies the trial and seed is its deterministic sampling seed.
// Post-conditions: The result starts with the marker and ends with
// specMarkdown, with length exactly len(marker)+len(specMarkdown).
func BuildSaltedSpec(specMarkdown, trialID string, seed int) string {
	return fmt.Sprintf("<!-- spark-eval-trial: %s seed: %d -->\n%s", trialID, seed, specMarkdown)
}

// ComputeReasoningRatio derives the fraction of a trial's output tokens spent
// on reasoning: float64(reasoningTokens)/float64(totalOutputTokens) clamped to
// [0, 1].
//
// Pre-conditions: Counters come from a TrialExecution and are expected to be
// non-negative, but negative or inconsistent values are tolerated.
// Post-conditions: The result is always within [0, 1]; it never panics and no
// error is reported even for degenerate inputs.
func ComputeReasoningRatio(reasoningTokens, totalOutputTokens int) float64 {
	if totalOutputTokens <= 0 || reasoningTokens <= 0 {
		return 0
	}
	if reasoningTokens >= totalOutputTokens {
		return 1
	}
	return float64(reasoningTokens) / float64(totalOutputTokens)
}

// NewCommandBridgeDriver builds a CommandBridgeDriver for an external agent
// command. A blank or whitespace-only command wraps ErrInvalidDriverConfig,
// and args is defensively copied so later caller mutation cannot alter it.
//
// Pre-conditions: command is the executable to launch and args are its
// arguments; both come from configuration and may be invalid.
// Post-conditions: On success the driver has a non-blank Command and an Args
// slice independent of the caller's, with nil Env and blank WorkDir until
// configured. On failure the driver is nil and the error wraps
// ErrInvalidDriverConfig.
func NewCommandBridgeDriver(command string, args ...string) (*CommandBridgeDriver, error) {
	if strings.TrimSpace(command) == "" {
		return nil, fmt.Errorf("%w: command must not be blank", ErrInvalidDriverConfig)
	}
	var copiedArgs []string
	if len(args) > 0 {
		copiedArgs = append([]string(nil), args...)
	}
	return &CommandBridgeDriver{Command: command, Args: copiedArgs}, nil
}

// buildEnv assembles the environment for one subprocess launch by concatenating
// the parent environment with d.Env, dropping every TRACEPARENT entry so no
// stale value survives, and appending the injected header last.
//
// Pre-conditions: d is non-nil; traceparent is a validated header value from
// NewW3CTraceparent.
// Post-conditions: The returned slice is freshly allocated, contains no
// TRACEPARENT entry other than the final injected one, and leaves d.Env and
// the parent environment unmodified.
func (d *CommandBridgeDriver) buildEnv(traceparent string) []string {
	inherited := os.Environ()
	env := make([]string, 0, len(inherited)+len(d.Env)+1)
	for _, entry := range inherited {
		if strings.HasPrefix(entry, traceparentPrefix) {
			continue
		}
		env = append(env, entry)
	}
	for _, entry := range d.Env {
		if strings.HasPrefix(entry, traceparentPrefix) {
			continue
		}
		env = append(env, entry)
	}
	return append(env, traceparentPrefix+traceparent)
}

// ExecuteTrial runs req in a subprocess of this driver and returns the
// normalized trial result. It validates its own configuration, that ctx is
// non-nil and not already done, that req.TrialID is non-blank, and that
// req.TraceID and req.SpanID satisfy the W3C trace context rules. It marshals
// req as JSON to the subprocess stdin, injects a TRACEPARENT environment
// variable (replacing any existing entry), binds the process to ctx, measures
// elapsed wall clock time, and decodes a TrialExecution from stdout. A zero
// ReasoningOverheadRatio with positive TotalOutputTokens is filled from
// ComputeReasoningRatio.
//
// Pre-conditions: The receiver is non-nil with a non-blank Command; ctx is a
// live context; req carries a non-blank TrialID, valid trace identifiers, and
// a resolvable WorktreePath.
// Post-conditions: On success the result has a non-negative WallClockSec and a
// ReasoningOverheadRatio consistent with its token counters, and the
// subprocess has terminated. On failure the result is the zero value and the
// error wraps ErrInvalidDriverConfig or ErrInvalidTrialRequest for validation
// problems, ErrSubprocessFailed for launch or non-zero exit failures
// (additionally unwrapping to ctx.Err() on cancellation or deadline expiry),
// or ErrMalformedOutput for undecodable stdout.
func (d *CommandBridgeDriver) ExecuteTrial(ctx context.Context, req TrialRequest) (TrialExecution, error) {
	if d == nil || strings.TrimSpace(d.Command) == "" {
		return TrialExecution{}, fmt.Errorf("%w: command must not be blank", ErrInvalidDriverConfig)
	}
	if ctx == nil {
		return TrialExecution{}, fmt.Errorf("%w: context must not be nil", ErrInvalidTrialRequest)
	}
	if err := ctx.Err(); err != nil {
		return TrialExecution{}, fmt.Errorf("%w: %w", ErrSubprocessFailed, err)
	}
	if strings.TrimSpace(req.TrialID) == "" {
		return TrialExecution{}, fmt.Errorf("%w: trial_id must not be blank", ErrInvalidTrialRequest)
	}

	traceparent, err := NewW3CTraceparent(req.TraceID, req.SpanID)
	if err != nil {
		return TrialExecution{}, fmt.Errorf("%w: %w", ErrInvalidTrialRequest, err)
	}

	payload, err := json.Marshal(req)
	if err != nil {
		return TrialExecution{}, fmt.Errorf("%w: marshal request: %w", ErrInvalidTrialRequest, err)
	}

	cmd := exec.CommandContext(ctx, d.Command, d.Args...)
	cmd.Stdin = bytes.NewReader(payload)

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if strings.TrimSpace(d.WorkDir) != "" {
		cmd.Dir = d.WorkDir
	}
	cmd.Env = d.buildEnv(traceparent)

	start := time.Now()
	runErr := cmd.Run()
	elapsed := time.Since(start).Seconds()

	if runErr != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return TrialExecution{}, fmt.Errorf("%w: %w", ErrSubprocessFailed, ctxErr)
		}
		return TrialExecution{}, fmt.Errorf("%w: %v (stderr: %s)",
			ErrSubprocessFailed, runErr, strings.TrimSpace(stderr.String()))
	}

	trimmed := bytes.TrimSpace(stdout.Bytes())
	if len(trimmed) == 0 {
		return TrialExecution{}, fmt.Errorf("%w: empty stdout", ErrMalformedOutput)
	}

	var result TrialExecution
	if err := json.Unmarshal(trimmed, &result); err != nil {
		return TrialExecution{}, fmt.Errorf("%w: %v", ErrMalformedOutput, err)
	}

	result.WallClockSec = elapsed
	if result.ReasoningOverheadRatio == 0 && result.TotalOutputTokens > 0 {
		result.ReasoningOverheadRatio = ComputeReasoningRatio(result.ReasoningTokens, result.TotalOutputTokens)
	}

	return result, nil
}
