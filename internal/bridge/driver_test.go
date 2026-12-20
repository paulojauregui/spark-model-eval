package bridge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

const (
	envWantHelper  = "GO_WANT_BRIDGE_HELPER"
	envHelperMode  = "BRIDGE_HELPER_MODE"
	envTraceparent = "TRACEPARENT"

	helperModeSuccess       = "success"
	helperModeSleep         = "sleep"
	helperModeFailExit      = "fail_exit"
	helperModeMalformedJSON = "malformed_json"
	helperModeEmptyStdout   = "empty_stdout"

	validTraceID = "4bf92f3577b34da6a3ce929d0e0e4736"
	validSpanID  = "00f067aa0ba902b7"
)

// TestHelperBridgeProcess is the child-side stand-in for the bridge subprocess.
// Parent tests re-exec the compiled test binary with GO_WANT_BRIDGE_HELPER=1
// plus BRIDGE_HELPER_MODE=<mode>; it is a no-op during a normal test run.
// Pre-conditions: env selects the mode; stdin carries JSON TrialRequest.
// Post-conditions: mode-driven stdout/stderr/exit-code side effects, then exit.
func TestHelperBridgeProcess(t *testing.T) {
	if os.Getenv(envWantHelper) != "1" {
		return
	}
	switch mode := os.Getenv(envHelperMode); mode {
	case helperModeSuccess:
		var req TrialRequest
		if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
			fmt.Fprintf(os.Stderr, "helper: decode stdin: %v", err)
			os.Exit(3)
		}
		summary := fmt.Sprintf("%s|%d|%s|%s|%s|%s", req.TrialID, req.Seed, req.WorktreePath,
			req.Profile.ID, req.Task.ID, os.Getenv(envTraceparent))
		out := TrialExecution{
			Status: "ok", Summary: summary, WallClockSec: 0.5, InputTokens: 100,
			ReasoningTokens: 25, OutputCodeTokens: 75, TotalOutputTokens: 100,
			ReasoningOverheadRatio: 0, Turns: 2,
		}
		if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
			fmt.Fprintf(os.Stderr, "helper: encode stdout: %v", err)
			os.Exit(4)
		}
		os.Exit(0)
	case helperModeSleep:
		time.Sleep(2 * time.Second)
		os.Exit(0)
	case helperModeFailExit:
		fmt.Fprint(os.Stderr, "simulated bridge error")
		os.Exit(2)
	case helperModeMalformedJSON:
		fmt.Fprint(os.Stdout, "{not-valid-json")
		os.Exit(0)
	case helperModeEmptyStdout:
		os.Exit(0)
	default:
		fmt.Fprintf(os.Stderr, "helper: unknown mode %q", mode)
		os.Exit(5)
	}
}

// newHelperDriver builds a driver that re-executes this test binary as the bridge.
// Pre-conditions: mode is one of the helperMode* constants; extraEnv is KEY=VAL.
// Post-conditions: returned driver has helper env vars and an existing WorkDir.
func newHelperDriver(t *testing.T, mode string, extraEnv ...string) *CommandBridgeDriver {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("resolve test executable: %v", err)
	}
	driver, err := NewCommandBridgeDriver(exe, "-test.run=^TestHelperBridgeProcess$")
	if err != nil {
		t.Fatalf("NewCommandBridgeDriver: %v", err)
	}
	driver.Env = append([]string{envWantHelper + "=1", envHelperMode + "=" + mode}, extraEnv...)
	driver.WorkDir = t.TempDir()
	return driver
}

// disableHelper removes the helper opt-in so an accidental spawn exits 0 with
// empty stdout (ErrMalformedOutput) instead of masking a validation failure.
func disableHelper(driver *CommandBridgeDriver) *CommandBridgeDriver {
	driver.Env = []string{envHelperMode + "=" + helperModeSuccess}
	return driver
}

func newTrialRequest(trialID, traceID, spanID, worktreePath string, seed int) TrialRequest {
	return TrialRequest{
		TrialID: trialID, TraceID: traceID, SpanID: spanID, Seed: seed, WorktreePath: worktreePath,
		Profile: manifest.ModelProfile{ID: "model-profile-alpha"},
		Task:    manifest.BenchmarkTask{ID: "benchmark-task-77"},
	}
}

func requireWraps(t *testing.T, err error, targets ...error) {
	t.Helper()
	if err == nil {
		t.Fatalf("expected error wrapping %v, got nil", targets)
	}
	for _, target := range targets {
		if !errors.Is(err, target) {
			t.Fatalf("error %v does not wrap %v", err, target)
		}
	}
}

func requireValidIDs(t *testing.T, traceID, spanID string) {
	t.Helper()
	if len(traceID) != 32 {
		t.Fatalf("trace id %q length = %d, want 32", traceID, len(traceID))
	}
	if len(spanID) != 16 {
		t.Fatalf("span id %q length = %d, want 16", spanID, len(spanID))
	}
	if _, err := NewW3CTraceparent(traceID, spanID); err != nil {
		t.Fatalf("NewW3CTraceparent(%q, %q) = err %v, want generated pair accepted", traceID, spanID, err)
	}
}

// TestNewW3CTraceparent checks exact formatting plus trace/span boundary cases.
func TestNewW3CTraceparent(t *testing.T) {
	got, err := NewW3CTraceparent(validTraceID, validSpanID)
	if err != nil {
		t.Fatalf("NewW3CTraceparent valid pair = %q, %v; want no error", got, err)
	}
	if want := "00-" + validTraceID + "-" + validSpanID + "-01"; got != want {
		t.Fatalf("NewW3CTraceparent = %q, want %q", got, want)
	}

	tests := []struct {
		name    string
		traceID string
		spanID  string
		wantErr error
	}{
		{name: "trace empty", traceID: "", spanID: validSpanID, wantErr: ErrInvalidTraceID},
		{name: "trace 31 chars", traceID: validTraceID[:31], spanID: validSpanID, wantErr: ErrInvalidTraceID},
		{name: "trace 33 chars", traceID: validTraceID + "a", spanID: validSpanID, wantErr: ErrInvalidTraceID},
		{name: "trace uppercase", traceID: "4BF92F3577B34DA6A3CE929D0E0E4736", spanID: validSpanID, wantErr: ErrInvalidTraceID},
		{name: "trace non hex", traceID: "4bf92f3577b34da6a3ce929d0e0e473g", spanID: validSpanID, wantErr: ErrInvalidTraceID},
		{name: "trace all zeroes", traceID: "00000000000000000000000000000000", spanID: validSpanID, wantErr: ErrInvalidTraceID},
		{name: "span empty", traceID: validTraceID, spanID: "", wantErr: ErrInvalidSpanID},
		{name: "span 15 chars", traceID: validTraceID, spanID: validSpanID[:15], wantErr: ErrInvalidSpanID},
		{name: "span 17 chars", traceID: validTraceID, spanID: validSpanID + "f", wantErr: ErrInvalidSpanID},
		{name: "span uppercase", traceID: validTraceID, spanID: "00F067AA0BA902B7", wantErr: ErrInvalidSpanID},
		{name: "span non hex", traceID: validTraceID, spanID: "00f067aa0ba902bz", wantErr: ErrInvalidSpanID},
		{name: "span all zeroes", traceID: validTraceID, spanID: "0000000000000000", wantErr: ErrInvalidSpanID},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewW3CTraceparent(tc.traceID, tc.spanID)
			requireWraps(t, err, tc.wantErr)
		})
	}
}

// TestGenerateTraceIDs checks validity, lengths, uniqueness and concurrency safety.
func TestGenerateTraceIDs(t *testing.T) {
	t.Run("sequential uniqueness", func(t *testing.T) {
		seenTrace := make(map[string]bool)
		seenSpan := make(map[string]bool)
		for i := 0; i < 64; i++ {
			traceID, spanID, err := GenerateTraceIDs()
			if err != nil {
				t.Fatalf("GenerateTraceIDs call %d: %v", i, err)
			}
			requireValidIDs(t, traceID, spanID)
			if seenTrace[traceID] {
				t.Fatalf("duplicate trace id %q at call %d", traceID, i)
			}
			if seenSpan[spanID] {
				t.Fatalf("duplicate span id %q at call %d", spanID, i)
			}
			seenTrace[traceID], seenSpan[spanID] = true, true
		}
	})

	t.Run("concurrent uniqueness", func(t *testing.T) {
		const workers = 16
		type pair struct{ traceID, spanID string }
		pairs := make(chan pair, workers)
		failures := make(chan error, workers)
		var wg sync.WaitGroup
		for i := 0; i < workers; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				traceID, spanID, err := GenerateTraceIDs()
				if err != nil {
					failures <- fmt.Errorf("GenerateTraceIDs: %w", err)
					return
				}
				pairs <- pair{traceID: traceID, spanID: spanID}
			}()
		}
		wg.Wait()
		close(pairs)
		close(failures)
		for err := range failures {
			t.Fatalf("concurrent GenerateTraceIDs: %v", err)
		}
		seen := make(map[string]bool, workers)
		for p := range pairs {
			requireValidIDs(t, p.traceID, p.spanID)
			if seen[p.traceID] {
				t.Fatalf("concurrent duplicate trace id %q", p.traceID)
			}
			seen[p.traceID] = true
		}
		if len(seen) != workers {
			t.Fatalf("collected %d unique pairs, want %d", len(seen), workers)
		}
	})
}

// TestBuildSaltedSpec checks the salt prefix, body fidelity, determinism, cache
// busting and boundary inputs.
func TestBuildSaltedSpec(t *testing.T) {
	const body = "# Task\n\nWrite a Go function.\n\nReturn the answer.\n"
	saltLine := func(trialID string, seed int) string {
		return fmt.Sprintf("<!-- spark-eval-trial: %s seed: %d -->\n", trialID, seed)
	}
	// requireSalted asserts that got is exactly the salt prefix for
	// (trialID, seed) followed by wantBody, with wantBody left untouched.
	//
	// Pre-conditions: got is the result of BuildSaltedSpec(wantBody, trialID, seed).
	// Post-conditions: test fails unless got == saltLine(trialID, seed)+wantBody and
	// stripping that prefix from got yields wantBody unchanged.
	requireSalted := func(t *testing.T, got, wantBody, trialID string, seed int) {
		t.Helper()
		prefix := saltLine(trialID, seed)
		if got != prefix+wantBody {
			t.Fatalf("BuildSaltedSpec(%q, %q, %d) = %q, want %q", wantBody, trialID, seed, got, prefix+wantBody)
		}
		if stripped := strings.TrimPrefix(got, prefix); stripped != wantBody {
			t.Fatalf("stripping first line gave %q, want unchanged body %q", stripped, wantBody)
		}
	}

	t.Run("exact prefix and untouched body", func(t *testing.T) {
		got := BuildSaltedSpec(body, "trial-42", 2)
		if !strings.HasPrefix(got, "<!-- spark-eval-trial: trial-42 seed: 2 -->\n") {
			t.Fatalf("BuildSaltedSpec = %q, want exact salt prefix", got)
		}
		requireSalted(t, got, body, "trial-42", 2)
	})

	t.Run("deterministic", func(t *testing.T) {
		first := BuildSaltedSpec(body, "trial-det", 9)
		for i := 0; i < 5; i++ {
			if again := BuildSaltedSpec(body, "trial-det", 9); again != first {
				t.Fatalf("call %d = %q, want byte-identical %q", i, again, first)
			}
		}
	})

	t.Run("distinct across seeds", func(t *testing.T) {
		seen := make(map[string]bool)
		for _, seed := range []int{1, 2, 3} {
			out := BuildSaltedSpec(body, "trial-seeds", seed)
			if seen[out] {
				t.Fatalf("seed %d collided with an earlier salted spec", seed)
			}
			seen[out] = true
			requireSalted(t, out, body, "trial-seeds", seed)
		}
	})

	t.Run("distinct across trial ids", func(t *testing.T) {
		seen := make(map[string]bool)
		for _, trialID := range []string{"trial-a", "trial-b", "trial-c"} {
			out := BuildSaltedSpec(body, trialID, 2)
			if seen[out] {
				t.Fatalf("trial %q collided with an earlier salted spec", trialID)
			}
			seen[out] = true
			requireSalted(t, out, body, trialID, 2)
		}
	})

	t.Run("boundary inputs", func(t *testing.T) {
		requireSalted(t, BuildSaltedSpec("", "trial-empty", 0), "", "trial-empty", 0)
		requireSalted(t, BuildSaltedSpec("", "trial-neg", -1), "", "trial-neg", -1)
		requireSalted(t, BuildSaltedSpec(body, "trial-neg", -1), body, "trial-neg", -1)
		if got := BuildSaltedSpec("", "trial-empty", 0); got != saltLine("trial-empty", 0) {
			t.Fatalf("empty spec = %q, want salt line only %q", got, saltLine("trial-empty", 0))
		}
	})
}

// TestComputeReasoningRatio checks clamping, invalid inputs and range safety.
func TestComputeReasoningRatio(t *testing.T) {
	tests := []struct {
		name      string
		reasoning int
		total     int
		want      float64
	}{
		{name: "zero total", reasoning: 25, total: 0, want: 0.0},
		{name: "negative total", reasoning: 25, total: -100, want: 0.0},
		{name: "zero reasoning", reasoning: 0, total: 100, want: 0.0},
		{name: "negative reasoning", reasoning: -25, total: 100, want: 0.0},
		{name: "quarter", reasoning: 25, total: 100, want: 0.25},
		{name: "unity", reasoning: 100, total: 100, want: 1.0},
		{name: "clamped above one", reasoning: 150, total: 100, want: 1.0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := ComputeReasoningRatio(tc.reasoning, tc.total)
			if diff := got - tc.want; diff > 1e-9 || diff < -1e-9 {
				t.Fatalf("ComputeReasoningRatio(%d, %d) = %v, want %v", tc.reasoning, tc.total, got, tc.want)
			}
			if math.IsNaN(got) || math.IsInf(got, 0) {
				t.Fatalf("ComputeReasoningRatio(%d, %d) = %v, want finite", tc.reasoning, tc.total, got)
			}
			if got < 0.0 || got > 1.0 {
				t.Fatalf("ComputeReasoningRatio(%d, %d) = %v, want within [0.0, 1.0]", tc.reasoning, tc.total, got)
			}
		})
	}
}

// TestNewCommandBridgeDriver checks config validation and args defensive copy.
func TestNewCommandBridgeDriver(t *testing.T) {
	for _, blank := range []string{"", " ", "\t", " \n "} {
		driver, err := NewCommandBridgeDriver(blank, "ignored")
		if driver != nil {
			t.Fatalf("NewCommandBridgeDriver(%q) driver = %v, want nil", blank, driver)
		}
		requireWraps(t, err, ErrInvalidDriverConfig)
	}

	args := []string{"-test.run=^TestHelperBridgeProcess$", "--verbose"}
	driver, err := NewCommandBridgeDriver("/usr/bin/true", args...)
	if err != nil {
		t.Fatalf("NewCommandBridgeDriver valid command: %v", err)
	}
	if driver == nil {
		t.Fatal("NewCommandBridgeDriver valid command returned nil driver")
	}
	var agent AgentDriver = driver
	if agent == nil {
		t.Fatal("*CommandBridgeDriver must satisfy AgentDriver")
	}
	if len(driver.Args) != 2 || driver.Args[0] != args[0] {
		t.Fatalf("driver.Args = %v, want copy of %v", driver.Args, args)
	}
	args[0] = "MUTATED"
	args[1] = "MUTATED"
	if driver.Args[0] != "-test.run=^TestHelperBridgeProcess$" || driver.Args[1] != "--verbose" {
		t.Fatalf("driver.Args = %v, want defensive copy immune to caller mutation", driver.Args)
	}
}

// TestCommandBridgeDriverExecuteTrial checks stdin transmission, TRACEPARENT
// injection over a stale value, output decoding, timing and ratio auto-fill.
func TestCommandBridgeDriverExecuteTrial(t *testing.T) {
	const staleTraceparent = "00-11111111111111111111111111111111-1111111111111111-01"
	driver := newHelperDriver(t, helperModeSuccess, envTraceparent+"="+staleTraceparent)
	req := newTrialRequest("trial-success", validTraceID, validSpanID, t.TempDir(), 7)

	result, err := driver.ExecuteTrial(context.Background(), req)
	if err != nil {
		t.Fatalf("ExecuteTrial: %v", err)
	}
	if result.Status != "ok" || result.InputTokens != 100 || result.ReasoningTokens != 25 ||
		result.OutputCodeTokens != 75 || result.TotalOutputTokens != 100 || result.Turns != 2 {
		t.Fatalf("ExecuteTrial result = %+v, want helper echo fields", result)
	}
	if result.WallClockSec <= 0 {
		t.Fatalf("WallClockSec = %v, want > 0", result.WallClockSec)
	}
	if diff := result.ReasoningOverheadRatio - 0.25; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("ReasoningOverheadRatio = %v, want 0.25 auto-filled from 25/100", result.ReasoningOverheadRatio)
	}
	wantTraceparent := "00-" + validTraceID + "-" + validSpanID + "-01"
	for _, want := range []string{req.TrialID, fmt.Sprintf("|%d|", req.Seed), req.WorktreePath,
		req.Profile.ID, req.Task.ID, wantTraceparent} {
		if !strings.Contains(result.Summary, want) {
			t.Fatalf("Summary = %q, want substring %q", result.Summary, want)
		}
	}
	if strings.Contains(result.Summary, staleTraceparent) {
		t.Fatalf("Summary = %q, must not carry stale TRACEPARENT %q", result.Summary, staleTraceparent)
	}
}

// TestCommandBridgeDriverExecuteTrialValidation checks rejections never spawn a
// subprocess: the helper opt-in is cleared, so an accidental spawn would yield
// ErrMalformedOutput and could not satisfy the expected sentinel errors.
func TestCommandBridgeDriverExecuteTrialValidation(t *testing.T) {
	base := disableHelper(newHelperDriver(t, helperModeSuccess))
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	defer cancel()

	tests := []struct {
		name    string
		driver  *CommandBridgeDriver
		ctx     context.Context
		mutate  func(*TrialRequest)
		wantErr []error
	}{
		{name: "nil receiver", driver: nil, wantErr: []error{ErrInvalidDriverConfig}},
		{name: "blank command", driver: &CommandBridgeDriver{Command: "   "}, wantErr: []error{ErrInvalidDriverConfig}},
		{name: "blank trial id", driver: base, wantErr: []error{ErrInvalidTrialRequest}, mutate: func(r *TrialRequest) { r.TrialID = "" }},
		{name: "invalid trace id", driver: base, wantErr: []error{ErrInvalidTrialRequest, ErrInvalidTraceID}, mutate: func(r *TrialRequest) { r.TraceID = "nope" }},
		{name: "invalid span id", driver: base, wantErr: []error{ErrInvalidTrialRequest, ErrInvalidSpanID}, mutate: func(r *TrialRequest) { r.SpanID = "00F067AA0BA902B7" }},
		{name: "canceled context", driver: base, ctx: canceled, wantErr: []error{context.Canceled}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := tc.ctx
			if ctx == nil {
				ctx = context.Background()
			}
			req := newTrialRequest("trial-validate", validTraceID, validSpanID, t.TempDir(), 3)
			if tc.mutate != nil {
				tc.mutate(&req)
			}
			_, err := tc.driver.ExecuteTrial(ctx, req)
			requireWraps(t, err, tc.wantErr...)
		})
	}
}

// TestCommandBridgeDriverExecuteTrialSubprocess covers timeout, exit code and
// stdout parsing failures.
func TestCommandBridgeDriverExecuteTrialSubprocess(t *testing.T) {
	tests := []struct {
		name       string
		mode       string
		timeout    time.Duration
		maxElapsed time.Duration
		wantErr    []error
	}{
		{name: "context deadline exceeded", mode: helperModeSleep, timeout: 60 * time.Millisecond,
			maxElapsed: 500 * time.Millisecond, wantErr: []error{ErrSubprocessFailed, context.DeadlineExceeded}},
		{name: "non-zero exit code", mode: helperModeFailExit, wantErr: []error{ErrSubprocessFailed}},
		{name: "malformed json stdout", mode: helperModeMalformedJSON, wantErr: []error{ErrMalformedOutput}},
		{name: "empty stdout", mode: helperModeEmptyStdout, wantErr: []error{ErrMalformedOutput}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			driver := newHelperDriver(t, tc.mode)
			req := newTrialRequest("trial-subprocess", validTraceID, validSpanID, t.TempDir(), 5)
			ctx := context.Background()
			if tc.timeout > 0 {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, tc.timeout)
				defer cancel()
			}
			start := time.Now()
			_, err := driver.ExecuteTrial(ctx, req)
			requireWraps(t, err, tc.wantErr...)
			if elapsed := time.Since(start); tc.maxElapsed > 0 && elapsed > tc.maxElapsed {
				t.Fatalf("ExecuteTrial took %v, want under %v for fast cancellation", elapsed, tc.maxElapsed)
			}
		})
	}
}

// TestCommandBridgeDriverExecuteTrialConcurrent proves per-call isolation under -race.
func TestCommandBridgeDriverExecuteTrialConcurrent(t *testing.T) {
	const workers = 4
	driver := newHelperDriver(t, helperModeSuccess)
	worktrees := make([]string, workers)
	for i := range worktrees {
		worktrees[i] = t.TempDir()
	}

	type outcome struct {
		trialID string
		summary string
		seed    int
		index   int
		err     error
	}
	results := make(chan outcome, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		req := newTrialRequest(
			fmt.Sprintf("trial-concurrent-%d", i),
			fmt.Sprintf("%032x", 0x1000+i),
			fmt.Sprintf("%016x", 0x2000+i),
			worktrees[i], 10+i,
		)
		wg.Add(1)
		go func(req TrialRequest, index int) {
			defer wg.Done()
			res, err := driver.ExecuteTrial(context.Background(), req)
			results <- outcome{trialID: req.TrialID, summary: res.Summary, seed: req.Seed, index: index, err: err}
		}(req, i)
	}
	wg.Wait()
	close(results)

	seen := make(map[string]bool, workers)
	for got := range results {
		if got.err != nil {
			t.Fatalf("ExecuteTrial for %s: %v", got.trialID, got.err)
		}
		wantTraceparent := fmt.Sprintf("00-%032x-%016x-01", 0x1000+got.index, 0x2000+got.index)
		for _, want := range []string{got.trialID, fmt.Sprintf("|%d|", got.seed), wantTraceparent} {
			if !strings.Contains(got.summary, want) {
				t.Fatalf("Summary = %q, want substring %q (cross-talk?)", got.summary, want)
			}
		}
		if seen[got.summary] {
			t.Fatalf("duplicate Summary %q across concurrent trials", got.summary)
		}
		seen[got.summary] = true
	}
}
