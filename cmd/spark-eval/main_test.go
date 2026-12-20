package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/paulojauregui/spark-model-eval/internal/bridge"
	"github.com/paulojauregui/spark-model-eval/internal/manifest"
	"github.com/paulojauregui/spark-model-eval/internal/report"
	"github.com/paulojauregui/spark-model-eval/internal/sandbox"
	"github.com/paulojauregui/spark-model-eval/internal/vllmctl"
)

const profilesDir = "../../profiles"

// runCLI invokes Run with fresh buffers.
//
// Pre-conditions: ctx may be nil to exercise the guard; args excludes argv[0].
// Post-conditions: Returns the exit code plus the captured stdout/stderr.
func runCLI(ctx context.Context, args ...string) (int, string, string) {
	var out, errOut bytes.Buffer
	code := Run(ctx, args, &out, &errOut)
	return code, out.String(), errOut.String()
}

// requireExit asserts the exit code, dumping streams on mismatch.
//
// Pre-conditions: t is a live *testing.T.
// Post-conditions: Fails t when code differs from want.
func requireExit(t *testing.T, code, want int, out, errOut string) {
	t.Helper()
	if code != want {
		t.Fatalf("exit=%d want=%d\nstdout=%q\nstderr=%q", code, want, out, errOut)
	}
}

// writeTrials marshals records into a fresh temp JSON file.
//
// Pre-conditions: records must be JSON-serializable.
// Post-conditions: Returns the file path, removed with the temp dir.
func writeTrials(t *testing.T, records []report.TrialRecord) string {
	t.Helper()
	data, err := json.Marshal(records)
	if err != nil {
		t.Fatalf("marshal trials: %v", err)
	}
	path := filepath.Join(t.TempDir(), "trials.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write trials: %v", err)
	}
	return path
}

// trial builds a fully populated TrialRecord for one cohort cell.
//
// Pre-conditions: profile and model identify the cohort; regime is isolated or
// co_resident; task and seed identify the measurement cell.
// Post-conditions: Returns a record with non-zero tokens, latency, and gates.
func trial(id, profile, model, task, regime string, seed int) report.TrialRecord {
	return report.TrialRecord{
		TrialID: id, ProfileID: profile, ModelID: model, TaskID: task,
		Tier: manifest.TierSynthesis, Seed: seed, ContentionRegime: regime,
		TraceID: "trace-" + id, MLflowRunID: "run-" + id,
		Execution: bridge.TrialExecution{Status: "ok", WallClockSec: 12.5, InputTokens: 4000,
			ReasoningTokens: 1200, OutputCodeTokens: 800, TotalOutputTokens: 2000,
			ReasoningOverheadRatio: 0.6, Turns: 3},
		Gate: sandbox.GateBreakdown{VerificationPassed: true, ZeroEmojis: true, DbCCompliant: true,
			AbsoluteImportsClean: true, TargetScopeClean: true},
		SpecDelta: vllmctl.SpecDecodeDelta{MeanTokensPerStep: 2.4, MeanTPOTMs: 11.5},
		Hardware:  vllmctl.HardwareSummary{Samples: 42, PeakMemUsedGiB: 61.2, MinMemAvailableGiB: 3.4, MaxSwapDeltaMiB: 2.0},
	}
}

// fullCohorts returns the four-cohort fixture across task-1 and task-2.
//
// Pre-conditions: None.
// Post-conditions: Returns 8 records covering three isolated profiles plus one
// co-resident candidate cohort, where M2 (glimmer15-nvfp4) emits 1200 output
// tokens versus M0 (qwen38-fp4) at 2000, a 40 percent reduction at equal
// Pass@1 and WallClockSec, so hypotheses H1 through H4 are all supported.
func fullCohorts() []report.TrialRecord {
	cohorts := []struct {
		profile, model, regime string
		total, reasoning       int
		ratio                  float64
	}{
		{"qwen38-fp4", "nvidia/Qwen3.8-Flash-Next-FP4-Local", report.ContentionIsolated, 2000, 1200, 0.6},
		{"glimmer15-bf16", "meta-models/Muse-Glimmer-1.5-30B", report.ContentionIsolated, 2000, 1200, 0.6},
		{"glimmer15-nvfp4", "meta-models/Muse-Glimmer-1.5-30B-NVFP4", report.ContentionIsolated, 1200, 600, 0.5},
		{"glimmer15-nvfp4", "meta-models/Muse-Glimmer-1.5-30B-NVFP4", report.ContentionCoResident, 1200, 600, 0.5},
	}
	var records []report.TrialRecord
	for _, task := range []string{"task-1", "task-2"} {
		for i, c := range cohorts {
			rec := trial(fmt.Sprintf("t-%d-%s", i, task), c.profile, c.model, task, c.regime, 1)
			rec.Execution.TotalOutputTokens = c.total
			rec.Execution.ReasoningTokens = c.reasoning
			rec.Execution.ReasoningOverheadRatio = c.ratio
			records = append(records, rec)
		}
	}
	return records
}

func TestVersion(t *testing.T) {
	code, out, errOut := runCLI(context.Background(), "version")
	requireExit(t, code, ExitOK, out, errOut)
	if out != "spark-model-eval "+Version+"\n" {
		t.Fatalf("stdout=%q", out)
	}
	if errOut != "" {
		t.Fatalf("stderr=%q", errOut)
	}
}

func TestVersionUsageErrors(t *testing.T) {
	for _, args := range [][]string{{"version", "--bogus"}, {"version", "extra"}} {
		code, _, errOut := runCLI(context.Background(), args...)
		requireExit(t, code, ExitUsage, "", errOut)
		if strings.TrimSpace(errOut) == "" {
			t.Fatalf("args %v: empty stderr diagnostic", args)
		}
	}
}

func TestNilStreamsDoNotPanic(t *testing.T) {
	if code := Run(context.Background(), []string{"version"}, nil, nil); code != ExitOK {
		t.Fatalf("exit=%d want=%d", code, ExitOK)
	}
}

func TestNilContextIsError(t *testing.T) {
	//nolint:staticcheck // deliberate nil ctx to exercise the guard.
	code, _, errOut := runCLI(nil, "version")
	requireExit(t, code, ExitError, "", errOut)
}

func TestUsageBoundaries(t *testing.T) {
	cases := [][]string{
		{},
		{"unknown"},
		{"validate"},
		{"validate", "--nope"},
		{"baseline-mine"},
		{"baseline-mine", "--nope"},
		{"report"},
		{"report", "--nope"},
	}
	for _, args := range cases {
		code, out, errOut := runCLI(context.Background(), args...)
		requireExit(t, code, ExitUsage, out, errOut)
	}
	code, out, errOut := runCLI(context.Background())
	requireExit(t, code, ExitUsage, out, errOut)
}

func TestValidateProfilesDir(t *testing.T) {
	code, out, errOut := runCLI(context.Background(), "validate", "--profiles-dir", profilesDir)
	requireExit(t, code, ExitOK, out, errOut)
	for _, want := range []string{
		"glimmer15-bf16", "glimmer15-nvfp4", "qwen38-fp4",
		"meta-models/Muse-Glimmer-1.5-30B", "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
		"nvidia/Qwen3.8-Flash-Next-FP4-Local",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("stdout missing %q\n%s", want, out)
		}
	}
	if strings.ContainsAny(out, "\U0001F600\U0001F680\U0001F389\u2705\u274C") {
		t.Fatalf("stdout contains emojis:\n%s", out)
	}
}

func TestValidateFailureCases(t *testing.T) {
	empty := t.TempDir()
	bad := t.TempDir()
	if err := os.WriteFile(filepath.Join(bad, "bad.yaml"), []byte("id: bad\ngpu_memory_utilization: 1.5\n"), 0o600); err != nil {
		t.Fatalf("write bad profile: %v", err)
	}
	for _, dir := range []string{empty, filepath.Join(empty, "missing"), bad} {
		code, out, errOut := runCLI(context.Background(), "validate", "--profiles-dir", dir)
		requireExit(t, code, ExitError, out, errOut)
		if strings.TrimSpace(errOut) == "" {
			t.Fatalf("dir %q: missing stderr diagnostic", dir)
		}
	}
}

const langfuseBody = `{"data":[{"id":"g1","traceId":"t1","model":"target-model","promptTokens":400,"completionTokens":200,"latency":2.0},{"id":"g2","traceId":"t2","model":"target-model","promptTokens":600,"completionTokens":300,"latency":3.0},{"id":"g3","traceId":"t3","model":"other-model","promptTokens":999,"completionTokens":999,"latency":1.0}],"meta":{"page":1,"limit":50,"totalItems":3,"totalPages":1}}`

// newLangfuseServer mocks GET /api/public/observations.
//
// Pre-conditions: status is the HTTP code to reply with; body the JSON payload;
// seen may be nil or a pointer to capture the Authorization header.
// Post-conditions: Returns a started server; caller must Close it.
func newLangfuseServer(t *testing.T, status int, body string, seen *string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/public/observations" || r.Method != http.MethodGet {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if seen != nil {
			*seen = r.Header.Get("Authorization")
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
}

func TestBaselineMineSuccess(t *testing.T) {
	var auth string
	lf := newLangfuseServer(t, http.StatusOK, langfuseBody, &auth)
	defer lf.Close()
	t.Setenv("LANGFUSE_AUTH_B64", "dGVzdDprZXk=")

	code, out, errOut := runCLI(context.Background(), "baseline-mine", "--langfuse-url", lf.URL, "--model", "target-model")
	requireExit(t, code, ExitOK, out, errOut)
	if auth != "Basic dGVzdDprZXk=" {
		t.Fatalf("Authorization=%q", auth)
	}
	for _, want := range []string{"input_tokens", "output_tokens", "latency_sec", "tok_per_sec"} {
		if !strings.Contains(out, want) {
			t.Fatalf("stdout missing %q\n%s", want, out)
		}
	}
}

func TestBaselineMineWithMLflow(t *testing.T) {
	lf := newLangfuseServer(t, http.StatusOK, langfuseBody, nil)
	defer lf.Close()
	t.Setenv("LANGFUSE_AUTH_B64", "dGVzdDprZXk=")

	var mu sync.Mutex
	hits := map[string]int{}
	logBatchPayload := ""
	mlflow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		hits[r.URL.Path]++
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/2.0/mlflow/experiments/get-by-name":
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"error_code":"RESOURCE_DOES_NOT_EXIST"}`))
		case "/api/2.0/mlflow/experiments/create":
			_, _ = w.Write([]byte(`{"experiment_id":"exp-42"}`))
		case "/api/2.0/mlflow/runs/create":
			_, _ = w.Write([]byte(`{"run":{"info":{"run_id":"run-99","experiment_id":"exp-42","artifact_uri":"mlflow-artifacts:/exp-42/run-99/artifacts"}}}`))
		case "/api/2.0/mlflow/runs/log-batch":
			buf := new(bytes.Buffer)
			_, _ = buf.ReadFrom(r.Body)
			mu.Lock()
			logBatchPayload = buf.String()
			mu.Unlock()
			_, _ = w.Write([]byte(`{}`))
		case "/api/2.0/mlflow/runs/update":
			_, _ = w.Write([]byte(`{}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mlflow.Close()

	code, out, errOut := runCLI(context.Background(), "baseline-mine",
		"--langfuse-url", lf.URL, "--model", "target-model", "--limit-pages", "1",
		"--mlflow-url", mlflow.URL, "--mlflow-experiment", "spark-baseline")
	requireExit(t, code, ExitOK, out, errOut)
	if !strings.Contains(out, "run-99") {
		t.Fatalf("stdout missing run-99:\n%s", out)
	}
	mu.Lock()
	defer mu.Unlock()
	for _, path := range []string{
		"/api/2.0/mlflow/experiments/get-by-name",
		"/api/2.0/mlflow/experiments/create",
		"/api/2.0/mlflow/runs/create",
		"/api/2.0/mlflow/runs/log-batch",
		"/api/2.0/mlflow/runs/update",
	} {
		if hits[path] == 0 {
			t.Fatalf("mlflow endpoint %s not hit: %v", path, hits)
		}
	}
	if !strings.Contains(logBatchPayload, "metrics") || !strings.Contains(logBatchPayload, "params") {
		t.Fatalf("log-batch payload lacks metrics/params: %s", logBatchPayload)
	}
}

func TestBaselineMineBoundaries(t *testing.T) {
	ctx := context.Background()
	lf := newLangfuseServer(t, http.StatusOK, langfuseBody, nil)
	defer lf.Close()

	code, out, errOut := runCLI(ctx, "baseline-mine", "--langfuse-url", lf.URL, "--model", "target-model", "--limit-pages", "0")
	requireExit(t, code, ExitUsage, out, errOut)

	empty := newLangfuseServer(t, http.StatusOK, `{"data":[],"meta":{"page":1,"limit":50,"totalItems":0,"totalPages":0}}`, nil)
	defer empty.Close()
	code, out, errOut = runCLI(ctx, "baseline-mine", "--langfuse-url", empty.URL, "--model", "target-model")
	requireExit(t, code, ExitError, out, errOut)

	failing := newLangfuseServer(t, http.StatusInternalServerError, `{"error":"boom"}`, nil)
	defer failing.Close()
	code, out, errOut = runCLI(ctx, "baseline-mine", "--langfuse-url", failing.URL, "--model", "target-model")
	requireExit(t, code, ExitError, out, errOut)

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	code, out, errOut = runCLI(canceled, "baseline-mine", "--langfuse-url", lf.URL, "--model", "target-model")
	requireExit(t, code, ExitError, out, errOut)
}

func TestReportFullCohorts(t *testing.T) {
	in := writeTrials(t, fullCohorts())
	outPath := filepath.Join(t.TempDir(), "report.md")
	code, out, errOut := runCLI(context.Background(), "report", "--input", in, "--out", outPath, "--experiment-name", "Spark Eval v1")
	requireExit(t, code, ExitOK, out, errOut)

	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	text := string(data)
	for _, want := range []string{
		"# Experiment Report: Spark Eval v1", "## Profile Aggregates",
		"qwen38-fp4", "glimmer15-bf16", "glimmer15-nvfp4",
		"## Hypothesis Verdicts", "H1", "H2", "H3", "H4", "SUPPORTED",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("report missing %q\n%s", want, text)
		}
	}
	if strings.ContainsAny(text, "\U0001F600\U0001F680\U0001F389\u2705\u274C") {
		t.Fatalf("report contains emojis:\n%s", text)
	}
}

func TestReportPartialCohort(t *testing.T) {
	in := writeTrials(t, []report.TrialRecord{
		trial("t1", "qwen38-fp4", "nvidia/Qwen3.8-Flash-Next-FP4-Local", "task-1", report.ContentionIsolated, 1),
	})
	outPath := filepath.Join(t.TempDir(), "report.md")
	code, out, errOut := runCLI(context.Background(), "report", "--input", in, "--out", outPath)
	requireExit(t, code, ExitOK, out, errOut)

	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	if !strings.Contains(string(data), "_No hypothesis verdicts recorded._") {
		t.Fatalf("report lacks verdict placeholder:\n%s", data)
	}
}

func TestReportInputErrors(t *testing.T) {
	dir := t.TempDir()
	missing := filepath.Join(dir, "absent.json")
	malformed := filepath.Join(dir, "malformed.json")
	emptyArr := filepath.Join(dir, "empty.json")
	if err := os.WriteFile(malformed, []byte("{not json"), 0o600); err != nil {
		t.Fatalf("write malformed: %v", err)
	}
	if err := os.WriteFile(emptyArr, []byte("[]"), 0o600); err != nil {
		t.Fatalf("write empty: %v", err)
	}
	outPath := filepath.Join(dir, "report.md")
	for _, in := range []string{missing, malformed, emptyArr} {
		code, out, errOut := runCLI(context.Background(), "report", "--input", in, "--out", outPath)
		requireExit(t, code, ExitError, out, errOut)
	}
}

func TestConcurrentRun(t *testing.T) {
	ctx := context.Background()
	outDir := t.TempDir()
	in := writeTrials(t, fullCohorts())
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			var args []string
			switch i % 3 {
			case 0:
				args = []string{"version"}
			case 1:
				args = []string{"validate", "--profiles-dir", profilesDir}
			default:
				args = []string{"report", "--input", in, "--out", filepath.Join(outDir, fmt.Sprintf("r-%d.md", i))}
			}
			var out, errOut bytes.Buffer
			if code := Run(ctx, args, &out, &errOut); code != ExitOK {
				t.Errorf("goroutine %d: exit=%d stdout=%q stderr=%q", i, code, out.String(), errOut.String())
			}
		}(i)
	}
	wg.Wait()
}
