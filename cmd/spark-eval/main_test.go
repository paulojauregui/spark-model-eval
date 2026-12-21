package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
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

// writeExecScript stores body as an executable shell script in a temp dir.
//
// Pre-conditions: body is valid POSIX shell text.
// Post-conditions: Returns the script path with mode 0o755, removed with the
// temp dir.
func writeExecScript(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "runner.sh")
	if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
		t.Fatalf("write script: %v", err)
	}
	return path
}

func TestInitSuiteSuccess(t *testing.T) {
	seedDir := filepath.Join(t.TempDir(), "seed")
	code, out, errOut := runCLI(context.Background(), "init-suite", "--dir", seedDir)
	requireExit(t, code, ExitOK, out, errOut)
	if errOut != "" {
		t.Fatalf("stderr=%q want empty", errOut)
	}

	raw, err := exec.Command("git", "-C", seedDir, "rev-parse", "HEAD").Output()
	if err != nil {
		t.Fatalf("git rev-parse HEAD: %v", err)
	}
	sha := strings.TrimSpace(string(raw))
	if len(sha) != 40 {
		t.Fatalf("sha=%q len=%d want 40", sha, len(sha))
	}
	if !strings.Contains(out, seedDir) {
		t.Fatalf("stdout missing seed dir %q\n%s", seedDir, out)
	}
	if !strings.Contains(out, sha) {
		t.Fatalf("stdout missing commit sha %q\n%s", sha, out)
	}
}

func TestInitSuiteUsageAndFailures(t *testing.T) {
	for _, args := range [][]string{
		{"init-suite"},
		{"init-suite", "--bogus"},
		{"init-suite", "--dir", "x", "extra"},
	} {
		code, out, errOut := runCLI(context.Background(), args...)
		requireExit(t, code, ExitUsage, out, errOut)
	}

	filled := t.TempDir()
	if err := os.WriteFile(filepath.Join(filled, "keep.txt"), []byte("x\n"), 0o600); err != nil {
		t.Fatalf("write seed file: %v", err)
	}
	code, out, errOut := runCLI(context.Background(), "init-suite", "--dir", filled)
	requireExit(t, code, ExitError, out, errOut)

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	code, out, errOut = runCLI(canceled, "init-suite", "--dir", filepath.Join(t.TempDir(), "aborted"))
	requireExit(t, code, ExitError, out, errOut)
}

func TestSSHCommandRunnerAndArgs(t *testing.T) {
	const host = "paulo@happy.tail749110.ts.net"
	want := []string{"-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "cat /proc/meminfo"}
	if got := sshArgs(host, "cat /proc/meminfo"); !reflect.DeepEqual(got, want) {
		t.Fatalf("sshArgs=%v want %v", got, want)
	}

	echo := writeExecScript(t, "#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
	out, err := (&sshCommandRunner{host: host, binary: echo}).Run(context.Background(), "cat /proc/meminfo")
	if err != nil {
		t.Fatalf("run echo: %v", err)
	}
	for _, want := range []string{"BatchMode=yes", "ConnectTimeout=10", host, "cat /proc/meminfo"} {
		if !strings.Contains(out, want) {
			t.Fatalf("output missing %q\n%s", want, out)
		}
	}

	if _, err := (&sshCommandRunner{host: " ", binary: echo}).Run(context.Background(), "uptime"); err == nil {
		t.Fatal("blank host: want error")
	}
	failing := writeExecScript(t, "#!/bin/sh\nexit 1\n")
	if _, err := (&sshCommandRunner{host: host, binary: failing}).Run(context.Background(), "uptime"); err == nil {
		t.Fatal("non-zero exit: want error")
	}
}

func TestBuildMetricsProbeAndNormalizeURL(t *testing.T) {
	for raw, want := range map[string]string{
		"http://happy:8000/":    "http://happy:8000",
		"http://happy:8000/v1/": "http://happy:8000",
		"  ":                    "",
	} {
		if got := normalizeVLLMBaseURL(raw); got != want {
			t.Fatalf("normalizeVLLMBaseURL(%q)=%q want %q", raw, got, want)
		}
	}

	body := "vllm:spec_decode_num_drafts_total 10\n" +
		"vllm:spec_decode_num_draft_tokens_total 40\n" +
		"vllm:spec_decode_num_accepted_tokens_total 30\n"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	prober := &vllmctl.HTTPClientProber{Client: srv.Client()}
	snap, err := buildMetricsProbe(prober, srv.URL+"/metrics")(context.Background())
	if err != nil {
		t.Fatalf("probe metrics: %v", err)
	}
	if snap.NumAcceptedTokens != 30 {
		t.Fatalf("accepted tokens=%v want 30", snap.NumAcceptedTokens)
	}
	if _, err := buildMetricsProbe(prober, srv.URL+"/bad")(context.Background()); err == nil {
		t.Fatal("probe /bad: want error")
	}
}

func TestRunUsageBoundaries(t *testing.T) {
	for _, args := range [][]string{
		{"run"},
		{"run", "--nope"},
		{"run", "--manifest", "m.yaml", "extra"},
		{"run", "--manifest", "m.yaml", "--spec-decode-tokens", "-1"},
		{"run", "--manifest", "m.yaml", "--min-timeout-sec", "-1"},
		{"run", "--manifest", "m.yaml", "--contention", "bogus"},
		{"run", "--manifest", "m.yaml", "--skip-profile-switch", "--worker-python", ""},
		{"run", "--manifest", "m.yaml", "--ssh-host", ""},
		{"run", "--manifest", "m.yaml", "--vllm-url", ""},
	} {
		code, out, errOut := runCLI(context.Background(), args...)
		requireExit(t, code, ExitUsage, out, errOut)
	}

	if !strings.Contains(usageText, "--min-timeout-sec") {
		t.Fatalf("usageText missing --min-timeout-sec:\n%s", usageText)
	}
}

// runTaskYAML renders a task document rooted at repoPath.
//
// Pre-conditions: repoPath is an existing directory path; id is non-empty.
// Post-conditions: Returns YAML for a calibration-eligible tier1 Go task that
// verifies with "go test ./...".
func runTaskYAML(id, repoPath string, calibration bool) string {
	return fmt.Sprintf(`id: %s
title: Mini Go Task
tier: tier1_synthesis
language: go
repo_path: %s
target_files:
  - calc.go
spec_markdown: "Verify Add works."
verification_command: "go test ./..."
timeout_sec: 30
calibration: %v
`, id, repoPath, calibration)
}

// initMiniGoRepo builds a throwaway committed Go module used as a seed repo.
//
// Pre-conditions: git and go are on PATH.
// Post-conditions: Returns a temp dir holding go.mod, calc.go and calc_test.go
// committed on branch main under an isolated git identity; the dir is removed
// with the test.
func initMiniGoRepo(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module example.com/mockrepo\n\ngo 1.27\n",
		"calc.go": "package mockrepo\n\n" +
			"// Add sums two integers.\n" +
			"// Pre-conditions: None.\n" +
			"// Post-conditions: Returns a + b.\n" +
			"func Add(a, b int) int { return a + b }\n",
		"calc_test.go": "package mockrepo\n\n" +
			"import \"testing\"\n\n" +
			"func TestAdd(t *testing.T) {\n" +
			"\tif Add(2, 3) != 5 { t.Fatal(\"bad sum\") }\n" +
			"}\n",
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	env := append(os.Environ(),
		"GIT_AUTHOR_NAME=test",
		"GIT_AUTHOR_EMAIL=test@example.com",
		"GIT_COMMITTER_NAME=test",
		"GIT_COMMITTER_EMAIL=test@example.com",
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_CONFIG_GLOBAL=/dev/null",
	)
	steps := [][]string{
		{"init", "-b", "main"},
		{"add", "--all"},
		{"-c", "commit.gpgsign=false", "commit", "-m", "init"},
	}
	for _, args := range steps {
		cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
		cmd.Env = env
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	return dir
}

func TestRunEndToEndWithMockWorker(t *testing.T) {
	repoRoot := t.TempDir()
	seedRepo := initMiniGoRepo(t)

	writeFile := func(rel, body string) string {
		t.Helper()
		path := filepath.Join(repoRoot, rel)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", rel, err)
		}
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
		return path
	}

	writeFile("profiles/glimmer15-nvfp4.yaml", `id: glimmer15-nvfp4
model_id: meta-models/Muse-Glimmer-1.5-30B-NVFP4
container_name: glimmer15-nvfp4
gpu_memory_utilization: 0.32
max_model_len: 262144
reasoning_effort: high
spec_decode_tokens: 15
`)
	writeFile("tasks/T01.yaml", runTaskYAML("T01", seedRepo, true))
	writeFile("tasks/T02.yaml", runTaskYAML("T02", seedRepo, false))
	manifestPath := writeFile("manifest.yaml", `id: exp-mini
name: Mini Eval
mlflow_experiment: mini-exp
seeds:
  - 101
profile_paths:
  - profiles/glimmer15-nvfp4.yaml
task_paths:
  - tasks/T01.yaml
  - tasks/T02.yaml
`)

	capturePath := filepath.Join(t.TempDir(), "worker_capture.txt")
	mockWorker := writeExecScript(t, "#!/bin/sh\n"+
		"{\n"+
		"  printf 'TRACEPARENT=%s\\n' \"$TRACEPARENT\"\n"+
		"  printf 'SPARK_UPSTREAM_URL=%s\\n' \"$SPARK_UPSTREAM_URL\"\n"+
		"  cat\n"+
		"} > '"+capturePath+"'\n"+
		"printf '{\"status\":\"ok\",\"failure_code\":\"NONE\",\"summary\":\"mock ok\",\"wall_clock_sec\":0.5,\"input_tokens\":500,\"reasoning_tokens\":100,\"output_code_tokens\":200,\"total_output_tokens\":300,\"reasoning_overhead_ratio\":0.3333,\"turns\":2}\\n'\n")

	var metricsCalls atomic.Int64
	vllmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			_, _ = w.Write([]byte("ok"))
		case "/metrics":
			drafts, draftTokens, accepted := "20", "80", "60"
			if metricsCalls.Add(1) == 1 {
				drafts, draftTokens, accepted = "10", "40", "30"
			}
			_, _ = fmt.Fprintf(w,
				"vllm:spec_decode_num_drafts_total %s\n"+
					"vllm:spec_decode_num_draft_tokens_total %s\n"+
					"vllm:spec_decode_num_accepted_tokens_total %s\n",
				drafts, draftTokens, accepted)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer vllmSrv.Close()

	mlflowSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/2.0/mlflow/experiments/get-by-name":
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"error":{"message":"not found"}}`))
		case "/api/2.0/mlflow/experiments/create":
			_, _ = w.Write([]byte(`{"experiment_id":"exp-1"}`))
		case "/api/2.0/mlflow/runs/create":
			_, _ = w.Write([]byte(`{"run":{"info":{"run_id":"run-1","experiment_id":"exp-1","artifact_uri":"s3://bucket/run-1"}}}`))
		case "/api/2.0/mlflow/runs/log-batch", "/api/2.0/mlflow/runs/update":
			_, _ = w.Write([]byte(`{}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mlflowSrv.Close()

	var langfuseHits atomic.Int64
	langfuseSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/api/public/scores" {
			langfuseHits.Add(1)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"s1"}`))
	}))
	defer langfuseSrv.Close()

	trialsOut := filepath.Join(t.TempDir(), "trials.json")
	reportOut := filepath.Join(t.TempDir(), "report.md")

	code, out, errOut := runCLI(context.Background(),
		"run",
		"--manifest", manifestPath,
		"--repo-root", repoRoot,
		"--seed-repo", seedRepo,
		"--worktree-root", filepath.Join(t.TempDir(), "wt"),
		"--profile", "glimmer15-nvfp4",
		"--calibration-only",
		"--reasoning-effort", "medium",
		"--spec-decode-tokens", "8",
		"--min-timeout-sec", "720",
		"--contention", "isolated",
		"--skip-profile-switch",
		"--ssh-host", "",
		"--vllm-url", vllmSrv.URL,
		"--worker-python", "/bin/sh",
		"--worker-script", mockWorker,
		"--trials-out", trialsOut,
		"--report-out", reportOut,
		"--mlflow-url", mlflowSrv.URL,
		"--langfuse-url", langfuseSrv.URL,
	)
	requireExit(t, code, ExitOK, out, errOut)

	raw, err := os.ReadFile(trialsOut)
	if err != nil {
		t.Fatalf("read trials: %v", err)
	}
	var records []report.TrialRecord
	if err := json.Unmarshal(raw, &records); err != nil {
		t.Fatalf("unmarshal trials: %v\n%s", err, raw)
	}
	if len(records) != 1 {
		t.Fatalf("records=%d want 1\n%s", len(records), raw)
	}
	rec := records[0]
	if rec.TaskID != "T01" {
		t.Fatalf("task id=%q want T01", rec.TaskID)
	}
	if rec.ProfileID != "glimmer15-nvfp4" {
		t.Fatalf("profile id=%q want glimmer15-nvfp4", rec.ProfileID)
	}
	if rec.Seed != 101 {
		t.Fatalf("seed=%d want 101", rec.Seed)
	}
	if !rec.Gate.AllPassed() {
		t.Fatalf("gate not passed: %+v", rec.Gate)
	}
	if rec.SpecDelta.AcceptedTokens != 30 {
		t.Fatalf("accepted tokens=%v want 30", rec.SpecDelta.AcceptedTokens)
	}
	if rec.MLflowRunID == "" {
		t.Fatal("mlflow run id is empty")
	}

	if got := langfuseHits.Load(); got < 2 {
		t.Fatalf("langfuse score hits=%d want >= 2", got)
	}

	captured, err := os.ReadFile(capturePath)
	if err != nil {
		t.Fatalf("read worker capture: %v", err)
	}
	captureText := string(captured)
	for _, want := range []string{
		"TRACEPARENT=00-",
		"SPARK_UPSTREAM_URL=" + vllmSrv.URL + "/v1",
		"\"reasoning_effort\":\"medium\"",
		"\"spec_decode_tokens\":8",
		"\"timeout_sec\":720",
	} {
		if !strings.Contains(captureText, want) {
			t.Fatalf("worker capture missing %q\n%s", want, captureText)
		}
	}

	rendered, err := os.ReadFile(reportOut)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	if !strings.Contains(string(rendered), "# Experiment Report: Mini Eval") {
		t.Fatalf("report missing title\n%s", rendered)
	}
}

func TestRunCanceledContext(t *testing.T) {
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	code, out, errOut := runCLI(canceled,
		"run",
		"--manifest", filepath.Join(t.TempDir(), "m.yaml"),
		"--skip-profile-switch",
		"--ssh-host", "",
		"--vllm-url", "",
		"--worker-python", "/bin/sh",
		"--worker-script", "",
	)
	requireExit(t, code, ExitError, out, errOut)
}
