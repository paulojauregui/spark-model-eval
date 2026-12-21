// Package runner_test contains permanent black-box unit tests for the
// experiment orchestrator.
package runner_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/bridge"
	"github.com/paulojauregui/spark-model-eval/internal/report"
	"github.com/paulojauregui/spark-model-eval/internal/runner"
	"github.com/paulojauregui/spark-model-eval/internal/tracker"
	"github.com/paulojauregui/spark-model-eval/internal/vllmctl"
)

// fakeDriver is a thread-safe bridge.AgentDriver double.
//
// Pre-conditions: fn may be nil, in which case ExecuteTrial returns a
// successful execution with a canned summary.
// Post-conditions: every request received is appended to reqs under mu.
type fakeDriver struct {
	mu   sync.Mutex
	reqs []bridge.TrialRequest
	fn   func(context.Context, bridge.TrialRequest) (bridge.TrialExecution, error)
}

// ExecuteTrial implements bridge.AgentDriver.
//
// Pre-conditions: ctx is non-nil; req carries a TrialID.
// Post-conditions: req is recorded and the fn result is returned verbatim.
func (d *fakeDriver) ExecuteTrial(ctx context.Context, req bridge.TrialRequest) (bridge.TrialExecution, error) {
	d.mu.Lock()
	d.reqs = append(d.reqs, req)
	fn := d.fn
	d.mu.Unlock()

	if fn != nil {
		return fn(ctx, req)
	}
	return bridge.TrialExecution{
		Status:                 "completed",
		Summary:                "done",
		WallClockSec:           1.5,
		InputTokens:            100,
		ReasoningTokens:        40,
		OutputCodeTokens:       60,
		TotalOutputTokens:      100,
		ReasoningOverheadRatio: 0.4,
		Turns:                  3,
	}, nil
}

// snapshot returns a copy of the recorded requests.
func (d *fakeDriver) snapshot() []bridge.TrialRequest {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]bridge.TrialRequest, len(d.reqs))
	copy(out, d.reqs)
	return out
}

// fakeCmdRunner is a thread-safe vllmctl.CommandRunner double.
type fakeCmdRunner struct {
	mu   sync.Mutex
	cmds []string
	fn   func(context.Context, string) (string, error)
}

// Run implements vllmctl.CommandRunner.
//
// Pre-conditions: command is non-empty.
// Post-conditions: command is recorded; fn output is returned when set.
func (r *fakeCmdRunner) Run(ctx context.Context, command string) (string, error) {
	r.mu.Lock()
	r.cmds = append(r.cmds, command)
	fn := r.fn
	r.mu.Unlock()

	if fn != nil {
		return fn(ctx, command)
	}
	return "", nil
}

// commands returns a copy of the recorded commands.
func (r *fakeCmdRunner) commands() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, len(r.cmds))
	copy(out, r.cmds)
	return out
}

// sawCommand reports whether any recorded command contains needle.
func (r *fakeCmdRunner) sawCommand(needle string) bool {
	for _, c := range r.commands() {
		if strings.Contains(c, needle) {
			return true
		}
	}
	return false
}

// fakeProber is a thread-safe vllmctl.HTTPProber double returning HTTP 200.
type fakeProber struct {
	mu    sync.Mutex
	calls []string
}

// Get implements vllmctl.HTTPProber.
//
// Pre-conditions: url is non-empty.
// Post-conditions: 200/ok is returned and url is recorded.
func (p *fakeProber) Get(ctx context.Context, url string) (int, string, error) {
	p.mu.Lock()
	p.calls = append(p.calls, url)
	p.mu.Unlock()
	return http.StatusOK, "ok", nil
}

// assertTrackerContracts pins the dual-plane tag keys used by the orchestrator.
//
// Pre-conditions: mlflowURL and langfuseURL are live httptest base URLs.
// Post-conditions: fails the test on any tag-key drift or client construction
// error; the constructed clients are discarded.
func assertTrackerContracts(t *testing.T, mlflowURL, langfuseURL string) {
	t.Helper()

	wantTags := map[string]string{
		tracker.TagLangfuseTraceID:  "langfuse.trace_id",
		tracker.TagLangfuseTraceURL: "langfuse.trace_url",
		tracker.TagMLflowRunID:      "mlflow.run_id",
		tracker.TagMLflowRunURL:     "mlflow.run_url",
	}
	for got, want := range wantTags {
		if got != want {
			t.Fatalf("tracker tag = %q, want %q", got, want)
		}
	}

	if _, err := tracker.NewMLflowClient(mlflowURL, "", "", mlflowSrvClient()); err != nil {
		t.Fatalf("NewMLflowClient: %v", err)
	}
	if _, err := tracker.NewLangfuseClient(langfuseURL, "YWRtaW46a2V5", mlflowSrvClient()); err != nil {
		t.Fatalf("NewLangfuseClient: %v", err)
	}
}

// mlflowSrvClient returns the default HTTP client for loopback test servers.
func mlflowSrvClient() *http.Client { return http.DefaultClient }

// writeFixture materialises a minimal experiment tree under t.TempDir().
//
// Pre-conditions: t is a live *testing.T.
// Post-conditions: returns repoRoot and the manifest path; two profiles, two
// tasks (T01 calibration-only) and one manifest with seeds [101, 202].
func writeFixture(t *testing.T) (string, string) {
	t.Helper()

	repoRoot := t.TempDir()
	write := func(rel, body string) {
		t.Helper()
		full := filepath.Join(repoRoot, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", rel, err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}

	write("profiles/qwen38-fp4.yaml", strings.Join([]string{
		"id: qwen38-fp4",
		"model_id: m0",
		"systemd_service: vllm-qwen38.service",
		"container_name: qwen38",
		"gpu_memory_utilization: 0.8",
		"max_model_len: 32768",
		"",
	}, "\n"))

	write("profiles/glimmer15-nvfp4.yaml", strings.Join([]string{
		"id: glimmer15-nvfp4",
		"model_id: m2",
		"compose_dir: /opt/glimmer",
		"compose_profile: nvfp4",
		"container_name: glimmer15",
		"gpu_memory_utilization: 0.32",
		"max_model_len: 32768",
		"reasoning_effort: high",
		"spec_decode_tokens: 15",
		"",
	}, "\n"))

	write("tasks/T01.yaml", strings.Join([]string{
		"id: T01",
		"title: T1",
		"tier: tier1_synthesis",
		"language: go",
		`repo_path: "${SEED_REPO}"`,
		"base_commit: HEAD",
		"target_files: [internal/t01/cipher.go]",
		`spec_markdown: "Implement cipher"`,
		`verification_command: "printf 'gate-ok\\n'"`,
		"timeout_sec: 30",
		"calibration: true",
		"",
	}, "\n"))

	write("tasks/T02.yaml", strings.Join([]string{
		"id: T02",
		"title: T1",
		"tier: tier1_synthesis",
		"language: go",
		`repo_path: "${SEED_REPO}"`,
		"base_commit: HEAD",
		"target_files: [internal/t01/cipher.go]",
		`spec_markdown: "Implement cipher"`,
		`verification_command: "printf 'gate-ok\\n'"`,
		"timeout_sec: 30",
		"calibration: false",
		"",
	}, "\n"))

	write("manifests/exp.yaml", strings.Join([]string{
		"id: exp-1",
		`name: "Test Eval"`,
		`mlflow_experiment: "test-exp"`,
		"seeds: [101, 202]",
		"profile_paths:",
		"  - profiles/qwen38-fp4.yaml",
		"  - profiles/glimmer15-nvfp4.yaml",
		"task_paths:",
		"  - tasks/T01.yaml",
		"  - tasks/T02.yaml",
		"",
	}, "\n"))

	return repoRoot, filepath.Join(repoRoot, "manifests", "exp.yaml")
}

// baseConfig builds a runnable config rooted at a fresh fixture.
//
// Pre-conditions: t is a live *testing.T.
// Post-conditions: returns a config with isolated regime and profile switching
// skipped; callers mutate per-case fields.
func baseConfig(t *testing.T) runner.RunConfig {
	t.Helper()
	repoRoot, manifest := writeFixture(t)
	dir := t.TempDir()
	return runner.RunConfig{
		ManifestPath:      manifest,
		RepoRoot:          repoRoot,
		SeedRepoDir:       filepath.Join(dir, "seed-repo"),
		WorktreeRoot:      filepath.Join(dir, "worktrees"),
		TrialsOutPath:     filepath.Join(dir, "trials.json"),
		ReportOutPath:     filepath.Join(dir, "report.md"),
		SkipProfileSwitch: true,
		ContentionRegime:  report.ContentionIsolated,
		Driver:            &fakeDriver{},
	}
}

func TestExecuteValidationAndFilters(t *testing.T) {
	repoRoot, manifest := writeFixture(t)

	base := runner.RunConfig{
		ManifestPath:      manifest,
		RepoRoot:          repoRoot,
		SeedRepoDir:       t.TempDir(),
		WorktreeRoot:      t.TempDir(),
		TrialsOutPath:     filepath.Join(t.TempDir(), "trials.json"),
		ReportOutPath:     filepath.Join(t.TempDir(), "report.md"),
		Driver:            &fakeDriver{},
		SkipProfileSwitch: true,
	}

	invalid := []struct {
		name   string
		mutate func(*runner.RunConfig)
		nilCtx bool
	}{
		{name: "nil context", nilCtx: true},
		{name: "blank manifest", mutate: func(c *runner.RunConfig) { c.ManifestPath = "" }},
		{name: "nil driver", mutate: func(c *runner.RunConfig) { c.Driver = nil }},
		{name: "blank worktree root", mutate: func(c *runner.RunConfig) { c.WorktreeRoot = "" }},
		{name: "bad regime", mutate: func(c *runner.RunConfig) { c.ContentionRegime = "burst" }},
		{name: "negative spec tokens", mutate: func(c *runner.RunConfig) { c.OverrideSpecDecodeTokens = -1 }},
		{name: "negative min timeout", mutate: func(c *runner.RunConfig) { c.MinTimeoutSec = -1 }},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			if tc.mutate != nil {
				tc.mutate(&cfg)
			}
			ctx := context.Background()
			if tc.nilCtx {
				//nolint:staticcheck // deliberate nil context contract probe.
				ctx = nil
			}
			_, err := runner.Execute(ctx, cfg)
			if !errors.Is(err, runner.ErrInvalidRunConfig) {
				t.Fatalf("Execute() err = %v, want ErrInvalidRunConfig", err)
			}
		})
	}

	t.Run("unknown filter profile", func(t *testing.T) {
		cfg := base
		cfg.FilterProfileID = "does-not-exist"
		_, err := runner.Execute(context.Background(), cfg)
		if !errors.Is(err, runner.ErrNoActiveProfiles) {
			t.Fatalf("Execute() err = %v, want ErrNoActiveProfiles", err)
		}
	})

	t.Run("calibration only with no calibration tasks", func(t *testing.T) {
		calRoot, _ := writeFixture(t)
		body := strings.Join([]string{
			"id: exp-cal",
			`name: "Cal Eval"`,
			`mlflow_experiment: "cal-exp"`,
			"seeds: [101]",
			"profile_paths:",
			"  - profiles/glimmer15-nvfp4.yaml",
			"task_paths:",
			"  - tasks/T02.yaml",
			"",
		}, "\n")
		manifestPath := filepath.Join(calRoot, "manifests", "cal.yaml")
		if err := os.WriteFile(manifestPath, []byte(body), 0o644); err != nil {
			t.Fatalf("write manifest: %v", err)
		}
		cfg := base
		cfg.ManifestPath = manifestPath
		cfg.RepoRoot = calRoot
		cfg.CalibrationOnly = true
		_, err := runner.Execute(context.Background(), cfg)
		if !errors.Is(err, runner.ErrNoActiveTasks) {
			t.Fatalf("Execute() err = %v, want ErrNoActiveTasks", err)
		}
	})

	t.Run("corrupt checkpoint", func(t *testing.T) {
		cfg := base
		path := filepath.Join(t.TempDir(), "trials.json")
		if err := os.WriteFile(path, []byte("{not json"), 0o644); err != nil {
			t.Fatalf("write checkpoint: %v", err)
		}
		cfg.TrialsOutPath = path
		_, err := runner.Execute(context.Background(), cfg)
		if !errors.Is(err, runner.ErrCheckpointLoad) {
			t.Fatalf("Execute() err = %v, want ErrCheckpointLoad", err)
		}
	})
}

func TestExecuteEndToEndObservabilityAndReport(t *testing.T) {
	var mlflowMu sync.Mutex
	var logBatchBody string
	var putBodies []string
	var createBodies []string

	mlflowSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		body, _ := io.ReadAll(r.Body)
		path := r.URL.Path
		switch {
		case strings.Contains(path, "experiments/get-by-name"):
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"error_code":"RESOURCE_DOES_NOT_EXIST","message":"nope"}`))
		case strings.Contains(path, "experiments/create"):
			_, _ = w.Write([]byte(`{"experiment_id":"exp-1"}`))
		case strings.Contains(path, "runs/create"):
			mlflowMu.Lock()
			runID := fmt.Sprintf("run-%d", len(createBodies)+1)
			createBodies = append(createBodies, string(body))
			mlflowMu.Unlock()
			_, _ = w.Write([]byte(fmt.Sprintf(
				`{"run":{"run_id":%q,"info":{"run_id":%q,"run_uuid":%q,"experiment_id":"exp-1","artifact_uri":"mlflow-artifacts:/exp-1/%s/artifacts"}}}`,
				runID, runID, runID, runID)))
		case strings.Contains(path, "runs/log-batch"):
			mlflowMu.Lock()
			logBatchBody += string(body) + "\n"
			mlflowMu.Unlock()
			_, _ = w.Write([]byte(`{}`))
		case strings.Contains(path, "runs/update"):
			_, _ = w.Write([]byte(`{}`))
		case r.Method == http.MethodPut && strings.HasPrefix(path, "/api/2.0/mlflow-artifacts/artifacts/"):
			mlflowMu.Lock()
			putBodies = append(putBodies, path+"\n"+string(body))
			mlflowMu.Unlock()
			_, _ = w.Write([]byte(`{}`))
		default:
			_, _ = w.Write([]byte(`{}`))
		}
	}))
	defer mlflowSrv.Close()

	var langfuseMu sync.Mutex
	var langfuseBody string
	langfuseSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		langfuseMu.Lock()
		langfuseBody += string(body) + "\n"
		langfuseMu.Unlock()
		w.WriteHeader(http.StatusCreated)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer langfuseSrv.Close()

	assertTrackerContracts(t, mlflowSrv.URL, langfuseSrv.URL)

	var probeMu sync.Mutex
	probeCalls := 0
	metricsProbe := func(ctx context.Context) (vllmctl.SpecDecodeSnapshot, error) {
		probeMu.Lock()
		defer probeMu.Unlock()
		probeCalls++
		if probeCalls%2 == 1 {
			return vllmctl.SpecDecodeSnapshot{}, nil
		}
		return vllmctl.SpecDecodeSnapshot{
			NumDrafts:         10,
			NumDraftTokens:    40,
			NumAcceptedTokens: 30,
			AcceptedByPos:     map[int]float64{0: 10, 1: 8, 2: 6, 3: 4, 4: 2},
			DraftByPos:        map[int]float64{0: 10, 1: 10, 2: 10, 3: 5, 4: 5},
			TTFTCount:         10,
			TTFTSumSec:        2.5,
			TPOTCount:         400,
			TPOTSumSec:        8.0,
		}, nil
	}
	hardwareProbe := func(ctx context.Context, step int64) (vllmctl.HardwareSample, error) {
		return vllmctl.HardwareSample{
			TimestampUnixMs:  time.Now().UnixMilli(),
			Step:             step,
			MemTotalGiB:      62.5,
			MemUsedGiB:       12.25,
			MemAvailableGiB:  48.0,
			SwapUsedMiB:      128,
			EngineCoreGPUMiB: 40960,
		}, nil
	}

	cfg := baseConfig(t)
	cfg.SeedRepoDir = filepath.Join(t.TempDir(), "missing-seed-repo")
	cfg.FilterProfileID = "glimmer15-nvfp4"
	cfg.CalibrationOnly = true
	cfg.OverrideReasoningEffort = "medium"
	cfg.OverrideSpecDecodeTokens = 12
	cfg.SkipProfileSwitch = true
	mlClient, err := tracker.NewMLflowClient(mlflowSrv.URL, "", "", mlflowSrv.Client())
	if err != nil {
		t.Fatalf("NewMLflowClient: %v", err)
	}
	lfClient, err := tracker.NewLangfuseClient(langfuseSrv.URL, "YWRtaW46a2V5", langfuseSrv.Client())
	if err != nil {
		t.Fatalf("NewLangfuseClient: %v", err)
	}
	cfg.MLflow = mlClient
	cfg.MLflowBaseURL = mlflowSrv.URL
	cfg.Langfuse = lfClient
	cfg.LangfuseBaseURL = langfuseSrv.URL
	cfg.MetricsProbe = metricsProbe
	cfg.HardwareProbe = hardwareProbe
	drv, ok := cfg.Driver.(*fakeDriver)
	if !ok {
		t.Fatal("base config driver is not *fakeDriver")
	}

	records, err := runner.Execute(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if len(records) != 2 {
		t.Fatalf("len(records) = %d, want 2", len(records))
	}

	reqs := drv.snapshot()
	if len(reqs) != 2 {
		t.Fatalf("driver requests = %d, want 2", len(reqs))
	}
	seenSeeds := map[int]bool{}
	for _, req := range reqs {
		if req.Seed == 0 {
			t.Fatalf("request %s: zero seed", req.TrialID)
		}
		seenSeeds[req.Seed] = true
		if req.Profile.ReasoningEffort != "medium" {
			t.Errorf("profile reasoning effort = %q, want medium", req.Profile.ReasoningEffort)
		}
		if req.Profile.SpecDecodeTokens != 12 {
			t.Errorf("profile spec decode tokens = %d, want 12", req.Profile.SpecDecodeTokens)
		}
		tp, terr := bridge.NewW3CTraceparent(req.TraceID, req.SpanID)
		if terr != nil {
			t.Errorf("NewW3CTraceparent(%q,%q): %v", req.TraceID, req.SpanID, terr)
		}
		if tp == "" {
			t.Errorf("empty traceparent for trial %s", req.TrialID)
		}
	}
	if !seenSeeds[101] || !seenSeeds[202] {
		t.Fatalf("seeds = %v, want 101 and 202", seenSeeds)
	}

	for _, rec := range records {
		if !rec.Gate.AllPassed() {
			t.Errorf("record %s: gate not all passed: %+v", rec.TrialID, rec.Gate)
		}
		if got := rec.SpecDelta.AcceptanceRate; got != 0.75 {
			t.Errorf("record %s: acceptance rate = %v, want 0.75", rec.TrialID, got)
		}
		if rec.Hardware.Samples < 1 {
			t.Errorf("record %s: expected at least 1 hardware sample, got %+v", rec.TrialID, rec.Hardware)
		}
	}

	mlflowMu.Lock()
	nCreated := len(createBodies)
	batch := logBatchBody
	puts := strings.Join(putBodies, "\n---\n")
	creates := strings.Join(createBodies, "\n")
	mlflowMu.Unlock()

	if nCreated != 3 {
		t.Fatalf("mlflow runs created = %d, want 3 (1 parent + 2 children)", nCreated)
	}
	if got := strings.Count(creates, "mlflow.parentRunId"); got != 2 {
		t.Fatalf("child runs with mlflow.parentRunId = %d, want 2; bodies=%s", got, creates)
	}

	for _, want := range []string{
		tracker.TagLangfuseTraceID, tracker.TagLangfuseTraceURL,
		tracker.TagMLflowRunID, tracker.TagMLflowRunURL,
		"gate.all_passed", "hw.step.mem_used_gib",
	} {
		if !strings.Contains(batch, want) {
			t.Errorf("log-batch body missing %q; body=%s", want, batch)
		}
	}
	if !strings.Contains(puts, "output_log.txt") {
		t.Errorf("no artifact PUT for output_log.txt; puts=%s", puts)
	}
	if !strings.Contains(puts, "gate-ok") {
		t.Errorf("artifact PUT missing gate-ok; puts=%s", puts)
	}

	langfuseMu.Lock()
	lfBody := langfuseBody
	langfuseMu.Unlock()
	for _, want := range []string{"eval.gate.all_passed", "spark.spec_decode.acceptance_rate", "1", "0.75"} {
		if !strings.Contains(lfBody, want) {
			t.Errorf("langfuse body missing %q; body=%s", want, lfBody)
		}
	}

	assertPersisted(t, cfg.TrialsOutPath, 2)

	repRaw, err := os.ReadFile(cfg.ReportOutPath)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	rep := string(repRaw)
	if !strings.Contains(rep, "# Experiment Report: Test Eval") {
		t.Errorf("report missing title; got=%s", rep)
	}
	if !strings.Contains(rep, "glimmer15-nvfp4") {
		t.Errorf("report missing profile id; got=%s", rep)
	}
}

// assertPersisted verifies the checkpoint JSON holds want records.
//
// Pre-conditions: path is a checkpoint written by a prior Execute call.
// Post-conditions: fails the test unless the file decodes to want records.
func assertPersisted(t *testing.T, path string, want int) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read checkpoint: %v", err)
	}
	var recs []report.TrialRecord
	if err := json.Unmarshal(raw, &recs); err != nil {
		t.Fatalf("checkpoint invalid: %v", err)
	}
	if len(recs) != want {
		t.Fatalf("persisted records = %d, want %d", len(recs), want)
	}
}

func TestExecuteCheckpointResumeAndRegime(t *testing.T) {
	cfg := baseConfig(t)
	cfg.FilterProfileID = "glimmer15-nvfp4"
	cfg.ContentionRegime = report.ContentionIsolated
	cfg.CalibrationOnly = true

	seedRec := report.TrialRecord{
		TrialID:          "glimmer15-nvfp4-T01-s101-isolated",
		ProfileID:        "glimmer15-nvfp4",
		ModelID:          "m2",
		TaskID:           "T01",
		Seed:             101,
		ContentionRegime: report.ContentionIsolated,
		Execution:        bridge.TrialExecution{Status: "completed"},
	}
	raw, err := json.Marshal([]report.TrialRecord{seedRec})
	if err != nil {
		t.Fatalf("marshal seed record: %v", err)
	}
	if err := os.MkdirAll(filepath.Dir(cfg.TrialsOutPath), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(cfg.TrialsOutPath, raw, 0o644); err != nil {
		t.Fatalf("write checkpoint: %v", err)
	}

	drv, ok := cfg.Driver.(*fakeDriver)
	if !ok {
		t.Fatal("base config driver is not *fakeDriver")
	}

	records, err := runner.Execute(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Execute resumed: %v", err)
	}
	if got := len(drv.snapshot()); got != 1 {
		t.Fatalf("driver runs = %d, want 1 (seed 202 only)", got)
	}
	if len(records) != 2 {
		t.Fatalf("len(records) = %d, want 2", len(records))
	}
	assertPersisted(t, cfg.TrialsOutPath, 2)

	records, err = runner.Execute(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Execute idempotent: %v", err)
	}
	if got := len(drv.snapshot()); got != 1 {
		t.Fatalf("driver runs after re-run = %d, want 1 (no new work)", got)
	}
	if len(records) != 2 {
		t.Fatalf("len(records) after re-run = %d, want 2", len(records))
	}

	cfg.ContentionRegime = report.ContentionCoResident
	records, err = runner.Execute(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Execute co_resident: %v", err)
	}
	if got := len(drv.snapshot()); got != 3 {
		t.Fatalf("driver runs total = %d, want 3 (2 new co_resident trials)", got)
	}
	if len(records) != 4 {
		t.Fatalf("len(records) = %d, want 4", len(records))
	}
	assertPersisted(t, cfg.TrialsOutPath, 4)
}

func TestExecuteProfileSwitchRestoreMetricsURLAndCancel(t *testing.T) {
	prom := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("vllm:num_requests_running 1\n"))
	}))
	defer prom.Close()

	t.Run("driver error still restores production", func(t *testing.T) {
		cfg := baseConfig(t)
		cfg.FilterProfileID = "glimmer15-nvfp4"
		cfg.CalibrationOnly = true
		cfg.SkipProfileSwitch = false
		cfg.MetricsURL = prom.URL
		cfg.ContentionRegime = report.ContentionIsolated

		cmds := &fakeCmdRunner{}
		cfg.Controller = &vllmctl.ProfileController{
			Runner:            cmds,
			Prober:            &fakeProber{},
			HealthURL:         "http://127.0.0.1:8000/health",
			PollInterval:      time.Millisecond,
			ProductionService: "vllm-qwen38.service",
		}
		cfg.Driver = &fakeDriver{fn: func(ctx context.Context, req bridge.TrialRequest) (bridge.TrialExecution, error) {
			return bridge.TrialExecution{}, errors.New("boom")
		}}

		_, err := runner.Execute(context.Background(), cfg)
		if err == nil {
			t.Fatal("Execute() err = nil, want driver failure propagated")
		}
		if !strings.Contains(err.Error(), "boom") {
			t.Fatalf("Execute() err = %v, want wrapped driver failure", err)
		}
		if !cmds.sawCommand("systemctl start vllm-qwen38.service") {
			t.Fatalf("RestoreProduction did not restart service; commands=%v", cmds.commands())
		}
	})

	t.Run("context cancellation still restores production", func(t *testing.T) {
		cfg := baseConfig(t)
		cfg.FilterProfileID = "glimmer15-nvfp4"
		cfg.CalibrationOnly = true
		cfg.SkipProfileSwitch = false
		cfg.MetricsURL = prom.URL
		cfg.ContentionRegime = report.ContentionIsolated

		cmds := &fakeCmdRunner{}
		cfg.Controller = &vllmctl.ProfileController{
			Runner:            cmds,
			Prober:            &fakeProber{},
			HealthURL:         "http://127.0.0.1:8000/health",
			PollInterval:      time.Millisecond,
			ProductionService: "vllm-qwen38.service",
		}
		runCtx, cancel := context.WithCancel(context.Background())
		t.Cleanup(cancel)
		cfg.Driver = &fakeDriver{fn: func(ctx context.Context, req bridge.TrialRequest) (bridge.TrialExecution, error) {
			cancel()
			return bridge.TrialExecution{}, runCtx.Err()
		}}

		_, err := runner.Execute(runCtx, cfg)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Execute() err = %v, want context.Canceled", err)
		}
		if !cmds.sawCommand("systemctl start vllm-qwen38.service") {
			t.Fatalf("RestoreProduction did not restart service under cancel; commands=%v", cmds.commands())
		}
	})
}

// TestExecuteMinTimeoutSecFloor pins the RunConfig.MinTimeoutSec clamp applied
// to each task timeout before the request reaches the driver.
//
// Pre-conditions: fixture task T01 is calibration-only with timeout_sec 30 and
// the manifest declares two seeds.
// Post-conditions: each subtest drives two trials whose recorded requests all
// carry the expected effective Task.TimeoutSec.
func TestExecuteMinTimeoutSecFloor(t *testing.T) {
	tests := []struct {
		name           string
		minTimeoutSec  int
		wantTimeoutSec int
	}{
		{name: "zero preserves task timeout", minTimeoutSec: 0, wantTimeoutSec: 30},
		{name: "smaller floor does not lower task timeout", minTimeoutSec: 20, wantTimeoutSec: 30},
		{name: "equal floor preserves task timeout", minTimeoutSec: 30, wantTimeoutSec: 30},
		{name: "larger floor raises task timeout", minTimeoutSec: 720, wantTimeoutSec: 720},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := baseConfig(t)
			cfg.FilterProfileID = "glimmer15-nvfp4"
			cfg.CalibrationOnly = true
			cfg.MinTimeoutSec = tc.minTimeoutSec

			drv, ok := cfg.Driver.(*fakeDriver)
			if !ok {
				t.Fatal("base config driver is not *fakeDriver")
			}

			records, err := runner.Execute(context.Background(), cfg)
			if err != nil {
				t.Fatalf("Execute: %v", err)
			}
			if len(records) != 2 {
				t.Fatalf("len(records) = %d, want 2", len(records))
			}

			reqs := drv.snapshot()
			if len(reqs) != 2 {
				t.Fatalf("driver requests = %d, want 2", len(reqs))
			}
			for _, req := range reqs {
				if req.Task.TimeoutSec != tc.wantTimeoutSec {
					t.Fatalf("trial %s Task.TimeoutSec = %d, want %d", req.TrialID, req.Task.TimeoutSec, tc.wantTimeoutSec)
				}
			}
		})
	}
}
