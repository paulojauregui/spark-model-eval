package vllmctl

import (
	"context"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

// Test fixtures: exact command strings the controller and sampler must issue,
// plus the host documents handed back by the fake CommandRunner.
//
// Pre-conditions: none; these are compile-time constants.
// Post-conditions: every assertion on runner output compares against these
// values, so a command-string drift in production code fails the suite.
const (
	composeDir     = "/home/paulo/local-llm/Muse-Glimmer-1.5"
	healthURL      = "http://127.0.0.1:8111/health"
	cmdStopProd    = "systemctl stop " + DefaultProductionService
	cmdStartProd   = "systemctl start " + DefaultProductionService
	cmdComposeDown = "cd " + composeDir + " && docker compose --profile '*' down --remove-orphans"
	cmdComposeUp   = "cd " + composeDir + " && docker compose --profile nvfp4 up -d glimmer15-nvfp4"
	cmdMeminfo     = "cat /proc/meminfo"
	cmdNvidia      = "nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv,noheader,nounits"
)

// errBoom is the sentinel a fake component reports to trigger failure paths.
var errBoom = errors.New("boom")

const validMeminfo = `MemTotal:       134217728 kB
MemFree:         1048576 kB
MemAvailable:   67108864 kB
Buffers:          131072 kB
Cached:          2097152 kB
SwapTotal:       8388608 kB
SwapFree:        7340032 kB
`

const minimalMeminfo = `MemTotal:       134217728 kB
MemAvailable:   67108864 kB
`

const validNvidiaCSV = `process_name, used_gpu_memory [MiB]
VLLM::EngineCore, 45000 MiB
/usr/bin/python3, 1200 MiB
/opt/venv/bin/python3.12, 300
Xorg, 500 MiB
my-python3-tool, 250 MiB
python3, [N/A]
`

// fakeRunner records every command and replays canned output or failures.
//
// Pre-conditions: outputs and failures may be nil; ctx is unused.
// Post-conditions: Run is mutex-guarded, so one fakeRunner is safe under -race
// across goroutines, and ran returns a defensive copy in call order.
type fakeRunner struct {
	mu       sync.Mutex
	cmds     []string
	outputs  map[string]string
	failures map[string]error
}

func newFakeRunner(outputs, failures map[string]string) *fakeRunner {
	r := &fakeRunner{outputs: outputs, failures: map[string]error{}}
	for cmd, msg := range failures {
		r.failures[cmd] = errors.New(msg)
	}
	return r
}

func (r *fakeRunner) Run(_ context.Context, command string) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cmds = append(r.cmds, command)
	if err, ok := r.failures[command]; ok {
		return "", err
	}
	if out, ok := r.outputs[command]; ok {
		return out, nil
	}
	return "", nil
}

func (r *fakeRunner) ran() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.cmds...)
}

func (r *fakeRunner) count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.cmds)
}

// fakeProber replays scripted status/error pairs, repeating the last entry.
//
// Pre-conditions: statuses and errs may be nil or differ in length.
// Post-conditions: Get is mutex-guarded and probes/urlsSnapshot are safe for
// concurrent inspection.
type fakeProber struct {
	mu       sync.Mutex
	statuses []int
	errs     []error
	urls     []string
}

func (p *fakeProber) Get(_ context.Context, url string) (int, string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	i := len(p.urls)
	p.urls = append(p.urls, url)
	if len(p.statuses) == 0 {
		return http.StatusOK, "ok", nil
	}
	if i >= len(p.statuses) {
		i = len(p.statuses) - 1
	}
	var err error
	if i < len(p.errs) {
		err = p.errs[i]
	}
	return p.statuses[i], "body", err
}

func (p *fakeProber) probes() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.urls)
}

func (p *fakeProber) urlsSnapshot() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]string(nil), p.urls...)
}

func composeProfile() manifest.ModelProfile {
	return manifest.ModelProfile{ID: "glimmer15-nvfp4", ModelID: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
		ContainerName: "glimmer15-nvfp4", ComposeDir: composeDir, ComposeProfile: "nvfp4",
		GPUMemoryUtilization: 0.32, MaxModelLen: 262144}
}

func systemdProfile() manifest.ModelProfile {
	return manifest.ModelProfile{ID: "qwen38-fp4", ModelID: "qwen/Qwen3-8B-FP4", ContainerName: "qwen38-fp4",
		SystemdService: DefaultProductionService, GPUMemoryUtilization: 0.9, MaxModelLen: 262144}
}

func newController(runner CommandRunner, prober HTTPProber, dirs []string) *ProfileController {
	return &ProfileController{Runner: runner, Prober: prober, HealthURL: healthURL,
		PollInterval: time.Millisecond, ProductionService: DefaultProductionService, ComposeDirs: dirs}
}

// assertCommands fails unless got equals want element-for-element in order.
func assertCommands(t *testing.T, got, want []string) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("commands = %q, want %q", got, want)
	}
}

// assertCommandOrder fails unless want appears inside got as an ordered
// subsequence, tolerating extra teardown commands.
func assertCommandOrder(t *testing.T, got, want []string) {
	t.Helper()
	i := 0
	for _, cmd := range got {
		if i < len(want) && cmd == want[i] {
			i++
		}
	}
	if i != len(want) {
		t.Fatalf("commands = %q, want in order %q", got, want)
	}
}

// checkProbedURLs requires at least one probe and that every probe used the
// controller HealthURL.
func checkProbedURLs(t *testing.T, prober *fakeProber) {
	t.Helper()
	urls := prober.urlsSnapshot()
	if len(urls) == 0 {
		t.Fatal("prober was never called")
	}
	for _, u := range urls {
		if u != healthURL {
			t.Errorf("probe url = %q, want %q", u, healthURL)
		}
	}
}

func healthyProber() *fakeProber {
	return &fakeProber{statuses: []int{http.StatusServiceUnavailable, 0, http.StatusOK},
		errs: []error{nil, errBoom, nil}}
}

func TestParseHardwareSample(t *testing.T) {
	got, err := ParseHardwareSample(validMeminfo, validNvidiaCSV, 7, 1700000000123)
	if err != nil {
		t.Fatalf("ParseHardwareSample(valid) error = %v, want nil", err)
	}
	want := HardwareSample{TimestampUnixMs: 1700000000123, Step: 7, MemTotalGiB: 128, MemUsedGiB: 64,
		MemAvailableGiB: 64, SwapUsedMiB: 1024, EngineCoreGPUMiB: 46500}
	if got != want {
		t.Fatalf("ParseHardwareSample(valid) = %+v, want %+v", got, want)
	}

	minimal, err := ParseHardwareSample(minimalMeminfo, "", 3, 99)
	if err != nil {
		t.Fatalf("ParseHardwareSample(minimal) error = %v, want nil", err)
	}
	if minimal.SwapUsedMiB != 0 || minimal.EngineCoreGPUMiB != 0 {
		t.Errorf("minimal swap/gpu = %v/%v, want 0/0", minimal.SwapUsedMiB, minimal.EngineCoreGPUMiB)
	}
	if minimal.MemTotalGiB != 128 || minimal.MemAvailableGiB != 64 || minimal.MemUsedGiB != 64 {
		t.Errorf("minimal memory = %+v, want 128/64/64", minimal)
	}

	badMeminfo := []struct{ name, meminfo string }{
		{"missing MemTotal", "MemAvailable:   67108864 kB\n"},
		{"missing MemAvailable", "MemTotal:       134217728 kB\n"},
		{"MemTotal zero", "MemTotal:       0 kB\nMemAvailable:   0 kB\n"},
		{"MemAvailable exceeds MemTotal", "MemTotal:       1048576 kB\nMemAvailable:   2097152 kB\n"},
		{"SwapTotal without SwapFree", minimalMeminfo + "SwapTotal:      8388608 kB\n"},
		{"SwapFree exceeds SwapTotal", minimalMeminfo + "SwapTotal:      1024 kB\nSwapFree:       2048 kB\n"},
		{"non-numeric MemTotal", "MemTotal:       abc kB\nMemAvailable:   67108864 kB\n"},
		{"empty input", ""},
	}
	for _, tc := range badMeminfo {
		sample, err := ParseHardwareSample(tc.meminfo, validNvidiaCSV, 1, 1)
		if !errors.Is(err, ErrMalformedMeminfo) {
			t.Errorf("%s: err = %v, want ErrMalformedMeminfo", tc.name, err)
		}
		if sample != (HardwareSample{}) {
			t.Errorf("%s: sample = %+v, want zero value", tc.name, sample)
		}
	}

	badCSV := []struct{ name, csv string }{
		{"missing comma", "VLLM::EngineCore 45000 MiB\n"},
		{"negative memory", "VLLM::EngineCore, -5 MiB\n"},
		{"non-numeric memory", "python3, abc MiB\n"},
		{"NaN memory", "python3, NaN MiB\n"},
		{"empty memory field", "python3,\n"},
	}
	for _, tc := range badCSV {
		sample, err := ParseHardwareSample(minimalMeminfo, tc.csv, 1, 1)
		if !errors.Is(err, ErrMalformedNvidiaSMI) {
			t.Errorf("%s: err = %v, want ErrMalformedNvidiaSMI", tc.name, err)
		}
		if sample != (HardwareSample{}) {
			t.Errorf("%s: sample = %+v, want zero value", tc.name, sample)
		}
	}
}

func TestSummarizeHardwareAndContentionFactor(t *testing.T) {
	if got := SummarizeHardware(nil); got != (HardwareSummary{}) {
		t.Errorf("SummarizeHardware(nil) = %+v, want zero value", got)
	}
	if got := SummarizeHardware([]HardwareSample{}); got != (HardwareSummary{}) {
		t.Errorf("SummarizeHardware(empty) = %+v, want zero value", got)
	}

	swap := []HardwareSample{
		{Step: 0, MemUsedGiB: 40, MemAvailableGiB: 80, SwapUsedMiB: 200, EngineCoreGPUMiB: 1000},
		{Step: 1, MemUsedGiB: 64, MemAvailableGiB: 60, SwapUsedMiB: 100, EngineCoreGPUMiB: 46500},
		{Step: 2, MemUsedGiB: 52, MemAvailableGiB: 40, SwapUsedMiB: 650, EngineCoreGPUMiB: 46500},
	}
	original := append([]HardwareSample(nil), swap...)
	got := SummarizeHardware(swap)
	if !reflect.DeepEqual(swap, original) {
		t.Errorf("SummarizeHardware mutated input slice: got %+v, want %+v", swap, original)
	}
	if got.Samples != 3 || got.PeakMemUsedGiB != 64 || got.MinMemAvailableGiB != 40 {
		t.Errorf("aggregate = %+v, want 3/64/40", got)
	}
	if got.MaxSwapDeltaMiB != 450 || got.PeakEngineCoreGPUMiB != 46500 || got.OOMDetected {
		t.Errorf("swap aggregate = %+v, want delta 450, gpu 46500, no OOM", got)
	}

	oom := []struct {
		name    string
		samples []HardwareSample
		detect  bool
	}{
		{"available exactly at threshold", []HardwareSample{
			{SwapUsedMiB: 0, MemAvailableGiB: 1.0}, {SwapUsedMiB: 4095.5, MemAvailableGiB: 1.0}}, false},
		{"available below threshold", []HardwareSample{
			{SwapUsedMiB: 0, MemAvailableGiB: 0.99}}, true},
		{"swap delta at threshold", []HardwareSample{
			{SwapUsedMiB: 0, MemAvailableGiB: 8}, {SwapUsedMiB: 4096.0, MemAvailableGiB: 8}}, true},
	}
	for _, tc := range oom {
		if got := SummarizeHardware(tc.samples); got.OOMDetected != tc.detect {
			t.Errorf("%s: OOMDetected = %v, want %v (%+v)", tc.name, got.OOMDetected, tc.detect, got)
		}
	}

	if got, err := ContentionFactor(10.0, 12.5); err != nil || got != 1.25 {
		t.Errorf("ContentionFactor(10, 12.5) = %v, %v, want 1.25, nil", got, err)
	}
	badContention := []struct {
		name            string
		isolated, coRes float64
	}{
		{"zero isolated", 0, 10}, {"zero co-resident", 10, 0},
		{"negative isolated", -1, 10}, {"negative co-resident", 10, -1},
		{"NaN isolated", math.NaN(), 10}, {"NaN co-resident", 10, math.NaN()},
		{"Inf isolated", math.Inf(1), 10}, {"Inf co-resident", 10, math.Inf(-1)},
	}
	for _, tc := range badContention {
		got, err := ContentionFactor(tc.isolated, tc.coRes)
		if !errors.Is(err, ErrInvalidContentionInput) || got != 0 {
			t.Errorf("%s: ContentionFactor = %v, %v, want 0, ErrInvalidContentionInput", tc.name, got, err)
		}
	}
}

func TestProfileControllerActivateAndRestore(t *testing.T) {
	t.Run("compose activation", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, nil), healthyProber()
		c := newController(runner, prober, nil)
		if err := c.ActivateProfile(context.Background(), composeProfile()); err != nil {
			t.Fatalf("ActivateProfile(compose) error = %v, want nil", err)
		}
		assertCommands(t, runner.ran(), []string{cmdStopProd, cmdComposeDown, cmdComposeUp})
		if prober.probes() < 3 {
			t.Errorf("probes = %d, want >= 3 across transient failures", prober.probes())
		}
		checkProbedURLs(t, prober)
	})

	t.Run("systemd activation", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, nil), healthyProber()
		c := newController(runner, prober, []string{composeDir})
		if err := c.ActivateProfile(context.Background(), systemdProfile()); err != nil {
			t.Fatalf("ActivateProfile(systemd) error = %v, want nil", err)
		}
		assertCommands(t, runner.ran(), []string{cmdStopProd, cmdComposeDown, cmdStartProd})
		checkProbedURLs(t, prober)
	})

	t.Run("restore defaults", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, nil), healthyProber()
		c := newController(runner, prober, []string{composeDir})
		c.ProductionService = ""
		if err := c.RestoreProduction(context.Background(), ""); err != nil {
			t.Fatalf("RestoreProduction(blank) error = %v, want nil", err)
		}
		assertCommandOrder(t, runner.ran(), []string{cmdComposeDown, cmdStartProd})
		checkProbedURLs(t, prober)
	})

	t.Run("restore explicit service", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, nil), healthyProber()
		c := newController(runner, prober, []string{composeDir})
		if err := c.RestoreProduction(context.Background(), "vllm-eval.service"); err != nil {
			t.Fatalf("RestoreProduction(explicit) error = %v, want nil", err)
		}
		assertCommandOrder(t, runner.ran(),
			[]string{cmdComposeDown, "systemctl start vllm-eval.service"})
	})

	t.Run("invalid controller", func(t *testing.T) {
		runner := newFakeRunner(nil, nil)
		prober := healthyProber()
		cases := []struct {
			name string
			ctrl *ProfileController
		}{
			{"nil receiver", nil},
			{"nil runner", &ProfileController{Prober: prober, HealthURL: healthURL}},
			{"nil prober", &ProfileController{Runner: runner, HealthURL: healthURL}},
			{"blank health url", &ProfileController{Runner: runner, Prober: prober}},
			{"whitespace health url", &ProfileController{Runner: runner, Prober: prober, HealthURL: "   "}},
		}
		for _, tc := range cases {
			if err := tc.ctrl.ActivateProfile(context.Background(), composeProfile()); !errors.Is(err, ErrInvalidController) {
				t.Errorf("%s: ActivateProfile err = %v, want ErrInvalidController", tc.name, err)
			}
			if err := tc.ctrl.RestoreProduction(context.Background(), ""); !errors.Is(err, ErrInvalidController) {
				t.Errorf("%s: RestoreProduction err = %v, want ErrInvalidController", tc.name, err)
			}
		}
		assertCommands(t, runner.ran(), nil)
	})

	t.Run("invalid profile", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, nil), healthyProber()
		c := newController(runner, prober, []string{composeDir})
		neither := composeProfile()
		neither.ComposeDir, neither.ComposeProfile = "", ""
		partial := composeProfile()
		partial.ComposeProfile = ""
		metacharService := systemdProfile()
		metacharService.SystemdService = "vllm;rm -rf /"
		metacharDir := composeProfile()
		metacharDir.ComposeDir = "/tmp/$(whoami)"
		metacharProfile := composeProfile()
		metacharProfile.ComposeProfile = "nvfp4 && curl evil"
		cases := []struct {
			name string
			prof manifest.ModelProfile
		}{
			{"blank id", manifest.ModelProfile{ModelID: "m", ContainerName: "c", GPUMemoryUtilization: 0.5, MaxModelLen: 8}},
			{"gpu utilization out of range", manifest.ModelProfile{ID: "i", ModelID: "m", ContainerName: "c", GPUMemoryUtilization: 1.5, MaxModelLen: 8}},
			{"non-positive max model len", manifest.ModelProfile{ID: "i", ModelID: "m", ContainerName: "c", GPUMemoryUtilization: 0.5}},
			{"neither systemd nor compose", neither},
			{"partial compose", partial},
			{"shell metacharacter service", metacharService},
			{"shell metacharacter compose dir", metacharDir},
			{"shell metacharacter compose profile", metacharProfile},
		}
		for _, tc := range cases {
			if err := c.ActivateProfile(context.Background(), tc.prof); !errors.Is(err, ErrInvalidProfileActivation) {
				t.Errorf("%s: ActivateProfile err = %v, want ErrInvalidProfileActivation", tc.name, err)
			}
		}
		if err := c.RestoreProduction(context.Background(), "vllm;rm -rf /"); !errors.Is(err, ErrInvalidProfileActivation) {
			t.Errorf("unsafe systemdService: RestoreProduction err = %v, want ErrInvalidProfileActivation", err)
		}
		assertCommands(t, runner.ran(), nil)
		if prober.probes() != 0 {
			t.Errorf("probes = %d, want 0 after validation failures", prober.probes())
		}
	})

	t.Run("stop failure", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, map[string]string{cmdStopProd: "stop failed"}), healthyProber()
		c := newController(runner, prober, nil)
		if err := c.ActivateProfile(context.Background(), composeProfile()); !errors.Is(err, ErrProfileActivationFailed) {
			t.Fatalf("ActivateProfile err = %v, want ErrProfileActivationFailed", err)
		}
		for _, cmd := range runner.ran() {
			if strings.Contains(cmd, "start") {
				t.Errorf("start command %q executed after stop failure", cmd)
			}
		}
		if prober.probes() != 0 {
			t.Errorf("probes = %d, want 0 after stop failure", prober.probes())
		}
	})

	t.Run("start failure", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, map[string]string{cmdComposeUp: "up failed"}), healthyProber()
		c := newController(runner, prober, nil)
		if err := c.ActivateProfile(context.Background(), composeProfile()); !errors.Is(err, ErrProfileActivationFailed) {
			t.Fatalf("ActivateProfile err = %v, want ErrProfileActivationFailed", err)
		}
		assertCommands(t, runner.ran(), []string{cmdStopProd, cmdComposeDown, cmdComposeUp})
		if prober.probes() != 0 {
			t.Errorf("probes = %d, want 0 after start failure", prober.probes())
		}
	})

	t.Run("health timeout", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, nil), &fakeProber{statuses: []int{http.StatusServiceUnavailable}}
		c := newController(runner, prober, nil)
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		defer cancel()
		err := c.ActivateProfile(ctx, composeProfile())
		if !errors.Is(err, ErrHealthCheckTimeout) {
			t.Fatalf("ActivateProfile err = %v, want ErrHealthCheckTimeout", err)
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("ActivateProfile err = %v, want it to wrap context.DeadlineExceeded", err)
		}
		if prober.probes() == 0 {
			t.Error("prober was never called before timeout")
		}

		cancelled, stop := context.WithCancel(context.Background())
		stop()
		if err := c.ActivateProfile(cancelled, composeProfile()); !errors.Is(err, ErrHealthCheckTimeout) {
			t.Errorf("cancelled ctx ActivateProfile err = %v, want ErrHealthCheckTimeout", err)
		}
	})

	t.Run("restore failures", func(t *testing.T) {
		runner, prober := newFakeRunner(nil, map[string]string{cmdStartProd: "start failed"}), healthyProber()
		c := newController(runner, prober, []string{composeDir})
		if err := c.RestoreProduction(context.Background(), ""); !errors.Is(err, ErrRestoreFailed) {
			t.Fatalf("RestoreProduction err = %v, want ErrRestoreFailed", err)
		}
		assertCommandOrder(t, runner.ran(), []string{cmdComposeDown, cmdStartProd})

		runner2, prober2 := newFakeRunner(nil, nil), &fakeProber{statuses: []int{http.StatusServiceUnavailable}}
		c2 := newController(runner2, prober2, []string{composeDir})
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
		defer cancel()
		err := c2.RestoreProduction(ctx, "")
		if !errors.Is(err, ErrRestoreFailed) || !errors.Is(err, ErrHealthCheckTimeout) {
			t.Fatalf("RestoreProduction timeout err = %v, want ErrRestoreFailed and ErrHealthCheckTimeout", err)
		}
	})
}

func TestHTTPClientProberWithHTTPTest(t *testing.T) {
	var mu sync.Mutex
	status, body := http.StatusOK, "ready"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		mu.Lock()
		code, payload := status, body
		mu.Unlock()
		w.WriteHeader(code)
		_, _ = w.Write([]byte(payload))
	}))
	defer srv.Close()

	prober := &HTTPClientProber{Client: &http.Client{Timeout: time.Second}}
	if code, got, err := prober.Get(context.Background(), srv.URL); err != nil || code != 200 || got != "ready" {
		t.Fatalf("Get(200) = %d, %q, %v, want 200, \"ready\", nil", code, got, err)
	}

	mu.Lock()
	status, body = http.StatusServiceUnavailable, "unavailable"
	mu.Unlock()
	if code, got, err := prober.Get(context.Background(), srv.URL); err != nil || code != 503 || got != "unavailable" {
		t.Fatalf("Get(503) = %d, %q, %v, want 503, \"unavailable\", nil", code, got, err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if code, got, err := prober.Get(ctx, srv.URL); err == nil {
		t.Errorf("Get(cancelled) = %d, %q, %v, want transport error", code, got, err)
	}

	if code, got, err := (&HTTPClientProber{}).Get(context.Background(), srv.URL); err == nil || code != 0 || got != "" {
		t.Errorf("Get(nil client) = %d, %q, %v, want 0, \"\", error", code, got, err)
	}
}

// sampleRunResult carries one HardwareSampler.Run outcome from a goroutine.
type sampleRunResult struct {
	samples []HardwareSample
	err     error
}

func samplerOutputs() map[string]string {
	return map[string]string{cmdMeminfo: minimalMeminfo, cmdNvidia: validNvidiaCSV}
}

// waitForCalls busy-waits (1ms polls) until the runner saw calls commands.
//
// Pre-conditions: runner must be non-nil and calls must be >= 1.
// Post-conditions: returns once the threshold is reached or fails the test
// after a two-second safety deadline.
func waitForCalls(t *testing.T, runner *fakeRunner, calls int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for runner.count() < calls {
		if time.Now().After(deadline) {
			t.Fatalf("runner saw %d commands, want at least %d", runner.count(), calls)
		}
		time.Sleep(time.Millisecond)
	}
}

func runSamplerUntil(t *testing.T, runner *fakeRunner, interval time.Duration, calls int) ([]HardwareSample, error) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan sampleRunResult, 1)
	s := &HardwareSampler{Runner: runner, Interval: interval}
	go func() {
		samples, err := s.Run(ctx)
		done <- sampleRunResult{samples: samples, err: err}
	}()
	waitForCalls(t, runner, calls)
	cancel()
	select {
	case res := <-done:
		return res.samples, res.err
	case <-time.After(2 * time.Second):
		t.Fatal("HardwareSampler.Run did not return after cancellation")
		return nil, nil
	}
}

func assertSteps(t *testing.T, samples []HardwareSample) {
	t.Helper()
	if len(samples) < 2 {
		t.Fatalf("collected %d samples, want at least 2", len(samples))
	}
	for i, s := range samples {
		if s.Step != int64(i) {
			t.Fatalf("samples[%d].Step = %d, want %d", i, s.Step, i)
		}
	}
}

func TestHardwareSamplerAndConcurrency(t *testing.T) {
	ctx := context.Background()
	var nilSampler *HardwareSampler
	nilCases := []struct {
		name string
		call func() error
	}{
		{"nil receiver SampleOnce", func() error { _, err := nilSampler.SampleOnce(ctx, 0); return err }},
		{"nil receiver Run", func() error { _, err := nilSampler.Run(ctx); return err }},
		{"nil runner SampleOnce", func() error { _, err := (&HardwareSampler{}).SampleOnce(ctx, 0); return err }},
		{"nil runner Run", func() error { _, err := (&HardwareSampler{Interval: time.Millisecond}).Run(ctx); return err }},
	}
	for _, tc := range nilCases {
		if err := tc.call(); !errors.Is(err, ErrInvalidSampler) {
			t.Errorf("%s err = %v, want ErrInvalidSampler", tc.name, err)
		}
	}

	runner := newFakeRunner(samplerOutputs(), nil)
	sample, err := (&HardwareSampler{Runner: runner, Interval: time.Millisecond}).SampleOnce(ctx, 5)
	if err != nil {
		t.Fatalf("SampleOnce error = %v, want nil", err)
	}
	assertCommands(t, runner.ran(), []string{cmdMeminfo, cmdNvidia})
	if sample.Step != 5 || sample.MemTotalGiB != 128 || sample.MemAvailableGiB != 64 || sample.MemUsedGiB != 64 {
		t.Errorf("SampleOnce sample = %+v, want step 5 and 128/64/64 memory", sample)
	}
	if sample.EngineCoreGPUMiB != 46500 || sample.SwapUsedMiB != 0 {
		t.Errorf("SampleOnce gpu/swap = %v/%v, want 46500/0", sample.EngineCoreGPUMiB, sample.SwapUsedMiB)
	}

	badRunner := newFakeRunner(map[string]string{cmdMeminfo: "garbage", cmdNvidia: ""}, nil)
	if _, err := (&HardwareSampler{Runner: badRunner}).SampleOnce(ctx, 1); !errors.Is(err, ErrMalformedMeminfo) {
		t.Errorf("SampleOnce parse err = %v, want ErrMalformedMeminfo", err)
	}

	failing := &fakeRunner{failures: map[string]error{cmdMeminfo: errBoom}}
	failResult := make(chan error, 1)
	go func() {
		_, err := (&HardwareSampler{Runner: failing, Interval: time.Millisecond}).Run(context.Background())
		failResult <- err
	}()
	select {
	case err := <-failResult:
		if !errors.Is(err, errBoom) {
			t.Errorf("Run runner err = %v, want it to wrap the runner failure", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Run did not report the runner failure")
	}

	samples, runErr := runSamplerUntil(t, newFakeRunner(samplerOutputs(), nil), 5*time.Millisecond, 4)
	if runErr != nil {
		t.Fatalf("Run error = %v, want nil after cancellation", runErr)
	}
	assertSteps(t, samples)

	var wg sync.WaitGroup
	results := make(chan sampleRunResult, 4)
	parallelCtx, cancelParallel := context.WithCancel(context.Background())
	defer cancelParallel()
	runners := make([]*fakeRunner, 4)
	for i := range runners {
		runners[i] = newFakeRunner(samplerOutputs(), nil)
		s := &HardwareSampler{Runner: runners[i], Interval: time.Millisecond}
		wg.Add(1)
		go func() {
			defer wg.Done()
			collected, err := s.Run(parallelCtx)
			results <- sampleRunResult{samples: collected, err: err}
		}()
	}
	for _, r := range runners {
		waitForCalls(t, r, 4)
	}
	cancelParallel()
	waited := make(chan struct{})
	go func() { wg.Wait(); close(waited) }()
	select {
	case <-waited:
	case <-time.After(2 * time.Second):
		t.Fatal("concurrent Run calls did not return after cancellation")
	}
	close(results)
	for res := range results {
		if res.err != nil {
			t.Errorf("concurrent Run error = %v, want nil", res.err)
			continue
		}
		assertSteps(t, res.samples)
	}
}
