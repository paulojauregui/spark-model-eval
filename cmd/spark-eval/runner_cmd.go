package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/bridge"
	"github.com/paulojauregui/spark-model-eval/internal/manifest"
	"github.com/paulojauregui/spark-model-eval/internal/report"
	"github.com/paulojauregui/spark-model-eval/internal/runner"
	"github.com/paulojauregui/spark-model-eval/internal/suitegen"
	"github.com/paulojauregui/spark-model-eval/internal/tracker"
	"github.com/paulojauregui/spark-model-eval/internal/vllmctl"
)

// default* constants are the baseline configuration consumed when a run flag is
// omitted. Pre-conditions: values are read-only after compilation.
// Post-conditions: paths anchor to --repo-root, URLs carry no trailing slash so
// they concatenate with endpoint suffixes, durations are strictly positive.
const (
	// defaultRepoRoot is the working directory assumed to hold manifest, profile
	// and task YAML when --repo-root is omitted.
	defaultRepoRoot = "."
	// defaultSeedRepo is where suitegen materialises the deterministic seed repo.
	defaultSeedRepo = "/tmp/spark-eval-seed"
	// defaultWorktreeRoot is the parent directory for per-trial git worktrees.
	defaultWorktreeRoot = "/tmp/spark-eval-wt"
	// defaultSSHHost is the Tailscale DNS name of the DGX Spark host that serves
	// vLLM and is controlled over non-interactive SSH.
	defaultSSHHost = "paulo@happy.tail749110.ts.net"
	// defaultVLLMURL is the OpenAI-compatible endpoint of the production vLLM
	// server, used for health polling, /metrics scraping and worker upstream.
	defaultVLLMURL = "http://happy.tail749110.ts.net:8000"
	// defaultWorkerPython is the interpreter of the bridge Poetry virtualenv on
	// the DGX Spark host.
	defaultWorkerPython = "/home/tron/.cache/pypoetry/virtualenvs/spark-agent-bridge-KYpVb0Us-py3.14/bin/python"
	// defaultWorkerScript is the worker entrypoint, resolved relative to
	// --repo-root when it is not an absolute path.
	defaultWorkerScript = "scripts/spark_trial_worker.py"
	// defaultTrialsOut is the JSON document written by runner.Execute.
	defaultTrialsOut = "experiments/trials.json"
	// defaultReportOut is the Markdown report written by runner.Execute.
	defaultReportOut = "experiments/report.md"
	// defaultSSHBinary is the SSH executable used when a runner leaves binary
	// unset; tests inject a stub script instead.
	defaultSSHBinary = "ssh"
	// defaultHTTPTimeout bounds every prober and tracker request issued while an
	// evaluation runs.
	defaultHTTPTimeout = 10 * time.Second
)

// sshCommandRunner executes remote shell commands over a non-interactive SSH
// session and returns their combined stdout and stderr.
//
// Pre-conditions: host is a non-blank "[user@]host" SSH destination; binary is a
// resolvable executable path or blank to select defaultSSHBinary.
//
// Post-conditions: Values satisfy vllmctl.CommandRunner, so every command is
// issued with BatchMode=yes and a bounded connect timeout and never blocks on a
// password or host-key prompt. A nil receiver is a valid value whose Run method
// reports a configuration error instead of panicking.
type sshCommandRunner struct {
	// host is the "[user@]host" SSH destination of the GPU serving node.
	host string
	// binary is the ssh executable to invoke, injectable for tests.
	binary string
}

var _ vllmctl.CommandRunner = (*sshCommandRunner)(nil)

// Run executes command on the remote host and returns its combined output.
//
// Pre-conditions: ctx is a non-nil context and command is non-blank; r and its
// host field are non-blank.
//
// Post-conditions: On success Returns the raw remote output verbatim and a nil
// error. When r, r.host, ctx or command are unusable Returns an empty string and
// an error naming ssh; when the remote command exits non-zero or ctx is
// cancelled Returns the partial output together with an error wrapping the
// underlying failure and the trimmed remote output.
func (r *sshCommandRunner) Run(ctx context.Context, command string) (string, error) {
	if r == nil {
		return "", errors.New("ssh: nil command runner")
	}
	if strings.TrimSpace(r.host) == "" {
		return "", errors.New("ssh: blank host")
	}
	if ctx == nil {
		return "", errors.New("ssh: nil context")
	}
	if strings.TrimSpace(command) == "" {
		return "", errors.New("ssh: blank command")
	}

	bin := strings.TrimSpace(r.binary)
	if bin == "" {
		bin = defaultSSHBinary
	}

	out, err := exec.CommandContext(ctx, bin, sshArgs(strings.TrimSpace(r.host), command)...).CombinedOutput()
	if err != nil {
		return string(out), fmt.Errorf("ssh %s: %w: %s", r.host, err, strings.TrimSpace(string(out)))
	}
	return string(out), nil
}

// sshArgs builds the argument vector for a single non-interactive SSH session.
//
// Pre-conditions: host and command are already trimmed by the caller when that
// matters; no validation is performed here.
//
// Post-conditions: Returns exactly the BatchMode and ConnectTimeout options
// followed by host and the single command string, so option parsing cannot leak
// into the remote argv.
func sshArgs(host, command string) []string {
	return []string{"-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command}
}

// normalizeVLLMBaseURL canonicalises a vLLM base URL to the form expected by the
// controller and bridge.
//
// Pre-conditions: raw may be blank or contain surrounding whitespace.
//
// Post-conditions: Returns raw without its whitespace, a single trailing slash
// and an optional trailing /v1 segment; a blank or slash-only input yields the
// empty string so callers can treat it as "not configured".
func normalizeVLLMBaseURL(raw string) string {
	base := strings.TrimSpace(raw)
	base = strings.TrimRight(base, "/")
	base = strings.TrimSuffix(base, "/v1")
	return strings.TrimRight(base, "/")
}

// buildMetricsProbe returns a metrics probe bound to a prober and URL.
//
// Pre-conditions: prober may be nil and metricsURL may be blank, both of which
// are treated as "collection not configured"; metricsURL is expected to be a
// full /metrics endpoint.
//
// Post-conditions: Returns a non-nil function that yields the parsed spec-decode
// snapshot for one scrape. The returned function errors when the probe is
// unconfigured, when the GET fails, when the response status is outside
// [200, 299], or when the payload is not parseable Prometheus text.
func buildMetricsProbe(prober vllmctl.HTTPProber, metricsURL string) func(context.Context) (vllmctl.SpecDecodeSnapshot, error) {
	return func(ctx context.Context) (vllmctl.SpecDecodeSnapshot, error) {
		if prober == nil || strings.TrimSpace(metricsURL) == "" {
			return vllmctl.SpecDecodeSnapshot{}, errors.New("metrics probe: prober or metrics URL not configured")
		}
		if ctx == nil {
			return vllmctl.SpecDecodeSnapshot{}, errors.New("metrics probe: nil context")
		}

		status, body, err := prober.Get(ctx, metricsURL)
		if err != nil {
			return vllmctl.SpecDecodeSnapshot{}, fmt.Errorf("metrics probe: get %s: %w", metricsURL, err)
		}
		if status < 200 || status > 299 {
			return vllmctl.SpecDecodeSnapshot{}, fmt.Errorf("metrics probe: %s: status %d", metricsURL, status)
		}
		return vllmctl.ParsePrometheusMetrics(body)
	}
}

// collectComposeDirs discovers compose directories for profiles switched with
// docker compose rather than systemctl.
//
// Pre-conditions: manifestPath is the path of a readable experiment manifest
// when that manifest exists; repoRoot anchors relative profile paths.
//
// Post-conditions: Returns the unique ComposeDir values, in manifest order, of
// profiles that name a compose directory but no systemd unit. Returns nil when
// the manifest cannot be loaded so runner.Execute surfaces the canonical
// manifest error, and also when no profile needs compose-based switching.
func collectComposeDirs(manifestPath, repoRoot string) []string {
	exp, err := manifest.LoadExperimentManifest(manifestPath)
	if err != nil {
		return nil
	}

	var dirs []string
	for _, profilePath := range exp.ProfilePaths {
		resolved := profilePath
		if !filepath.IsAbs(resolved) {
			resolved = filepath.Join(repoRoot, profilePath)
		}
		profile, err := manifest.LoadModelProfile(resolved)
		if err != nil {
			continue
		}
		if strings.TrimSpace(profile.SystemdService) != "" || strings.TrimSpace(profile.ComposeDir) == "" {
			continue
		}
		if !slices.Contains(dirs, profile.ComposeDir) {
			dirs = append(dirs, profile.ComposeDir)
		}
	}
	return dirs
}

// runInitSuite implements the init-suite subcommand.
//
// Pre-conditions: args holds the tokens after "init-suite"; stdout and stderr
// are non-nil writers; ctx governs cancellation of the git pipeline.
//
// Post-conditions: Returns ExitOK and prints the materialised seed path plus its
// 40-character base commit to stdout after building a deterministic repository
// in --dir. Returns ExitUsage on unknown, missing or surplus arguments, and
// ExitError with a diagnostic when the seed build fails or ctx is already
// cancelled.
func runInitSuite(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newFlagSet("init-suite", stderr)
	dir := fs.String("dir", "", "destination directory for the deterministic seed repository")
	if err := fs.Parse(args); err != nil {
		return ExitUsage
	}
	if code := requireFlags(fs, stderr, "init-suite", "dir", *dir); code != ExitOK {
		return code
	}
	if fs.NArg() != 0 {
		usageErrf(stderr, "init-suite", "unexpected positional argument %q", fs.Arg(0))
		return ExitUsage
	}
	if ctx == nil {
		ctx = context.Background()
	}

	sha, err := suitegen.BuildSeedRepo(ctx, *dir)
	if err != nil {
		return diagf(stderr, "init-suite", "build seed repo %q: %v", *dir, err)
	}

	fmt.Fprintf(stdout, "Seed repository: %s\nBase commit: %s\n", *dir, sha)
	return ExitOK
}

// runEval implements the run subcommand.
//
// Pre-conditions: args holds the tokens after "run"; stdout and stderr are
// non-nil writers; ctx bounds the whole evaluation.
//
// Post-conditions: Returns ExitUsage when flags are unknown, missing or
// semantically invalid (negative token override, negative minimum timeout,
// unknown contention regime, blank worker interpreter, or blank SSH host or
// vLLM URL while profile switching is enabled). Otherwise wires the bridge
// driver, probes, controller and optional trackers into a runner.RunConfig
// and delegates to runner.Execute, returning ExitOK with an emoji-free
// summary on success and ExitError with a diagnostic on failure.
func runEval(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newFlagSet("run", stderr)
	manifestPath := fs.String("manifest", "", "path to the experiment manifest YAML (required)")
	repoRoot := fs.String("repo-root", defaultRepoRoot, "repository root anchoring manifest, profile and task paths")
	seedRepo := fs.String("seed-repo", defaultSeedRepo, "directory holding the deterministic seed repository")
	worktreeRoot := fs.String("worktree-root", defaultWorktreeRoot, "parent directory for per-trial git worktrees")
	profileID := fs.String("profile", "", "restrict the run to a single model profile id")
	calibrationOnly := fs.Bool("calibration-only", false, "run only tasks flagged for calibration")
	reasoningEffort := fs.String("reasoning-effort", "", "override reasoning effort for every profile")
	specDecodeTokens := fs.Int("spec-decode-tokens", 0, "override speculative decoding token budget for every profile")
	minTimeoutSec := fs.Int("min-timeout-sec", 0, "minimum per-task timeout in seconds, 0 leaves task timeouts unchanged")
	contention := fs.String("contention", report.ContentionIsolated, "contention regime: isolated or co_resident")
	skipProfileSwitch := fs.Bool("skip-profile-switch", false, "leave the served profile untouched and skip systemd and compose control")
	sshHost := fs.String("ssh-host", defaultSSHHost, "SSH destination of the DGX Spark host controlling vLLM")
	vllmURL := fs.String("vllm-url", defaultVLLMURL, "base URL of the vLLM OpenAI-compatible server")
	workerPython := fs.String("worker-python", defaultWorkerPython, "interpreter used to run the trial worker")
	workerScript := fs.String("worker-script", defaultWorkerScript, "trial worker script, resolved against repo-root when relative")
	trialsOut := fs.String("trials-out", defaultTrialsOut, "destination JSON document for trial records")
	reportOut := fs.String("report-out", defaultReportOut, "destination Markdown report")
	mlflowURL := fs.String("mlflow-url", "", "MLflow tracking server base URL, empty disables tracking")
	langfuseURL := fs.String("langfuse-url", "", "Langfuse base URL, empty disables observability")

	if err := fs.Parse(args); err != nil {
		return ExitUsage
	}
	if code := requireFlags(fs, stderr, "run", "manifest", *manifestPath); code != ExitOK {
		return code
	}
	if fs.NArg() != 0 {
		usageErrf(stderr, "run", "unexpected positional argument %q", fs.Arg(0))
		return ExitUsage
	}
	if *specDecodeTokens < 0 {
		usageErrf(stderr, "run", "--spec-decode-tokens must be >= 0, got %d", *specDecodeTokens)
		return ExitUsage
	}
	if *minTimeoutSec < 0 {
		usageErrf(stderr, "run", "--min-timeout-sec must be >= 0, got %d", *minTimeoutSec)
		return ExitUsage
	}
	regime := strings.TrimSpace(*contention)
	if regime != report.ContentionIsolated && regime != report.ContentionCoResident {
		usageErrf(stderr, "run", "--contention must be %q or %q, got %q",
			report.ContentionIsolated, report.ContentionCoResident, *contention)
		return ExitUsage
	}
	if strings.TrimSpace(*workerPython) == "" {
		usageErrf(stderr, "run", "--worker-python must not be blank")
		return ExitUsage
	}

	trimmedSSHHost := strings.TrimSpace(*sshHost)
	vllmBase := normalizeVLLMBaseURL(*vllmURL)
	if !*skipProfileSwitch {
		if trimmedSSHHost == "" {
			usageErrf(stderr, "run", "--ssh-host must not be blank unless --skip-profile-switch is set")
			return ExitUsage
		}
		if vllmBase == "" {
			usageErrf(stderr, "run", "--vllm-url must not be blank unless --skip-profile-switch is set")
			return ExitUsage
		}
	}
	if ctx == nil {
		ctx = context.Background()
	}

	driver, code := buildBridgeDriver(stderr, *repoRoot, *workerPython, *workerScript, vllmBase)
	if code != ExitOK {
		return code
	}

	httpClient := &http.Client{Timeout: defaultHTTPTimeout}

	var prober vllmctl.HTTPProber
	if vllmBase != "" {
		prober = &vllmctl.HTTPClientProber{Client: httpClient}
	}

	cfg := runner.RunConfig{
		ManifestPath:             *manifestPath,
		RepoRoot:                 *repoRoot,
		SeedRepoDir:              *seedRepo,
		WorktreeRoot:             *worktreeRoot,
		TrialsOutPath:            *trialsOut,
		ReportOutPath:            *reportOut,
		FilterProfileID:          strings.TrimSpace(*profileID),
		CalibrationOnly:          *calibrationOnly,
		OverrideReasoningEffort:  strings.TrimSpace(*reasoningEffort),
		OverrideSpecDecodeTokens: *specDecodeTokens,
		MinTimeoutSec:            *minTimeoutSec,
		ContentionRegime:         regime,
		SkipProfileSwitch:        *skipProfileSwitch,
		Driver:                   driver,
		MLflowBaseURL:            strings.TrimSpace(*mlflowURL),
		LangfuseBaseURL:          strings.TrimSpace(*langfuseURL),
	}

	if vllmBase != "" {
		cfg.MetricsURL = vllmBase + "/metrics"
		cfg.MetricsProbe = buildMetricsProbe(prober, cfg.MetricsURL)
	}

	sshRunner := &sshCommandRunner{host: trimmedSSHHost}
	if trimmedSSHHost != "" {
		sampler := &vllmctl.HardwareSampler{Runner: sshRunner, Interval: vllmctl.DefaultSampleInterval}
		cfg.HardwareProbe = sampler.SampleOnce
	}

	if !*skipProfileSwitch {
		cfg.Controller = &vllmctl.ProfileController{
			Runner:            sshRunner,
			Prober:            prober,
			HealthURL:         vllmBase + "/health",
			PollInterval:      vllmctl.DefaultPollInterval,
			ProductionService: vllmctl.DefaultProductionService,
			ComposeDirs:       collectComposeDirs(*manifestPath, *repoRoot),
		}
	}

	if baseURL := strings.TrimSpace(*mlflowURL); baseURL != "" {
		client, err := tracker.NewMLflowClient(baseURL,
			os.Getenv("MLFLOW_TRACKING_USERNAME"),
			os.Getenv("MLFLOW_TRACKING_PASSWORD"),
			httpClient)
		if err != nil {
			return diagf(stderr, "run", "build mlflow client: %v", err)
		}
		cfg.MLflow = client
	}
	if baseURL := strings.TrimSpace(*langfuseURL); baseURL != "" {
		client, err := tracker.NewLangfuseClient(baseURL, os.Getenv("LANGFUSE_AUTH_B64"), httpClient)
		if err != nil {
			return diagf(stderr, "run", "build langfuse client: %v", err)
		}
		cfg.Langfuse = client
	}

	records, err := runner.Execute(ctx, cfg)
	if err != nil {
		return diagf(stderr, "run", "execute evaluation: %v", err)
	}

	fmt.Fprintf(stdout, "Completed evaluation: %d trial record(s) written to %s.\n", len(records), *trialsOut)
	if strings.TrimSpace(*reportOut) != "" {
		fmt.Fprintf(stdout, "Report written to %s.\n", *reportOut)
	}
	return ExitOK
}

// buildBridgeDriver assembles the command bridge driver for the trial worker.
//
// Pre-conditions: repoRoot and workerPython are non-blank (validated by the
// caller); workerScript may be blank, absolute, or relative to repoRoot;
// vllmBase is canonicalised or blank.
//
// Post-conditions: Returns ExitOK with a driver whose argv is the interpreter
// followed by the resolved script path when one exists, whose work directory is
// repoRoot, and whose environment pins SPARK_UPSTREAM_URL to vllmBase/v1 when a
// vLLM base URL is known. Returns ExitError with a diagnostic when the driver
// cannot be constructed.
func buildBridgeDriver(stderr io.Writer, repoRoot, workerPython, workerScript, vllmBase string) (*bridge.CommandBridgeDriver, int) {
	var driver *bridge.CommandBridgeDriver
	var err error

	script := strings.TrimSpace(workerScript)
	if script == "" {
		driver, err = bridge.NewCommandBridgeDriver(workerPython)
	} else {
		driver, err = bridge.NewCommandBridgeDriver(workerPython, resolveWorkerScript(repoRoot, script))
	}
	if err != nil {
		diagf(stderr, "run", "build bridge driver: %v", err)
		return nil, ExitError
	}

	driver.WorkDir = repoRoot
	if vllmBase != "" {
		driver.Env = []string{"SPARK_UPSTREAM_URL=" + vllmBase + "/v1"}
	}
	return driver, ExitOK
}

// resolveWorkerScript turns a worker script value into a concrete path.
//
// Pre-conditions: script is non-blank; repoRoot is a directory path.
//
// Post-conditions: Returns script unchanged when it is absolute or when
// repoRoot/script does not name a regular file, so an explicit path always wins
// over a relative guess; otherwise Returns the repoRoot-joined path.
func resolveWorkerScript(repoRoot, script string) string {
	if filepath.IsAbs(script) {
		return script
	}
	joined := filepath.Join(repoRoot, script)
	if info, err := os.Stat(joined); err == nil && info.Mode().IsRegular() {
		return joined
	}
	return script
}
