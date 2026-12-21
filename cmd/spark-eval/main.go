// Command spark-eval is the single CLI entrypoint for the spark-model-eval
// toolkit. It dispatches subcommands over a caller-supplied argument slice and
// output streams, returning a POSIX exit code instead of terminating the
// process, so the behaviour is fully exercisable from tests without spawning a
// subprocess.
//
// Subcommands: version, validate, baseline-mine, report, init-suite, run. Human-readable,
// emoji-free prose is written to stdout and diagnostics (usage errors, parse
// errors, validation and API failures) are written to stderr.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
	"github.com/paulojauregui/spark-model-eval/internal/report"
	"github.com/paulojauregui/spark-model-eval/internal/stats"
	"github.com/paulojauregui/spark-model-eval/internal/tracker"
)

// CLI version string and POSIX exit codes.
//
// Pre-conditions: All are compile-time constants; immutable.
// Post-conditions: Version equals "v0.1.0", ExitOK equals 0, ExitError equals 1
// (runtime, I/O, validation or API failure) and ExitUsage equals 2 (invalid
// usage, unknown subcommand or flag, or missing required flag).
const (
	Version   = "v0.1.0"
	ExitOK    = 0
	ExitError = 1
	ExitUsage = 2
)

// usageText is the help block printed to stderr on usage failures and
// baselineDefaultLimitPages is the default Langfuse pagination cap.
//
// Pre-conditions: Both are compile-time constants; immutable.
// Post-conditions: usageText ends in a newline so it can follow a diagnostic
// line, and baselineDefaultLimitPages equals 10.
const (
	usageText = `usage: spark-eval <subcommand> [flags]
subcommands:
  version
  validate      --profiles-dir <dir>
  baseline-mine --langfuse-url <url> --model <id> [--limit-pages N] [--mlflow-url <url>] [--mlflow-experiment <name>]
  report        --input <trials.json> --out <report.md> [--experiment-name <name>] [--control-profile <id>] [--ref-profile <id>] [--candidate-profile <id>]
  init-suite    --dir <path>
  run           --manifest <path> [--repo-root .] [--seed-repo <dir>] [--worktree-root <dir>] [--profile <id>] [--calibration-only] [--reasoning-effort <effort>] [--spec-decode-tokens <int>] [--min-timeout-sec <int>] [--contention <isolated|co_resident>] [--skip-profile-switch] [--ssh-host <host>] [--vllm-url <url>] [--worker-python <path>] [--worker-script <path>] [--trials-out <path>] [--report-out <path>] [--mlflow-url <url>] [--langfuse-url <url>]
`
	baselineDefaultLimitPages = 10
)

// diagf writes an emoji-free "spark-eval: <cmd>: <message>" line to stderr.
//
// Pre-conditions: stderr is non-nil; cmd names the failing subcommand.
// Post-conditions: Returns ExitError so callers can propagate the code directly.
func diagf(stderr io.Writer, cmd, format string, args ...any) int {
	fmt.Fprintf(stderr, "spark-eval: %s: %s\n", cmd, fmt.Sprintf(format, args...))
	return ExitError
}

// usageErrf writes an emoji-free diagnostic followed by usageText to stderr.
//
// Pre-conditions: stderr is non-nil; cmd names the subcommand being validated.
// Post-conditions: Returns ExitUsage; stderr always holds a non-blank diagnostic.
func usageErrf(stderr io.Writer, cmd, format string, args ...any) int {
	fmt.Fprintf(stderr, "spark-eval: %s: %s\n%s", cmd, fmt.Sprintf(format, args...), usageText)
	return ExitUsage
}

// newFlagSet builds a subcommand flag set that reports parse errors on stderr.
//
// Pre-conditions: name is the subcommand name; stderr is non-nil.
// Post-conditions: Returns a ContinueOnError FlagSet whose output is stderr.
func newFlagSet(name string, stderr io.Writer) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	return fs
}

// requireFlags validates the flag preconditions shared by every subcommand: no
// positional leftovers and no blank required values.
//
// Pre-conditions: fs has already parsed the tokens for cmd; required is a flat
// sequence of required flag names (without dashes) paired with their values.
// Post-conditions: Returns ExitOK when validation passes; otherwise ExitUsage
// with the offending detail already reported on stderr.
func requireFlags(fs *flag.FlagSet, stderr io.Writer, cmd string, required ...string) int {
	if fs.NArg() > 0 {
		return usageErrf(stderr, cmd, "unexpected argument %q", fs.Arg(0))
	}
	for i := 0; i+1 < len(required); i += 2 {
		if strings.TrimSpace(required[i+1]) == "" {
			return usageErrf(stderr, cmd, "--%s is required", required[i])
		}
	}
	return ExitOK
}

// flushTable flushes a tabwriter bound to stdout, reporting failures on stderr.
//
// Pre-conditions: tw wraps a non-nil writer; cmd names the subcommand.
// Post-conditions: Returns ExitOK after a successful flush, else ExitError with
// a diagnostic written to stderr.
func flushTable(tw *tabwriter.Writer, stderr io.Writer, cmd string) int {
	if err := tw.Flush(); err != nil {
		return diagf(stderr, cmd, "flush stdout: %v", err)
	}
	return ExitOK
}

// Run executes the spark-eval CLI with the provided context, argument slice
// (excluding argv[0]), and output streams, returning a POSIX exit code.
// Supported subcommands: version, validate, baseline-mine, report, init-suite and run.
//
// Pre-conditions: ctx should be non-nil (a nil ctx is rejected with ExitError and
// a stderr diagnostic); args contains the CLI arguments after argv[0] and is
// never mutated; stdout and stderr may be nil, defaulting to io.Discard.
// Post-conditions: Returns ExitOK when the subcommand succeeds, ExitUsage when
// args is empty, the subcommand is unrecognized, flags fail to parse, required
// flags are blank or unexpected positional arguments are supplied, and ExitError
// on nil context, I/O, validation, API or empty-dataset failures. Writes
// emoji-free prose to stdout and diagnostics to stderr, never calls os.Exit and
// mutates no package-level global state, so concurrent invocations are safe.
func Run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	if stdout == nil {
		stdout = io.Discard
	}
	if stderr == nil {
		stderr = io.Discard
	}
	if ctx == nil {
		fmt.Fprint(stderr, "spark-eval: context must not be nil\n")
		return ExitError
	}
	if len(args) == 0 {
		fmt.Fprint(stderr, usageText)
		return ExitUsage
	}
	switch args[0] {
	case "version":
		return runVersion(args[1:], stdout, stderr)
	case "validate":
		return runValidate(args[1:], stdout, stderr)
	case "baseline-mine":
		return runBaselineMine(ctx, args[1:], stdout, stderr)
	case "report":
		return runReport(args[1:], stdout, stderr)
	case "init-suite":
		return runInitSuite(ctx, args[1:], stdout, stderr)
	case "run":
		return runEval(ctx, args[1:], stdout, stderr)
	default:
		fmt.Fprintf(stderr, "spark-eval: unknown subcommand %q\n%s", args[0], usageText)
		return ExitUsage
	}
}

// runVersion prints the tool version.
//
// Pre-conditions: args holds the tokens after "version"; stdout and stderr are
// non-nil writers.
// Post-conditions: Returns ExitOK after writing "spark-model-eval <Version>\n" to
// stdout, or ExitUsage with the failure already reported on stderr.
func runVersion(args []string, stdout, stderr io.Writer) int {
	fs := newFlagSet("version", stderr)
	if err := fs.Parse(args); err != nil {
		return ExitUsage
	}
	if code := requireFlags(fs, stderr, "version"); code != ExitOK {
		return code
	}
	fmt.Fprintf(stdout, "spark-model-eval %s\n", Version)
	return ExitOK
}

// runValidate loads every YAML model profile in a directory and prints a table.
//
// Pre-conditions: args holds the tokens after "validate"; stdout and stderr are
// non-nil writers.
// Post-conditions: Returns ExitUsage on parse errors, positional arguments or a
// blank --profiles-dir; ExitError with a stderr diagnostic when the directory
// cannot be read, holds no .yaml files or a profile fails to load; ExitOK after
// printing one aligned row per profile plus a summary line counting them.
func runValidate(args []string, stdout, stderr io.Writer) int {
	fs := newFlagSet("validate", stderr)
	profilesDir := fs.String("profiles-dir", "", "directory containing model profile YAML files (required)")
	if err := fs.Parse(args); err != nil {
		return ExitUsage
	}
	if code := requireFlags(fs, stderr, "validate", "profiles-dir", *profilesDir); code != ExitOK {
		return code
	}
	entries, err := os.ReadDir(*profilesDir)
	if err != nil {
		return diagf(stderr, "validate", "read profiles dir %q: %v", *profilesDir, err)
	}
	var names []string
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".yaml") {
			names = append(names, entry.Name())
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		return diagf(stderr, "validate", "no .yaml model profiles found in %q", *profilesDir)
	}
	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	fmt.Fprint(tw, "ID\tMODEL_ID\tQUANTIZATION\tGPU_MEM_UTIL\tMAX_MODEL_LEN\tCO_RESIDENCY\n")
	for _, name := range names {
		profile, loadErr := manifest.LoadModelProfile(filepath.Join(*profilesDir, name))
		if loadErr != nil {
			return diagf(stderr, "validate", "load profile %q: %v", name, loadErr)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%.2f\t%d\t%t\n", profile.ID, profile.ModelID, profile.Quantization,
			profile.GPUMemoryUtilization, profile.MaxModelLen, profile.CoResidencyEligible)
	}
	if code := flushTable(tw, stderr, "validate"); code != ExitOK {
		return code
	}
	fmt.Fprintf(stdout, "Validated %d model profile(s).\n", len(names))
	return ExitOK
}

// baselineMetric pairs a mined metric name with its sampled values and summary.
//
// Pre-conditions: name is non-blank and unique within its metric slice.
// Post-conditions: summary holds the stats.Summarize result computed over values.
type baselineMetric struct {
	name    string
	values  []float64
	summary stats.Summary
}

// runBaselineMine fetches Langfuse generations for a model, prints per-metric
// statistics, and optionally mirrors the summary into an MLflow run.
//
// Pre-conditions: args holds the tokens after "baseline-mine"; ctx is non-nil;
// stdout and stderr are non-nil writers.
// Post-conditions: Returns ExitUsage on parse errors, positional arguments, blank
// --langfuse-url or --model values, or --limit-pages below 1; ExitError with a
// stderr diagnostic when the Langfuse fetch fails, yields no generations or any
// MLflow call fails; ExitOK after printing the aligned METRIC/COUNT/MEAN/
// MEDIAN/P90/P95/IQR/MIN/MAX table plus an MLflow run line when --mlflow-url
// is set.
func runBaselineMine(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	const cmd = "baseline-mine"
	fs := newFlagSet(cmd, stderr)
	langfuseURL := fs.String("langfuse-url", "", "Langfuse base URL (required)")
	model := fs.String("model", "", "model id to filter generations by (required)")
	limitPages := fs.Int("limit-pages", baselineDefaultLimitPages, "maximum number of Langfuse pages to fetch")
	mlflowURL := fs.String("mlflow-url", "", "optional MLflow tracking server base URL")
	mlflowExperiment := fs.String("mlflow-experiment", "spark-model-eval-baseline", "MLflow experiment name")
	if err := fs.Parse(args); err != nil {
		return ExitUsage
	}
	if code := requireFlags(fs, stderr, cmd, "langfuse-url", *langfuseURL, "model", *model); code != ExitOK {
		return code
	}
	if *limitPages < 1 {
		return usageErrf(stderr, cmd, "--limit-pages must be >= 1, got %d", *limitPages)
	}
	client, err := tracker.NewLangfuseClient(*langfuseURL, os.Getenv("LANGFUSE_AUTH_B64"), nil)
	if err != nil {
		return diagf(stderr, cmd, "build langfuse client: %v", err)
	}
	records, err := client.FetchGenerations(ctx, *model, *limitPages)
	if err != nil {
		return diagf(stderr, cmd, "fetch generations: %v", err)
	}
	if len(records) == 0 {
		return diagf(stderr, cmd, "no generations found for model %q", *model)
	}
	metrics := []baselineMetric{{name: "input_tokens"}, {name: "output_tokens"}, {name: "latency_sec"}, {name: "tok_per_sec"}}
	for i := range metrics {
		metrics[i].values = make([]float64, 0, len(records))
	}
	for _, rec := range records {
		metrics[0].values = append(metrics[0].values, float64(rec.PromptTokens))
		metrics[1].values = append(metrics[1].values, float64(rec.CompletionTokens))
		metrics[2].values = append(metrics[2].values, rec.LatencySec)
		metrics[3].values = append(metrics[3].values, rec.EffectiveTokPerSec)
	}
	for i := range metrics {
		summary, sumErr := stats.Summarize(metrics[i].values)
		if sumErr != nil {
			return diagf(stderr, cmd, "summarize %s: %v", metrics[i].name, sumErr)
		}
		metrics[i].summary = summary
	}
	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	fmt.Fprint(tw, "METRIC\tCOUNT\tMEAN\tMEDIAN\tP90\tP95\tIQR\tMIN\tMAX\n")
	for _, m := range metrics {
		fmt.Fprintf(tw, "%s\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n", m.name, m.summary.Count,
			m.summary.Mean, m.summary.Median, m.summary.P90, m.summary.P95, m.summary.IQR, m.summary.Min, m.summary.Max)
	}
	if code := flushTable(tw, stderr, cmd); code != ExitOK {
		return code
	}
	if strings.TrimSpace(*mlflowURL) == "" {
		return ExitOK
	}
	return logBaselineToMLflow(ctx, mlflowSummary{url: *mlflowURL, experiment: *mlflowExperiment, model: *model,
		langfuseURL: *langfuseURL, limitPages: *limitPages, generationCount: len(records), metrics: metrics}, stdout, stderr)
}

// mlflowSummary carries the validated inputs needed to mirror a mined baseline
// into MLflow.
//
// Pre-conditions: url is non-blank and metrics is non-empty and fully summarized.
// Post-conditions: Value type; it owns no resources and mutates no globals.
type mlflowSummary struct {
	url             string
	experiment      string
	model           string
	langfuseURL     string
	limitPages      int
	generationCount int
	metrics         []baselineMetric
}

// logBaselineToMLflow creates an MLflow run, logs the mined summary, and closes
// the run.
//
// Pre-conditions: ms.url is non-blank; ctx is non-nil; ms.metrics is non-empty;
// stdout and stderr are non-nil writers.
// Post-conditions: Returns ExitOK after logging the run and printing "MLflow run
// logged: <id>"; returns ExitError with a stderr diagnostic when client
// construction, experiment creation, run creation, batch logging or
// finalisation fails, attempting to mark the run FAILED on a failed batch log.
func logBaselineToMLflow(ctx context.Context, ms mlflowSummary, stdout, stderr io.Writer) int {
	const cmd = "baseline-mine"
	client, err := tracker.NewMLflowClient(ms.url,
		os.Getenv("MLFLOW_TRACKING_USERNAME"), os.Getenv("MLFLOW_TRACKING_PASSWORD"), nil)
	if err != nil {
		return diagf(stderr, cmd, "build mlflow client: %v", err)
	}
	experimentID, err := client.EnsureExperiment(ctx, ms.experiment)
	if err != nil {
		return diagf(stderr, cmd, "ensure experiment %q: %v", ms.experiment, err)
	}
	runInfo, err := client.CreateRun(ctx, experimentID, "baseline-mine-"+ms.model, "",
		map[string]string{"source": "langfuse", "model_id": ms.model})
	if err != nil {
		return diagf(stderr, cmd, "create run: %v", err)
	}
	now := time.Now().UnixMilli()
	params := map[string]string{
		"model_id":         ms.model,
		"langfuse_url":     ms.langfuseURL,
		"limit_pages":      strconv.Itoa(ms.limitPages),
		"generation_count": strconv.Itoa(ms.generationCount),
	}
	mlMetrics := make([]tracker.MLflowMetric, 0, 3*len(ms.metrics))
	for _, m := range ms.metrics {
		mlMetrics = append(mlMetrics,
			tracker.MLflowMetric{Key: m.name + ".mean", Value: m.summary.Mean, TimestampMs: now},
			tracker.MLflowMetric{Key: m.name + ".median", Value: m.summary.Median, TimestampMs: now},
			tracker.MLflowMetric{Key: m.name + ".p95", Value: m.summary.P95, TimestampMs: now})
	}
	if logErr := client.LogBatch(ctx, runInfo.RunID, params, mlMetrics, nil); logErr != nil {
		_ = client.FinishRun(ctx, runInfo.RunID, "FAILED", 0)
		return diagf(stderr, cmd, "log batch: %v", logErr)
	}
	if finishErr := client.FinishRun(ctx, runInfo.RunID, "FINISHED", 0); finishErr != nil {
		return diagf(stderr, cmd, "finish run: %v", finishErr)
	}
	fmt.Fprintf(stdout, "MLflow run logged: %s\n", runInfo.RunID)
	return ExitOK
}

// runReport renders a Markdown experiment report from a trial JSON file.
//
// Pre-conditions: args holds the tokens after "report"; stdout and stderr are
// non-nil writers.
// Post-conditions: Returns ExitUsage on parse errors, positional arguments or
// blank --input or --out values; ExitError with a stderr diagnostic when the
// input cannot be read or unmarshalled, holds no records, aggregation or
// hypothesis evaluation fails, or the report cannot be written; ExitOK after
// writing the rendered Markdown to --out (creating its parent directory) and
// printing a confirmation line to stdout.
func runReport(args []string, stdout, stderr io.Writer) int {
	const cmd = "report"
	fs := newFlagSet(cmd, stderr)
	input := fs.String("input", "", "path to the trials JSON file (required)")
	outPath := fs.String("out", "", "path of the Markdown report to write (required)")
	experimentName := fs.String("experiment-name", "spark-model-eval", "experiment name used in the report title")
	controlProfile := fs.String("control-profile", "qwen38-fp4", "control (M0) profile id")
	refProfile := fs.String("ref-profile", "glimmer15-bf16", "reference BF16 (M1) profile id")
	candidateProfile := fs.String("candidate-profile", "glimmer15-nvfp4", "NVFP4 candidate (M2) profile id")
	if err := fs.Parse(args); err != nil {
		return ExitUsage
	}
	if code := requireFlags(fs, stderr, cmd, "input", *input, "out", *outPath); code != ExitOK {
		return code
	}
	data, err := os.ReadFile(*input)
	if err != nil {
		return diagf(stderr, cmd, "read input %q: %v", *input, err)
	}
	var records []report.TrialRecord
	if unmarshalErr := json.Unmarshal(data, &records); unmarshalErr != nil {
		return diagf(stderr, cmd, "decode %q: %v", *input, unmarshalErr)
	}
	if len(records) == 0 {
		return diagf(stderr, cmd, "no trial records in %q", *input)
	}
	groups := make(map[string][]report.TrialRecord)
	for _, rec := range records {
		groups[rec.ProfileID] = append(groups[rec.ProfileID], rec)
	}
	profileIDs := make([]string, 0, len(groups))
	for id := range groups {
		profileIDs = append(profileIDs, id)
	}
	sort.Strings(profileIDs)
	aggregates := make([]report.ProfileAggregate, 0, len(profileIDs))
	for _, id := range profileIDs {
		aggregate, aggErr := report.AggregateProfile(groups[id])
		if aggErr != nil {
			return diagf(stderr, cmd, "aggregate profile %q: %v", id, aggErr)
		}
		aggregates = append(aggregates, aggregate)
	}
	controlM0 := selectCohort(records, *controlProfile, false)
	refBF16M1 := selectCohort(records, *refProfile, false)
	candNVFP4M2 := selectCohort(records, *candidateProfile, false)
	coResidentM2 := selectCohort(records, *candidateProfile, true)
	var verdicts []report.HypothesisVerdict
	if len(controlM0) > 0 && len(refBF16M1) > 0 && len(candNVFP4M2) > 0 && len(coResidentM2) > 0 {
		evaluated, evalErr := report.EvaluateHypotheses(controlM0, refBF16M1, candNVFP4M2, coResidentM2)
		if evalErr != nil {
			return diagf(stderr, cmd, "evaluate hypotheses: %v", evalErr)
		}
		verdicts = evaluated
	}
	markdown := report.RenderMarkdownReport(*experimentName, aggregates, verdicts)
	if dir := filepath.Dir(*outPath); dir != "" {
		if mkErr := os.MkdirAll(dir, 0o755); mkErr != nil {
			return diagf(stderr, cmd, "create output dir %q: %v", dir, mkErr)
		}
	}
	if writeErr := os.WriteFile(*outPath, []byte(markdown), 0o644); writeErr != nil {
		return diagf(stderr, cmd, "write report %q: %v", *outPath, writeErr)
	}
	fmt.Fprintf(stdout, "Report written to %s (%d trial record(s), %d profile aggregate(s), %d hypothesis verdict(s)).\n",
		*outPath, len(records), len(aggregates), len(verdicts))
	return ExitOK
}

// selectCohort filters trial records by profile id and contention regime.
//
// Pre-conditions: records may be empty; profileID identifies the cohort under
// test; coResident selects the co-resident regime when true and every
// non-co-resident regime when false.
// Post-conditions: Returns a new slice, in input order, holding exactly the
// matching records, or nil when none match; records is not mutated.
func selectCohort(records []report.TrialRecord, profileID string, coResident bool) []report.TrialRecord {
	var cohort []report.TrialRecord
	for _, rec := range records {
		if rec.ProfileID != profileID {
			continue
		}
		if (rec.ContentionRegime == report.ContentionCoResident) == coResident {
			cohort = append(cohort, rec)
		}
	}
	return cohort
}

// main bridges the real process environment to Run and terminates the process
// with the code Run returns.
//
// Pre-conditions: None; invoked by the Go runtime.
// Post-conditions: The process exits with the exit code returned by Run for
// os.Args[1:] and the process stdout/stderr streams.
func main() {
	os.Exit(Run(context.Background(), os.Args[1:], os.Stdout, os.Stderr))
}
