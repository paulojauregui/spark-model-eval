// Package runner orchestrates a full evaluation run: profile activation,
// trial execution, checkpointing, observability logging, and report rendering.
package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/bridge"
	"github.com/paulojauregui/spark-model-eval/internal/manifest"
	"github.com/paulojauregui/spark-model-eval/internal/report"
	"github.com/paulojauregui/spark-model-eval/internal/sandbox"
	"github.com/paulojauregui/spark-model-eval/internal/suitegen"
	"github.com/paulojauregui/spark-model-eval/internal/tracker"
	"github.com/paulojauregui/spark-model-eval/internal/vllmctl"
)

// Sentinel errors reported by Execute and its helpers. Callers should compare
// with errors.Is and unwrap for the underlying cause.
var (
	// ErrInvalidRunConfig indicates RunConfig failed validation.
	//
	// Pre-conditions: none (sentinel).
	// Post-conditions: returned wrapped with a field-specific message.
	ErrInvalidRunConfig = errors.New("runner: invalid run configuration")

	// ErrNoActiveProfiles indicates no ModelProfile survived filtering.
	//
	// Pre-conditions: none (sentinel).
	// Post-conditions: returned when the active profile set is empty.
	ErrNoActiveProfiles = errors.New("runner: no active model profiles")

	// ErrNoActiveTasks indicates no BenchmarkTask survived filtering.
	//
	// Pre-conditions: none (sentinel).
	// Post-conditions: returned when the active task set is empty.
	ErrNoActiveTasks = errors.New("runner: no active benchmark tasks")

	// ErrCheckpointLoad indicates the existing TrialsOutPath is unreadable.
	//
	// Pre-conditions: none (sentinel).
	// Post-conditions: returned wrapped when checkpoint deserialization fails.
	ErrCheckpointLoad = errors.New("runner: load trials checkpoint failed")

	// ErrCheckpointWrite indicates TrialsOutPath could not be atomically written.
	//
	// Pre-conditions: none (sentinel).
	// Post-conditions: returned wrapped when the rename or fsync step fails.
	ErrCheckpointWrite = errors.New("runner: write trials checkpoint failed")
)

const (
	// defaultRestoreTimeout bounds the profile restore performed after ctx is
	// already cancelled, so shutdown cleanup cannot hang forever.
	defaultRestoreTimeout = 2 * time.Minute

	// seedRepoPlaceholder is the manifest token expanded to RunConfig.SeedRepoDir.
	seedRepoPlaceholder = "${SEED_REPO}"

	// Hypothesis cohort profile IDs expected by report.EvaluateHypotheses.
	cohortQwenFP4      = "qwen38-fp4"
	cohortGlimmerBF16  = "glimmer15-bf16"
	cohortGlimmerNVFP4 = "glimmer15-nvfp4"
)

// trialKey identifies one unit of work for checkpoint deduplication.
//
// Pre-conditions: every field is taken verbatim from a TrialRecord or from the
// normalized run inputs.
// Post-conditions: value type, safe to use as a map key; two keys are equal only
// when profile, task, seed, and regime all match.
type trialKey struct {
	profileID        string
	taskID           string
	seed             int
	contentionRegime string
}

// trialContext bundles the immutable inputs one trial needs.
//
// Pre-conditions: populated by runProfile after profile activation; cfg.Driver is
// non-nil and ctx is not yet cancelled.
// Post-conditions: read by executeSingleTrial only; it owns no resources and
// requires no cleanup.
type trialContext struct {
	cfg          RunConfig
	expManifest  manifest.ExperimentManifest
	experimentID string
	parentRunID  string
	regime       string
	profile      manifest.ModelProfile
	task         manifest.BenchmarkTask
	seed         int
}

// RunConfig carries every input required to execute one evaluation run.
//
// Pre-conditions:
//   - ManifestPath, RepoRoot, WorktreeRoot, and TrialsOutPath are non-empty.
//   - FilterProfileID is either empty or names exactly one declared profile.
//   - ContentionRegime is "" or one of report.ContentionIsolated,
//     report.ContentionCoResident.
//   - OverrideReasoningEffort is "" or a supported reasoning effort level.
//   - OverrideSpecDecodeTokens is >= 0; 0 means "do not override".
//   - MinTimeoutSec is >= 0; 0 means "do not raise task timeouts".
//   - Driver is non-nil.
//   - Controller, MLflow, and Langfuse may be nil, disabling those subsystems.
//   - HardwareProbe and MetricsProbe may be nil, disabling those samples.
//
// Post-conditions:
//   - The struct is a plain value bag; constructing it mutates no state.
//   - Reference fields are shared with Execute and must not be reused
//     concurrently across runs.
type RunConfig struct {
	ManifestPath             string
	RepoRoot                 string
	SeedRepoDir              string
	WorktreeRoot             string
	TrialsOutPath            string
	ReportOutPath            string
	FilterProfileID          string
	CalibrationOnly          bool
	OverrideReasoningEffort  string
	OverrideSpecDecodeTokens int
	MinTimeoutSec            int
	ContentionRegime         string
	SkipProfileSwitch        bool
	MetricsURL               string
	MLflow                   *tracker.MLflowClient
	MLflowBaseURL            string
	Langfuse                 *tracker.LangfuseClient
	LangfuseBaseURL          string
	Driver                   bridge.AgentDriver
	Controller               *vllmctl.ProfileController
	HardwareProbe            func(ctx context.Context, step int64) (vllmctl.HardwareSample, error)
	MetricsProbe             func(ctx context.Context) (vllmctl.SpecDecodeSnapshot, error)
}

// Execute runs every pending trial and returns the full trial record set.
//
// Pre-conditions:
//   - ctx is non-nil and may be cancelled; cancellation aborts in-flight work.
//   - cfg satisfies every RunConfig pre-condition; violations yield
//     ErrInvalidRunConfig wrapped with the offending field.
//   - cfg.ManifestPath parses into an ExperimentManifest referencing existing
//     ModelProfile and BenchmarkTask YAML files.
//   - TrialsOutPath either does not exist or contains a valid checkpoint.
//
// Post-conditions:
//   - Loads the ExperimentManifest, ModelProfiles (applying FilterProfileID,
//     OverrideReasoningEffort, OverrideSpecDecodeTokens), and BenchmarkTasks,
//     keeping only Calibration==true tasks when CalibrationOnly is set,
//     substituting ${SEED_REPO} with SeedRepoDir, and materializing the seed
//     fixture repo via suitegen.BuildSeedRepo when SeedRepoDir is absent.
//     task.TimeoutSec is raised to cfg.MinTimeoutSec whenever
//     cfg.MinTimeoutSec > 0 && task.TimeoutSec < cfg.MinTimeoutSec.
//   - Returns ErrNoActiveProfiles or ErrNoActiveTasks when those filtered
//     sets are empty; returns ErrCheckpointLoad wrapped when the existing
//     checkpoint is unreadable.
//   - Loads existing TrialRecords from TrialsOutPath and skips every
//     (profile_id, task_id, seed, contention_regime) tuple already present,
//     so the result is a superset of the prior checkpoint.
//   - For each active ModelProfile with pending trials: activates it via
//     Controller when !SkipProfileSwitch && Controller != nil, opens an MLflow
//     Parent Run when MLflow != nil, then iterates tasks x seeds to prepare a
//     worktree via sandbox.WorktreeManager, generate W3C trace/span IDs,
//     scrape the pre-trial vllmctl.SpecDecodeSnapshot, run a background 1 Hz
//     HardwareProbe sampler, call Driver.ExecuteTrial, stop the sampler,
//     scrape the post-trial snapshot and reduce it with ComputeMetricsDelta,
//     evaluate the worktree via sandbox.WorktreeManager.Evaluate, log an
//     MLflow Child Run (params, gate/token/spec/hardware metrics, 1 Hz step
//     metrics, DualPlaneLinks tags, proxied output_log artifact) plus Langfuse
//     scores eval.gate.all_passed and spark.spec_decode.acceptance_rate,
//     append the TrialRecord, and atomically checkpoint TrialsOutPath.
//   - Calls Controller.RestoreProduction(ctx, vllmctl.DefaultProductionService)
//     via defer whenever profile switching is enabled, so the host is left on
//     the production profile even on error paths.
//   - Writes report.RenderMarkdownReport to ReportOutPath when non-empty.
//   - A checkpoint write failure is returned wrapped in ErrCheckpointWrite;
//     successfully executed trials are not rolled back.
func Execute(ctx context.Context, cfg RunConfig) (records []report.TrialRecord, retErr error) {
	switch {
	case ctx == nil:
		return nil, fmt.Errorf("%w: ctx must not be nil", ErrInvalidRunConfig)
	case strings.TrimSpace(cfg.ManifestPath) == "":
		return nil, fmt.Errorf("%w: ManifestPath must not be blank", ErrInvalidRunConfig)
	case cfg.Driver == nil:
		return nil, fmt.Errorf("%w: Driver must not be nil", ErrInvalidRunConfig)
	case strings.TrimSpace(cfg.WorktreeRoot) == "":
		return nil, fmt.Errorf("%w: WorktreeRoot must not be blank", ErrInvalidRunConfig)
	case cfg.OverrideSpecDecodeTokens < 0:
		return nil, fmt.Errorf("%w: OverrideSpecDecodeTokens must be >= 0", ErrInvalidRunConfig)
	case cfg.MinTimeoutSec < 0:
		return nil, fmt.Errorf("%w: MinTimeoutSec must be >= 0", ErrInvalidRunConfig)
	}
	regime := strings.TrimSpace(cfg.ContentionRegime)
	if regime == "" {
		regime = report.ContentionIsolated
	}
	if regime != report.ContentionIsolated && regime != report.ContentionCoResident {
		return nil, fmt.Errorf("%w: ContentionRegime %q unsupported", ErrInvalidRunConfig, cfg.ContentionRegime)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	repoRoot := strings.TrimSpace(cfg.RepoRoot)
	if repoRoot == "" {
		repoRoot = filepath.Dir(cfg.ManifestPath)
	}

	expManifest, err := manifest.LoadExperimentManifest(cfg.ManifestPath)
	if err != nil {
		return nil, fmt.Errorf("runner: load experiment manifest: %w", err)
	}
	profiles, err := loadActiveProfiles(repoRoot, expManifest.ProfilePaths, cfg)
	if err != nil {
		return nil, err
	}
	tasks, needsSeed, err := loadActiveTasks(repoRoot, expManifest.TaskPaths, cfg)
	if err != nil {
		return nil, err
	}
	records, completed, err := loadCheckpoint(cfg.TrialsOutPath)
	if err != nil {
		return nil, err
	}

	if needsSeed && hasPendingTrials(profiles, tasks, expManifest.Seeds, regime, completed) {
		if _, statErr := os.Stat(filepath.Join(cfg.SeedRepoDir, ".git")); errors.Is(statErr, os.ErrNotExist) {
			if _, err := suitegen.BuildSeedRepo(ctx, cfg.SeedRepoDir); err != nil {
				return records, err
			}
		}
	}

	if !cfg.SkipProfileSwitch && cfg.Controller != nil {
		defer func() {
			restoreCtx := ctx
			if restoreCtx.Err() != nil {
				var cancel context.CancelFunc
				restoreCtx, cancel = context.WithTimeout(context.WithoutCancel(ctx), defaultRestoreTimeout)
				defer cancel()
			}
			if rErr := cfg.Controller.RestoreProduction(restoreCtx, vllmctl.DefaultProductionService); rErr != nil && retErr == nil {
				retErr = fmt.Errorf("runner: restore production: %w", rErr)
			}
		}()
	}

	var experimentID string
	if cfg.MLflow != nil {
		experimentID, err = cfg.MLflow.EnsureExperiment(ctx, expManifest.MLflowExperiment)
		if err != nil {
			return records, fmt.Errorf("runner: ensure experiment: %w", err)
		}
	}

	for _, profile := range profiles {
		if !profileHasPending(profile.ID, tasks, expManifest.Seeds, regime, completed) {
			continue
		}
		if err := runProfile(ctx, cfg, expManifest, experimentID, regime, profile, tasks, &records, completed); err != nil {
			return records, err
		}
	}

	if strings.TrimSpace(cfg.ReportOutPath) != "" {
		if err := writeMarkdownReport(cfg.ReportOutPath, expManifest.Name, records); err != nil {
			return records, err
		}
	}
	return records, nil
}

// loadActiveProfiles loads every profile document named by paths and applies the
// cfg filters and overrides.
//
// Pre-conditions: repoRoot is the manifest root; every paths entry resolves to a
// readable ModelProfile document; cfg overrides are already validated.
//
// Post-conditions: returns the profiles surviving FilterProfileID, in paths
// order, with OverrideReasoningEffort and OverrideSpecDecodeTokens applied;
// returns ErrNoActiveProfiles wrapped when nothing survives, or the loader error.
func loadActiveProfiles(repoRoot string, paths []string, cfg RunConfig) ([]manifest.ModelProfile, error) {
	profiles := make([]manifest.ModelProfile, 0, len(paths))
	for _, p := range paths {
		prof, err := manifest.LoadModelProfile(resolvePath(repoRoot, p))
		if err != nil {
			return nil, fmt.Errorf("runner: load model profile: %w", err)
		}
		if filter := strings.TrimSpace(cfg.FilterProfileID); filter != "" && prof.ID != filter {
			continue
		}
		if eff := strings.TrimSpace(cfg.OverrideReasoningEffort); eff != "" {
			prof.ReasoningEffort = eff
		}
		if cfg.OverrideSpecDecodeTokens > 0 {
			prof.SpecDecodeTokens = cfg.OverrideSpecDecodeTokens
		}
		profiles = append(profiles, prof)
	}
	if len(profiles) == 0 {
		return nil, fmt.Errorf("%w: filter=%q", ErrNoActiveProfiles, cfg.FilterProfileID)
	}
	return profiles, nil
}

// loadActiveTasks loads every task document named by paths and applies the
// calibration filter and seed/path substitutions.
//
// Pre-conditions: repoRoot is the manifest root; every paths entry resolves to a
// readable BenchmarkTask document; cfg overrides are already validated.
//
// Post-conditions: returns the tasks in paths order with RepoPath and
// SpecMarkdown absolutized and ${SEED_REPO} expanded, and with task.TimeoutSec
// raised to cfg.MinTimeoutSec whenever cfg.MinTimeoutSec > 0 &&
// task.TimeoutSec < cfg.MinTimeoutSec, plus needsSeed reporting
// whether any task depended on SeedRepoDir; returns ErrNoActiveTasks wrapped when
// nothing survives, ErrInvalidRunConfig when a seeded task lacks SeedRepoDir, or
// the loader error.
func loadActiveTasks(repoRoot string, paths []string, cfg RunConfig) ([]manifest.BenchmarkTask, bool, error) {
	var needsSeed bool
	tasks := make([]manifest.BenchmarkTask, 0, len(paths))
	for _, p := range paths {
		task, err := manifest.LoadBenchmarkTask(resolvePath(repoRoot, p))
		if err != nil {
			return nil, false, fmt.Errorf("runner: load benchmark task: %w", err)
		}
		if cfg.CalibrationOnly && !task.Calibration {
			continue
		}
		if strings.Contains(task.RepoPath, seedRepoPlaceholder) {
			if strings.TrimSpace(cfg.SeedRepoDir) == "" {
				return nil, false, fmt.Errorf("%w: SeedRepoDir must not be blank for task %q", ErrInvalidRunConfig, task.ID)
			}
			task.RepoPath = strings.ReplaceAll(task.RepoPath, seedRepoPlaceholder, cfg.SeedRepoDir)
			needsSeed = true
		} else if !filepath.IsAbs(task.RepoPath) {
			task.RepoPath = filepath.Join(repoRoot, task.RepoPath)
		}
		if !filepath.IsAbs(task.SpecMarkdown) && !strings.ContainsAny(task.SpecMarkdown, "\r\n") {
			if cand := filepath.Join(repoRoot, task.SpecMarkdown); fileExists(cand) {
				task.SpecMarkdown = cand
			}
		}
		if cfg.MinTimeoutSec > 0 && task.TimeoutSec < cfg.MinTimeoutSec {
			task.TimeoutSec = cfg.MinTimeoutSec
		}
		tasks = append(tasks, task)
	}
	if len(tasks) == 0 {
		return nil, false, fmt.Errorf("%w: calibration_only=%t", ErrNoActiveTasks, cfg.CalibrationOnly)
	}
	return tasks, needsSeed, nil
}

// loadCheckpoint reads the trial checkpoint at path and indexes its records.
//
// Pre-conditions: path is a checkpoint path or the empty string; when non-empty
// the file either does not exist or holds a JSON array of TrialRecord.
//
// Post-conditions: returns the persisted records and a set keyed by
// (profile_id, task_id, seed, contention_regime); a blank path or missing file
// yields empty values, any other failure yields ErrCheckpointLoad wrapped.
func loadCheckpoint(path string) ([]report.TrialRecord, map[trialKey]struct{}, error) {
	records := []report.TrialRecord{}
	completed := make(map[trialKey]struct{})
	if strings.TrimSpace(path) == "" {
		return records, completed, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return records, completed, nil
		}
		return nil, nil, fmt.Errorf("%w: %v", ErrCheckpointLoad, err)
	}
	if len(bytes.TrimSpace(raw)) > 0 {
		if err := json.Unmarshal(raw, &records); err != nil {
			return nil, nil, fmt.Errorf("%w: decode %s: %v", ErrCheckpointLoad, path, err)
		}
	}
	for _, r := range records {
		completed[trialKey{profileID: r.ProfileID, taskID: r.TaskID, seed: r.Seed, contentionRegime: r.ContentionRegime}] = struct{}{}
	}
	return records, completed, nil
}

// hasPendingTrials reports whether any profile/task/seed tuple is missing from
// the completed set.
//
// Pre-conditions: profiles and tasks may be empty; seeds may be empty; completed
// may be empty but never nil.
//
// Post-conditions: returns true on the first uncovered tuple and false when the
// checkpoint already covers the full Cartesian product for regime.
func hasPendingTrials(profiles []manifest.ModelProfile, tasks []manifest.BenchmarkTask, seeds []int, regime string, completed map[trialKey]struct{}) bool {
	for _, profile := range profiles {
		if profileHasPending(profile.ID, tasks, seeds, regime, completed) {
			return true
		}
	}
	return false
}

// profileHasPending reports whether one profile still owes trials.
//
// Pre-conditions: same as hasPendingTrials; profileID names one loaded profile.
//
// Post-conditions: returns true when at least one (task, seed) pair for regime is
// absent from completed.
func profileHasPending(profileID string, tasks []manifest.BenchmarkTask, seeds []int, regime string, completed map[trialKey]struct{}) bool {
	for _, task := range tasks {
		for _, seed := range seeds {
			if _, ok := completed[trialKey{profileID: profileID, taskID: task.ID, seed: seed, contentionRegime: regime}]; !ok {
				return true
			}
		}
	}
	return false
}

// runProfile executes every pending trial for one profile, checkpointing each.
//
// Pre-conditions: ctx is non-nil; profile has at least one pending trial;
// records and completed are the shared run state owned by Execute; MLflow and
// Controller follow the RunConfig nil rules.
//
// Post-conditions: activates the profile and opens an MLflow parent run when
// those subsystems are enabled, appending each executed record to *records and
// marking it completed before an atomic checkpoint flush; returns ctx.Err() on
// cancellation, the first trial or checkpoint error otherwise, and mutates no
// other state.
func runProfile(ctx context.Context, cfg RunConfig, expManifest manifest.ExperimentManifest, experimentID, regime string,
	profile manifest.ModelProfile, tasks []manifest.BenchmarkTask, records *[]report.TrialRecord,
	completed map[trialKey]struct{}) (retErr error) {
	if !cfg.SkipProfileSwitch && cfg.Controller != nil {
		if err := cfg.Controller.ActivateProfile(ctx, profile); err != nil {
			return fmt.Errorf("runner: activate profile %q: %w", profile.ID, err)
		}
	}

	var parentRunID string
	if cfg.MLflow != nil {
		info, err := cfg.MLflow.CreateRun(ctx, experimentID,
			fmt.Sprintf("%s-%s-%s", expManifest.ID, profile.ID, regime), "", parentTags(expManifest, profile, regime))
		if err != nil {
			return fmt.Errorf("runner: create parent run: %w", err)
		}
		parentRunID = info.RunID
		defer func() {
			status := "FINISHED"
			if retErr != nil {
				status = "FAILED"
			}
			finishCtx := ctx
			if finishCtx.Err() != nil {
				var cancel context.CancelFunc
				finishCtx, cancel = context.WithTimeout(context.WithoutCancel(ctx), defaultRestoreTimeout)
				defer cancel()
			}
			_ = cfg.MLflow.FinishRun(finishCtx, parentRunID, status, time.Now().UnixMilli())
		}()
	}

	for _, task := range tasks {
		for _, seed := range expManifest.Seeds {
			if err := ctx.Err(); err != nil {
				return err
			}
			k := trialKey{profileID: profile.ID, taskID: task.ID, seed: seed, contentionRegime: regime}
			if _, ok := completed[k]; ok {
				continue
			}
			rec, err := executeSingleTrial(ctx, trialContext{
				cfg: cfg, expManifest: expManifest, experimentID: experimentID, parentRunID: parentRunID,
				regime: regime, profile: profile, task: task, seed: seed,
			})
			if err != nil {
				return err
			}
			*records = append(*records, rec)
			completed[k] = struct{}{}
			if strings.TrimSpace(cfg.TrialsOutPath) != "" {
				if err := writeCheckpointAtomic(cfg.TrialsOutPath, *records); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// parentTags builds the MLflow tag set for a profile-level parent run.
//
// Pre-conditions: expManifest and profile are the values being run; regime is a
// normalized contention token.
//
// Post-conditions: returns a fresh map with non-blank experiment, profile, model
// and regime tags, safe for the tracker to retain.
func parentTags(expManifest manifest.ExperimentManifest, profile manifest.ModelProfile, regime string) map[string]string {
	return map[string]string{
		"experiment_id": expManifest.ID,
		"experiment":    expManifest.Name,
		"profile_id":    profile.ID,
		"model_id":      profile.ModelID,
		"regime":        regime,
	}
}

// writeFileAtomic writes data to path via a same-directory temp file and rename.
//
// Pre-conditions: path is a non-blank file path; parent directories are
// creatable; data is the full desired content.
//
// Post-conditions: on success path holds data byte-for-byte; on any failure the
// temp file is removed and path keeps its previous content.
func writeFileAtomic(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("runner: mkdir %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, ".runner-*.tmp")
	if err != nil {
		return fmt.Errorf("runner: create temp in %s: %w", dir, err)
	}
	tmpPath := tmp.Name()
	defer func() {
		if _, statErr := os.Stat(tmpPath); statErr == nil {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("runner: write %s: %w", tmpPath, err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("runner: sync %s: %w", tmpPath, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("runner: close %s: %w", tmpPath, err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("runner: rename %s -> %s: %w", tmpPath, path, err)
	}
	return nil
}

// writeCheckpointAtomic serializes records to path as indented JSON.
//
// Pre-conditions: path is non-blank; records is the full record set to persist.
//
// Post-conditions: on success path holds a trailing-newline JSON array of
// records; failures return ErrCheckpointWrite wrapped and leave the prior
// checkpoint intact.
func writeCheckpointAtomic(path string, records []report.TrialRecord) error {
	raw, err := json.MarshalIndent(records, "", "  ")
	if err != nil {
		return fmt.Errorf("%w: encode: %v", ErrCheckpointWrite, err)
	}
	if err := writeFileAtomic(path, append(raw, '\n')); err != nil {
		return fmt.Errorf("%w: %v", ErrCheckpointWrite, err)
	}
	return nil
}

// writeMarkdownReport renders and atomically writes the experiment report.
//
// Pre-conditions: path is non-blank; experimentName may be blank; records may be
// empty and is never mutated.
//
// Post-conditions: path holds RenderMarkdownReport output for one aggregate per
// distinct ProfileID, sorted, with H1-H4 verdicts included only when all four
// standard cohorts are non-empty; ErrInsufficientPairedTasks is tolerated while
// other hypothesis failures are returned.
func writeMarkdownReport(path, experimentName string, records []report.TrialRecord) error {
	byProfile := make(map[string][]report.TrialRecord)
	for _, r := range records {
		byProfile[r.ProfileID] = append(byProfile[r.ProfileID], r)
	}
	ids := make([]string, 0, len(byProfile))
	for id := range byProfile {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	aggregates := make([]report.ProfileAggregate, 0, len(ids))
	for _, id := range ids {
		agg, err := report.AggregateProfile(byProfile[id])
		if err != nil {
			continue
		}
		aggregates = append(aggregates, agg)
	}

	var verdicts []report.HypothesisVerdict
	cohorts := [][]report.TrialRecord{
		cohort(byProfile, cohortQwenFP4, false),
		cohort(byProfile, cohortGlimmerBF16, false),
		cohort(byProfile, cohortGlimmerNVFP4, false),
		cohort(byProfile, cohortGlimmerNVFP4, true),
	}
	complete := true
	for _, c := range cohorts {
		if len(c) == 0 {
			complete = false
			break
		}
	}
	if complete {
		v, err := report.EvaluateHypotheses(cohorts[0], cohorts[1], cohorts[2], cohorts[3])
		if err != nil && !errors.Is(err, report.ErrInsufficientPairedTasks) {
			return fmt.Errorf("runner: evaluate hypotheses: %w", err)
		}
		verdicts = v
	}

	if err := writeFileAtomic(path, []byte(report.RenderMarkdownReport(experimentName, aggregates, verdicts))); err != nil {
		return fmt.Errorf("runner: write report: %w", err)
	}
	return nil
}

// cohort selects the records of one profile, optionally restricted to the
// co-resident contention regime.
//
// Pre-conditions: byProfile groups records by non-blank ProfileID; profileID
// names the desired group.
//
// Post-conditions: returns the subset whose ContentionRegime matches coResident,
// and nil for a missing group; the input map is not mutated.
func cohort(byProfile map[string][]report.TrialRecord, profileID string, coResident bool) []report.TrialRecord {
	var out []report.TrialRecord
	for _, r := range byProfile[profileID] {
		if (r.ContentionRegime == report.ContentionCoResident) == coResident {
			out = append(out, r)
		}
	}
	return out
}

// resolvePath joins p onto repoRoot unless p is already absolute.
//
// Pre-conditions: repoRoot is a directory path; p is a manifest-declared path.
//
// Post-conditions: returns a cleaned filesystem path without performing any
// filesystem access.
func resolvePath(repoRoot, p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(repoRoot, p)
}

// fileExists reports whether path names a regular file.
//
// Pre-conditions: path is a non-blank filesystem path.
//
// Post-conditions: returns true only when stat succeeds and the target is not a
// directory; stat errors collapse to false.
func fileExists(path string) bool {
	fi, err := os.Stat(path)
	return err == nil && !fi.IsDir()
}

// executeSingleTrial prepares, runs, scores, and logs one trial.
//
// Pre-conditions: tc is fully populated by runProfile with a non-nil Driver and a
// ctx that is not yet cancelled.
//
// Post-conditions: a fully populated report.TrialRecord is returned on success; the
// prepared worktree is removed and the hardware sampler goroutine is stopped before
// returning on every path. Errors are wrapped with a "runner: " prefix and the trial
// id, and no partially populated record is returned alongside an error.
func executeSingleTrial(ctx context.Context, tc trialContext) (report.TrialRecord, error) {
	trialID := sanitizeTrialID(fmt.Sprintf("%s-%s-s%d-%s", tc.profile.ID, tc.task.ID, tc.seed, tc.regime))

	wtMgr := sandbox.WorktreeManager{RootDir: tc.cfg.WorktreeRoot}
	worktreePath, cleanup, err := wtMgr.Prepare(ctx, tc.task.RepoPath, tc.task.BaseCommit, trialID)
	if err != nil {
		return report.TrialRecord{}, fmt.Errorf("runner: prepare worktree for %s: %w", trialID, err)
	}
	defer func() { _ = cleanup() }()

	traceID, spanID, err := bridge.GenerateTraceIDs()
	if err != nil {
		return report.TrialRecord{}, fmt.Errorf("runner: generate trace ids for %s: %w", trialID, err)
	}

	preSnap, err := scrapeSpecMetrics(ctx, tc.cfg)
	if err != nil {
		return report.TrialRecord{}, fmt.Errorf("runner: scrape pre metrics for %s: %w", trialID, err)
	}

	stopSampler := startHardwareSampler(ctx, tc.cfg.HardwareProbe)
	defer stopSampler()

	execRes, execErr := tc.cfg.Driver.ExecuteTrial(ctx, bridge.TrialRequest{
		TrialID:      trialID,
		TraceID:      traceID,
		SpanID:       spanID,
		Seed:         tc.seed,
		WorktreePath: worktreePath,
		Profile:      tc.profile,
		Task:         tc.task,
	})
	hwSamples := stopSampler()
	if execErr != nil {
		return report.TrialRecord{}, fmt.Errorf("runner: execute trial %s: %w", trialID, execErr)
	}

	postSnap, err := scrapeSpecMetrics(ctx, tc.cfg)
	if err != nil {
		return report.TrialRecord{}, fmt.Errorf("runner: scrape post metrics for %s: %w", trialID, err)
	}
	specDelta := vllmctl.ComputeMetricsDelta(preSnap, postSnap)
	hwSummary := vllmctl.SummarizeHardware(hwSamples)

	gate, err := wtMgr.Evaluate(ctx, worktreePath, tc.task)
	if err != nil {
		return report.TrialRecord{}, fmt.Errorf("runner: evaluate worktree for %s: %w", trialID, err)
	}

	var childRunID string
	if tc.cfg.MLflow != nil {
		childRunID, err = logMLflowChildRun(ctx, tc, trialID, traceID, execRes, gate, specDelta, hwSummary, hwSamples)
		if err != nil {
			return report.TrialRecord{}, fmt.Errorf("runner: log child run for %s: %w", trialID, err)
		}
	}

	if tc.cfg.Langfuse != nil {
		if err := tc.cfg.Langfuse.PostScore(ctx, traceID, "eval.gate.all_passed", boolToFloat(gate.AllPassed()), strings.Join(gate.ViolationNotes, "; ")); err != nil {
			return report.TrialRecord{}, fmt.Errorf("runner: post gate score for %s: %w", trialID, err)
		}
		if err := tc.cfg.Langfuse.PostScore(ctx, traceID, "spark.spec_decode.acceptance_rate", specDelta.AcceptanceRate, ""); err != nil {
			return report.TrialRecord{}, fmt.Errorf("runner: post acceptance rate score for %s: %w", trialID, err)
		}
	}

	return report.TrialRecord{
		TrialID:          trialID,
		ProfileID:        tc.profile.ID,
		ModelID:          tc.profile.ModelID,
		TaskID:           tc.task.ID,
		Tier:             tc.task.Tier,
		Seed:             tc.seed,
		ContentionRegime: tc.regime,
		TraceID:          traceID,
		MLflowRunID:      childRunID,
		Execution:        execRes,
		Gate:             gate,
		SpecDelta:        specDelta,
		Hardware:         hwSummary,
	}, nil
}

// sanitizeTrialID maps raw composite identifiers onto a filesystem-safe token.
//
// Pre-conditions: raw is non-empty.
//
// Post-conditions: the result contains only [a-zA-Z0-9._-] and never a ".."
// sequence, so it is safe to use as a single worktree path segment.
func sanitizeTrialID(raw string) string {
	var b strings.Builder
	b.Grow(len(raw))
	for _, r := range raw {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '-':
			b.WriteRune(r)
		case r == '.':
			b.WriteRune(r)
		default:
			b.WriteRune('-')
		}
	}
	return strings.ReplaceAll(b.String(), "..", "_")
}

// boolToFloat encodes a boolean as a numeric score for observability backends.
//
// Pre-conditions: none.
//
// Post-conditions: returns 1.0 for true and 0.0 for false.
func boolToFloat(v bool) float64 {
	if v {
		return 1.0
	}
	return 0.0
}

// scrapeSpecMetrics reads one vLLM spec-decode Prometheus snapshot.
//
// Pre-conditions: cfg is valid; cfg.MetricsProbe and cfg.MetricsURL are mutually
// exclusive in practice, with MetricsProbe taking precedence.
//
// Post-conditions: the probe result, a snapshot parsed from the configured metrics
// URL (10s timeout, 4 MiB body cap, 2xx required), or the zero snapshot is returned;
// a non-nil error means no usable snapshot was produced.
func scrapeSpecMetrics(ctx context.Context, cfg RunConfig) (vllmctl.SpecDecodeSnapshot, error) {
	if cfg.MetricsProbe != nil {
		return cfg.MetricsProbe(ctx)
	}
	if strings.TrimSpace(cfg.MetricsURL) == "" {
		return vllmctl.SpecDecodeSnapshot{}, nil
	}

	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, cfg.MetricsURL, nil)
	if err != nil {
		return vllmctl.SpecDecodeSnapshot{}, fmt.Errorf("runner: build metrics request: %w", err)
	}

	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return vllmctl.SpecDecodeSnapshot{}, fmt.Errorf("runner: scrape metrics: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return vllmctl.SpecDecodeSnapshot{}, fmt.Errorf("runner: scrape metrics: unexpected status %d", resp.StatusCode)
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return vllmctl.SpecDecodeSnapshot{}, fmt.Errorf("runner: read metrics body: %w", err)
	}
	return vllmctl.ParsePrometheusMetrics(string(data))
}

// startHardwareSampler polls probe at 1 Hz until execution finishes.
//
// Pre-conditions: probe is either nil or a goroutine-safe sampler; ctx outlives the
// returned stop function's use.
//
// Post-conditions: step 0 is collected synchronously, later steps in a background
// goroutine, and the returned stop function is idempotent, cancels the goroutine,
// waits for it, and returns the collected samples without a data race.
func startHardwareSampler(ctx context.Context, probe func(context.Context, int64) (vllmctl.HardwareSample, error)) func() []vllmctl.HardwareSample {
	if probe == nil {
		return func() []vllmctl.HardwareSample { return nil }
	}

	sampleCtx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})

	var samples []vllmctl.HardwareSample
	if s, err := probe(sampleCtx, 0); err == nil {
		samples = append(samples, s)
	}

	go func() {
		defer close(done)
		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()
		var step int64 = 1
		for {
			select {
			case <-sampleCtx.Done():
				return
			case <-ticker.C:
				if s, err := probe(sampleCtx, step); err == nil {
					samples = append(samples, s)
				}
				step++
			}
		}
	}()

	var once sync.Once
	return func() []vllmctl.HardwareSample {
		once.Do(func() {
			cancel()
			<-done
		})
		return samples
	}
}

// logMLflowChildRun writes one trial's telemetry as a child MLflow run.
//
// Pre-conditions: tc.cfg.MLflow is non-nil; execRes, gate, specDelta, hwSummary and
// hwSamples all belong to the same trial identified by trialID and traceID.
//
// Post-conditions: the child run is created under tc.parentRunID, carries dual-plane
// tags, params, batched metrics (500 per call), and the proxied output log when the
// artifact store is mlflow-artifacts; the run is finished FINISHED on success or
// FAILED on any error, and the child run id is returned.
func logMLflowChildRun(
	ctx context.Context,
	tc trialContext,
	trialID, traceID string,
	execRes bridge.TrialExecution,
	gate sandbox.GateBreakdown,
	specDelta vllmctl.SpecDecodeDelta,
	hwSummary vllmctl.HardwareSummary,
	hwSamples []vllmctl.HardwareSample,
) (string, error) {
	childRun, err := tc.cfg.MLflow.CreateRun(ctx, tc.experimentID, trialID, tc.parentRunID, map[string]string{
		"profile_id":        tc.profile.ID,
		"task_id":           tc.task.ID,
		"contention_regime": tc.regime,
	})
	if err != nil {
		return "", fmt.Errorf("runner: create child run: %w", err)
	}

	finish := func(status string) {
		_ = tc.cfg.MLflow.FinishRun(ctx, childRun.RunID, status, 0)
	}

	if err := appendChildRunData(ctx, tc, childRun, trialID, traceID, execRes, gate, specDelta, hwSummary, hwSamples); err != nil {
		finish("FAILED")
		return childRun.RunID, err
	}

	if strings.HasPrefix(childRun.ArtifactURI, "mlflow-artifacts:/") {
		if err := tc.cfg.MLflow.UploadProxiedArtifact(ctx, childRun.ArtifactURI, "output_log.txt", []byte(gate.OutputLog)); err != nil {
			finish("FAILED")
			return childRun.RunID, fmt.Errorf("runner: upload output log: %w", err)
		}
	}

	finish("FINISHED")
	return childRun.RunID, nil
}

// maxMetricsPerBatch bounds the metric count sent in a single MLflow log-batch
// request, keeping payloads well under typical gateway limits.
//
// Pre-conditions: None; the constant is immutable.
//
// Post-conditions: Equals 500 and is the chunk size used by appendChildRunData.
const maxMetricsPerBatch = 500

// appendChildRunData logs params, dual-plane tags, and every scalar metric for
// one trial onto an existing MLflow child run.
//
// Pre-conditions: tc.cfg.MLflow is non-nil; childRun identifies a run already
// created under tc.parentRunID; trialID and traceID name the same trial;
// execRes, gate, specDelta, hwSummary and hwSamples all belong to that trial.
//
// Post-conditions: on success a single log-batch carries trial params plus the
// Langfuse/MLflow cross-reference tags, and follow-up log-batch calls carry all
// gate, exec, spec, hardware-summary, and per-sample hw.step metrics in chunks
// of maxMetricsPerBatch metrics each; no chunk other than the first carries
// params or tags. Returns a wrapped "runner: " error on the first transport or
// validation failure and mutates nothing else.
func appendChildRunData(
	ctx context.Context,
	tc trialContext,
	childRun tracker.MLflowRunInfo,
	trialID, traceID string,
	execRes bridge.TrialExecution,
	gate sandbox.GateBreakdown,
	specDelta vllmctl.SpecDecodeDelta,
	hwSummary vllmctl.HardwareSummary,
	hwSamples []vllmctl.HardwareSample,
) error {
	dualTags := tracker.DualPlaneLinks(tc.cfg.LangfuseBaseURL, traceID, tc.cfg.MLflowBaseURL, tc.experimentID, childRun.RunID)

	params := map[string]string{
		"trial_id":           trialID,
		"profile_id":         tc.profile.ID,
		"model_id":           tc.profile.ModelID,
		"task_id":            tc.task.ID,
		"tier":               string(tc.task.Tier),
		"language":           tc.task.Language,
		"seed":               strconv.Itoa(tc.seed),
		"contention_regime":  tc.regime,
		"reasoning_effort":   tc.profile.ReasoningEffort,
		"spec_decode_method": tc.profile.SpecDecodeMethod,
		"spec_decode_tokens": strconv.Itoa(tc.profile.SpecDecodeTokens),
		"status":             execRes.Status,
		"failure_code":       execRes.FailureCode,
	}

	nowMs := time.Now().UnixMilli()

	metrics := make([]tracker.MLflowMetric, 0, 32+4*len(hwSamples))
	add := func(key string, value float64) {
		metrics = append(metrics, tracker.MLflowMetric{Key: key, Value: value, TimestampMs: nowMs})
	}
	addAt := func(tsMs, step int64, key string, value float64) {
		metrics = append(metrics, tracker.MLflowMetric{Key: key, Value: value, TimestampMs: tsMs, Step: step})
	}

	add("gate.all_passed", boolToFloat(gate.AllPassed()))
	add("gate.verification_passed", boolToFloat(gate.VerificationPassed))
	add("gate.zero_emojis", boolToFloat(gate.ZeroEmojis))
	add("gate.dbc_compliant", boolToFloat(gate.DbCCompliant))
	add("gate.absolute_imports_clean", boolToFloat(gate.AbsoluteImportsClean))
	add("gate.target_scope_clean", boolToFloat(gate.TargetScopeClean))
	add("gate.exit_code", float64(gate.ExitCode))
	add("gate.duration_sec", gate.DurationSec)

	add("exec.wall_clock_sec", execRes.WallClockSec)
	add("exec.input_tokens", float64(execRes.InputTokens))
	add("exec.reasoning_tokens", float64(execRes.ReasoningTokens))
	add("exec.output_code_tokens", float64(execRes.OutputCodeTokens))
	add("exec.total_output_tokens", float64(execRes.TotalOutputTokens))
	add("exec.reasoning_overhead_ratio", execRes.ReasoningOverheadRatio)
	add("exec.turns", float64(execRes.Turns))

	add("spec.draft_steps", specDelta.DraftSteps)
	add("spec.draft_tokens", specDelta.DraftTokens)
	add("spec.accepted_tokens", specDelta.AcceptedTokens)
	add("spec.acceptance_rate", specDelta.AcceptanceRate)
	add("spec.mean_tokens_per_step", specDelta.MeanTokensPerStep)
	add("spec.early_pos_share_0_to_7", specDelta.EarlyPosShare0To7)
	add("spec.mean_ttft_ms", specDelta.MeanTTFTMs)
	add("spec.mean_tpot_ms", specDelta.MeanTPOTMs)

	add("hw.samples", float64(hwSummary.Samples))
	add("hw.peak_mem_used_gib", hwSummary.PeakMemUsedGiB)
	add("hw.min_mem_available_gib", hwSummary.MinMemAvailableGiB)
	add("hw.max_swap_delta_mib", hwSummary.MaxSwapDeltaMiB)
	add("hw.peak_engine_core_gpu_mib", hwSummary.PeakEngineCoreGPUMiB)
	add("hw.oom_detected", boolToFloat(hwSummary.OOMDetected))

	for _, s := range hwSamples {
		ts := s.TimestampUnixMs
		if ts <= 0 {
			ts = nowMs
		}
		addAt(ts, s.Step, "hw.step.mem_used_gib", s.MemUsedGiB)
		addAt(ts, s.Step, "hw.step.mem_available_gib", s.MemAvailableGiB)
		addAt(ts, s.Step, "hw.step.swap_used_mib", s.SwapUsedMiB)
		addAt(ts, s.Step, "hw.step.engine_core_gpu_mib", s.EngineCoreGPUMiB)
	}

	for start := 0; ; start += maxMetricsPerBatch {
		end := start + maxMetricsPerBatch
		if end > len(metrics) {
			end = len(metrics)
		}
		chunkParams, chunkTags := params, dualTags
		if start > 0 {
			chunkParams, chunkTags = nil, nil
		}
		if err := tc.cfg.MLflow.LogBatch(ctx, childRun.RunID, chunkParams, metrics[start:end], chunkTags); err != nil {
			return fmt.Errorf("runner: log child run batch for %s: %w", trialID, err)
		}
		if end == len(metrics) {
			break
		}
	}

	return nil
}
