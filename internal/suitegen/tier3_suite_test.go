package suitegen_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

const (
	tier3TaskDir, tier3SpecDir                   = "suites/v1/tasks", "suites/v1/specs"
	tier3CalibrationFile, tier3FullMatrixFile    = "suites/v1/calibration.yaml", "suites/v1/full-matrix.yaml"
	tier3TaskCount, tier3FullTaskCount           = 10, 30
	tier3TargetCount, tier3TimeoutSec            = 1, 720
	tier3SeedRepoPath, tier3BaseCommit           = "${SEED_REPO}", "HEAD"
	tier3CalibrationTotal, tier3MlflowExperiment = 6, "spark-coding-eval-v1"
)

// tier3VerifyTimeout bounds every verification command run by these tests.
const tier3VerifyTimeout = 60 * time.Second

// tier3Want is the authoritative expectation for one tier-3 debug task.
// Pre-conditions: only instances produced by tier3Expected are asserted against.
// Post-conditions: every field is populated and describes one task identity, its
// language and calibration flag, its single buggy target file and the read-only
// regression test that pins the correct behaviour.
type tier3Want struct {
	id          string
	language    string
	calibration bool
	target      string
	readOnlyFix string
}

// tier3Expected returns the authoritative tier-3 debug expectations, T21..T30.
// Pre-conditions: none.
// Post-conditions: exactly ten entries in ascending id order, two calibration
// tasks (T21 and T26), five Go and five Python targets, no target a test file.
func tier3Expected() []tier3Want {
	return []tier3Want{
		{id: "T21", language: "go", calibration: true, target: "internal/b21/cache.go", readOnlyFix: "internal/b21/cache_test.go"},
		{id: "T22", language: "go", calibration: false, target: "internal/b22/snapshot.go", readOnlyFix: "internal/b22/snapshot_test.go"},
		{id: "T23", language: "go", calibration: false, target: "internal/b23/patch.go", readOnlyFix: "internal/b23/patch_test.go"},
		{id: "T24", language: "go", calibration: false, target: "internal/b24/runner.go", readOnlyFix: "internal/b24/runner_test.go"},
		{id: "T25", language: "go", calibration: false, target: "internal/b25/ratelimit.go", readOnlyFix: "internal/b25/ratelimit_test.go"},
		{id: "T26", language: "python", calibration: true, target: "src/benchpy/b26/prompt.py", readOnlyFix: "tests/test_b26.py"},
		{id: "T27", language: "python", calibration: false, target: "src/benchpy/b27/normalizer.py", readOnlyFix: "tests/test_b27.py"},
		{id: "T28", language: "python", calibration: false, target: "src/benchpy/b28/stage.py", readOnlyFix: "tests/test_b28.py"},
		{id: "T29", language: "python", calibration: false, target: "src/benchpy/b29/timing.py", readOnlyFix: "tests/test_b29.py"},
		{id: "T30", language: "python", calibration: false, target: "src/benchpy/b30/watchdog.py", readOnlyFix: "tests/test_b30.py"},
	}
}

// tier3FullMatrixTaskPaths returns the ordered suites/v1/tasks paths T01..T30.
// Pre-conditions: none.
// Post-conditions: exactly 30 slash-separated paths in ascending id order, each
// shaped suites/v1/tasks/T<nn>.yaml with a two-digit zero-padded id.
func tier3FullMatrixTaskPaths() []string {
	paths := make([]string, 0, tier3FullTaskCount)
	for i := 1; i <= tier3FullTaskCount; i++ {
		paths = append(paths, fmt.Sprintf("%s/T%02d.yaml", tier3TaskDir, i))
	}
	return paths
}

// tier3Load loads the manifest for task id from suites/v1/tasks beneath root.
// Pre-conditions: root contains suites/v1/tasks/<id>.yaml and id is non-blank.
// Post-conditions: returns a fully populated manifest.BenchmarkTask, never the
// zero value, or fails the test with the loader error.
func tier3Load(t *testing.T, root, id string) manifest.BenchmarkTask {
	t.Helper()
	path := filepath.Join(root, tier3TaskDir, id+".yaml")
	task, err := manifest.LoadBenchmarkTask(path)
	if err != nil {
		t.Fatalf("LoadBenchmarkTask(%q): %v", path, err)
	}
	return task
}

// tier3ReadAsset reads rel beneath root, asserting non-empty valid UTF-8 assets.
// Pre-conditions: root is an existing directory and rel is a slash-separated
// path to an existing file inside it.
// Post-conditions: returns the file body verbatim; the test fails when the asset
// is missing, blank, invalid UTF-8 or contains an emoji rune.
func tier3ReadAsset(t *testing.T, root, rel string) string {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile(%q): %v", path, err)
	}
	content := string(raw)
	if strings.TrimSpace(content) == "" {
		t.Fatalf("asset %q is empty", rel)
	}
	if !utf8.ValidString(content) {
		t.Fatalf("asset %q is not valid UTF-8", rel)
	}
	if bad, found := hasEmojiRune(content); found {
		t.Fatalf("asset %q contains emoji rune %q", rel, bad)
	}
	return content
}

// tier3MustFail runs command via sh -c inside dir and asserts it fails.
// Pre-conditions: dir is a usable working directory, command is a non-empty POSIX
// shell command and parent is a non-nil context.
// Post-conditions: the test fails unless the command exits non-zero, reported as
// a non-nil *exec.ExitError with a non-zero exit code, within 60 seconds.
func tier3MustFail(t *testing.T, parent context.Context, dir, command, what string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(parent, tier3VerifyTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "sh", "-c", command)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("%s: expected command %q to fail in %q, but it succeeded\noutput:\n%s", what, command, dir, out)
	}
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) {
		t.Fatalf("%s: command %q failed with non-ExitError %v\noutput:\n%s", what, command, err, out)
	}
	if exitErr.ExitCode() == 0 {
		t.Fatalf("%s: command %q reported exit code 0 in %q\noutput:\n%s", what, command, dir, out)
	}
}

// TestTier3ManifestsAndSpecs asserts the ten tier-3 manifests and their spec
// markdown match the authoritative expectations.
// Pre-conditions: the repository root (two levels above this package) contains
// suites/v1/tasks and suites/v1/specs for T21..T30.
// Post-conditions: each task loads with the expected identity, tier, language,
// repo path, base commit, timeout, calibration flag, spec path and non-blank
// verification command; each task declares exactly one non-test target file
// equal to the authoritative buggy implementation, both assets are non-empty
// UTF-8 without emojis, and each spec documents pre- and post-conditions.
func TestTier3ManifestsAndSpecs(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	want := tier3Expected()
	if len(want) != tier3TaskCount {
		t.Fatalf("tier3Expected returned %d entries, want %d", len(want), tier3TaskCount)
	}
	calibrations := 0
	for _, exp := range want {
		if exp.calibration {
			calibrations++
		}
	}
	if calibrations != 2 {
		t.Fatalf("authoritative calibration count = %d, want 2 (T21 and T26)", calibrations)
	}

	for _, exp := range want {
		t.Run(exp.id, func(t *testing.T) {
			t.Parallel()
			task := tier3Load(t, root, exp.id)
			if strings.TrimSpace(task.Title) == "" {
				t.Fatalf("title for %s is blank", exp.id)
			}
			if strings.TrimSpace(task.VerificationCommand) == "" {
				t.Fatalf("verification_command for %s is blank", exp.id)
			}
			if task.TimeoutSec != tier3TimeoutSec {
				t.Fatalf("timeout_sec for %s = %d, want %d", exp.id, task.TimeoutSec, tier3TimeoutSec)
			}
			if task.Calibration != exp.calibration {
				t.Fatalf("calibration for %s = %v, want %v", exp.id, task.Calibration, exp.calibration)
			}
			fields := []struct{ field, got, want string }{
				{"id", task.ID, exp.id},
				{"tier", string(task.Tier), string(manifest.TierDebug)},
				{"language", task.Language, exp.language},
				{"repo_path", task.RepoPath, tier3SeedRepoPath},
				{"base_commit", task.BaseCommit, tier3BaseCommit},
				{"spec_markdown", task.SpecMarkdown, tier3SpecDir + "/" + exp.id + ".md"},
			}
			for _, f := range fields {
				if f.got != f.want {
					t.Fatalf("%s for %s = %q, want %q", f.field, exp.id, f.got, f.want)
				}
			}
			if len(task.TargetFiles) != tier3TargetCount {
				t.Fatalf("target_files for %s has %d entries, want %d: %v", exp.id, len(task.TargetFiles), tier3TargetCount, task.TargetFiles)
			}
			if task.TargetFiles[0] != exp.target {
				t.Fatalf("target_files[0] for %s = %q, want %q", exp.id, task.TargetFiles[0], exp.target)
			}
			// Regression tests are read-only: a target may never name a test file.
			if base := filepath.Base(task.TargetFiles[0]); strings.HasSuffix(base, "_test.go") || strings.HasPrefix(base, "test_") {
				t.Fatalf("target_files for %s = %q targets a test file; regression tests are read-only", exp.id, task.TargetFiles[0])
			}
			tier3ReadAsset(t, root, tier3TaskDir+"/"+exp.id+".yaml")
			spec := tier3ReadAsset(t, root, task.SpecMarkdown)
			for _, marker := range []string{"Pre-conditions:", "Post-conditions:"} {
				if !strings.Contains(spec, marker) {
					t.Fatalf("spec for %s missing %q section", exp.id, marker)
				}
			}
		})
	}
}

// TestExperimentManifestsAndCalibrationBalance asserts both experiment manifests
// match their authoritative contents and that calibration sampling stays balanced
// across the three tiers and both languages.
// Pre-conditions: the repository root contains suites/v1/calibration.yaml,
// suites/v1/full-matrix.yaml, every profile under profiles/ they reference and
// all thirty task manifests they reference.
// Post-conditions: both raw manifests are non-empty UTF-8 without emojis; both
// load with the exact id, non-blank name, mlflow experiment, seeds, profile paths
// and ordered task paths; every referenced profile loads with a non-empty id;
// exactly 6 of the 30 tasks are calibration tasks with 2 per tier, one Go and one
// Python each, in the exact order listed by calibration.yaml.
func TestExperimentManifestsAndCalibrationBalance(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	tier3ReadAsset(t, root, tier3CalibrationFile)
	tier3ReadAsset(t, root, tier3FullMatrixFile)
	calibration, err := manifest.LoadExperimentManifest(filepath.Join(root, tier3CalibrationFile))
	if err != nil {
		t.Fatalf("LoadExperimentManifest(%q): %v", tier3CalibrationFile, err)
	}
	full, err := manifest.LoadExperimentManifest(filepath.Join(root, tier3FullMatrixFile))
	if err != nil {
		t.Fatalf("LoadExperimentManifest(%q): %v", tier3FullMatrixFile, err)
	}
	experiments := []struct {
		name         string
		manifest     manifest.ExperimentManifest
		id           string
		seeds        []int
		profilePaths []string
		taskPaths    []string
	}{
		{
			name: tier3CalibrationFile, manifest: calibration, id: "exp-v1-calibration", seeds: []int{101},
			profilePaths: []string{"profiles/glimmer15-nvfp4.yaml"},
			taskPaths: []string{
				"suites/v1/tasks/T01.yaml", "suites/v1/tasks/T07.yaml",
				"suites/v1/tasks/T13.yaml", "suites/v1/tasks/T17.yaml",
				"suites/v1/tasks/T21.yaml", "suites/v1/tasks/T26.yaml",
			},
		},
		{
			name: tier3FullMatrixFile, manifest: full, id: "exp-v1-glimmer15-vs-qwen38", seeds: []int{101, 202, 303},
			profilePaths: []string{"profiles/qwen38-fp4.yaml", "profiles/glimmer15-bf16.yaml", "profiles/glimmer15-nvfp4.yaml"},
			taskPaths:    tier3FullMatrixTaskPaths(),
		},
	}
	seenProfiles := make(map[string]bool)
	for _, exp := range experiments {
		if exp.manifest.ID != exp.id {
			t.Fatalf("id for %s = %q, want %q", exp.name, exp.manifest.ID, exp.id)
		}
		if strings.TrimSpace(exp.manifest.Name) == "" {
			t.Fatalf("name for %s is blank", exp.name)
		}
		if exp.manifest.MLflowExperiment != tier3MlflowExperiment {
			t.Fatalf("mlflow_experiment for %s = %q, want %q", exp.name, exp.manifest.MLflowExperiment, tier3MlflowExperiment)
		}
		if !slices.Equal(exp.manifest.Seeds, exp.seeds) {
			t.Fatalf("seeds for %s = %v, want %v", exp.name, exp.manifest.Seeds, exp.seeds)
		}
		if !slices.Equal(exp.manifest.ProfilePaths, exp.profilePaths) {
			t.Fatalf("profile_paths for %s = %v, want %v", exp.name, exp.manifest.ProfilePaths, exp.profilePaths)
		}
		if !slices.Equal(exp.manifest.TaskPaths, exp.taskPaths) {
			t.Fatalf("task_paths for %s = %v, want %v", exp.name, exp.manifest.TaskPaths, exp.taskPaths)
		}
		for _, rel := range exp.manifest.ProfilePaths {
			if seenProfiles[rel] {
				continue
			}
			seenProfiles[rel] = true
			profile, err := manifest.LoadModelProfile(filepath.Join(root, filepath.FromSlash(rel)))
			if err != nil {
				t.Fatalf("LoadModelProfile(%q): %v", rel, err)
			}
			if strings.TrimSpace(profile.ID) == "" {
				t.Fatalf("profile %s has a blank id", rel)
			}
		}
	}
	if len(full.TaskPaths) != tier3FullTaskCount {
		t.Fatalf("full matrix task_paths has %d entries, want %d", len(full.TaskPaths), tier3FullTaskCount)
	}
	perTier := map[manifest.TaskTier]map[string]int{
		manifest.TierSynthesis: {"go": 0, "python": 0},
		manifest.TierRefactor:  {"go": 0, "python": 0},
		manifest.TierDebug:     {"go": 0, "python": 0},
	}
	calibratedPaths := make([]string, 0, tier3CalibrationTotal)
	for _, rel := range full.TaskPaths {
		task, err := manifest.LoadBenchmarkTask(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("LoadBenchmarkTask(%q): %v", rel, err)
		}
		if !task.Calibration {
			continue
		}
		calibratedPaths = append(calibratedPaths, rel)
		langs, ok := perTier[task.Tier]
		if !ok {
			t.Fatalf("task %s has unknown tier %q", task.ID, string(task.Tier))
		}
		if _, known := langs[task.Language]; !known {
			t.Fatalf("task %s has unknown language %q", task.ID, task.Language)
		}
		langs[task.Language]++
	}
	if len(calibratedPaths) != tier3CalibrationTotal {
		t.Fatalf("calibration tasks = %d (%v), want %d", len(calibratedPaths), calibratedPaths, tier3CalibrationTotal)
	}
	for _, tier := range []manifest.TaskTier{manifest.TierSynthesis, manifest.TierRefactor, manifest.TierDebug} {
		counts := perTier[tier]
		if counts["go"] != 1 || counts["python"] != 1 {
			t.Fatalf("tier %s calibration counts = go %d, python %d; want 1 and 1", string(tier), counts["go"], counts["python"])
		}
	}
	if !slices.Equal(calibratedPaths, calibration.TaskPaths) {
		t.Fatalf("collected calibration task paths = %v, want %v", calibratedPaths, calibration.TaskPaths)
	}
	for _, rel := range calibration.TaskPaths {
		task, err := manifest.LoadBenchmarkTask(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("LoadBenchmarkTask(%q): %v", rel, err)
		}
		if !task.Calibration {
			t.Fatalf("calibration manifest lists %s but its calibration flag is false", rel)
		}
	}
}

// TestTier3RedBaselineOnSeedRepo proves every tier-3 task is red on the seeded
// repository because each buggy implementation still fails its read-only test.
// Pre-conditions: buildSeed can materialise the deterministic seed repo and the
// ten tier-3 manifests are loadable.
// Post-conditions: per task, the single buggy target file and its read-only
// regression test both exist non-empty in the seed repo and the task's
// verification command exits non-zero within 60 seconds.
func TestTier3RedBaselineOnSeedRepo(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root := filepath.Join("..", "..")
	seedDir := filepath.Join(t.TempDir(), "seed")
	_ = buildSeed(t, ctx, seedDir)
	for _, exp := range tier3Expected() {
		t.Run(exp.id, func(t *testing.T) {
			t.Parallel()
			task := tier3Load(t, root, exp.id)
			// Both the buggy target and its read-only regression test must exist.
			for _, rel := range []string{task.TargetFiles[0], exp.readOnlyFix} {
				path := filepath.Join(seedDir, filepath.FromSlash(rel))
				info, err := os.Stat(path)
				if err != nil {
					t.Fatalf("Stat(%q): %v", path, err)
				}
				if info.IsDir() {
					t.Fatalf("%q is a directory, want a regular file", rel)
				}
				if info.Size() == 0 {
					t.Fatalf("%q is empty, want non-empty content", rel)
				}
			}
			tier3MustFail(t, ctx, seedDir, task.VerificationCommand, exp.id+" verification on buggy seed repo")
		})
	}
}
