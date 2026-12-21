package suitegen_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

// tier2Want is the authoritative expectation for one tier-2 refactor task.
//
// Pre-conditions: only instances produced by tier2Expected are asserted
// against; a zero-valued tier2Want is never meaningful.
// Post-conditions: every field is populated and describes one task identity,
// its language and calibration flags, its minimum monolith size and its four
// ordered target files.
type tier2Want struct {
	id          string
	language    string
	calibration bool
	minLines    int
	targets     []string
}

// tier2Expected returns the authoritative expectations for the eight tier-2
// refactor tasks, in T13..T20 order.
//
// Pre-conditions: none.
// Post-conditions: exactly eight entries are returned, ordered by ascending
// task id, exactly two of them are calibration tasks (T13 and T17), and each
// entry carries a unique id plus exactly four slash-separated target files.
func tier2Expected() []tier2Want {
	return []tier2Want{
		{id: "T13", language: "go", calibration: true, minLines: minTier2GoStoreLines,
			targets: []string{"internal/m13/store.go", "internal/m13/types.go", "internal/m13/runs.go", "internal/m13/quota.go"}},
		{id: "T14", language: "go", calibration: false, minLines: minTier2Lines,
			targets: []string{"internal/m14/activities.go", "internal/m14/state.go", "internal/m14/content.go", "internal/m14/publish.go"}},
		{id: "T15", language: "go", calibration: false, minLines: minTier2Lines,
			targets: []string{"internal/m15/telemetry.go", "internal/m15/mlflow.go", "internal/m15/langfuse.go", "internal/m15/links.go"}},
		{id: "T16", language: "go", calibration: false, minLines: minTier2Lines,
			targets: []string{"internal/m16/hardware.go", "internal/m16/meminfo.go", "internal/m16/prometheus.go", "internal/m16/summary.go"}},
		{id: "T17", language: "python", calibration: true, minLines: minTier2Lines,
			targets: []string{"src/benchpy/m17/tts_monolith.py", "src/benchpy/m17/errors.py", "src/benchpy/m17/chunking.py", "src/benchpy/m17/audio.py"}},
		{id: "T18", language: "python", calibration: false, minLines: minTier2Lines,
			targets: []string{"src/benchpy/m18/video_monolith.py", "src/benchpy/m18/errors.py", "src/benchpy/m18/models.py", "src/benchpy/m18/media.py"}},
		{id: "T19", language: "python", calibration: false, minLines: minTier2Lines,
			targets: []string{"src/benchpy/m19/aligner_monolith.py", "src/benchpy/m19/errors.py", "src/benchpy/m19/wer.py", "src/benchpy/m19/segments.py"}},
		{id: "T20", language: "python", calibration: false, minLines: minTier2Lines,
			targets: []string{"src/benchpy/m20/image_monolith.py", "src/benchpy/m20/errors.py", "src/benchpy/m20/prompts.py", "src/benchpy/m20/encoding.py"}},
	}
}

// tier2Load loads the manifest for task id from suites/v1/tasks beneath root.
//
// Pre-conditions: root is an existing repository root containing
// suites/v1/tasks/<id>.yaml; id is non-blank.
// Post-conditions: returns a fully populated manifest.BenchmarkTask, never the
// zero value, or fails the test with the loader error.
func tier2Load(t *testing.T, root, id string) manifest.BenchmarkTask {
	t.Helper()

	path := filepath.Join(root, "suites", "v1", "tasks", id+".yaml")
	task, err := manifest.LoadBenchmarkTask(path)
	if err != nil {
		t.Fatalf("LoadBenchmarkTask(%q): %v", path, err)
	}
	return task
}

// tier2ReadAsset reads rel beneath root and asserts it is a non-empty, valid
// UTF-8, emoji-free asset.
//
// Pre-conditions: root is an existing directory and rel is a slash-separated
// path to an existing file inside it.
// Post-conditions: returns the file body verbatim; the test fails when the
// asset is missing, blank, invalid UTF-8 or contains an emoji rune.
func tier2ReadAsset(t *testing.T, root, rel string) string {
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

// tier2LineCount reports the number of newline-delimited lines in content.
//
// Pre-conditions: content is valid UTF-8 text; a trailing newline is optional.
// Post-conditions: returns 0 for the empty string, otherwise the line count
// ignoring a trailing newline.
func tier2LineCount(content string) int {
	if content == "" {
		return 0
	}
	return strings.Count(strings.TrimRight(content, "\n"), "\n") + 1
}

// tier2AssertMonolithSize asserts the monolith still reaches its minimum size.
//
// Pre-conditions: seedDir is a built seed repo; monolith is a slash-separated
// path inside it; minLines is a positive line floor.
// Post-conditions: returns after asserting the file exists, is non-empty,
// emoji-free and spans at least minLines lines, or fails the test.
func tier2AssertMonolithSize(t *testing.T, seedDir, monolith string, minLines int) {
	t.Helper()

	body := tier2ReadAsset(t, seedDir, monolith)
	if got := tier2LineCount(body); got < minLines {
		t.Fatalf("monolith %s has %d lines, want >= %d", monolith, got, minLines)
	}
}

// tier2MustFail runs command via sh -c inside dir and asserts it fails.
//
// Pre-conditions: dir is an existing directory usable as a working directory;
// command is a non-empty POSIX shell command; parent is a non-nil context.
// Post-conditions: the test fails unless the command exits non-zero, reported
// as a non-nil *exec.ExitError with a non-zero exit code, within 60 seconds.
func tier2MustFail(t *testing.T, parent context.Context, dir, command, what string) {
	t.Helper()

	ctx, cancel := context.WithTimeout(parent, 60*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, "sh", "-c", command)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("%s: expected command %q to fail in %q, but it succeeded\noutput:\n%s", what, command, dir, out)
	}
	exitErr, ok := err.(*exec.ExitError)
	if !ok {
		t.Fatalf("%s: command %q failed with non-ExitError %v\noutput:\n%s", what, command, err, out)
	}
	if exitErr.ExitCode() == 0 {
		t.Fatalf("%s: command %q reported exit code 0 in %q\noutput:\n%s", what, command, dir, out)
	}
}

// tier2WriteFile writes content to rel inside repo, creating parent dirs.
//
// Pre-conditions: repo is an existing directory; rel is a non-empty
// slash-separated relative path; content is the exact desired file body.
// Post-conditions: repo/rel exists with mode 0o644 and holds exactly content.
func tier2WriteFile(t *testing.T, repo, rel, content string) {
	t.Helper()

	path := filepath.Join(repo, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("MkdirAll(%q): %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("WriteFile(%q): %v", path, err)
	}
}

// TestTier2ManifestsAndSpecs asserts the eight tier-2 manifests and their spec
// markdown match the authoritative expectations.
//
// Pre-conditions: the repository root (two levels above this package) contains
// suites/v1/tasks and suites/v1/specs for T13..T20.
// Post-conditions: each task loads with the expected identity, tier, language,
// repo path, base commit, timeout, calibration flag, four non-test target
// files, spec path and verification command; both assets are non-empty UTF-8
// without emojis and each spec documents pre- and post-conditions.
func TestTier2ManifestsAndSpecs(t *testing.T) {
	t.Parallel()

	root := filepath.Join("..", "..")
	want := tier2Expected()
	if len(want) != 8 {
		t.Fatalf("tier2Expected returned %d entries, want 8", len(want))
	}
	calibrations := 0
	for _, exp := range want {
		if exp.calibration {
			calibrations++
		}
	}
	if calibrations != 2 {
		t.Fatalf("authoritative calibration count = %d, want 2 (T13 and T17)", calibrations)
	}

	for _, exp := range want {
		t.Run(exp.id, func(t *testing.T) {
			t.Parallel()

			task := tier2Load(t, root, exp.id)
			if strings.TrimSpace(task.Title) == "" {
				t.Fatalf("title for %s is blank", exp.id)
			}
			if task.TimeoutSec != 900 {
				t.Fatalf("timeout_sec for %s = %d, want 900", exp.id, task.TimeoutSec)
			}
			if task.Calibration != exp.calibration {
				t.Fatalf("calibration for %s = %v, want %v", exp.id, task.Calibration, exp.calibration)
			}
			if strings.TrimSpace(task.VerificationCommand) == "" {
				t.Fatalf("verification_command for %s is blank", exp.id)
			}
			fields := []struct{ field, got, want string }{
				{"id", task.ID, exp.id},
				{"tier", string(task.Tier), string(manifest.TierRefactor)},
				{"language", task.Language, exp.language},
				{"repo_path", task.RepoPath, "${SEED_REPO}"},
				{"base_commit", task.BaseCommit, "HEAD"},
				{"spec_markdown", task.SpecMarkdown, "suites/v1/specs/" + exp.id + ".md"},
			}
			for _, f := range fields {
				if f.got != f.want {
					t.Fatalf("%s for %s = %q, want %q", f.field, exp.id, f.got, f.want)
				}
			}
			if len(task.TargetFiles) != 4 {
				t.Fatalf("target_files for %s has %d entries, want 4: %v", exp.id, len(task.TargetFiles), task.TargetFiles)
			}
			for i, target := range task.TargetFiles {
				if target != exp.targets[i] {
					t.Fatalf("target_files[%d] for %s = %q, want %q", i, exp.id, target, exp.targets[i])
				}
				if base := filepath.Base(target); strings.HasSuffix(base, "_test.go") || strings.HasPrefix(base, "test_") {
					t.Fatalf("target_files[%d] for %s = %q targets a test file; tests are read-only", i, exp.id, target)
				}
			}

			tier2ReadAsset(t, root, "suites/v1/tasks/"+exp.id+".yaml")
			spec := tier2ReadAsset(t, root, task.SpecMarkdown)
			for _, marker := range []string{"Pre-conditions:", "Post-conditions:"} {
				if !strings.Contains(spec, marker) {
					t.Fatalf("spec for %s missing %q section", exp.id, marker)
				}
			}
		})
	}
}

// TestTier2RedBaselineOnSeedRepo proves every tier-2 task is red on the
// unsplit seed repo.
//
// Pre-conditions: buildSeed can materialise the seed repo and the eight
// manifests are loadable.
// Post-conditions: per task, the monolith target reaches its minimum line
// count, the three extracted targets are absent from the seed repo, and the
// verification command exits non-zero.
func TestTier2RedBaselineOnSeedRepo(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	root := filepath.Join("..", "..")
	seedDir := filepath.Join(t.TempDir(), "seed")
	_ = buildSeed(t, ctx, seedDir)

	for _, exp := range tier2Expected() {
		t.Run(exp.id, func(t *testing.T) {
			t.Parallel()

			task := tier2Load(t, root, exp.id)
			tier2AssertMonolithSize(t, seedDir, task.TargetFiles[0], exp.minLines)
			for _, extracted := range task.TargetFiles[1:] {
				path := filepath.Join(seedDir, filepath.FromSlash(extracted))
				if _, err := os.Stat(path); !os.IsNotExist(err) {
					t.Fatalf("extracted file %s unexpectedly exists in seed repo (err=%v)", extracted, err)
				}
			}
			tier2MustFail(t, ctx, seedDir, task.VerificationCommand, exp.id+" verification on unsplit seed repo")
		})
	}
}

// tier2RejectUnslimmed stubs the extracted targets of id and asserts the
// verification command still rejects the never-slimmed monolith.
//
// Pre-conditions: seedDir is a built seed repo; root is the repository root
// holding the manifests; id names a tier-2 task whose first target is the
// monolith; stubBody is the minimal non-empty body for extracted files;
// minLines is that task's monolith line floor.
// Post-conditions: the three extracted targets exist as stubs, the monolith is
// still at least minLines lines, and the verification command exited non-zero.
func tier2RejectUnslimmed(t *testing.T, parent context.Context, root, seedDir, id, stubBody string, minLines int) {
	t.Helper()

	task := tier2Load(t, root, id)
	for _, stub := range task.TargetFiles[1:] {
		tier2WriteFile(t, seedDir, stub, stubBody)
	}
	tier2AssertMonolithSize(t, seedDir, task.TargetFiles[0], minLines)
	tier2MustFail(t, parent, seedDir, task.VerificationCommand,
		id+" verification with unslimmed monolith "+task.TargetFiles[0])
}

// TestTier2VerificationRejectsUnslimmedMonolith proves the verification
// commands also reject a partially split repo whose monolith was never slimmed.
//
// Pre-conditions: buildSeed can materialise the seed repo and the T13 and T17
// manifests are loadable.
// Post-conditions: the three extracted targets of T13 and T17 exist as stubs,
// the untouched monoliths still exceed their minimum line counts, and both
// verification commands exit non-zero.
func TestTier2VerificationRejectsUnslimmedMonolith(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	root := filepath.Join("..", "..")
	seedDir := filepath.Join(t.TempDir(), "seed")
	_ = buildSeed(t, ctx, seedDir)

	t.Run("go_unslimmed", func(t *testing.T) {
		t.Parallel()
		tier2RejectUnslimmed(t, ctx, root, seedDir, "T13", "package m13\n", minTier2GoStoreLines)
	})
	t.Run("python_unslimmed", func(t *testing.T) {
		t.Parallel()
		tier2RejectUnslimmed(t, ctx, root, seedDir, "T17", "\"\"\"stub.\"\"\"\n", minTier2Lines)
	})
}
