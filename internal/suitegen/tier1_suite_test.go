package suitegen_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

const (
	tier1TaskDir          = "suites/v1/tasks"
	tier1SpecDir          = "suites/v1/specs"
	tier1TaskCount        = 12
	tier1TargetCount      = 2
	tier1CalibrationCount = 2
	tier1TimeoutSec       = 720
	tier1SeedRepoPath     = "${SEED_REPO}"
	tier1BaseCommit       = "HEAD"
)

// tier1VerifyTimeout bounds every verification command executed by these tests.
const tier1VerifyTimeout = 60 * time.Second

// tier1Want is the frozen expectation for one Tier-1 task document.
type tier1Want struct {
	id          string
	language    string
	calibration bool
	targets     []string
}

// tier1Expected returns the authoritative T01..T12 Tier-1 expectations.
//
// Pre-conditions: none.
// Post-conditions: returns exactly 12 entries in T01..T12 order, each with two
// target files, and exactly two entries flagged calibration (T01 and T07).
func tier1Expected() []tier1Want {
	return []tier1Want{
		{id: "T01", language: "go", calibration: true, targets: []string{"internal/t01/cipher.go", "internal/t01/cipher_test.go"}},
		{id: "T02", language: "go", calibration: false, targets: []string{"internal/t02/ranker.go", "internal/t02/ranker_test.go"}},
		{id: "T03", language: "go", calibration: false, targets: []string{"internal/t03/traceparent.go", "internal/t03/traceparent_test.go"}},
		{id: "T04", language: "go", calibration: false, targets: []string{"internal/t04/aligner.go", "internal/t04/aligner_test.go"}},
		{id: "T05", language: "go", calibration: false, targets: []string{"internal/t05/promdelta.go", "internal/t05/promdelta_test.go"}},
		{id: "T06", language: "go", calibration: false, targets: []string{"internal/t06/pool.go", "internal/t06/pool_test.go"}},
		{id: "T07", language: "python", calibration: true, targets: []string{"src/benchpy/t07_normalizer.py", "tests/test_t07.py"}},
		{id: "T08", language: "python", calibration: false, targets: []string{"src/benchpy/t08_snac.py", "tests/test_t08.py"}},
		{id: "T09", language: "python", calibration: false, targets: []string{"src/benchpy/t09_ass_margins.py", "tests/test_t09.py"}},
		{id: "T10", language: "python", calibration: false, targets: []string{"src/benchpy/t10_chunker.py", "tests/test_t10.py"}},
		{id: "T11", language: "python", calibration: false, targets: []string{"src/benchpy/t11_retry.py", "tests/test_t11.py"}},
		{id: "T12", language: "python", calibration: false, targets: []string{"src/benchpy/t12_manifest.py", "tests/test_t12.py"}},
	}
}

// tier1Load loads suites/v1/tasks/<id>.yaml from the repository root.
//
// Pre-conditions: root is a directory containing suites/v1/tasks/<id>.yaml and
// the document is a valid BenchmarkTask.
// Post-conditions: returns the decoded task, or fails the test with the loader
// error; the file on disk is never modified.
func tier1Load(t *testing.T, root, id string) manifest.BenchmarkTask {
	t.Helper()
	path := filepath.Join(root, tier1TaskDir, id+".yaml")
	task, err := manifest.LoadBenchmarkTask(path)
	if err != nil {
		t.Fatalf("LoadBenchmarkTask(%s): %v", path, err)
	}
	return task
}

// tier1ReadAsset reads a repository-relative asset and asserts hygiene rules.
//
// Pre-conditions: root is an existing directory and rel is a slash path inside
// it that must exist and be non-empty.
// Post-conditions: returns the file body, or fails the test when the file is
// missing, empty, invalid UTF-8, or contains an emoji rune.
func tier1ReadAsset(t *testing.T, root, rel string) string {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", rel, err)
	}
	if len(b) == 0 {
		t.Fatalf("%s is empty", rel)
	}
	if !utf8.Valid(b) {
		t.Fatalf("%s is not valid UTF-8", rel)
	}
	if r, bad := hasEmojiRune(string(b)); bad {
		t.Fatalf("%s contains emoji rune U+%04X", rel, r)
	}
	return string(b)
}

// tier1MustFail runs a shell command inside dir and requires a non-zero exit.
//
// Pre-conditions: dir exists; command is a POSIX shell snippet; parent is a
// non-nil parent context.
// Post-conditions: the command runs under its own tier1VerifyTimeout deadline
// and returns nil once it has exited non-zero via an *exec.ExitError;
// otherwise the test fails including the captured output.
func tier1MustFail(t *testing.T, parent context.Context, dir, command, what string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(parent, tier1VerifyTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "sh", "-c", command)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	var ee *exec.ExitError
	if err == nil {
		t.Fatalf("%s: %q unexpectedly succeeded on %s\noutput:\n%s", what, command, dir, out)
	}
	if !errors.As(err, &ee) || ee.ExitCode() == 0 {
		t.Fatalf("%s: %q did not report a non-zero exit code (err=%v)\noutput:\n%s", what, command, err, out)
	}
}

// tier1Overwrite writes content over a seed file, creating parent directories.
//
// Pre-conditions: repo is an existing seed repository root; rel is a slash path
// inside it; content is the exact desired body (possibly empty).
// Post-conditions: the file exists with exactly content, or the test fails on
// any I/O error.
func tier1Overwrite(t *testing.T, repo, rel, content string) {
	t.Helper()
	path := filepath.Join(repo, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir for %s: %v", rel, err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", rel, err)
	}
}

// tier1TaskByIndex returns the expected task at index i, failing on drift.
//
// Pre-conditions: want is the slice returned by tier1Expected.
// Post-conditions: returns the entry for index i, or fails the test when want
// does not hold exactly tier1TaskCount entries.
func tier1TaskByIndex(t *testing.T, want []tier1Want, i int) tier1Want {
	t.Helper()
	if len(want) != tier1TaskCount {
		t.Fatalf("expected table has %d entries, want %d", len(want), tier1TaskCount)
	}
	return want[i]
}

func TestTier1ManifestsAndSpecs(t *testing.T) {
	t.Parallel()

	root := filepath.Join("..", "..")
	want := tier1Expected()
	if len(want) != tier1TaskCount {
		t.Fatalf("expected table has %d entries, want %d", len(want), tier1TaskCount)
	}

	calibration := 0
	for i := range want {
		exp := tier1TaskByIndex(t, want, i)
		task := tier1Load(t, root, exp.id)

		if task.ID != exp.id {
			t.Errorf("%s: id = %q, want %q", exp.id, task.ID, exp.id)
		}
		if strings.TrimSpace(task.Title) == "" {
			t.Errorf("%s: title is blank", exp.id)
		}
		if task.Tier != manifest.TierSynthesis {
			t.Errorf("%s: tier = %q, want %q", exp.id, task.Tier, manifest.TierSynthesis)
		}
		if task.Language != exp.language {
			t.Errorf("%s: language = %q, want %q", exp.id, task.Language, exp.language)
		}
		if task.RepoPath != tier1SeedRepoPath {
			t.Errorf("%s: repo_path = %q, want %q", exp.id, task.RepoPath, tier1SeedRepoPath)
		}
		if task.BaseCommit != tier1BaseCommit {
			t.Errorf("%s: base_commit = %q, want %q", exp.id, task.BaseCommit, tier1BaseCommit)
		}
		if task.TimeoutSec != tier1TimeoutSec {
			t.Errorf("%s: timeout_sec = %d, want %d", exp.id, task.TimeoutSec, tier1TimeoutSec)
		}
		if task.Calibration != exp.calibration {
			t.Errorf("%s: calibration = %v, want %v", exp.id, task.Calibration, exp.calibration)
		}
		if len(task.TargetFiles) != tier1TargetCount {
			t.Errorf("%s: target_files = %v, want exactly %d entries", exp.id, task.TargetFiles, tier1TargetCount)
		} else if !reflect.DeepEqual(task.TargetFiles, exp.targets) {
			t.Errorf("%s: target_files = %v, want %v", exp.id, task.TargetFiles, exp.targets)
		}
		wantSpec := fmt.Sprintf("%s/%s.md", tier1SpecDir, exp.id)
		if task.SpecMarkdown != wantSpec {
			t.Errorf("%s: spec_markdown = %q, want %q", exp.id, task.SpecMarkdown, wantSpec)
		}
		if strings.TrimSpace(task.VerificationCommand) == "" {
			t.Errorf("%s: verification_command is blank", exp.id)
		}

		tier1ReadAsset(t, root, filepath.Join(tier1TaskDir, exp.id+".yaml"))
		spec := tier1ReadAsset(t, root, task.SpecMarkdown)
		for _, marker := range []string{"Pre-conditions:", "Post-conditions:"} {
			if !strings.Contains(spec, marker) {
				t.Errorf("%s: spec %s missing %q", exp.id, task.SpecMarkdown, marker)
			}
		}

		if task.Calibration {
			calibration++
		}
	}

	if calibration != tier1CalibrationCount {
		t.Errorf("calibration task count = %d, want %d", calibration, tier1CalibrationCount)
	}
}

func TestTier1RedBaselineOnSeedRepo(t *testing.T) {
	t.Parallel()

	seedDir := filepath.Join(t.TempDir(), "seed")
	_ = buildSeed(t, context.Background(), seedDir)

	for _, exp := range tier1Expected() {
		t.Run(exp.id, func(t *testing.T) {
			task := tier1Load(t, filepath.Join("..", ".."), exp.id)
			for _, rel := range task.TargetFiles {
				tier1ReadAsset(t, seedDir, rel)
			}
			tier1MustFail(t, context.Background(), seedDir, task.VerificationCommand, "red baseline")
		})
	}
}

func TestTier1VerificationRejectsZeroTests(t *testing.T) {
	t.Parallel()

	seedDir := filepath.Join(t.TempDir(), "seed")
	_ = buildSeed(t, context.Background(), seedDir)
	root := filepath.Join("..", "..")

	t.Run("go_zero_tests", func(t *testing.T) {
		task := tier1Load(t, root, "T01")
		tier1Overwrite(t, seedDir, "internal/t01/cipher_test.go", "package t01\n")
		tier1MustFail(t, context.Background(), seedDir, task.VerificationCommand, "go zero-test rejection")
	})

	t.Run("python_zero_tests", func(t *testing.T) {
		task := tier1Load(t, root, "T07")
		tier1Overwrite(t, seedDir, "tests/test_t07.py", "")
		tier1MustFail(t, context.Background(), seedDir, task.VerificationCommand, "python zero-test rejection")
	})
}
