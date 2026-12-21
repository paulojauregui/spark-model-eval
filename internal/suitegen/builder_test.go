package suitegen_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/paulojauregui/spark-model-eval/internal/suitegen"
)

const (
	minTier2GoStoreLines = 280
	minTier2Lines        = 260
	shaHexLen            = 40
	pythonPathEnv        = "PYTHONPATH=src"
)

var shaRe = regexp.MustCompile(`^[0-9a-f]{40}$`)

// entry is a canonical seed repository file plus its minimum line count.
// A zero minimum only requires the file to exist and be non-empty.
type entry struct {
	rel     string
	minLine int
}

// canonicalManifest enumerates every file BuildSeedRepo must materialize.
//
// Pre-conditions: none.
// Post-conditions: returns the root, Tier-1, Tier-2 and Tier-3 fixtures
// (Go and Python, sources and tests) in stable declaration order.
func canonicalManifest() []entry {
	var m []entry
	add := func(rel string, minLine int) { m = append(m, entry{rel: rel, minLine: minLine}) }

	add("go.mod", 2)
	add(".gitignore", 3)
	add("src/benchpy/__init__.py", 1)

	for i, base := range []string{"cipher", "ranker", "traceparent", "aligner", "promdelta", "pool"} {
		dir := fmt.Sprintf("internal/t%02d", i+1)
		add(dir+"/"+base+".go", 0)
		add(dir+"/"+base+"_test.go", 0)
	}
	for i, base := range []string{"normalizer", "snac", "ass_margins", "chunker", "retry", "manifest"} {
		id := fmt.Sprintf("t%02d", i+7)
		add("src/benchpy/"+id+"_"+base+".py", 0)
		add("tests/test_"+id+".py", 0)
	}
	for i, base := range []string{"store", "activities", "telemetry", "hardware"} {
		dir, minLine := fmt.Sprintf("internal/m%02d", i+13), minTier2Lines
		if base == "store" {
			minLine = minTier2GoStoreLines
		}
		add(dir+"/"+base+".go", minLine)
		add(dir+"/"+base+"_test.go", 0)
	}
	for i, base := range []string{"tts_monolith", "video_monolith", "aligner_monolith", "image_monolith"} {
		id := fmt.Sprintf("m%02d", i+17)
		add("src/benchpy/"+id+"/__init__.py", 1)
		add("src/benchpy/"+id+"/"+base+".py", minTier2Lines)
		add("tests/test_"+id+".py", 0)
	}
	for i, base := range []string{"cache", "snapshot", "patch", "runner", "ratelimit"} {
		dir := fmt.Sprintf("internal/b%02d", i+21)
		add(dir+"/"+base+".go", 0)
		add(dir+"/"+base+"_test.go", 0)
	}
	for i, base := range []string{"prompt", "normalizer", "stage", "timing", "watchdog"} {
		id := fmt.Sprintf("b%02d", i+26)
		add("src/benchpy/"+id+"/__init__.py", 1)
		add("src/benchpy/"+id+"/"+base+".py", 0)
		add("tests/test_"+id+".py", 0)
	}
	return m
}

// buildSeed materializes a seed repository at dir and returns its base commit.
//
// Pre-conditions: ctx is non-nil; dir is a fresh destination path.
// Post-conditions: fails the test unless BuildSeedRepo succeeds and returns a
// 40-character lowercase hex SHA.
func buildSeed(t *testing.T, ctx context.Context, dir string) string {
	t.Helper()
	sha, err := suitegen.BuildSeedRepo(ctx, dir)
	if err != nil {
		t.Fatalf("BuildSeedRepo(%q): unexpected error: %v", dir, err)
	}
	if len(sha) != shaHexLen || !shaRe.MatchString(sha) {
		t.Fatalf("BuildSeedRepo(%q): SHA %q is not 40 lowercase hex chars", dir, sha)
	}
	return sha
}

// run executes a command inside dir capturing combined output.
//
// Pre-conditions: dir exists; env entries are KEY=VALUE strings (nil inherits);
// timeout <= 0 disables the deadline.
// Post-conditions: returns stdout+stderr and the command error (nil on exit 0).
func run(dir string, env []string, timeout time.Duration, name string, args ...string) (string, error) {
	ctx := context.Background()
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = dir
	if env != nil {
		cmd.Env = append(os.Environ(), env...)
	}
	out, err := cmd.CombinedOutput()
	return string(out), err
}

// mustExit asserts the requested exit status for a command run inside dir.
//
// Pre-conditions: dir exists; wantSuccess requests exit code zero.
// Post-conditions: the test fails when the observed status does not match.
func mustExit(t *testing.T, dir string, env []string, timeout time.Duration, wantSuccess bool, name string, args ...string) {
	t.Helper()
	out, err := run(dir, env, timeout, name, args...)
	var ee *exec.ExitError
	if wantSuccess == (err == nil) && (wantSuccess || errors.As(err, &ee)) {
		return
	}
	t.Fatalf("%s %v: want success=%v, got err=%v\noutput:\n%s", name, args, wantSuccess, err, out)
}

// mustPass asserts a command exits with status zero using the ambient env.
func mustPass(t *testing.T, dir, name string, args ...string) {
	t.Helper()
	mustExit(t, dir, nil, 0, true, name, args...)
}

// mustFail asserts a command exits with a non-zero exit code.
func mustFail(t *testing.T, dir string, env []string, timeout time.Duration, name string, args ...string) {
	t.Helper()
	mustExit(t, dir, env, timeout, false, name, args...)
}

// readSeedFile reads a seed file and asserts that it is non-empty.
func readSeedFile(t *testing.T, repo, rel string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(repo, filepath.FromSlash(rel)))
	if err != nil {
		t.Fatalf("read %s: %v", rel, err)
	}
	if len(b) == 0 {
		t.Fatalf("file %s is empty", rel)
	}
	return string(b)
}

// verifyManifest asserts every canonical file exists with its minimum size.
func verifyManifest(t *testing.T, repo string) {
	t.Helper()
	for _, e := range canonicalManifest() {
		content := readSeedFile(t, repo, e.rel)
		if e.minLine <= 0 {
			continue
		}
		if got := strings.Count(strings.TrimRight(content, "\n"), "\n") + 1; got < e.minLine {
			t.Errorf("%s has %d lines, want >= %d", e.rel, got, e.minLine)
		}
	}
}

// hasEmojiRune reports whether s contains a banned emoji code point.
func hasEmojiRune(s string) (rune, bool) {
	for _, r := range s {
		if (r >= 0x1F300 && r <= 0x1FAFF) || (r >= 0x2600 && r <= 0x27BF) || r == 0xFE0F {
			return r, true
		}
	}
	return 0, false
}

// verifyContractDocs asserts every canonical file is valid UTF-8 and free of
// emoji runes, and that non-test Go and Python sources carry Design-by-Contract
// markers.
//
// Pre-conditions: repo is an extracted seed repository root.
// Post-conditions: the test fails when any manifest file is invalid UTF-8 or
// emoji-bearing, or when a non-test .go or .py source lacks a contract doc.
func verifyContractDocs(t *testing.T, repo string) {
	t.Helper()
	for _, e := range canonicalManifest() {
		base := filepath.Base(e.rel)
		content := readSeedFile(t, repo, e.rel)
		ext := filepath.Ext(base)
		source := (ext == ".go" || ext == ".py") &&
			!strings.HasSuffix(base, "_test.go") && !strings.HasPrefix(base, "test_")
		if source {
			for _, want := range []string{"Pre-conditions:", "Post-conditions:"} {
				if !strings.Contains(content, want) {
					t.Errorf("%s missing %q contract doc", e.rel, want)
				}
			}
		}
		if r, bad := hasEmojiRune(content); bad {
			t.Errorf("%s contains emoji rune U+%04X", e.rel, r)
		}
		if !utf8.ValidString(content) {
			t.Errorf("%s is not valid UTF-8", e.rel)
		}
	}
}

func TestBuildSeedRepoInvalidInputs(t *testing.T) {
	t.Parallel()

	for _, blank := range []string{"", "   "} {
		if _, err := suitegen.BuildSeedRepo(context.Background(), blank); !errors.Is(err, suitegen.ErrInvalidDestDir) {
			t.Errorf("blank destDir %q: got %v, want ErrInvalidDestDir", blank, err)
		}
	}

	fileDest := filepath.Join(t.TempDir(), "regular-file")
	if err := os.WriteFile(fileDest, []byte("x"), 0o600); err != nil {
		t.Fatalf("write fixture file: %v", err)
	}
	if _, err := suitegen.BuildSeedRepo(context.Background(), fileDest); !errors.Is(err, suitegen.ErrInvalidDestDir) {
		t.Errorf("existing regular file destDir: got %v, want ErrInvalidDestDir", err)
	}

	nonEmpty := t.TempDir()
	if err := os.WriteFile(filepath.Join(nonEmpty, "leftover.txt"), []byte("data"), 0o600); err != nil {
		t.Fatalf("write leftover: %v", err)
	}
	if _, err := suitegen.BuildSeedRepo(context.Background(), nonEmpty); !errors.Is(err, suitegen.ErrInvalidDestDir) {
		t.Errorf("non-empty dir destDir: got %v, want ErrInvalidDestDir", err)
	}

	var nilCtx context.Context
	if _, err := suitegen.BuildSeedRepo(nilCtx, filepath.Join(t.TempDir(), "nil-ctx")); !errors.Is(err, suitegen.ErrInvalidDestDir) {
		t.Errorf("nil context: got %v, want ErrInvalidDestDir", err)
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := suitegen.BuildSeedRepo(canceled, filepath.Join(t.TempDir(), "canceled")); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled context: got %v, want context.Canceled", err)
	}
}

func TestBuildSeedRepoDeterminismAndLayout(t *testing.T) {
	t.Parallel()

	dirA := filepath.Join(t.TempDir(), "seed-a")
	dirB := t.TempDir()
	shaA := buildSeed(t, context.Background(), dirA)
	shaB := buildSeed(t, context.Background(), dirB)
	if shaA != shaB {
		t.Fatalf("non-deterministic base commit: %q != %q", shaA, shaB)
	}

	git := func(args ...string) string {
		out, err := run(dirA, nil, 0, "git", append([]string{"-C", dirA}, args...)...)
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(out)
	}
	if got := git("rev-parse", "--abbrev-ref", "HEAD"); got != "main" {
		t.Fatalf("branch = %q, want %q", got, "main")
	}
	if got := git("rev-parse", "HEAD"); got != shaA {
		t.Fatalf("git HEAD = %q, want %q", got, shaA)
	}
	if got := git("status", "--porcelain"); got != "" {
		t.Fatalf("working tree not clean:\n%s", got)
	}

	goMod := readSeedFile(t, dirA, "go.mod")
	for _, want := range []string{"module example.com/benchseed", "go 1.27"} {
		if !strings.Contains(goMod, want) {
			t.Errorf("go.mod missing %q", want)
		}
	}

	verifyManifest(t, dirA)
	verifyContractDocs(t, dirA)
}

func TestBuildSeedRepoGoFixturesVerification(t *testing.T) {
	t.Parallel()

	repo := filepath.Join(t.TempDir(), "go-seed")
	_ = buildSeed(t, context.Background(), repo)

	mustPass(t, repo, "go", "vet", "./internal/...")
	mustPass(t, repo, "go", "test", "-race",
		"./internal/m13/...", "./internal/m14/...", "./internal/m15/...", "./internal/m16/...")

	for i := 21; i <= 25; i++ {
		mustFail(t, repo, nil, 0, "go", "test", "-race", "-timeout", "30s", fmt.Sprintf("./internal/b%02d/...", i))
	}
	for i := 1; i <= 6; i++ {
		mustFail(t, repo, nil, 0, "go", "test", "-race", fmt.Sprintf("./internal/t%02d/...", i))
	}
}

func TestBuildSeedRepoPythonFixturesVerification(t *testing.T) {
	t.Parallel()

	repo := filepath.Join(t.TempDir(), "py-seed")
	_ = buildSeed(t, context.Background(), repo)
	env := []string{pythonPathEnv}

	mustExit(t, repo, env, 0, true, "python3", "-m", "unittest",
		"tests/test_m17.py", "tests/test_m18.py", "tests/test_m19.py", "tests/test_m20.py")

	for i := 26; i <= 30; i++ {
		mustFail(t, repo, env, 20*time.Second, "python3", "-m", "unittest", fmt.Sprintf("tests/test_b%02d.py", i))
	}
	for i := 7; i <= 12; i++ {
		mustFail(t, repo, env, 0, "python3", "-m", "unittest", fmt.Sprintf("tests/test_t%02d.py", i))
	}
}

func TestBuildSeedRepoConcurrent(t *testing.T) {
	t.Parallel()

	const workers = 3
	var wg sync.WaitGroup
	shas := make([]string, workers)
	errs := make([]error, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			dest := filepath.Join(t.TempDir(), fmt.Sprintf("seed-%d", i))
			shas[i], errs[i] = suitegen.BuildSeedRepo(context.Background(), dest)
		}(i)
	}
	wg.Wait()

	for i, err := range errs {
		if err != nil {
			t.Fatalf("worker %d: BuildSeedRepo failed: %v", i, err)
		}
		if len(shas[i]) != shaHexLen || !shaRe.MatchString(shas[i]) {
			t.Fatalf("worker %d: SHA %q is not 40 lowercase hex chars", i, shas[i])
		}
		if shas[i] != shas[0] {
			t.Fatalf("worker %d: SHA %q differs from worker 0 SHA %q", i, shas[i], shas[0])
		}
	}
}

// TestSeedRepoPythonBytecodeIgnoredByGitStatus proves the seed repository ships
// a .gitignore that keeps Python bytecode and tooling caches untracked.
//
// Pre-conditions: BuildSeedRepo and python3 are available; repo is a fresh
// temporary path.
// Post-conditions: .gitignore lists every required cache pattern,
// tests/test_m17.py exits 0 under PYTHONPATH=src, and
// `git status --porcelain=v1 -uall` reports no changes after the run.
func TestSeedRepoPythonBytecodeIgnoredByGitStatus(t *testing.T) {
	t.Parallel()

	repo := filepath.Join(t.TempDir(), "py-gitignore-seed")
	buildSeed(t, context.Background(), repo)

	gitignore := readSeedFile(t, repo, ".gitignore")
	for _, want := range []string{
		"__pycache__/",
		"*.py[cod]",
		".pytest_cache/",
		".mypy_cache/",
		".ruff_cache/",
		"*.test",
		"*.out",
	} {
		if !strings.Contains(gitignore, want) {
			t.Errorf(".gitignore missing %q", want)
		}
	}

	mustExit(t, repo, []string{pythonPathEnv}, 0, true,
		"python3", "-m", "unittest", "-v", "tests/test_m17.py")

	out, err := run(repo, nil, 0, "git", "status", "--porcelain=v1", "-uall")
	if err != nil {
		t.Fatalf("git status --porcelain=v1 -uall: %v\n%s", err, out)
	}
	if out != "" {
		t.Fatalf("git status not clean after python bytecode run:\n%s", out)
	}
}
