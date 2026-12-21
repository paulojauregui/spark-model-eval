// Package sandbox tests the worktree isolation and verification gate contracts.
package sandbox

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

// Emoji probes are built from code points so this source contains no emoji runes.
var (
	emojiProbes    = []string{string(rune(0x1F300)), string(rune(0x1F680)), string(rune(0x1FAFF)), string(rune(0x2600)), string(rune(0x27BF)), string(rune(0xFE0F))}
	nonEmojiProbes = []string{string(rune(0x25FF)), string(rune(0x27C0)), string(rune(0x1F2FF))}
	unsafeTrialIDs = []string{"", "../bad", "a/b"}
)

// Fixtures that satisfy (or deliberately violate) the audited contracts.
const (
	goClean  = "package pkg\n\n// Fn works.\n//\n// Pre-conditions: x is non-nil.\n// Post-conditions: returns the value at x.\nfunc Fn(x *int) int { return *x }\n"
	goTest   = "package pkg\n\nimport \"testing\"\n\nfunc TestFn(t *testing.T) { _ = Fn(new(int)) }\n"
	goNoPre  = "package pkg\n\n// Fn works.\n//\n// Post-conditions: returns 1.\nfunc Fn() int { return 1 }\n"
	pyClean  = "# Pre-conditions: arg is a str.\n# Post-conditions: returns fn(arg).\nfrom pkg.mod import fn\n# from . import x\n\n\ndef run(arg):\n    return fn(arg)\n"
	pyTest   = "import pytest\n\n\ndef test_run():\n    assert True\n"
	pyNoPost = "# Pre-conditions: arg is a str.\nfrom pkg.mod import fn\n\n\ndef run(arg):\n    return fn(arg)\n"
	pyRelHdr = "# Pre-conditions: none.\n# Post-conditions: none.\n"
	pyBad    = "from . import bad\n" + string(rune(0x1F680)) + "\n"
	mainSrc  = "package main\n\n// main starts the program.\n// Pre-conditions: none.\n// Post-conditions: exits cleanly.\nfunc main() {}\n"
)

var mainFiles = map[string]string{"main.go": mainSrc}

// runGit executes git in dir and returns its trimmed combined output.
// Pre-conditions: t is non-nil; args are git arguments excluding the binary.
// Post-conditions: returns output, or fails the test fatally on error.
func runGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_SYSTEM=/dev/null")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v: %s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

// initTestRepo initialises a git repository with the supplied files committed.
// Pre-conditions: t is non-nil; files maps slash-relative paths to contents.
// Post-conditions: returns the repository dir and the trimmed HEAD SHA.
func initTestRepo(t *testing.T, files map[string]string) (string, string) {
	t.Helper()
	repoDir := t.TempDir()
	runGit(t, repoDir, "init", "-q")
	runGit(t, repoDir, "config", "user.name", "test-bot")
	runGit(t, repoDir, "config", "user.email", "test-bot@example.com")
	for rel, content := range files {
		writeFile(t, repoDir, rel, content)
	}
	runGit(t, repoDir, "add", ".")
	runGit(t, repoDir, "commit", "-q", "-m", "init")
	return repoDir, runGit(t, repoDir, "rev-parse", "HEAD")
}

// writeFile creates rel under dir with content, creating parent directories.
// Pre-conditions: t is non-nil; dir exists; rel is relative to dir.
// Post-conditions: the file exists with that content, else the test fails fatally.
func writeFile(t *testing.T, dir, rel, content string) {
	t.Helper()
	full := filepath.Join(dir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", rel, err)
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", rel, err)
	}
}

// newTask builds a task carrying command, language, and target scope.
// Pre-conditions: language is "go" or "python"; targets may be nil.
// Post-conditions: returns a task with a five second verification budget.
func newTask(command, language string, targets []string) manifest.BenchmarkTask {
	return manifest.BenchmarkTask{ID: "t1", Language: language, TargetFiles: targets, VerificationCommand: command, TimeoutSec: 5}
}

// auditOK asserts AuditTargetFiles reports a fully clean result.
// Pre-conditions: t is non-nil; dir, lang, and files are valid audit inputs.
// Post-conditions: test fails fatally on any error, false flag, or note.
func auditOK(t *testing.T, dir, lang string, files []string) {
	t.Helper()
	zero, dbc, imports, notes, err := AuditTargetFiles(dir, lang, files)
	if err != nil || !zero || !dbc || !imports || len(notes) != 0 {
		t.Fatalf("audit %v = (%v,%v,%v,%v,%v), want (true,true,true,[],nil)", files, zero, dbc, imports, notes, err)
	}
}

// auditOne audits a single file, failing fatally on transport errors only.
// Pre-conditions: t is non-nil; file is relative to dir.
// Post-conditions: returns the three flags and the violation notes.
func auditOne(t *testing.T, dir, lang, file string) (bool, bool, bool, []string) {
	t.Helper()
	zero, dbc, imports, notes, err := AuditTargetFiles(dir, lang, []string{file})
	if err != nil {
		t.Fatalf("AuditTargetFiles(%s): %v", file, err)
	}
	return zero, dbc, imports, notes
}

// assertAbsent asserts a path no longer exists on disk.
// Pre-conditions: t is non-nil.
// Post-conditions: test fails fatally when path still exists.
func assertAbsent(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("path %s still exists (err=%v), want absent", path, err)
	}
}

// hasNote reports whether any note contains one of the needles (case-insensitive).
// Pre-conditions: needles is non-empty.
// Post-conditions: returns true when at least one note matches a needle.
func hasNote(notes []string, needles ...string) bool {
	for _, n := range notes {
		lower := strings.ToLower(n)
		for _, needle := range needles {
			if strings.Contains(lower, needle) {
				return true
			}
		}
	}
	return false
}

// TestGateBreakdownAllPassed checks the conjunction of the five gate booleans.
func TestGateBreakdownAllPassed(t *testing.T) {
	all := GateBreakdown{VerificationPassed: true, ZeroEmojis: true, DbCCompliant: true, AbsoluteImportsClean: true, TargetScopeClean: true}
	cases := []struct {
		name string
		mut  func(*GateBreakdown)
		want bool
	}{
		{"all passed", func(*GateBreakdown) {}, true},
		{"verification failed", func(g *GateBreakdown) { g.VerificationPassed = false }, false},
		{"emoji found", func(g *GateBreakdown) { g.ZeroEmojis = false }, false},
		{"dbc violated", func(g *GateBreakdown) { g.DbCCompliant = false }, false},
		{"imports violated", func(g *GateBreakdown) { g.AbsoluteImportsClean = false }, false},
		{"scope violated", func(g *GateBreakdown) { g.TargetScopeClean = false }, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := all
			tc.mut(&g)
			if got := g.AllPassed(); got != tc.want {
				t.Fatalf("AllPassed() = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestAuditTargetFiles exercises emoji, DbC, import auditing, and error paths.
func TestAuditTargetFiles(t *testing.T) {
	t.Run("clean go sources", func(t *testing.T) {
		repo := t.TempDir()
		writeFile(t, repo, "pkg/mod.go", goClean)
		writeFile(t, repo, "pkg/pkg_test.go", goTest)
		auditOK(t, repo, "go", []string{"pkg/mod.go", "pkg/pkg_test.go"})
	})

	t.Run("clean python sources", func(t *testing.T) {
		repo := t.TempDir()
		writeFile(t, repo, "pkg/mod.py", pyClean)
		writeFile(t, repo, "pkg/test_mod.py", pyTest)
		auditOK(t, repo, "python", []string{"pkg/mod.py", "pkg/test_mod.py"})
	})

	t.Run("probed runes", func(t *testing.T) {
		probe := func(t *testing.T, prefix string, runes []string, wantZero bool) {
			repo := t.TempDir()
			for i, r := range runes {
				name := prefix + string(rune('0'+i)) + ".go"
				writeFile(t, repo, name, goClean+"// note "+r+"\n")
				zero, _, _, notes := auditOne(t, repo, "go", name)
				if zero != wantZero {
					t.Fatalf("%U: zeroEmojis = %v, want %v", []rune(r)[0], zero, wantZero)
				}
				if !wantZero && len(notes) == 0 {
					t.Fatalf("%U: notes empty, want violation note", []rune(r)[0])
				}
			}
		}
		t.Run("emoji ranges detected", func(t *testing.T) { probe(t, "e", emojiProbes, false) })
		t.Run("non-emoji boundaries pass", func(t *testing.T) { probe(t, "b", nonEmojiProbes, true) })
	})

	t.Run("missing pre-conditions in go", func(t *testing.T) {
		repo := t.TempDir()
		writeFile(t, repo, "m.go", goNoPre)
		if _, dbc, _, notes := auditOne(t, repo, "go", "m.go"); dbc || len(notes) == 0 {
			t.Fatalf("dbcOK = %v with notes %v, want false plus a note", dbc, notes)
		}
	})

	t.Run("missing post-conditions in python", func(t *testing.T) {
		repo := t.TempDir()
		writeFile(t, repo, "m.py", pyNoPost)
		if _, dbc, _, notes := auditOne(t, repo, "python", "m.py"); dbc || len(notes) == 0 {
			t.Fatalf("dbcOK = %v with notes %v, want false plus a note", dbc, notes)
		}
	})

	t.Run("non source file exempt from dbc", func(t *testing.T) {
		repo := t.TempDir()
		writeFile(t, repo, "README.md", "# Spark\n\nNo design by contract markers here.\n")
		if _, dbc, _, _ := auditOne(t, repo, "go", "README.md"); !dbc {
			t.Fatal("dbcOK = false, want true for non-source file")
		}
	})

	t.Run("python relative imports rejected", func(t *testing.T) {
		for _, rel := range []string{"from . import foo\n", "  from ..sub.mod import bar\n"} {
			t.Run(strings.TrimSpace(rel), func(t *testing.T) {
				repo := t.TempDir()
				writeFile(t, repo, "m.py", pyRelHdr+rel)
				if _, _, imports, notes := auditOne(t, repo, "python", "m.py"); imports || len(notes) == 0 {
					t.Fatalf("importsOK = %v with notes %v, want false plus a note", imports, notes)
				}
			})
		}
	})

	t.Run("go comments ignore python import syntax", func(t *testing.T) {
		repo := t.TempDir()
		writeFile(t, repo, "m.go", goClean+"// from . import foo\n")
		if _, _, imports, _ := auditOne(t, repo, "go", "m.go"); !imports {
			t.Fatal("importsOK = false, want true (only Python files checked)")
		}
	})

	t.Run("edge and error cases", func(t *testing.T) {
		repo := t.TempDir()
		writeFile(t, repo, "m.go", goClean)
		auditOK(t, repo, "go", nil)
		if _, _, _, _, err := AuditTargetFiles("", "go", []string{"m.go"}); !errors.Is(err, ErrInvalidWorktreeDir) {
			t.Fatalf("blank worktreeDir err = %v, want ErrInvalidWorktreeDir", err)
		}
		if _, _, _, _, err := AuditTargetFiles(repo, "go", []string{"../escape.go"}); !errors.Is(err, ErrPathTraversal) {
			t.Fatalf("path traversal err = %v, want ErrPathTraversal", err)
		}
		if _, _, _, _, err := AuditTargetFiles(repo, "go", []string{"missing.go"}); err == nil {
			t.Fatal("missing file err = nil, want non-nil error")
		}
	})
}

// TestWorktreeManagerPrepareAndCleanup covers isolation, cleanup, and validation.
func TestWorktreeManagerPrepareAndCleanup(t *testing.T) {
	t.Run("isolation", func(t *testing.T) {
		repoDir, sha := initTestRepo(t, mainFiles)
		root := t.TempDir()
		m := WorktreeManager{RootDir: root}
		path, cleanup, err := m.Prepare(context.Background(), repoDir, sha, "trial-01")
		defer func() {
			if cleanup != nil {
				_ = cleanup()
			}
		}()
		if err != nil {
			t.Fatalf("Prepare: %v", err)
		}
		if want := filepath.Join(root, "trial-01"); path != want {
			t.Fatalf("worktree path = %q, want %q", path, want)
		}
		if fi, statErr := os.Stat(path); statErr != nil || !fi.IsDir() {
			t.Fatalf("worktree dir missing: %v", statErr)
		}
		writeFile(t, path, "main.go", "// mutated\n")
		writeFile(t, path, "scratch.txt", "scratch\n")
		if data, readErr := os.ReadFile(filepath.Join(repoDir, "main.go")); readErr != nil || string(data) != mainSrc {
			t.Fatalf("repo main.go mutated: %q (err %v), want unchanged", data, readErr)
		}
		assertAbsent(t, filepath.Join(repoDir, "scratch.txt"))
	})

	t.Run("idempotent concurrent cleanup", func(t *testing.T) {
		repoDir, sha := initTestRepo(t, mainFiles)
		m := WorktreeManager{RootDir: t.TempDir()}
		path, cleanup, err := m.Prepare(context.Background(), repoDir, sha, "trial-01")
		if err != nil {
			t.Fatalf("Prepare: %v", err)
		}
		var wg sync.WaitGroup
		errs := make([]error, 2)
		wg.Add(2)
		for i := 0; i < 2; i++ {
			go func(i int) {
				defer wg.Done()
				errs[i] = cleanup()
			}(i)
		}
		wg.Wait()
		if err = cleanup(); err != nil {
			errs = append(errs, err)
		}
		for i, e := range errs {
			if e != nil {
				t.Fatalf("cleanup call %d = %v, want nil", i, e)
			}
		}
		assertAbsent(t, path)
		if out := runGit(t, repoDir, "worktree", "list", "--porcelain"); strings.Contains(out, path) {
			t.Fatalf("worktree list still references %q:\n%s", path, out)
		}
	})

	t.Run("empty base commit defaults to head", func(t *testing.T) {
		repoDir, _ := initTestRepo(t, mainFiles)
		m := WorktreeManager{RootDir: t.TempDir()}
		path, cleanup, err := m.Prepare(context.Background(), repoDir, "", "trial-01")
		defer func() {
			if cleanup != nil {
				_ = cleanup()
			}
		}()
		if err != nil {
			t.Fatalf("Prepare with empty baseCommit: %v", err)
		}
		if path == "" {
			t.Fatal("worktree path empty, want prepared path")
		}
	})

	t.Run("invalid inputs", func(t *testing.T) {
		repoDir, sha := initTestRepo(t, mainFiles)
		valid := WorktreeManager{RootDir: t.TempDir()}
		if _, _, err := (WorktreeManager{}).Prepare(context.Background(), repoDir, sha, "trial-01"); !errors.Is(err, ErrInvalidWorktreeConfig) {
			t.Fatalf("blank RootDir err = %v, want ErrInvalidWorktreeConfig", err)
		}
		if _, _, err := valid.Prepare(context.Background(), "", sha, "trial-01"); !errors.Is(err, ErrInvalidWorktreeConfig) {
			t.Fatalf("blank repoDir err = %v, want ErrInvalidWorktreeConfig", err)
		}
		for _, bad := range unsafeTrialIDs {
			if _, _, err := valid.Prepare(context.Background(), repoDir, sha, bad); !errors.Is(err, ErrInvalidTrialID) {
				t.Fatalf("trialID %q err = %v, want ErrInvalidTrialID", bad, err)
			}
		}
		if _, _, err := valid.Prepare(context.Background(), repoDir, "deadbeefdeadbeef", "trial-01"); err == nil {
			t.Fatal("invalid baseCommit err = nil, want error")
		}
		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		if _, _, err := valid.Prepare(cancelled, repoDir, sha, "trial-01"); err == nil {
			t.Fatal("cancelled ctx err = nil, want error")
		}
	})
}

// TestWorktreeManagerEvaluate covers verification, timeout, scope, and audit gates.
func TestWorktreeManagerEvaluate(t *testing.T) {
	prepare := func(t *testing.T) (WorktreeManager, string) {
		t.Helper()
		repoDir, sha := initTestRepo(t, mainFiles)
		m := WorktreeManager{RootDir: t.TempDir()}
		path, cleanup, err := m.Prepare(context.Background(), repoDir, sha, "trial-01")
		if err != nil {
			t.Fatalf("Prepare: %v", err)
		}
		t.Cleanup(func() { _ = cleanup() })
		return m, path
	}

	t.Run("verification outcomes", func(t *testing.T) {
		cases := []struct {
			name, cmd, log string
			wantPass       bool
			wantCode       int
		}{
			{"pass", "echo verify-ok", "verify-ok", true, 0},
			{"fail", "echo verify-fail >&2; exit 7", "verify-fail", false, 7},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				m, path := prepare(t)
				got, err := m.Evaluate(context.Background(), path, newTask(tc.cmd, "go", []string{"main.go"}))
				if err != nil {
					t.Fatalf("Evaluate: %v", err)
				}
				if got.VerificationPassed != tc.wantPass || got.ExitCode != tc.wantCode || got.AllPassed() != tc.wantPass {
					t.Fatalf("gate = (%v,%d,%v), want (%v,%d,%v)", got.VerificationPassed, got.ExitCode, got.AllPassed(), tc.wantPass, tc.wantCode, tc.wantPass)
				}
				if !strings.Contains(got.OutputLog, tc.log) {
					t.Fatalf("OutputLog = %q, want substring %q", got.OutputLog, tc.log)
				}
				if tc.wantPass && got.DurationSec < 0 {
					t.Fatalf("DurationSec = %v, want >= 0", got.DurationSec)
				}
				if !tc.wantPass && len(got.ViolationNotes) == 0 {
					t.Fatal("ViolationNotes empty, want note")
				}
			})
		}
	})

	t.Run("bounded timeout", func(t *testing.T) {
		m, path := prepare(t)
		ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
		defer cancel()
		start := time.Now()
		got, err := m.Evaluate(ctx, path, newTask("sleep 5", "go", []string{"main.go"}))
		if elapsed := time.Since(start); elapsed >= time.Second {
			t.Fatalf("Evaluate took %v, want < 1s", elapsed)
		}
		if err != nil {
			t.Fatalf("Evaluate err = %v, want nil", err)
		}
		if got.VerificationPassed || got.ExitCode == 0 || got.AllPassed() {
			t.Fatalf("timeout gate = (%v,%d,%v), want (false,non-zero,false)", got.VerificationPassed, got.ExitCode, got.AllPassed())
		}
		if !hasNote(got.ViolationNotes, "timeout", "timed out", "deadline") {
			t.Fatalf("ViolationNotes = %v, want a timeout note", got.ViolationNotes)
		}
	})

	t.Run("target scope violation", func(t *testing.T) {
		m, path := prepare(t)
		writeFile(t, path, "outside.txt", "stray\n")
		got, err := m.Evaluate(context.Background(), path, newTask("echo ok", "go", []string{"main.go"}))
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		if got.TargetScopeClean || got.AllPassed() {
			t.Fatalf("scope gate = (%v,%v), want (false,false)", got.TargetScopeClean, got.AllPassed())
		}
		if !hasNote(got.ViolationNotes, "outside.txt") {
			t.Fatalf("ViolationNotes = %v, want mention of outside.txt", got.ViolationNotes)
		}
	})

	t.Run("empty target files allows modifications", func(t *testing.T) {
		m, path := prepare(t)
		writeFile(t, path, "main.go", "// touched\n")
		got, err := m.Evaluate(context.Background(), path, newTask("echo ok", "go", nil))
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		if !got.TargetScopeClean {
			t.Fatalf("TargetScopeClean = false, want true (notes: %v)", got.ViolationNotes)
		}
	})

	t.Run("end to end audit failure", func(t *testing.T) {
		m, path := prepare(t)
		writeFile(t, path, "bad.py", pyBad)
		got, err := m.Evaluate(context.Background(), path, newTask("echo ok", "python", []string{"bad.py"}))
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		if got.ZeroEmojis || got.DbCCompliant || got.AbsoluteImportsClean || got.AllPassed() {
			t.Fatalf("audit gate = (%v,%v,%v,%v), want all false", got.ZeroEmojis, got.DbCCompliant, got.AbsoluteImportsClean, got.AllPassed())
		}
	})

	t.Run("invalid inputs", func(t *testing.T) {
		m, path := prepare(t)
		if _, err := m.Evaluate(context.Background(), "", newTask("echo ok", "go", nil)); !errors.Is(err, ErrInvalidWorktreeDir) {
			t.Fatalf("blank worktreePath err = %v, want ErrInvalidWorktreeDir", err)
		}
		if _, err := m.Evaluate(context.Background(), path, newTask("", "go", nil)); !errors.Is(err, ErrInvalidVerificationCommand) {
			t.Fatalf("blank command err = %v, want ErrInvalidVerificationCommand", err)
		}
		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := m.Evaluate(cancelled, path, newTask("echo ok", "go", nil)); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled ctx err = %v, want context.Canceled", err)
		}
	})
}

// TestWorktreeEvaluateMissingTargetFileRecordsViolation pins the contract that a
// target file absent from the worktree is reported as a violation note rather than
// aborting the evaluation.
// Pre-conditions: git and a shell are available; this file's helpers are functional.
// Post-conditions: the test fails fatally on any gate flag, note, or error deviation.
func TestWorktreeEvaluateMissingTargetFileRecordsViolation(t *testing.T) {
	prepare := func(t *testing.T) (WorktreeManager, string) {
		t.Helper()
		repoDir, sha := initTestRepo(t, mainFiles)
		m := WorktreeManager{RootDir: t.TempDir()}
		path, cleanup, err := m.Prepare(context.Background(), repoDir, sha, "trial-01")
		if err != nil {
			t.Fatalf("Prepare: %v", err)
		}
		t.Cleanup(func() { _ = cleanup() })
		return m, path
	}

	t.Run("missing target alongside clean target records note without error", func(t *testing.T) {
		m, path := prepare(t)
		got, err := m.Evaluate(context.Background(), path, newTask("echo ok", "go", []string{"main.go", "split_missing.go"}))
		if err != nil {
			t.Fatalf("Evaluate err = %v, want nil", err)
		}
		if !got.VerificationPassed || !got.ZeroEmojis || !got.AbsoluteImportsClean || !got.TargetScopeClean {
			t.Fatalf("gates = (verify %v, emoji %v, imports %v, scope %v), want all true (notes: %v)",
				got.VerificationPassed, got.ZeroEmojis, got.AbsoluteImportsClean, got.TargetScopeClean, got.ViolationNotes)
		}
		if got.DbCCompliant || got.AllPassed() {
			t.Fatalf("DbCCompliant/AllPassed = (%v,%v), want (false,false)", got.DbCCompliant, got.AllPassed())
		}
		if !hasNote(got.ViolationNotes, "missing target file: split_missing.go") {
			t.Fatalf("ViolationNotes = %v, want note %q", got.ViolationNotes, "missing target file: split_missing.go")
		}
	})

	t.Run("missing target still audits existing target", func(t *testing.T) {
		m, path := prepare(t)
		writeFile(t, path, "bad.py", pyBad)
		got, err := m.Evaluate(context.Background(), path, newTask("echo ok", "python", []string{"bad.py", "missing.py"}))
		if err != nil {
			t.Fatalf("Evaluate err = %v, want nil", err)
		}
		if got.ZeroEmojis || got.DbCCompliant || got.AbsoluteImportsClean || got.AllPassed() {
			t.Fatalf("audit gates = (emoji %v, dbc %v, imports %v, all %v), want all false",
				got.ZeroEmojis, got.DbCCompliant, got.AbsoluteImportsClean, got.AllPassed())
		}
		if !hasNote(got.ViolationNotes, "missing target file: missing.py") {
			t.Fatalf("ViolationNotes = %v, want note %q", got.ViolationNotes, "missing target file: missing.py")
		}
		if !hasNote(got.ViolationNotes, "bad.py") {
			t.Fatalf("ViolationNotes = %v, want an audit note mentioning bad.py", got.ViolationNotes)
		}
	})

	t.Run("invalid target paths still error", func(t *testing.T) {
		m, path := prepare(t)
		cases := []struct {
			name    string
			targets []string
		}{
			{"blank", []string{""}},
			{"absolute", []string{"/etc/passwd"}},
			{"parent escape", []string{"../escape.go"}},
			{"mixed missing and escape", []string{"missing.go", "../escape.go"}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := m.Evaluate(context.Background(), path, newTask("echo ok", "go", tc.targets)); !errors.Is(err, ErrPathTraversal) {
					t.Fatalf("targets %v err = %v, want ErrPathTraversal", tc.targets, err)
				}
			})
		}
	})
}
