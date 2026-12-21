// Package sandbox provides ephemeral git worktree isolation and gate auditing
// for benchmark trial execution.
package sandbox

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

const (
	// defaultVerificationTimeout bounds a verification run when the task omits
	// a positive TimeoutSec.
	//
	// Pre-conditions: Read only; never mutated at runtime.
	// Post-conditions: Exactly 60 seconds.
	defaultVerificationTimeout = 60 * time.Second

	// cleanupTimeout bounds the detached teardown of a trial worktree so it can
	// complete even after the caller context has already expired.
	//
	// Pre-conditions: Read only; never mutated at runtime.
	// Post-conditions: Exactly 30 seconds.
	cleanupTimeout = 30 * time.Second

	// statusTimeout bounds the target-scope "git status" probe.
	//
	// Pre-conditions: Read only; never mutated at runtime.
	// Post-conditions: Exactly 10 seconds.
	statusTimeout = 10 * time.Second

	// verificationWaitDelay grace-periods pipes and children after the
	// verification command's context is cancelled.
	//
	// Pre-conditions: Read only; never mutated at runtime.
	// Post-conditions: Exactly 500 milliseconds.
	verificationWaitDelay = 500 * time.Millisecond

	// timeoutExitCode is the shell convention reported when a verification
	// command is killed by its own deadline.
	//
	// Pre-conditions: Read only; never mutated at runtime.
	// Post-conditions: Exactly 124.
	timeoutExitCode = 124
)

var (
	// ErrInvalidWorktreeConfig signals an invalid WorktreeManager configuration or blank repoDir.
	//
	// Pre-conditions: WorktreeManager.Prepare is invoked with invalid RootDir or repoDir.
	// Post-conditions: Immutable sentinel matched with errors.Is.
	ErrInvalidWorktreeConfig = errors.New("invalid worktree configuration")

	// ErrInvalidTrialID signals a blank or unsafe trialID containing path traversal or separators.
	//
	// Pre-conditions: WorktreeManager.Prepare is invoked with trialID.
	// Post-conditions: Immutable sentinel matched with errors.Is.
	ErrInvalidTrialID = errors.New("invalid trial ID")

	// ErrInvalidVerificationCommand signals a blank VerificationCommand on BenchmarkTask.
	//
	// Pre-conditions: WorktreeManager.Evaluate is invoked with a BenchmarkTask.
	// Post-conditions: Immutable sentinel matched with errors.Is.
	ErrInvalidVerificationCommand = errors.New("invalid verification command")
)

// WorktreeManager creates and tears down isolated git worktrees for trials.
//
// Pre-conditions: RootDir is a non-blank absolute or relative directory path that
// the caller permits this process to create and populate.
// Post-conditions: The manager is stateless and safe for concurrent use by multiple
// goroutines; every prepared worktree is registered only on the filesystem, so the
// value itself may be copied freely.
type WorktreeManager struct {
	// RootDir is the parent directory under which ephemeral trial worktrees are created.
	RootDir string
}

// Prepare provisions an isolated detached git worktree for a single trial run.
//
// Pre-conditions: ctx is non-nil; m.RootDir and repoDir are non-blank; trialID is
// non-blank and a single safe path segment (no "/", "\", "..", or control characters);
// baseCommit is a valid commit-ish in repoDir (or blank, defaulting to "HEAD").
//
// Post-conditions: Ensures m.RootDir exists, creates an isolated detached git worktree
// at "<m.RootDir>/<trialID>" via "git -C repoDir worktree add --detach <worktreePath>
// <commit>", and returns an idempotent, thread-safe cleanup closure executing
// "git -C repoDir worktree remove --force <worktreePath>" at most once. On error returns
// zero path, nil cleanup, and a wrapped error.
func (m WorktreeManager) Prepare(ctx context.Context, repoDir, baseCommit, trialID string) (worktreePath string, cleanup func() error, err error) {
	if ctx == nil {
		return "", nil, fmt.Errorf("%w: context must not be nil", ErrInvalidWorktreeConfig)
	}
	if ctx.Err() != nil {
		return "", nil, ctx.Err()
	}
	if strings.TrimSpace(m.RootDir) == "" {
		return "", nil, fmt.Errorf("%w: root directory must not be blank", ErrInvalidWorktreeConfig)
	}
	if strings.TrimSpace(repoDir) == "" {
		return "", nil, fmt.Errorf("%w: repository directory must not be blank", ErrInvalidWorktreeConfig)
	}
	if !isSafeTrialID(trialID) {
		return "", nil, fmt.Errorf("%w: %q", ErrInvalidTrialID, trialID)
	}

	commitRef := strings.TrimSpace(baseCommit)
	if commitRef == "" {
		commitRef = "HEAD"
	}

	if mkErr := os.MkdirAll(m.RootDir, 0o755); mkErr != nil {
		return "", nil, fmt.Errorf("create worktree root %q: %w", m.RootDir, mkErr)
	}

	worktreePath = filepath.Join(m.RootDir, trialID)
	addCmd := exec.CommandContext(ctx, "git", "-C", repoDir, "worktree", "add", "--detach", worktreePath, commitRef)
	out, cmdErr := addCmd.CombinedOutput()
	if cmdErr != nil {
		return "", nil, fmt.Errorf("git worktree add %q: %w: %s", worktreePath, cmdErr, strings.TrimSpace(string(out)))
	}

	var (
		once       sync.Once
		cleanupErr error
	)
	cleanup = func() error {
		once.Do(func() {
			removeCtx, cancel := context.WithTimeout(context.Background(), cleanupTimeout)
			defer cancel()
			removeCmd := exec.CommandContext(removeCtx, "git", "-C", repoDir, "worktree", "remove", "--force", worktreePath)
			removeOut, removeErr := removeCmd.CombinedOutput()
			if removeErr != nil {
				cleanupErr = fmt.Errorf("git worktree remove %q: %w: %s",
					worktreePath, removeErr, strings.TrimSpace(string(removeOut)))
			}
		})
		return cleanupErr
	}

	return worktreePath, cleanup, nil
}

// Evaluate runs the task verification command inside a prepared worktree and reports
// the resulting gate breakdown.
//
// Pre-conditions: ctx is non-nil; worktreePath is an existing git worktree directory;
// task.VerificationCommand is non-blank.
//
// Post-conditions: Executes task.VerificationCommand via "sh -c" in worktreePath with a
// bounded timeout (task.TimeoutSec seconds if greater than zero, else 60s), captures
// combined output (OutputLog), ExitCode, and DurationSec, verifies modified/untracked git
// paths stay within task.TargetFiles (when len(task.TargetFiles) > 0), and runs
// AuditTargetFiles(worktreePath, task.Language, auditTargets) over the target files that
// survive the missing-file filter below. Populates all GateBreakdown fields and
// ViolationNotes.
//
// Each entry of task.TargetFiles is resolved against filepath.Abs(worktreePath): entries
// that are blank, absolute, or escape the worktree root are forwarded untouched so
// AuditTargetFiles still reports ErrPathTraversal, and a valid in-worktree relative path
// whose os.Stat fails with os.ErrNotExist is omitted from auditTargets and instead records
// "missing target file: <rel>" in ViolationNotes while forcing DbCCompliant to false.
// Returns parent ctx.Err() if caller context was cancelled; returns nil error with
// VerificationPassed == false when the verification command fails or hits
// task.TimeoutSec, and nil error with AllPassed() == false when a target file is missing.
// Returns a wrapped ErrInvalidWorktreeDir when filepath.Abs(worktreePath) fails while
// len(task.TargetFiles) > 0, and a wrapped audit error when AuditTargetFiles fails.
func (m WorktreeManager) Evaluate(ctx context.Context, worktreePath string, task manifest.BenchmarkTask) (GateBreakdown, error) {
	if ctx == nil {
		return GateBreakdown{}, fmt.Errorf("%w: context must not be nil", ErrInvalidWorktreeConfig)
	}
	if errors.Is(ctx.Err(), context.Canceled) {
		return GateBreakdown{}, ctx.Err()
	}
	if strings.TrimSpace(worktreePath) == "" {
		return GateBreakdown{}, fmt.Errorf("%w: path must not be blank", ErrInvalidWorktreeDir)
	}
	if fi, statErr := os.Stat(worktreePath); statErr != nil || !fi.IsDir() {
		return GateBreakdown{}, fmt.Errorf("%w: %s", ErrInvalidWorktreeDir, worktreePath)
	}
	if strings.TrimSpace(task.VerificationCommand) == "" {
		return GateBreakdown{}, fmt.Errorf("%w: command must not be blank", ErrInvalidVerificationCommand)
	}

	timeout := defaultVerificationTimeout
	if task.TimeoutSec > 0 {
		timeout = time.Duration(task.TimeoutSec) * time.Second
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := exec.CommandContext(runCtx, "sh", "-c", task.VerificationCommand)
	cmd.Dir = worktreePath
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process != nil {
			_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		}
		return nil
	}
	cmd.WaitDelay = verificationWaitDelay

	start := time.Now()
	out, cmdErr := cmd.CombinedOutput()
	durationSec := time.Since(start).Seconds()

	breakdown := GateBreakdown{
		DurationSec:      durationSec,
		OutputLog:        string(out),
		TargetScopeClean: true,
	}

	var exitErr *exec.ExitError
	switch {
	case cmdErr == nil:
		breakdown.VerificationPassed = true
		breakdown.ExitCode = 0
	case errors.Is(ctx.Err(), context.Canceled):
		return breakdown, ctx.Err()
	case errors.Is(runCtx.Err(), context.DeadlineExceeded):
		breakdown.VerificationPassed = false
		breakdown.ExitCode = timeoutExitCode
		breakdown.ViolationNotes = append(breakdown.ViolationNotes,
			fmt.Sprintf("verification command timed out after %.2fs", durationSec))
	case errors.As(cmdErr, &exitErr):
		breakdown.VerificationPassed = false
		breakdown.ExitCode = exitErr.ExitCode()
		breakdown.ViolationNotes = append(breakdown.ViolationNotes,
			fmt.Sprintf("verification command failed with exit code %d", exitErr.ExitCode()))
	default:
		return breakdown, fmt.Errorf("execute verification command: %w", cmdErr)
	}

	if len(task.TargetFiles) > 0 {
		scopeNotes, scopeErr := m.targetScopeNotes(worktreePath, task.TargetFiles)
		if scopeErr != nil {
			breakdown.TargetScopeClean = false
			breakdown.ViolationNotes = append(breakdown.ViolationNotes,
				fmt.Sprintf("unable to verify target scope: %v", scopeErr))
		} else if len(scopeNotes) > 0 {
			breakdown.TargetScopeClean = false
			breakdown.ViolationNotes = append(breakdown.ViolationNotes, scopeNotes...)
		}
	}

	var auditTargets []string
	missingTarget := false
	if len(task.TargetFiles) > 0 {
		absRoot, absErr := filepath.Abs(worktreePath)
		if absErr != nil {
			return breakdown, fmt.Errorf("audit target files: %w: %s: %v", ErrInvalidWorktreeDir, worktreePath, absErr)
		}

		auditTargets = make([]string, 0, len(task.TargetFiles))
		for _, rel := range task.TargetFiles {
			if strings.TrimSpace(rel) == "" || filepath.IsAbs(rel) {
				auditTargets = append(auditTargets, rel)
				continue
			}
			fullPath := filepath.Join(absRoot, filepath.FromSlash(rel))
			relToRoot, relErr := filepath.Rel(absRoot, fullPath)
			if relErr != nil || relToRoot == ".." ||
				strings.HasPrefix(relToRoot, ".."+string(filepath.Separator)) {
				auditTargets = append(auditTargets, rel)
				continue
			}
			if _, statErr := os.Stat(fullPath); errors.Is(statErr, os.ErrNotExist) {
				breakdown.ViolationNotes = append(breakdown.ViolationNotes, "missing target file: "+rel)
				missingTarget = true
				continue
			}
			auditTargets = append(auditTargets, rel)
		}
	}

	zeroEmojis, dbcOK, importsOK, auditNotes, auditErr := AuditTargetFiles(worktreePath, task.Language, auditTargets)
	if auditErr != nil {
		return breakdown, fmt.Errorf("audit target files: %w", auditErr)
	}
	if missingTarget {
		dbcOK = false
	}
	breakdown.ZeroEmojis = zeroEmojis
	breakdown.DbCCompliant = dbcOK
	breakdown.AbsoluteImportsClean = importsOK
	breakdown.ViolationNotes = append(breakdown.ViolationNotes, auditNotes...)

	return breakdown, nil
}

// targetScopeNotes reports the worktree paths that fall outside the allowed scope.
//
// Pre-conditions: worktreePath is an existing git worktree directory; targetFiles is
// non-empty and holds slash-relative paths declared for the task.
//
// Post-conditions: Runs "git -C worktreePath status --porcelain=v1 -z -uall" under a
// fresh 10 second background context (so an expired verification context cannot break
// the probe), and returns one "out-of-scope file modified: <path>" note per changed or
// untracked path absent from the normalized targetFiles set, including rename and copy
// sources. Returns a non-nil error only when the status probe itself fails.
func (m WorktreeManager) targetScopeNotes(worktreePath string, targetFiles []string) ([]string, error) {
	statusCtx, cancel := context.WithTimeout(context.Background(), statusTimeout)
	defer cancel()

	cmd := exec.CommandContext(statusCtx, "git", "-C", worktreePath, "status", "--porcelain=v1", "-z", "-uall")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("git status %q: %w: %s", worktreePath, err, strings.TrimSpace(stderr.String()))
	}

	allowed := make(map[string]struct{}, len(targetFiles))
	for _, target := range targetFiles {
		allowed[filepath.ToSlash(filepath.Clean(target))] = struct{}{}
	}

	var notes []string
	violate := func(path string) {
		notes = append(notes, fmt.Sprintf("out-of-scope file modified: %s", path))
	}
	check := func(path string) {
		if _, ok := allowed[path]; !ok {
			violate(path)
		}
	}

	records := bytes.Split(out, []byte{0})
	for i := 0; i < len(records); i++ {
		record := records[i]
		if len(record) < 4 {
			continue
		}
		status := record[:2]
		check(filepath.ToSlash(filepath.Clean(string(record[3:]))))
		if isRenameOrCopy(status) && i+1 < len(records) {
			i++
			source := filepath.ToSlash(filepath.Clean(string(records[i])))
			if source != "" && source != "." {
				check(source)
			}
		}
	}

	return notes, nil
}

// isRenameOrCopy reports whether a porcelain v1 status pair denotes a rename or copy.
//
// Pre-conditions: status holds exactly the two status columns of a porcelain v1 record.
//
// Post-conditions: Returns true iff either column is 'R' or 'C'; otherwise false.
// Pure, no state touched.
func isRenameOrCopy(status []byte) bool {
	return status[0] == 'R' || status[0] == 'C' || status[1] == 'R' || status[1] == 'C'
}

// isSafeTrialID reports whether id is usable as a single worktree directory name.
//
// Pre-conditions: id is the caller-supplied trial identifier, possibly blank.
//
// Post-conditions: Returns true iff id is non-blank, is not "." or "..", contains no
// "/", "\", "..", or control rune (below U+0020 or U+007F), and equals its own
// filepath.Base; returns false otherwise. Pure, no state touched.
func isSafeTrialID(id string) bool {
	if strings.TrimSpace(id) == "" || id == "." || id == ".." {
		return false
	}
	if strings.Contains(id, "/") || strings.Contains(id, "\\") || strings.Contains(id, "..") {
		return false
	}
	for _, r := range id {
		if r < 0x20 || r == 0x7f {
			return false
		}
	}
	return filepath.Base(id) == id
}
