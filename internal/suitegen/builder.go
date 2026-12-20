// Package suitegen builds the deterministic, offline-verifiable Git seed
// repository used by the 30-task Go+Python benchmark suite.
//
// The seed repository is generated locally with no network access so that every
// task starts from a byte-for-byte reproducible commit. It contains Go fixtures
// (a go.mod for module example.com/benchseed plus package trees under internal/)
// and Python fixtures (a src/benchpy/ package with a tests/ directory). Fixtures
// are written in sorted path order with deterministic permissions and committed
// using a fixed author/committer identity and a fixed UTC timestamp, so the
// resulting HEAD commit SHA is stable across machines and runs.
package suitegen

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
)

const (
	// dirMode is the permission bits used for every directory created by the
	// builder, chosen to be independent of the caller's umask expectations.
	dirMode os.FileMode = 0o755
	// fileMode is the permission bits used for every fixture file written by the
	// builder; fixture files are plain non-executable sources.
	fileMode os.FileMode = 0o644
	// shaHexLen is the length of a Git SHA-1 object id in lowercase hex.
	shaHexLen = 40
	// seedCommitMessage is the fixed seed commit subject. It must never change,
	// otherwise the reproducible base commit SHA would differ between runs.
	seedCommitMessage = "chore(seed): initialize deterministic benchmark seed repository"
	// gitFallbackPath is used when the parent process has no PATH, so that the
	// git executable can still be resolved on conventional Unix locations.
	gitFallbackPath = "/usr/local/bin:/usr/bin:/bin"
)

// gitDeterministicEnv lists the environment entries that isolate the seed build
// from host git configuration and pin the commit metadata.
var gitDeterministicEnv = []string{
	"GIT_AUTHOR_NAME=benchseed-builder",
	"GIT_AUTHOR_EMAIL=benchseed@example.com",
	"GIT_COMMITTER_NAME=benchseed-builder",
	"GIT_COMMITTER_EMAIL=benchseed@example.com",
	"GIT_AUTHOR_DATE=2026-01-01T00:00:00Z",
	"GIT_COMMITTER_DATE=2026-01-01T00:00:00Z",
	"GIT_CONFIG_NOSYSTEM=1",
	"GIT_CONFIG_GLOBAL=/dev/null",
}

// ErrInvalidDestDir is the sentinel error returned when the caller supplies an
// unusable seed repository destination directory.
//
// Pre-conditions: N/A; this value is a package-level sentinel and is never
// constructed at run time.
//
// Post-conditions: Errors returned to callers of BuildSeedRepo wrap this value
// when destDir is blank, resolves to an existing regular file, or names a
// non-empty directory that cannot host a fresh git repository. Comparison via
// errors.Is(err, ErrInvalidDestDir) succeeds for every such failure.
var ErrInvalidDestDir = errors.New("invalid seed repository destination directory")

// ErrGitCommand is the sentinel error returned when an external git invocation
// fails while building the seed repository.
//
// Pre-conditions: N/A; this value is a package-level sentinel and is never
// constructed at run time.
//
// Post-conditions: Errors returned to callers of BuildSeedRepo wrap this value
// whenever a git subprocess (init, add, commit, rev-parse) exits non-zero, fails
// to start, or produces output that cannot be parsed. Comparison via
// errors.Is(err, ErrGitCommand) succeeds for every such failure.
var ErrGitCommand = errors.New("git command failed")

// BuildSeedRepo creates the deterministic seed Git repository at destDir and
// returns the 40-character lowercase hexadecimal SHA of its HEAD commit.
//
// Pre-conditions: ctx is non-nil and not already canceled or expired. destDir is
// a non-blank path that either does not exist yet or is an existing empty
// directory; it is never a regular file or a non-empty directory. The git
// executable is available on PATH, and no network access is required.
//
// Post-conditions: On success a git repository initialized with
// "git init -b main" exists at destDir, all Go fixtures (go.mod for module
// example.com/benchseed plus internal/{t01..t06,m13..m16,b21..b25}) and Python
// fixtures (src/benchpy/ plus tests/) returned by goFixtures() and pyFixtures()
// have been written in sorted path order with deterministic permissions, and
// everything is committed with a fixed author/committer identity and the fixed
// UTC timestamp 2026-01-01T00:00:00Z. The returned baseCommit is the 40-character
// lowercase hexadecimal HEAD commit SHA and is identical for identical fixture
// sets. On invalid inputs BuildSeedRepo returns "" and an error wrapping
// ErrInvalidDestDir, or ctx.Err() if ctx becomes canceled; on git execution
// failure it returns "" and an error wrapping ErrGitCommand. No partially built
// repository state is ever reported as success.
func BuildSeedRepo(ctx context.Context, destDir string) (baseCommit string, err error) {
	if err = prepareDestination(ctx, destDir); err != nil {
		return "", err
	}
	if err = materializeFixtures(destDir); err != nil {
		return "", err
	}
	return commitSeedRepository(ctx, destDir)
}

// prepareDestination validates ctx and destDir and guarantees destDir exists as
// an empty directory ready to host the seed repository.
//
// Pre-conditions: destDir is the caller-supplied destination path; ctx may be
// nil or already canceled, which are treated as input failures.
//
// Post-conditions: Returns nil only when destDir exists as a directory that
// contains no entries. Returns an error wrapping ErrInvalidDestDir when ctx is
// nil, destDir is blank, destDir cannot be stat'ed or created, destDir is not a
// directory, or destDir is not empty. Returns ctx.Err() unchanged when ctx is
// already canceled or expired.
func prepareDestination(ctx context.Context, destDir string) error {
	if ctx == nil {
		return fmt.Errorf("%w: context must not be nil", ErrInvalidDestDir)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if strings.TrimSpace(destDir) == "" {
		return fmt.Errorf("%w: destination directory must not be blank", ErrInvalidDestDir)
	}

	fi, err := os.Stat(destDir)
	switch {
	case errors.Is(err, os.ErrNotExist):
		if err := os.MkdirAll(destDir, dirMode); err != nil {
			return fmt.Errorf("%w: create %q: %v", ErrInvalidDestDir, destDir, err)
		}
		return nil
	case err != nil:
		return fmt.Errorf("%w: stat %q: %v", ErrInvalidDestDir, destDir, err)
	case !fi.IsDir():
		return fmt.Errorf("%w: %q is not a directory", ErrInvalidDestDir, destDir)
	}

	entries, err := os.ReadDir(destDir)
	if err != nil || len(entries) > 0 {
		return fmt.Errorf("%w: %q must be empty", ErrInvalidDestDir, destDir)
	}
	return nil
}

// materializeFixtures merges the Go and Python fixture tables and writes every
// fixture under destDir in sorted path order.
//
// Pre-conditions: destDir exists as a writable directory. goFixtures() and
// pyFixtures() return non-nil maps keyed by slash-separated relative paths.
//
// Post-conditions: Returns nil only after every fixture has been written with
// fileMode and its parent directories created with dirMode, in ascending path
// order, so the resulting tree is independent of map iteration order. Returns an
// error wrapping ErrInvalidDestDir when a key is empty, is not a clean
// slash-relative path, escapes destDir, or is declared by both fixture tables.
func materializeFixtures(destDir string) error {
	fixtures := make(map[string]string)
	for name, src := range map[string]map[string]string{
		"go":     goFixtures(),
		"python": pyFixtures(),
	} {
		for rel, content := range src {
			if _, dup := fixtures[rel]; dup {
				return fmt.Errorf("%w: duplicate fixture path %q in %s fixtures", ErrInvalidDestDir, rel, name)
			}
			fixtures[rel] = content
		}
	}

	paths := make([]string, 0, len(fixtures))
	for rel := range fixtures {
		paths = append(paths, rel)
	}
	slices.Sort(paths)

	for _, rel := range paths {
		target, err := fixtureTargetPath(destDir, rel)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(target), dirMode); err != nil {
			return fmt.Errorf("%w: create parent of %q: %v", ErrInvalidDestDir, rel, err)
		}
		if err := os.WriteFile(target, []byte(fixtures[rel]), fileMode); err != nil {
			return fmt.Errorf("%w: write %q: %v", ErrInvalidDestDir, rel, err)
		}
	}
	return nil
}

// fixtureTargetPath validates a fixture key and resolves it to an absolute path
// rooted at destDir.
//
// Pre-conditions: destDir is the seed destination path; rel is a candidate
// fixture key taken from a fixture table.
//
// Post-conditions: Returns the absolute path for rel on success. Returns an
// error wrapping ErrInvalidDestDir when rel is empty, absolute, backslash- or
// drive-qualified, not equal to path.Clean(rel) (so traversal, dot segments,
// empty and trailing elements are rejected), or resolves outside destDir.
func fixtureTargetPath(destDir, rel string) (string, error) {
	if rel == "" {
		return "", fmt.Errorf("%w: fixture path must not be empty", ErrInvalidDestDir)
	}
	if strings.ContainsRune(rel, '\\') || strings.ContainsRune(rel, ':') || strings.HasPrefix(rel, "/") {
		return "", fmt.Errorf("%w: fixture path %q must be slash-relative", ErrInvalidDestDir, rel)
	}
	if filepath.IsAbs(rel) {
		return "", fmt.Errorf("%w: fixture path %q must be relative", ErrInvalidDestDir, rel)
	}
	cleaned := path.Clean(rel)
	if cleaned != rel || cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return "", fmt.Errorf("%w: fixture path %q must be a clean relative path", ErrInvalidDestDir, rel)
	}

	root, err := filepath.Abs(destDir)
	if err != nil {
		return "", fmt.Errorf("%w: resolve %q: %v", ErrInvalidDestDir, destDir, err)
	}
	target := filepath.Join(root, filepath.FromSlash(cleaned))
	inside, err := filepath.Rel(root, target)
	if err != nil || inside == ".." || strings.HasPrefix(inside, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: fixture path %q escapes %q", ErrInvalidDestDir, rel, destDir)
	}
	return target, nil
}

// commitSeedRepository initializes a git repository at destDir and commits every
// materialized fixture with fixed metadata.
//
// Pre-conditions: destDir exists as a non-empty git-able directory containing the
// materialized fixtures; ctx is non-nil.
//
// Post-conditions: Returns the 40-character lowercase hexadecimal HEAD commit SHA
// after init -b main, local identity and gpgsign configuration, add --all, and a
// single seed commit performed with the deterministic git environment. Returns
// ctx.Err() when a git failure coincides with ctx cancellation or expiry, and an
// error wrapping ErrGitCommand otherwise, including the trimmed subprocess
// output. HEAD is always a full object id when nil is returned.
func commitSeedRepository(ctx context.Context, destDir string) (string, error) {
	steps := [][]string{
		{"init", "-b", "main"},
		{"config", "user.name", "benchseed-builder"},
		{"config", "user.email", "benchseed@example.com"},
		{"config", "commit.gpgsign", "false"},
		{"add", "--all"},
		{"commit", "-m", seedCommitMessage},
	}
	for _, args := range steps {
		if _, err := runGit(ctx, destDir, args...); err != nil {
			return "", err
		}
	}

	out, err := runGit(ctx, destDir, "rev-parse", "HEAD")
	if err != nil {
		return "", err
	}
	sha := strings.TrimSpace(out)
	if !isLowerHexSHA(sha) {
		return "", fmt.Errorf("%w: rev-parse HEAD returned %q, want %d lowercase hex characters",
			ErrGitCommand, sha, shaHexLen)
	}
	return sha, nil
}

// runGit executes git inside destDir with the deterministic environment.
//
// Pre-conditions: ctx is non-nil; destDir exists; args are git subcommand
// arguments and must not contain the leading "-C destDir" pair, which runGit
// prepends itself.
//
// Post-conditions: Returns the raw combined stdout and stderr of a successful
// invocation. Returns ctx.Err() when the command failed and ctx is canceled or
// expired; otherwise returns an error wrapping ErrGitCommand that names the
// arguments, the underlying failure, and the trimmed combined output.
func runGit(ctx context.Context, destDir string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", destDir}, args...)...)
	cmd.Env = gitEnvironment()

	out, err := cmd.CombinedOutput()
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return "", ctxErr
		}
		return "", fmt.Errorf("%w: git %v: %v: %s",
			ErrGitCommand, args, err, strings.TrimSpace(string(out)))
	}
	return string(out), nil
}

// gitEnvironment returns the environment handed to every git subprocess.
//
// Pre-conditions: none; it only reads the parent PATH.
//
// Post-conditions: Returns a slice containing a PATH entry (the inherited PATH,
// or gitFallbackPath when unset) followed by every entry in
// gitDeterministicEnv, so host system and global git configuration, and the
// author, committer and timestamps are fully pinned while git stays reachable.
func gitEnvironment() []string {
	env := make([]string, 0, len(gitDeterministicEnv)+1)
	if p := os.Getenv("PATH"); p != "" {
		env = append(env, "PATH="+p)
	} else {
		env = append(env, "PATH="+gitFallbackPath)
	}
	return append(env, gitDeterministicEnv...)
}

// isLowerHexSHA reports whether s is a full lowercase hexadecimal git object id.
//
// Pre-conditions: s is already whitespace-trimmed command output.
//
// Post-conditions: Returns true only when s has length shaHexLen and consists
// exclusively of characters in [0-9a-f]; abbreviated, uppercase or malformed
// output always yields false.
func isLowerHexSHA(s string) bool {
	if len(s) != shaHexLen {
		return false
	}
	for i := 0; i < len(s); i++ {
		if !isHexDigit(s[i]) {
			return false
		}
	}
	return true
}

// isHexDigit reports whether b is a lowercase hexadecimal digit.
//
// Pre-conditions: b is a byte from candidate SHA output.
//
// Post-conditions: Returns true exactly for [0-9a-f] and false for every other
// byte, including uppercase hex letters and separators.
func isHexDigit(b byte) bool {
	return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f')
}
