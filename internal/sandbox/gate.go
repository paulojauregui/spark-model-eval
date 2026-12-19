// Package sandbox provides the release-gate evaluation primitives used to audit
// generated task output inside a git worktree before it is accepted.
//
// The package exposes a small, side-effect-free contract surface: sentinel
// errors for invalid inputs, a GateBreakdown value type describing the outcome
// of a gate run, and the AuditTargetFiles scanner for source hygiene checks
// (emoji usage, Design-by-Contract annotations, relative imports).
package sandbox

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

var (
	// ErrInvalidWorktreeDir signals a blank or non-directory worktree path.
	//
	// Pre-conditions: Passed to AuditTargetFiles or Evaluate.
	// Post-conditions: Immutable sentinel matched with errors.Is.
	ErrInvalidWorktreeDir = errors.New("invalid worktree directory")

	// ErrPathTraversal signals a target file path escaping the worktree root.
	//
	// Pre-conditions: A target file path is resolved relative to worktreeDir.
	// Post-conditions: Immutable sentinel matched with errors.Is.
	ErrPathTraversal = errors.New("target file path escapes worktree")
)

// sourceExtensions lists the file extensions whose non-test files must carry
// Design-by-Contract annotations.
//
// Pre-conditions: Read only; never mutated at runtime.
// Post-conditions: Contains exactly ".go", ".py", and ".rs", lowercased.
var sourceExtensions = map[string]bool{
	".go": true,
	".py": true,
	".rs": true,
}

// pythonRelativeImportRe matches a Python relative import at the start of a
// line, ignoring leading indentation.
//
// Pre-conditions: Applied to a single source line via MatchString.
// Post-conditions: Matches lines such as "from . import x" and
// "    from ..pkg.mod import y"; never matches absolute imports.
var pythonRelativeImportRe = regexp.MustCompile(`(?m)^\s*from\s+\.`)

// GateBreakdown is the immutable record of a single gate evaluation run.
//
// Pre-conditions: Produced by an Evaluate invocation over an existing worktree
// whose target files were audited; each boolean reflects one independent check
// and ExitCode and DurationSec mirror the underlying verification command.
//
// Post-conditions: Value type safe to copy. AllPassed reports the aggregate
// verdict; ViolationNotes and OutputLog are emoji-free diagnostic payloads and
// are omitted from JSON when empty.
type GateBreakdown struct {
	VerificationPassed   bool     `json:"verification_passed"`
	ZeroEmojis           bool     `json:"zero_emojis"`
	DbCCompliant         bool     `json:"dbc_compliant"`
	AbsoluteImportsClean bool     `json:"absolute_imports_clean"`
	TargetScopeClean     bool     `json:"target_scope_clean"`
	ExitCode             int      `json:"exit_code"`
	DurationSec          float64  `json:"duration_sec"`
	ViolationNotes       []string `json:"violation_notes,omitempty"`
	OutputLog            string   `json:"output_log,omitempty"`
}

// AllPassed reports whether every gate check succeeded.
//
// Pre-conditions: None; g is a value receiver and may be the zero GateBreakdown.
//
// Post-conditions: Returns true iff all 5 booleans (VerificationPassed,
// ZeroEmojis, DbCCompliant, AbsoluteImportsClean, TargetScopeClean) are true;
// otherwise false. Mutates no state and returns no error.
func (g GateBreakdown) AllPassed() bool {
	return g.VerificationPassed && g.ZeroEmojis && g.DbCCompliant &&
		g.AbsoluteImportsClean && g.TargetScopeClean
}

// AuditTargetFiles scans the named target files for source hygiene violations.
//
// Pre-conditions: worktreeDir is a non-blank existing directory; each entry in
// targetFiles is a relative path within worktreeDir (no path traversal)
// referring to a readable file; language names the task language (for example
// "go" or "python").
//
// Post-conditions: When targetFiles is empty, returns (true, true, true, nil,
// nil). Otherwise scans each target file for (a) zero emoji runes in Unicode
// ranges U+1F300..U+1FAFF, U+2600..U+27BF, and U+FE0F, (b) both
// "Pre-conditions:" and "Post-conditions:" present in non-test source files
// (excluding *_test.go, *_test.py, test_*.py, and non-source files), and (c)
// zero relative imports matching ^\s*from\s+\. in Python files (.py files or
// language == "python"). Appends descriptive, emoji-free messages to notes for
// each violation found. Returns wrapped ErrInvalidWorktreeDir or
// ErrPathTraversal or OS read errors on invalid inputs.
func AuditTargetFiles(worktreeDir string, language string, targetFiles []string) (zeroEmojis bool, dbcOK bool, importsOK bool, notes []string, err error) {
	if strings.TrimSpace(worktreeDir) == "" {
		return false, false, false, nil, fmt.Errorf("%w: path must not be blank", ErrInvalidWorktreeDir)
	}
	fi, statErr := os.Stat(worktreeDir)
	if statErr != nil || !fi.IsDir() {
		return false, false, false, nil, fmt.Errorf("%w: %s", ErrInvalidWorktreeDir, worktreeDir)
	}
	if len(targetFiles) == 0 {
		return true, true, true, nil, nil
	}

	absRoot, absErr := filepath.Abs(worktreeDir)
	if absErr != nil {
		return false, false, false, nil, fmt.Errorf("%w: %s: %v", ErrInvalidWorktreeDir, worktreeDir, absErr)
	}

	zeroEmojis, dbcOK, importsOK = true, true, true

	for _, rel := range targetFiles {
		if strings.TrimSpace(rel) == "" || filepath.IsAbs(rel) {
			return false, false, false, nil, fmt.Errorf("%w: %q", ErrPathTraversal, rel)
		}
		fullPath := filepath.Join(absRoot, filepath.FromSlash(rel))
		relToRoot, relErr := filepath.Rel(absRoot, fullPath)
		if relErr != nil || relToRoot == ".." ||
			strings.HasPrefix(relToRoot, ".."+string(filepath.Separator)) {
			return false, false, false, nil, fmt.Errorf("%w: %q", ErrPathTraversal, rel)
		}

		data, readErr := os.ReadFile(fullPath)
		if readErr != nil {
			return false, false, false, nil, fmt.Errorf("read target file %q: %w", rel, readErr)
		}

		content := string(data)
		lines := strings.Split(content, "\n")
		base := filepath.Base(filepath.FromSlash(rel))
		ext := strings.ToLower(filepath.Ext(base))

		for i, line := range lines {
			for _, r := range line {
				if isEmojiRune(r) {
					zeroEmojis = false
					notes = append(notes, fmt.Sprintf("emoji rune U+%04X detected in %s:%d", r, rel, i+1))
				}
			}
		}

		if sourceExtensions[ext] && !isTestSourceFile(base, ext) {
			if !strings.Contains(content, "Pre-conditions:") {
				dbcOK = false
				notes = append(notes, fmt.Sprintf("missing Pre-conditions: in %s", rel))
			}
			if !strings.Contains(content, "Post-conditions:") {
				dbcOK = false
				notes = append(notes, fmt.Sprintf("missing Post-conditions: in %s", rel))
			}
		}

		if ext == ".py" || isPythonLanguage(language) {
			for i, line := range lines {
				if pythonRelativeImportRe.MatchString(line) {
					importsOK = false
					notes = append(notes, fmt.Sprintf("relative Python import detected in %s:%d", rel, i+1))
				}
			}
		}
	}

	return zeroEmojis, dbcOK, importsOK, notes, nil
}

// isPythonLanguage reports whether the declared task language is Python.
//
// Pre-conditions: language is the task language label, possibly blank or mixed
// case (for example "python", "Python", "py").
//
// Post-conditions: Returns true for the accepted Python labels ("python",
// "py", case-insensitive) and false otherwise, including for blank input.
// Pure, no state touched.
func isPythonLanguage(language string) bool {
	switch strings.ToLower(strings.TrimSpace(language)) {
	case "python", "py":
		return true
	default:
		return false
	}
}

// isEmojiRune reports whether r belongs to one of the audited emoji planes.
//
// Pre-conditions: r is any valid Unicode code point, including values produced
// by range iteration over a string.
//
// Post-conditions: Returns true iff r is in U+1F300..U+1FAFF, U+2600..U+27BF,
// or equals U+FE0F; all other runes return false. Pure, no state touched.
func isEmojiRune(r rune) bool {
	return (r >= 0x1F300 && r <= 0x1FAFF) || (r >= 0x2600 && r <= 0x27BF) || r == 0xFE0F
}

// isTestSourceFile reports whether base names a language test file that is
// exempt from the Design-by-Contract marker requirement.
//
// Pre-conditions: base is a file name (no directory separators); ext is its
// lowercased extension including the leading dot.
//
// Post-conditions: Returns true for *_test.go, *_test.py, and test_*.py names;
// false for every other name. Pure, no state touched.
func isTestSourceFile(base, ext string) bool {
	if strings.HasSuffix(base, "_test.go") {
		return true
	}
	if strings.HasSuffix(base, "_test.py") {
		return true
	}
	return ext == ".py" && strings.HasPrefix(base, "test_")
}
