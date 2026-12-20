package report

import (
	"fmt"
	"strings"
)

// untitledExperimentName is the fallback heading text used when the caller
// supplies a blank (or whitespace-only) experiment name.
const untitledExperimentName = "Untitled Experiment"

// Placeholder sentences emitted for sections that received no rows.
const (
	noAggregatesNote = "_No profile aggregates recorded._"
	noVerdictsNote   = "_No hypothesis verdicts recorded._"
)

// RenderMarkdownReport renders a deterministic GitHub-Flavored Markdown report
// describing an experiment's per-profile aggregates and hypothesis verdicts.
//
// The output is intended to be byte-for-byte reproducible for identical
// inputs so that reports can be diffed, checksummed, and committed alongside
// the experiment artifacts they describe.
//
// Pre-conditions:
//   - experimentName may be any string; a blank or whitespace-only value
//     defaults to "Untitled Experiment" in the rendered heading.
//   - aggregates may be nil or empty; it is only read and is never mutated.
//   - verdicts may be nil or empty; it is only read and is never mutated.
//   - The caller retains ownership of both slices and their elements.
//
// Post-conditions:
//   - Returns a deterministic GitHub-Flavored Markdown document containing
//     zero emojis.
//   - The document opens with a single top-level heading of the form
//     "# Experiment Report: <name>".
//   - A "## Profile Aggregates" section holds a GFM table over aggregates, or
//     a placeholder note when aggregates is nil or empty.
//   - A "## Hypothesis Verdicts" section holds a GFM table over verdicts using
//     the labels "SUPPORTED" and "NOT SUPPORTED", or a placeholder note when
//     verdicts is nil or empty.
//   - Pipe and newline characters appearing inside table cell values are
//     escaped so that no cell can break the surrounding table structure.
//   - The returned string always ends with a trailing newline.
//   - No input slice, and no element of either slice, is modified.
func RenderMarkdownReport(experimentName string, aggregates []ProfileAggregate, verdicts []HypothesisVerdict) string {
	var out strings.Builder

	out.WriteString("# Experiment Report: ")
	out.WriteString(normalizeExperimentName(experimentName))
	out.WriteString("\n\n")

	out.WriteString("## Profile Aggregates\n\n")
	if len(aggregates) == 0 {
		out.WriteString(noAggregatesNote)
		out.WriteString("\n\n")
	} else {
		out.WriteString("| Profile | Model | Tasks | Trials | Pass@1 | Pass@3 | Median TTG (s) | " +
			"Mean Output Tokens | Mean Reasoning Ratio | Mean Decode (tok/s) | Mean Tok/Step | " +
			"Peak Mem (GiB) | Min Avail Mem (GiB) |\n")
		out.WriteString("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | " +
			"---: | ---: | ---: |\n")
		for i := range aggregates {
			a := aggregates[i]
			fmt.Fprintf(&out, "| %s | %s | %d | %d | %.1f%% | %.1f%% | %.2f | %.1f | %.1f%% | %.2f | %.2f | %.2f | %.2f |\n",
				escapeMarkdownCell(a.ProfileID),
				escapeMarkdownCell(a.ModelID),
				a.Tasks,
				a.Trials,
				a.PassAt1*100,
				a.PassAt3*100,
				a.MedianTimeToGreenSec,
				a.MeanOutputTokens,
				a.MeanReasoningRatio*100,
				a.MeanDecodeTokPerSec,
				a.MeanTokensPerStep,
				a.PeakMemUsedGiB,
				a.MinMemAvailableGiB,
			)
		}
		out.WriteString("\n")
	}

	out.WriteString("## Hypothesis Verdicts\n\n")
	if len(verdicts) == 0 {
		out.WriteString(noVerdictsNote)
		out.WriteString("\n")
		return out.String()
	}

	out.WriteString("| ID | Hypothesis | Verdict | Effect Size | P-Value | Summary |\n")
	out.WriteString("| :--- | :--- | :--- | ---: | ---: | :--- |\n")
	for i := range verdicts {
		v := verdicts[i]
		verdictLabel := "NOT SUPPORTED"
		if v.Supported {
			verdictLabel = "SUPPORTED"
		}
		fmt.Fprintf(&out, "| %s | %s | %s | %.4f | %.4f | %s |\n",
			escapeMarkdownCell(v.ID),
			escapeMarkdownCell(v.Title),
			verdictLabel,
			v.EffectSize,
			v.PValue,
			escapeMarkdownCell(v.Summary),
		)
	}
	return out.String()
}

// escapeMarkdownCell renders raw as the content of a single GFM table cell.
//
// Pre-conditions: raw may be any string, including the empty string, and is
// never mutated (strings are immutable value copies in Go).
//
// Post-conditions: Returns a string free of carriage returns, line feeds and
// leading or trailing whitespace, in which every literal pipe character is
// escaped as `\|`; the result therefore never breaks out of, nor spans
// multiple rows of, the table row that embeds it.
func escapeMarkdownCell(raw string) string {
	cell := strings.ReplaceAll(raw, "\r\n", " ")
	cell = strings.ReplaceAll(cell, "\n", " ")
	cell = strings.ReplaceAll(cell, "\r", " ")
	cell = strings.ReplaceAll(cell, "|", `\|`)
	return strings.TrimSpace(cell)
}

// normalizeExperimentName trims surrounding whitespace from name and falls
// back to untitledExperimentName when the result is empty.
//
// Pre-conditions: name may be any string, including the empty string.
//
// Post-conditions: Returns a non-empty string free of leading and trailing
// whitespace and free of carriage returns and line feeds, so that it always
// renders as a single Markdown heading line.
func normalizeExperimentName(name string) string {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" {
		return untitledExperimentName
	}
	trimmed = strings.ReplaceAll(trimmed, "\r\n", " ")
	trimmed = strings.ReplaceAll(trimmed, "\n", " ")
	trimmed = strings.ReplaceAll(trimmed, "\r", " ")
	return strings.TrimSpace(trimmed)
}
