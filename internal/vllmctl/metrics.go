// Package vllmctl parses vLLM operational telemetry and chat completion
// payloads used by the spark-model-eval harness: Prometheus speculative
// decoding and latency samples, snapshot deltas, and reasoning-trace
// extraction.
package vllmctl

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Recognized vLLM Prometheus metric names and exposition-format tokens.
const (
	metricNumDrafts            = "vllm:spec_decode_num_drafts_total"
	metricNumDraftTokens       = "vllm:spec_decode_num_draft_tokens_total"
	metricNumAcceptedTokens    = "vllm:spec_decode_num_accepted_tokens_total"
	metricAcceptedTokensPerPos = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
	metricDraftTokensPerPos    = "vllm:spec_decode_num_draft_tokens_per_pos_total"
	metricTTFTCount            = "vllm:time_to_first_token_seconds_count"
	metricTTFTSum              = "vllm:time_to_first_token_seconds_sum"
	metricTPOTCount            = "vllm:time_per_output_token_seconds_count"
	metricTPOTSum              = "vllm:time_per_output_token_seconds_sum"
	createdSuffix              = "_created"
	positionLabel              = "position"
	earlyPosLowerBound         = 0
	earlyPosUpperBound         = 7
)

var (
	// ErrMalformedPrometheusMetric signals a recognized vLLM Prometheus sample
	// line whose label block, required position label, or numeric value cannot
	// be parsed.
	//
	// Pre-conditions: Returned by ParsePrometheusMetrics when inspecting raw
	// Prometheus text exposition input.
	// Post-conditions: Immutable sentinel comparable via errors.Is; callers can
	// distinguish syntax/value errors from valid empty scrapes.
	ErrMalformedPrometheusMetric = errors.New("vllmctl: malformed prometheus metric line")
)

// SpecDecodeSnapshot holds raw cumulative counter and histogram sums scraped
// from a vLLM Prometheus /metrics endpoint at a single point in time.
//
// Pre-conditions: Constructed directly or returned by ParsePrometheusMetrics.
// Map fields may be nil when zero-initialized by callers, and are always
// initialized non-nil by ParsePrometheusMetrics.
// Post-conditions: All counter and sum fields represent cumulative non-negative
// readings from the scraped vLLM instance; AcceptedByPos and DraftByPos map
// zero-based draft token positions to their cumulative counts.
type SpecDecodeSnapshot struct {
	NumDrafts         float64
	NumDraftTokens    float64
	NumAcceptedTokens float64
	AcceptedByPos     map[int]float64
	DraftByPos        map[int]float64
	TTFTCount         float64
	TTFTSumSec        float64
	TPOTCount         float64
	TPOTSumSec        float64
}

// SpecDecodeDelta holds non-negative counter deltas and derived speculative
// decoding and latency metrics computed across two SpecDecodeSnapshot readings.
//
// Pre-conditions: Produced by ComputeMetricsDelta(before, after).
// Post-conditions: All fields are non-negative and finite. AcceptanceRate is
// AcceptedTokens/DraftTokens (0 when DraftTokens == 0). MeanTokensPerStep is
// 1 + AcceptedTokens/DraftSteps (0 when DraftSteps == 0). EarlyPosShare0To7 is
// sum(pos 0..7 accepted deltas)/AcceptedTokens (0 when AcceptedTokens == 0).
// MeanTTFTMs and MeanTPOTMs are mean latencies in milliseconds (0 when their
// respective count delta is 0).
type SpecDecodeDelta struct {
	DraftSteps        float64
	DraftTokens       float64
	AcceptedTokens    float64
	AcceptanceRate    float64
	MeanTokensPerStep float64
	EarlyPosShare0To7 float64
	MeanTTFTMs        float64
	MeanTPOTMs        float64
}

// ChatChoiceMessage models an OpenAI-compatible chat completion message emitted
// by vLLM across both vLLM 0.36+ (reasoning) and legacy (reasoning_content)
// schemas.
//
// Pre-conditions: Populated via JSON unmarshaling of a chat completion choice
// message or direct struct literal construction.
// Post-conditions: Preserves role, final assistant content, and raw reasoning
// fields without mutating whitespace or encoding.
type ChatChoiceMessage struct {
	Role             string `json:"role"`
	Content          string `json:"content"`
	Reasoning        string `json:"reasoning"`
	ReasoningContent string `json:"reasoning_content"`
}

// ParsePrometheusMetrics parses vLLM speculative decoding counters and latency
// histogram summaries from raw Prometheus text exposition format.
//
// Pre-conditions: raw is a UTF-8 string containing zero or more lines in
// Prometheus text exposition format (0.0.4 / OpenMetrics). Empty strings,
// # comment lines, *_created timestamp lines, and unrecognized metric names
// are valid and ignored.
// Post-conditions: On success, returns a SpecDecodeSnapshot with non-nil
// AcceptedByPos and DraftByPos maps aggregating:
//   - vllm:spec_decode_num_drafts_total
//   - vllm:spec_decode_num_draft_tokens_total
//   - vllm:spec_decode_num_accepted_tokens_total
//   - vllm:spec_decode_num_accepted_tokens_per_pos_total{...,position="N"}
//   - vllm:spec_decode_num_draft_tokens_per_pos_total{...,position="N"}
//   - vllm:time_to_first_token_seconds_count
//   - vllm:time_to_first_token_seconds_sum
//   - vllm:time_per_output_token_seconds_count
//   - vllm:time_per_output_token_seconds_sum
//
// Returns a zero snapshot and an error wrapping ErrMalformedPrometheusMetric
// if any recognized target metric line has malformed labels, a missing or
// negative/non-integer position label on per-pos metrics, or a missing,
// non-numeric, NaN, or infinite sample value.
func ParsePrometheusMetrics(raw string) (SpecDecodeSnapshot, error) {
	snapshot := SpecDecodeSnapshot{
		AcceptedByPos: make(map[int]float64),
		DraftByPos:    make(map[int]float64),
	}
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, rest := splitMetricName(line)
		if !isTargetMetric(name) {
			continue
		}
		labels, sample, err := parseLabelBlock(rest)
		if err != nil {
			return SpecDecodeSnapshot{}, fmt.Errorf("%w: metric %q: %v", ErrMalformedPrometheusMetric, name, err)
		}
		value, err := parseSampleValue(sample, name)
		if err != nil {
			return SpecDecodeSnapshot{}, err
		}
		if err := accumulateSample(&snapshot, name, labels, value); err != nil {
			return SpecDecodeSnapshot{}, err
		}
	}
	return snapshot, nil
}

// ComputeMetricsDelta computes non-negative counter deltas and derived
// speculative decoding efficiency and latency metrics between before and after
// snapshots.
//
// Pre-conditions: before and after are SpecDecodeSnapshot values (nil maps are
// permitted and treated as empty). Counters that decreased between before and
// after (e.g., due to a server restart) are clamped to zero delta.
// Post-conditions: Returns a SpecDecodeDelta where all fields are >= 0 and
// finite:
//   - DraftSteps, DraftTokens, AcceptedTokens are non-negative deltas.
//   - AcceptanceRate = AcceptedTokens / DraftTokens (0 when DraftTokens == 0).
//   - MeanTokensPerStep = 1 + AcceptedTokens/DraftSteps (0 when DraftSteps == 0).
//   - EarlyPosShare0To7 = sum(non-negative delta of AcceptedByPos[0..7]) / AcceptedTokens (0 when AcceptedTokens == 0).
//   - MeanTTFTMs = (delta TTFTSumSec / delta TTFTCount) * 1000 (0 when delta TTFTCount == 0).
//   - MeanTPOTMs = (delta TPOTSumSec / delta TPOTCount) * 1000 (0 when delta TPOTCount == 0).
func ComputeMetricsDelta(before, after SpecDecodeSnapshot) SpecDecodeDelta {
	delta := SpecDecodeDelta{
		DraftSteps:     nonNegDelta(before.NumDrafts, after.NumDrafts),
		DraftTokens:    nonNegDelta(before.NumDraftTokens, after.NumDraftTokens),
		AcceptedTokens: nonNegDelta(before.NumAcceptedTokens, after.NumAcceptedTokens),
	}
	if delta.DraftTokens > 0 {
		delta.AcceptanceRate = delta.AcceptedTokens / delta.DraftTokens
	}
	if delta.DraftSteps > 0 {
		delta.MeanTokensPerStep = 1.0 + delta.AcceptedTokens/delta.DraftSteps
	}
	var earlyAccepted float64
	for pos := earlyPosLowerBound; pos <= earlyPosUpperBound; pos++ {
		earlyAccepted += nonNegDelta(before.AcceptedByPos[pos], after.AcceptedByPos[pos])
	}
	if delta.AcceptedTokens > 0 {
		delta.EarlyPosShare0To7 = earlyAccepted / delta.AcceptedTokens
	}
	if ttftCount := nonNegDelta(before.TTFTCount, after.TTFTCount); ttftCount > 0 {
		ttftSum := nonNegDelta(before.TTFTSumSec, after.TTFTSumSec)
		delta.MeanTTFTMs = meanLatencyMs(ttftSum, ttftCount)
	}
	if tpotCount := nonNegDelta(before.TPOTCount, after.TPOTCount); tpotCount > 0 {
		tpotSum := nonNegDelta(before.TPOTSumSec, after.TPOTSumSec)
		delta.MeanTPOTMs = meanLatencyMs(tpotSum, tpotCount)
	}
	return delta
}

// ExtractReasoningText returns the reasoning trace from an OpenAI-compatible
// chat completion message across vLLM schema versions.
//
// Pre-conditions: msg is any ChatChoiceMessage value.
// Post-conditions: Returns msg.Reasoning verbatim when msg.Reasoning != "";
// otherwise returns msg.ReasoningContent verbatim (empty string if both are
// empty). Does not mutate msg.
func ExtractReasoningText(msg ChatChoiceMessage) string {
	if msg.Reasoning != "" {
		return msg.Reasoning
	}
	return msg.ReasoningContent
}

// isTargetMetric reports whether name is one of the nine recognized vLLM
// samples (never an OpenMetrics *_created companion series).
//
// Pre-conditions: name is a whitespace- and label-free metric name.
// Post-conditions: Returns true only for the nine target metric names.
func isTargetMetric(name string) bool {
	if strings.HasSuffix(name, createdSuffix) {
		return false
	}
	switch name {
	case metricNumDrafts, metricNumDraftTokens, metricNumAcceptedTokens,
		metricAcceptedTokensPerPos, metricDraftTokensPerPos,
		metricTTFTCount, metricTTFTSum, metricTPOTCount, metricTPOTSum:
		return true
	default:
		return false
	}
}

// splitMetricName separates the leading metric name from the remainder of a
// sample line.
//
// Pre-conditions: line is a non-empty, whitespace-trimmed sample line.
// Post-conditions: Returns the name up to the first '{', ' ', or '\t' plus the
// untouched remainder (empty when the name spans the whole line).
func splitMetricName(line string) (name, rest string) {
	name = line
	for i := 0; i < len(line); i++ {
		if line[i] == '{' || line[i] == ' ' || line[i] == '\t' {
			return line[:i], line[i:]
		}
	}
	return name, ""
}

// parseLabelBlock parses an optional Prometheus label block.
//
// Pre-conditions: in begins with the character immediately after the metric
// name, either '{', whitespace, or empty. Quoted values may contain spaces,
// commas, slashes, and backslash escapes (\", \\, \n).
// Post-conditions: On success returns the parsed labels (nil when no block was
// present) plus the remainder after the closing '}'. On failure returns an
// error describing unclosed blocks or invalid key/value syntax.
func parseLabelBlock(in string) (map[string]string, string, error) {
	if in == "" || in[0] != '{' {
		return nil, in, nil
	}
	var labels map[string]string
	i := 1
	for {
		i = skipLabelSpace(in, i)
		if i >= len(in) {
			return nil, "", errors.New("unclosed label block")
		}
		if in[i] == '}' {
			return labels, in[i+1:], nil
		}
		key, next, err := readLabelKey(in, i)
		if err != nil {
			return nil, "", err
		}
		i = skipLabelSpace(in, next)
		if i >= len(in) || in[i] != '=' {
			return nil, "", fmt.Errorf("label %q missing '='", key)
		}
		i = skipLabelSpace(in, i+1)
		if i >= len(in) || in[i] != '"' {
			return nil, "", fmt.Errorf("label %q value is not double quoted", key)
		}
		value, next, err := readQuotedValue(in, i)
		if err != nil {
			return nil, "", err
		}
		if labels == nil {
			labels = make(map[string]string, 2)
		}
		labels[key] = value
		i = skipLabelSpace(in, next)
		if i >= len(in) {
			return nil, "", errors.New("unclosed label block")
		}
		switch in[i] {
		case ',':
			i++
		case '}':
			return labels, in[i+1:], nil
		default:
			return nil, "", fmt.Errorf("unexpected %q after label %q", in[i], key)
		}
	}
}

// readLabelKey reads an unquoted label key starting at index i.
//
// Pre-conditions: 0 <= i < len(in) and in[i] begins a key (not '}' or ',').
// Post-conditions: Returns the key and the index of the first delimiter
// character, or an error when the key is empty or the input is exhausted.
func readLabelKey(in string, i int) (string, int, error) {
	start := i
	for i < len(in) {
		c := in[i]
		if c == '=' || c == ',' || c == '}' || c == ' ' || c == '\t' {
			break
		}
		i++
	}
	if i == start {
		if i >= len(in) {
			return "", 0, errors.New("unclosed label block")
		}
		return "", 0, fmt.Errorf("unexpected %q in label block", in[i])
	}
	return in[start:i], i, nil
}

// readQuotedValue reads a double-quoted label value starting at index i.
//
// Pre-conditions: in[i] == '"' opens the value.
// Post-conditions: Returns the unescaped value and the index just past the
// closing quote, or an error when the quote is never closed. Recognized
// escapes: \" , \\ , \n (and any other escaped literal is passed through).
func readQuotedValue(in string, i int) (string, int, error) {
	var b strings.Builder
	for i++; i < len(in); {
		switch c := in[i]; c {
		case '\\':
			if i+1 >= len(in) {
				return "", 0, errors.New("dangling escape in label value")
			}
			switch escaped := in[i+1]; escaped {
			case 'n':
				b.WriteByte('\n')
			case 't':
				b.WriteByte('\t')
			default:
				b.WriteByte(escaped)
			}
			i += 2
		case '"':
			return b.String(), i + 1, nil
		default:
			b.WriteByte(c)
			i++
		}
	}
	return "", 0, errors.New("unterminated label value")
}

// skipLabelSpace returns the index of the first non-space character at or
// after i, tolerating horizontal whitespace around keys, '=', and separators.
//
// Pre-conditions: 0 <= i <= len(in).
// Post-conditions: Returns i advanced past ' ' and '\t' characters only.
func skipLabelSpace(in string, i int) int {
	for i < len(in) && (in[i] == ' ' || in[i] == '\t') {
		i++
	}
	return i
}

// parseSampleValue parses the sample value token of a target metric line.
//
// Pre-conditions: rest is the text following the metric name or label block;
// name is the target metric name used for diagnostics. Optional trailing
// Prometheus timestamps are tolerated.
// Post-conditions: Returns the parsed finite float, or an error wrapping
// ErrMalformedPrometheusMetric when the token is absent, non-numeric, NaN, or
// infinite.
func parseSampleValue(rest, name string) (float64, error) {
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return 0, malformedf("metric %q: missing sample value", name)
	}
	value, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0, malformedf("metric %q: invalid sample value %q", name, fields[0])
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return 0, malformedf("metric %q: non-finite sample value %q", name, fields[0])
	}
	return value, nil
}

// accumulateSample adds one parsed sample to the snapshot.
//
// Pre-conditions: snapshot has non-nil AcceptedByPos and DraftByPos maps, name
// satisfies isTargetMetric, labels holds the parsed label block, and value is
// finite.
// Post-conditions: Adds value to the matching cumulative field, aggregating
// repeated series (for example multiple engines) by addition. Per-position
// metrics require an integer position label >= 0, otherwise an error wrapping
// ErrMalformedPrometheusMetric is returned and the snapshot must be discarded.
func accumulateSample(snapshot *SpecDecodeSnapshot, name string, labels map[string]string, value float64) error {
	switch name {
	case metricNumDrafts:
		snapshot.NumDrafts += value
	case metricNumDraftTokens:
		snapshot.NumDraftTokens += value
	case metricNumAcceptedTokens:
		snapshot.NumAcceptedTokens += value
	case metricAcceptedTokensPerPos:
		pos, err := positionFromLabels(labels, name)
		if err != nil {
			return err
		}
		snapshot.AcceptedByPos[pos] += value
	case metricDraftTokensPerPos:
		pos, err := positionFromLabels(labels, name)
		if err != nil {
			return err
		}
		snapshot.DraftByPos[pos] += value
	case metricTTFTCount:
		snapshot.TTFTCount += value
	case metricTTFTSum:
		snapshot.TTFTSumSec += value
	case metricTPOTCount:
		snapshot.TPOTCount += value
	case metricTPOTSum:
		snapshot.TPOTSumSec += value
	}
	return nil
}

// positionFromLabels extracts the required draft position label.
//
// Pre-conditions: labels are the parsed labels of a per-position target metric
// line; name is that metric's name.
// Post-conditions: Returns the non-negative integer position, or an error
// wrapping ErrMalformedPrometheusMetric when the label is absent, non-integer,
// or negative.
func positionFromLabels(labels map[string]string, name string) (int, error) {
	raw, ok := labels[positionLabel]
	if !ok {
		return 0, malformedf("metric %q: missing %q label", name, positionLabel)
	}
	pos, err := strconv.Atoi(raw)
	if err != nil {
		return 0, malformedf("metric %q: non-integer %q label %q", name, positionLabel, raw)
	}
	if pos < 0 {
		return 0, malformedf("metric %q: negative %q label %d", name, positionLabel, pos)
	}
	return pos, nil
}

// nonNegDelta returns the forward growth of a cumulative counter.
//
// Pre-conditions: beforeVal and afterVal are cumulative readings of the same
// series.
// Post-conditions: Returns afterVal-beforeVal when that difference is strictly
// positive and finite; otherwise 0 (covering counter resets, equal readings,
// and NaN or infinite inputs).
func nonNegDelta(beforeVal, afterVal float64) float64 {
	diff := afterVal - beforeVal
	if !(diff > 0) || math.IsNaN(diff) || math.IsInf(diff, 0) {
		return 0
	}
	return diff
}

// meanLatencyMs converts a summed-seconds/count pair into mean milliseconds.
//
// Pre-conditions: sumSec and count are finite and count > 0.
// Post-conditions: Returns (sumSec/count)*1000 in milliseconds.
func meanLatencyMs(sumSec, count float64) float64 {
	return (sumSec / count) * 1000.0
}

// malformedf builds a parser error attributed to ErrMalformedPrometheusMetric.
//
// Pre-conditions: format is a fmt.Sprintf format string and args match it.
// Post-conditions: Returns an error such that errors.Is(err,
// ErrMalformedPrometheusMetric) is true while preserving the detail message.
func malformedf(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrMalformedPrometheusMetric, fmt.Sprintf(format, args...))
}
