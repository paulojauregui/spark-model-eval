// Package report aggregates per-trial execution evidence into profile-level
// metrics and evaluates the registered benchmark hypotheses (H1-H4) against
// paired trial records.
//
// All declarations in this file are specified Design-by-Contract style: every
// exported symbol and helper carries explicit Pre-conditions and
// Post-conditions that the black-box tests in internal/report assert.
package report

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/paulojauregui/spark-model-eval/internal/bridge"
	"github.com/paulojauregui/spark-model-eval/internal/manifest"
	"github.com/paulojauregui/spark-model-eval/internal/sandbox"
	"github.com/paulojauregui/spark-model-eval/internal/stats"
	"github.com/paulojauregui/spark-model-eval/internal/vllmctl"
)

// Thresholds and identifiers shared by the aggregation and hypothesis layers.
//
// Pre-conditions: callers must treat the contention values as opaque,
// comparable identifiers and the numeric values as read-only decision
// thresholds; no alternate spelling or tuning at call sites is permitted.
//
// Post-conditions: the contention tokens are non-empty, lowercase, distinct
// ASCII strings; every numeric threshold is finite and strictly positive;
// floatEps is many orders of magnitude below any reported metric magnitude.
const (
	// ContentionIsolated marks trials executed with exclusive access to the
	// GPU, host memory, and engine cores (no co-resident workload).
	ContentionIsolated = "isolated"
	// ContentionCoResident marks trials executed while a second workload
	// shares the same GPU and host cores, inducing contention noise.
	ContentionCoResident = "co_resident"

	// passAt3Cutoff is the k handed to stats.PassAtK for the Pass@3 metric.
	passAt3Cutoff = 3
	// seedOne is the only seed whose records feed the H1 paired comparison.
	seedOne = 1
	// bootstrapIterations is the resample count of the H2 mean-difference CI.
	bootstrapIterations = 2000
	// bootstrapSeed keeps the H2 confidence interval reproducible.
	bootstrapSeed = 42
	// bootstrapConfidence is the nominal coverage of the H2 interval.
	bootstrapConfidence = 0.95
	// floatEps absorbs IEEE-754 representation error at inclusive boundaries.
	floatEps = 1e-12
	// maxPassDropH1 is the largest M1-to-M2 Pass@1 drop H1 may accept.
	maxPassDropH1 = 0.034
	// minTokenReductionH2 is the token economy reduction H2 must observe.
	minTokenReductionH2 = 0.25
	// maxTimeToGreenRatioH2 caps M2 median time-to-green relative to M0.
	maxTimeToGreenRatioH2 = 1.15
	// minTokensPerStepH3 is the DFlash-2 acceptance threshold used by H3.
	minTokensPerStepH3 = 2.2
	// maxSwapDeltaMiBH4 is the exclusive swap-delta ceiling used by H4.
	maxSwapDeltaMiBH4 = 10.0
	// maxPeakMemGiBH4 is the inclusive peak-memory ceiling used by H4.
	maxPeakMemGiBH4 = 90.0
)

// Sentinel errors returned by the aggregation and hypothesis-evaluation
// functions. They are compared with errors.Is by callers and tests.
//
// Pre-conditions: none; they are package-level immutable values created once
// at initialization.
//
// Post-conditions: each error is non-nil, carries the "report: " namespace
// prefix, and the four sentinels are pairwise distinct error identities.
var (
	// ErrEmptyRecords is returned when an aggregation or evaluation entry
	// point receives a nil or zero-length trial record slice.
	ErrEmptyRecords = errors.New("report: trial records slice must not be empty")
	// ErrInconsistentProfile is returned when the records handed to a single
	// profile-scoped computation contain a blank ProfileID or TaskID, or when
	// more than one distinct ProfileID is present.
	ErrInconsistentProfile = errors.New("report: records have blank identifier or span multiple profiles")
	// ErrInsufficientPairedTasks is returned when no task identifier is
	// shared between the profiles being compared, making paired statistics
	// undefined.
	ErrInsufficientPairedTasks = errors.New("report: no shared paired tasks between profiles")
	// ErrInvalidMetricValue is returned when a metric sampled from the trial
	// records is NaN, infinite, or otherwise outside its admissible domain
	// (for example a negative token count or wall-clock duration).
	ErrInvalidMetricValue = errors.New("report: non-finite or invalid metric value in trial records")
)

// TrialRecord is the immutable, single-trial evidence bundle joining the
// bridge execution report, the sandbox gate breakdown, the speculative
// decoding delta, and the hardware sampler summary.
//
// Pre-conditions: constructed only by the runner/pipeline layer, with
// TrialID, ProfileID, ModelID and TaskID non-blank, Seed >= 0,
// ContentionRegime equal to ContentionIsolated, ContentionCoResident or the
// empty string, and every nested struct fully populated (never a partially
// written zero value used as a placeholder).
//
// Post-conditions: all fields are value-copied, JSON-marshable with the
// snake_case tags declared below, and safe to read concurrently after
// construction; no field is ever mutated by this package.
type TrialRecord struct {
	TrialID          string                  `json:"trial_id"`
	ProfileID        string                  `json:"profile_id"`
	ModelID          string                  `json:"model_id"`
	TaskID           string                  `json:"task_id"`
	Tier             manifest.TaskTier       `json:"tier"`
	Seed             int                     `json:"seed"`
	ContentionRegime string                  `json:"contention_regime"`
	TraceID          string                  `json:"trace_id"`
	MLflowRunID      string                  `json:"mlflow_run_id"`
	Execution        bridge.TrialExecution   `json:"execution"`
	Gate             sandbox.GateBreakdown   `json:"gate"`
	SpecDelta        vllmctl.SpecDecodeDelta `json:"spec_delta"`
	Hardware         vllmctl.HardwareSummary `json:"hardware"`
}

// ProfileAggregate is the profile-level roll-up consumed by report rendering
// and by the hypothesis verdict narratives.
//
// Pre-conditions: only produced by AggregateProfile, therefore every field
// reflects a single, non-empty, homogeneous profile record set.
//
// Post-conditions: Tasks counts distinct TaskID values, Trials counts record
// rows, PassAt1 and PassAt3 lie in [0, 1], the token, ratio, throughput and
// memory aggregates are finite, non-negative numbers, and
// MedianTimeToGreenSec is zero when no trial reached a green gate.
type ProfileAggregate struct {
	ProfileID            string  `json:"profile_id"`
	ModelID              string  `json:"model_id"`
	Tasks                int     `json:"tasks"`
	Trials               int     `json:"trials"`
	PassAt1              float64 `json:"pass_at_1"`
	PassAt3              float64 `json:"pass_at_3"`
	MedianTimeToGreenSec float64 `json:"median_time_to_green_sec"`
	MeanOutputTokens     float64 `json:"mean_output_tokens"`
	MeanReasoningRatio   float64 `json:"mean_reasoning_ratio"`
	MeanDecodeTokPerSec  float64 `json:"mean_decode_tok_per_sec"`
	MeanTokensPerStep    float64 `json:"mean_tokens_per_step"`
	PeakMemUsedGiB       float64 `json:"peak_mem_used_gib"`
	MinMemAvailableGiB   float64 `json:"min_mem_available_gib"`
}

// HypothesisVerdict is the machine-readable outcome of one registered
// hypothesis test (H1-H4) over a paired record comparison.
//
// Pre-conditions: only produced by EvaluateHypotheses; ID is one of the
// registered hypothesis identifiers, Title is non-blank, and PValue is a
// two-sided probability in [0, 1].
//
// Post-conditions: Supported is the accept/reject decision under the
// hypothesis-specific thresholds, EffectSize is the reported point estimate
// and is always finite and JSON-encodable, and Summary is a non-blank,
// emoji-free sentence suitable for direct rendering.
type HypothesisVerdict struct {
	ID         string  `json:"id"`
	Title      string  `json:"title"`
	Supported  bool    `json:"supported"`
	EffectSize float64 `json:"effect_size"`
	PValue     float64 `json:"p_value"`
	Summary    string  `json:"summary"`
}

// taskOutcome accumulates the trial and gate-pass counts of one TaskID during
// a single aggregation pass.
//
// Pre-conditions: only mutated by AggregateProfile; trials is always >= 1 and
// 0 <= passes <= trials.
//
// Post-conditions: the counters depend solely on the records observed for that
// TaskID, so repeated aggregation of the same input yields identical values.
type taskOutcome struct {
	// trials is the number of records sampled for the task.
	trials int
	// passes is the number of those records whose gate was fully green.
	passes int
}

// finiteNonNegative reports whether v is a usable magnitude measurement.
//
// Pre-conditions: none.
//
// Post-conditions: the result is true exactly when v is neither NaN nor
// infinite and v >= 0.0.
func finiteNonNegative(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0.0
}

// decisionWord renders a verdict flag as plain ASCII prose.
//
// Pre-conditions: none.
//
// Post-conditions: the result is non-empty, emoji-free and differs between the
// two flag values.
func decisionWord(supported bool) string {
	if supported {
		return "supported"
	}
	return "not supported"
}

// sampleMean returns the arithmetic mean of a finite sample via stats.Summarize.
//
// Pre-conditions: values is non-empty and every element is finite; values is
// caller-owned and must not be retained by the caller for mutation afterwards.
//
// Post-conditions: returns stats.Summarize's Mean without mutating values, or
// wraps ErrInvalidMetricValue together with the stats error when the sample is
// rejected (empty, non-finite, or overflowing the accumulators).
func sampleMean(values []float64) (float64, error) {
	summary, err := stats.Summarize(values)
	if err != nil {
		return 0, fmt.Errorf("%w: mean over %d samples: %w", ErrInvalidMetricValue, len(values), err)
	}
	return summary.Mean, nil
}

// validateRecord enforces the admissible domain of one trial record.
//
// Pre-conditions: expectedProfileID is the ProfileID of records[0], i.e. the
// cohort being aggregated; rec is a caller-owned copy.
//
// Post-conditions: returns nil when the identity fields, the contention regime
// and every execution, speculative-decoding and hardware metric are admissible;
// otherwise wraps ErrInconsistentProfile for identity faults or
// ErrInvalidMetricValue for regime and metric faults. rec is never mutated.
func validateRecord(rec TrialRecord, expectedProfileID string) error {
	if strings.TrimSpace(rec.ProfileID) == "" || strings.TrimSpace(rec.TaskID) == "" {
		return fmt.Errorf("%w: blank profile or task identifier in trial %q", ErrInconsistentProfile, rec.TrialID)
	}
	if rec.ProfileID != expectedProfileID {
		return fmt.Errorf("%w: trial %q carries profile %q, expected %q",
			ErrInconsistentProfile, rec.TrialID, rec.ProfileID, expectedProfileID)
	}
	switch rec.ContentionRegime {
	case "", ContentionIsolated, ContentionCoResident:
	default:
		return fmt.Errorf("%w: trial %q contention regime %q", ErrInvalidMetricValue, rec.TrialID, rec.ContentionRegime)
	}
	exec := rec.Execution
	switch {
	case exec.TotalOutputTokens < 0, exec.ReasoningTokens < 0:
		return fmt.Errorf("%w: trial %q token counts out=%d reasoning=%d",
			ErrInvalidMetricValue, rec.TrialID, exec.TotalOutputTokens, exec.ReasoningTokens)
	case !finiteNonNegative(exec.WallClockSec):
		return fmt.Errorf("%w: trial %q wall clock %v", ErrInvalidMetricValue, rec.TrialID, exec.WallClockSec)
	case !finiteNonNegative(exec.ReasoningOverheadRatio) || exec.ReasoningOverheadRatio > 1.0:
		return fmt.Errorf("%w: trial %q reasoning overhead ratio %v outside [0, 1]",
			ErrInvalidMetricValue, rec.TrialID, exec.ReasoningOverheadRatio)
	}
	spec := rec.SpecDelta
	if !finiteNonNegative(spec.MeanTPOTMs) {
		return fmt.Errorf("%w: trial %q mean TPOT %v", ErrInvalidMetricValue, rec.TrialID, spec.MeanTPOTMs)
	}
	if !finiteNonNegative(spec.MeanTokensPerStep) {
		return fmt.Errorf("%w: trial %q mean tokens per step %v", ErrInvalidMetricValue, rec.TrialID, spec.MeanTokensPerStep)
	}
	hw := rec.Hardware
	switch {
	case !finiteNonNegative(hw.PeakMemUsedGiB):
		return fmt.Errorf("%w: trial %q peak memory %v GiB", ErrInvalidMetricValue, rec.TrialID, hw.PeakMemUsedGiB)
	case !finiteNonNegative(hw.MinMemAvailableGiB):
		return fmt.Errorf("%w: trial %q minimum available memory %v GiB", ErrInvalidMetricValue, rec.TrialID, hw.MinMemAvailableGiB)
	case !finiteNonNegative(hw.MaxSwapDeltaMiB):
		return fmt.Errorf("%w: trial %q maximum swap delta %v MiB", ErrInvalidMetricValue, rec.TrialID, hw.MaxSwapDeltaMiB)
	}
	return nil
}

// AggregateProfile rolls a homogeneous slice of trial records up into a
// ProfileAggregate for the single profile they describe.
//
// Pre-conditions:
//   - records is non-nil and non-empty, otherwise ErrEmptyRecords;
//   - every record carries a non-blank ProfileID and TaskID and all records
//     share the ProfileID of records[0], otherwise ErrInconsistentProfile;
//   - every ContentionRegime is empty, ContentionIsolated or
//     ContentionCoResident, and every metric read from Execution, SpecDelta
//     and Hardware is finite and inside its admissible domain (token counts,
//     wall clock, tokens-per-step and memory non-negative,
//     ReasoningOverheadRatio within [0, 1]), otherwise ErrInvalidMetricValue.
//
// Post-conditions:
//   - on success error is nil, ProfileID and ModelID are copied from the
//     records, Trials == len(records) and Tasks is the number of distinct
//     TaskID values;
//   - PassAt1 averages stats.PassAtK(n, c, 1) over every task and PassAt3
//     averages stats.PassAtK(n, c, 3) over the tasks with n >= 3 (0.0 when no
//     task qualifies), where c counts gate-AllPassed trials, so both lie in
//     [0, 1];
//   - MedianTimeToGreenSec is the stats.Summarize median of WallClockSec over
//     gate-AllPassed trials (0.0 when none);
//   - MeanOutputTokens is the mean of TotalOutputTokens, MeanReasoningRatio
//     the mean of the per-trial ratio (ReasoningOverheadRatio when positive,
//     else ReasoningTokens/TotalOutputTokens when both counts are positive,
//     else 0.0), MeanDecodeTokPerSec the mean of the per-trial decode rate
//     (1000/MeanTPOTMs when positive, else TotalOutputTokens/WallClockSec when
//     both are positive, else 0.0), and MeanTokensPerStep the mean of
//     SpecDelta.MeanTokensPerStep;
//   - PeakMemUsedGiB is the maximum and MinMemAvailableGiB the minimum of the
//     per-trial hardware samples, both finite;
//   - records is never mutated, so concurrent aggregations are race-free.
func AggregateProfile(records []TrialRecord) (ProfileAggregate, error) {
	if len(records) == 0 {
		return ProfileAggregate{}, ErrEmptyRecords
	}
	profileID := records[0].ProfileID

	var (
		byTask     = make(map[string]*taskOutcome, len(records))
		taskIDs    []string
		greenSecs  []float64
		outTokens  = make([]float64, 0, len(records))
		ratios     = make([]float64, 0, len(records))
		decodeRate = make([]float64, 0, len(records))
		tokPerStep = make([]float64, 0, len(records))
	)

	for i := range records {
		rec := records[i]
		if err := validateRecord(rec, profileID); err != nil {
			return ProfileAggregate{}, err
		}
		outcome := byTask[rec.TaskID]
		if outcome == nil {
			outcome = &taskOutcome{}
			byTask[rec.TaskID] = outcome
			taskIDs = append(taskIDs, rec.TaskID)
		}
		outcome.trials++
		passed := rec.Gate.AllPassed()
		if passed {
			outcome.passes++
			greenSecs = append(greenSecs, rec.Execution.WallClockSec)
		}

		exec, spec := rec.Execution, rec.SpecDelta
		outTokens = append(outTokens, float64(exec.TotalOutputTokens))
		ratios = append(ratios, reasoningRatio(exec))
		decodeRate = append(decodeRate, decodeTokensPerSecond(exec, spec))
		tokPerStep = append(tokPerStep, spec.MeanTokensPerStep)
	}

	slices.Sort(taskIDs)
	agg := ProfileAggregate{
		ProfileID: profileID,
		ModelID:   records[0].ModelID,
		Tasks:     len(taskIDs),
		Trials:    len(records),
	}

	var pass1Sum, pass3Sum float64
	pass3Tasks := 0
	for _, taskID := range taskIDs {
		outcome := byTask[taskID]
		pass1, err := stats.PassAtK(outcome.trials, outcome.passes, 1)
		if err != nil {
			return ProfileAggregate{}, fmt.Errorf("%w: task %q pass@1: %w", ErrInvalidMetricValue, taskID, err)
		}
		pass1Sum += pass1
		if outcome.trials >= passAt3Cutoff {
			pass3, err := stats.PassAtK(outcome.trials, outcome.passes, passAt3Cutoff)
			if err != nil {
				return ProfileAggregate{}, fmt.Errorf("%w: task %q pass@3: %w", ErrInvalidMetricValue, taskID, err)
			}
			pass3Sum += pass3
			pass3Tasks++
		}
	}
	agg.PassAt1 = pass1Sum / float64(len(taskIDs))
	if pass3Tasks > 0 {
		agg.PassAt3 = pass3Sum / float64(pass3Tasks)
	}

	if len(greenSecs) > 0 {
		summary, err := stats.Summarize(greenSecs)
		if err != nil {
			return ProfileAggregate{}, fmt.Errorf("%w: time-to-green sample: %w", ErrInvalidMetricValue, err)
		}
		agg.MedianTimeToGreenSec = summary.Median
	}

	for _, sample := range []struct {
		name   string
		values []float64
		target *float64
	}{
		{"mean_output_tokens", outTokens, &agg.MeanOutputTokens},
		{"mean_reasoning_ratio", ratios, &agg.MeanReasoningRatio},
		{"mean_decode_tok_per_sec", decodeRate, &agg.MeanDecodeTokPerSec},
		{"mean_tokens_per_step", tokPerStep, &agg.MeanTokensPerStep},
	} {
		mean, err := sampleMean(sample.values)
		if err != nil {
			return ProfileAggregate{}, fmt.Errorf("aggregate %s: %w", sample.name, err)
		}
		*sample.target = mean
	}

	for i := range records {
		hw := records[i].Hardware
		if i == 0 || hw.PeakMemUsedGiB > agg.PeakMemUsedGiB {
			agg.PeakMemUsedGiB = hw.PeakMemUsedGiB
		}
		if i == 0 || hw.MinMemAvailableGiB < agg.MinMemAvailableGiB {
			agg.MinMemAvailableGiB = hw.MinMemAvailableGiB
		}
	}
	return agg, nil
}

// reasoningRatio resolves the reasoning share of one trial's output budget.
//
// Pre-conditions: exec is an already-validated execution report, so the
// reported ratio lies in [0, 1] and both token counts are non-negative.
//
// Post-conditions: returns ReasoningOverheadRatio when it is strictly
// positive, else ReasoningTokens/TotalOutputTokens when both counts are
// strictly positive, else 0.0; the result always lies in [0, 1].
func reasoningRatio(exec bridge.TrialExecution) float64 {
	if exec.ReasoningOverheadRatio > 0 {
		return exec.ReasoningOverheadRatio
	}
	if exec.TotalOutputTokens > 0 && exec.ReasoningTokens > 0 {
		return float64(exec.ReasoningTokens) / float64(exec.TotalOutputTokens)
	}
	return 0.0
}

// decodeTokensPerSecond resolves the sustained decode throughput of one trial.
//
// Pre-conditions: exec and spec are already validated, so MeanTPOTMs,
// WallClockSec and TotalOutputTokens are finite and non-negative.
//
// Post-conditions: returns 1000/MeanTPOTMs when MeanTPOTMs is strictly
// positive, else TotalOutputTokens/WallClockSec when both are strictly
// positive, else 0.0; the result is never negative.
func decodeTokensPerSecond(exec bridge.TrialExecution, spec vllmctl.SpecDecodeDelta) float64 {
	if spec.MeanTPOTMs > 0 {
		return 1000.0 / spec.MeanTPOTMs
	}
	if exec.WallClockSec > 0 && exec.TotalOutputTokens > 0 {
		return float64(exec.TotalOutputTokens) / exec.WallClockSec
	}
	return 0.0
}

// meanTokensByGroup joins two cohorts into index-aligned total-output-token
// series keyed by (TaskID, Seed) when bySeed is true, or by TaskID otherwise.
//
// Pre-conditions: control and candidate are validated, non-empty cohorts; each
// group average is therefore finite.
//
// Post-conditions: returns two equal-length slices ordered by the ascending
// lexicographic keys present in both cohorts, so disjoint cohorts yield two
// empty slices; neither input slice is mutated.
func meanTokensByGroup(control, candidate []TrialRecord, bySeed bool) (base, cand []float64) {
	group := func(records []TrialRecord) map[string]float64 {
		sums := make(map[string]float64, len(records))
		counts := make(map[string]int, len(records))
		for i := range records {
			key := records[i].TaskID
			if bySeed {
				key = fmt.Sprintf("%s\x00%d", records[i].TaskID, records[i].Seed)
			}
			sums[key] += float64(records[i].Execution.TotalOutputTokens)
			counts[key]++
		}
		means := make(map[string]float64, len(sums))
		for key, sum := range sums {
			means[key] = sum / float64(counts[key])
		}
		return means
	}

	controlGroups, candidateGroups := group(control), group(candidate)
	shared := make([]string, 0, len(controlGroups))
	for key := range controlGroups {
		if _, ok := candidateGroups[key]; ok {
			shared = append(shared, key)
		}
	}
	slices.Sort(shared)
	for _, key := range shared {
		base = append(base, controlGroups[key])
		cand = append(cand, candidateGroups[key])
	}
	return base, cand
}

// seedOnePassByTask indexes the gate verdict of the seed-1 trial of each task.
//
// Pre-conditions: records is a validated single-profile cohort; records with a
// seed other than seedOne are ignored.
//
// Post-conditions: the map holds one entry per TaskID that owns a seed-1
// record, keyed by TaskID, holding that record's Gate.AllPassed value (the
// last such record wins); records is never mutated.
func seedOnePassByTask(records []TrialRecord) map[string]bool {
	passed := make(map[string]bool, len(records))
	for i := range records {
		if records[i].Seed == seedOne {
			passed[records[i].TaskID] = records[i].Gate.AllPassed()
		}
	}
	return passed
}

// evaluateQuantizationParity tests H1, the BF16-to-NVFP4 correctness parity.
//
// Pre-conditions: aggM1 and aggM2 are the aggregates of ref and cand
// respectively; ref and cand are validated, non-empty single-profile cohorts.
//
// Post-conditions: returns a verdict with ID "H1" whose EffectSize is the
// M1-minus-M2 PassAt1 drop, whose PValue is stats.McNemarExact's exact
// two-sided p-value over the seed-1 pairs of the sorted shared TaskIDs, and
// whose Supported flag holds exactly when that drop stays within
// maxPassDropH1; returns a wrapped ErrInsufficientPairedTasks when no TaskID
// carries a seed-1 record in both cohorts. Neither cohort is mutated.
func evaluateQuantizationParity(aggM1, aggM2 ProfileAggregate, ref, cand []TrialRecord) (HypothesisVerdict, error) {
	refPass, candPass := seedOnePassByTask(ref), seedOnePassByTask(cand)
	shared := make([]string, 0, len(refPass))
	for taskID := range refPass {
		if _, ok := candPass[taskID]; ok {
			shared = append(shared, taskID)
		}
	}
	if len(shared) == 0 {
		return HypothesisVerdict{}, fmt.Errorf("%w: H1 requires shared seed-1 tasks between M1 and M2", ErrInsufficientPairedTasks)
	}
	slices.Sort(shared)

	pairs := make([][2]bool, 0, len(shared))
	for _, taskID := range shared {
		pairs = append(pairs, [2]bool{refPass[taskID], candPass[taskID]})
	}
	mc, err := stats.McNemarExact(pairs)
	if err != nil {
		return HypothesisVerdict{}, fmt.Errorf("H1 McNemarExact on %d pairs: %w", len(pairs), err)
	}

	drop := aggM1.PassAt1 - aggM2.PassAt1
	supported := drop <= maxPassDropH1+floatEps
	return HypothesisVerdict{
		ID:         "H1",
		Title:      "Quantization Parity (M1 BF16 vs M2 NVFP4)",
		Supported:  supported,
		EffectSize: drop,
		PValue:     mc.PValue,
		Summary: fmt.Sprintf(
			"M1 BF16 Pass@1 %.4f vs M2 NVFP4 Pass@1 %.4f: Pass@1 drop %.4f against the %.3f ceiling. "+
				"McNemar exact test on %d shared seed-1 tasks (both pass %d, both fail %d, M1-only %d, M2-only %d) yields p-value %.4f; verdict %s.",
			aggM1.PassAt1, aggM2.PassAt1, drop, maxPassDropH1,
			mc.TotalPairs, mc.BothPass, mc.BothFail, mc.AOnlyPass, mc.BOnlyPass, mc.PValue, decisionWord(supported),
		),
	}, nil
}

// evaluateTokenEconomy tests H2, the token economy and time-to-green claim.
//
// Pre-conditions: aggM0 and aggM2 are the aggregates of control and candidate
// respectively; both are validated, non-empty single-profile cohorts.
//
// Post-conditions: pairs the cohorts on TotalOutputTokens by shared
// (TaskID, Seed) keys, falling back to per-task means over shared TaskID keys,
// and returns a verdict with ID "H2" whose EffectSize is the relative mean
// output-token reduction of M2 over M0, whose PValue is
// stats.WilcoxonSignedRank's two-sided p-value on that pair of series, and
// whose Summary quotes the stats.PairedBootstrapMeanDiff 95 percent interval;
// Supported holds exactly when M2 keeps M0's PassAt1, the reduction reaches
// minTokenReductionH2 and M2's median time-to-green stays within
// maxTimeToGreenRatioH2 of M0's. Returns a wrapped ErrInsufficientPairedTasks
// when the cohorts share neither keys nor tasks. Neither cohort is mutated.
func evaluateTokenEconomy(aggM0, aggM2 ProfileAggregate, control, candidate []TrialRecord) (HypothesisVerdict, error) {
	m0Tokens, m2Tokens := meanTokensByGroup(control, candidate, true)
	if len(m0Tokens) == 0 {
		m0Tokens, m2Tokens = meanTokensByGroup(control, candidate, false)
	}
	if len(m0Tokens) == 0 {
		return HypothesisVerdict{}, fmt.Errorf("%w: H2 requires shared tasks between M0 and M2", ErrInsufficientPairedTasks)
	}

	wx, err := stats.WilcoxonSignedRank(m0Tokens, m2Tokens)
	if err != nil {
		return HypothesisVerdict{}, fmt.Errorf("H2 WilcoxonSignedRank on %d pairs: %w", len(m0Tokens), err)
	}
	ci, err := stats.PairedBootstrapMeanDiff(m0Tokens, m2Tokens, bootstrapSeed, bootstrapIterations, bootstrapConfidence)
	if err != nil {
		return HypothesisVerdict{}, fmt.Errorf("H2 PairedBootstrapMeanDiff on %d pairs: %w", len(m0Tokens), err)
	}

	tokenReduction := 0.0
	if aggM0.MeanOutputTokens > 0 {
		tokenReduction = (aggM0.MeanOutputTokens - aggM2.MeanOutputTokens) / aggM0.MeanOutputTokens
	}
	ttgRatio := 0.0
	if aggM0.MedianTimeToGreenSec > 0 {
		ttgRatio = aggM2.MedianTimeToGreenSec / aggM0.MedianTimeToGreenSec
	}
	supported := aggM2.PassAt1+floatEps >= aggM0.PassAt1 &&
		aggM0.MeanOutputTokens > 0 && tokenReduction+floatEps >= minTokenReductionH2 &&
		aggM2.MedianTimeToGreenSec <= maxTimeToGreenRatioH2*aggM0.MedianTimeToGreenSec+floatEps

	return HypothesisVerdict{
		ID:         "H2",
		Title:      "Token Economy and Time-to-Green (M0 vs M2)",
		Supported:  supported,
		EffectSize: tokenReduction,
		PValue:     wx.PValueTwoSided,
		Summary: fmt.Sprintf(
			"M2 Pass@1 %.4f vs M0 Pass@1 %.4f; mean output tokens %.1f to %.1f, a %.2f%% reduction (paired bootstrap 95%% CI [%.2f, %.2f] over %d resamples); "+
				"Wilcoxon signed-rank two-sided p-value %.4f on %d pairs; median time-to-green %.3fs vs %.3fs (ratio %.4f, ceiling %.2f); verdict %s.",
			aggM2.PassAt1, aggM0.PassAt1, aggM0.MeanOutputTokens, aggM2.MeanOutputTokens, tokenReduction*100.0,
			ci.Lower, ci.Upper, ci.Iterations, wx.PValueTwoSided, wx.N,
			aggM2.MedianTimeToGreenSec, aggM0.MedianTimeToGreenSec, ttgRatio, maxTimeToGreenRatioH2, decisionWord(supported),
		),
	}, nil
}

// evaluateSpeculativeSpeedup tests H3, the DFlash-2 speculative decoding claim.
//
// Pre-conditions: aggM2 is the aggregate of the NVFP4 M2 candidate cohort.
//
// Post-conditions: returns a verdict with ID "H3" whose EffectSize is
// aggM2.MeanTokensPerStep and whose Supported flag holds exactly when that
// mean reaches minTokensPerStepH3; PValue is the finite, JSON-safe 0.0 because
// the claim is a deterministic threshold check with no sampling distribution.
func evaluateSpeculativeSpeedup(aggM2 ProfileAggregate) HypothesisVerdict {
	supported := aggM2.MeanTokensPerStep+floatEps >= minTokensPerStepH3
	return HypothesisVerdict{
		ID:         "H3",
		Title:      "DFlash-2 Speculative Speedup (M2)",
		Supported:  supported,
		EffectSize: aggM2.MeanTokensPerStep,
		PValue:     0.0,
		Summary: fmt.Sprintf(
			"M2 mean accepted tokens per verification step %.4f against the %.1f threshold (mean decode rate %.2f tok/s across %d trials); verdict %s.",
			aggM2.MeanTokensPerStep, minTokensPerStepH3, aggM2.MeanDecodeTokPerSec, aggM2.Trials, decisionWord(supported),
		),
	}
}

// evaluateCoResidency tests H4, the zero-handoff co-residency stability claim.
//
// Pre-conditions: coResident is a validated, non-empty single-profile cohort
// sampled under contention; hardware metrics are finite and non-negative.
//
// Post-conditions: returns a verdict with ID "H4" whose EffectSize is the
// maximum observed PeakMemUsedGiB and whose Supported flag holds exactly when
// no trial reported an OOM, the maximum swap delta is strictly below
// maxSwapDeltaMiBH4 and the maximum peak memory stays within maxPeakMemGiBH4;
// PValue is the finite, JSON-safe 0.0 because the claim is a deterministic
// resource-safety check. coResident is never mutated.
func evaluateCoResidency(coResident []TrialRecord) HypothesisVerdict {
	oomCount := 0
	maxSwapDeltaMiB := 0.0
	maxPeakMemGiB := 0.0
	for i := range coResident {
		hw := coResident[i].Hardware
		if hw.OOMDetected {
			oomCount++
		}
		if i == 0 || hw.MaxSwapDeltaMiB > maxSwapDeltaMiB {
			maxSwapDeltaMiB = hw.MaxSwapDeltaMiB
		}
		if i == 0 || hw.PeakMemUsedGiB > maxPeakMemGiB {
			maxPeakMemGiB = hw.PeakMemUsedGiB
		}
	}
	supported := oomCount == 0 &&
		maxSwapDeltaMiB < maxSwapDeltaMiBH4 &&
		maxPeakMemGiB <= maxPeakMemGiBH4+floatEps

	return HypothesisVerdict{
		ID:         "H4",
		Title:      "Zero-Handoff Co-Residency Stability (M2)",
		Supported:  supported,
		EffectSize: maxPeakMemGiB,
		PValue:     0.0,
		Summary: fmt.Sprintf(
			"Co-resident M2 over %d trials: %d OOM events (ceiling 0), maximum swap delta %.3f MiB (ceiling < %.1f), maximum peak memory %.3f GiB (ceiling <= %.1f); verdict %s.",
			len(coResident), oomCount, maxSwapDeltaMiB, maxSwapDeltaMiBH4, maxPeakMemGiB, maxPeakMemGiBH4, decisionWord(supported),
		),
	}
}

// EvaluateHypotheses runs the registered H1-H4 paired comparisons over the
// four record cohorts and returns one verdict per hypothesis, in H1..H4 order.
//
// Pre-conditions:
//   - controlM0 (baseline M0), refBF16M1 (bf16 M1 reference),
//     candNVFP4M2 (NVFP4 M2 candidate) and coResidentM2 (co-resident M2
//     contention cohort) are each non-nil and non-empty, otherwise
//     ErrEmptyRecords;
//   - each slice is internally homogeneous in a non-blank ProfileID and holds
//     a non-blank TaskID per record, otherwise ErrInconsistentProfile;
//   - all execution, speculative-decoding and hardware metrics are finite and
//     admissible, otherwise ErrInvalidMetricValue;
//   - at least one TaskID is shared between M1 and M2 at seed 1, and between
//     M0 and M2 overall, otherwise ErrInsufficientPairedTasks.
//
// Post-conditions:
//   - on success error is nil and exactly four verdicts are returned in H1,
//     H2, H3, H4 order with unique non-blank ID and Title fields and
//     non-blank, emoji-free Summary prose;
//   - H1 reports the M1-minus-M2 PassAt1 drop with stats.McNemarExact's exact
//     p-value on the seed-1 shared-task pass/fail pairs;
//   - H2 reports the relative mean output-token reduction with
//     stats.WilcoxonSignedRank's two-sided p-value on the paired token series
//     and a stats.PairedBootstrapMeanDiff 95 percent interval in its Summary;
//   - H3 reports M2's mean tokens per verification step against its threshold
//     and H4 reports the co-resident OOM, swap-delta and peak-memory ceilings;
//   - every PValue is finite, lies in [0, 1] and JSON-marshals; every
//     EffectSize is finite;
//   - the four input slices are never mutated, so concurrent evaluations of
//     shared cohorts are race-free.
func EvaluateHypotheses(controlM0, refBF16M1, candNVFP4M2, coResidentM2 []TrialRecord) ([]HypothesisVerdict, error) {
	aggM0, err := AggregateProfile(controlM0)
	if err != nil {
		return nil, fmt.Errorf("control cohort M0: %w", err)
	}
	aggM1, err := AggregateProfile(refBF16M1)
	if err != nil {
		return nil, fmt.Errorf("reference cohort M1: %w", err)
	}
	aggM2, err := AggregateProfile(candNVFP4M2)
	if err != nil {
		return nil, fmt.Errorf("candidate cohort M2: %w", err)
	}
	if _, err := AggregateProfile(coResidentM2); err != nil {
		return nil, fmt.Errorf("co-resident cohort M2: %w", err)
	}

	h1, err := evaluateQuantizationParity(aggM1, aggM2, refBF16M1, candNVFP4M2)
	if err != nil {
		return nil, err
	}
	h2, err := evaluateTokenEconomy(aggM0, aggM2, controlM0, candNVFP4M2)
	if err != nil {
		return nil, err
	}
	h3 := evaluateSpeculativeSpeedup(aggM2)
	h4 := evaluateCoResidency(coResidentM2)

	return []HypothesisVerdict{h1, h2, h3, h4}, nil
}
