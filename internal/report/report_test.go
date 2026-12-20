// Package report_test exercises the exported aggregation and rendering API of
// internal/report as a black box: JSON tags, input validation, metric math and
// Markdown output shape.
package report_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/paulojauregui/spark-model-eval/internal/bridge"
	"github.com/paulojauregui/spark-model-eval/internal/manifest"
	"github.com/paulojauregui/spark-model-eval/internal/report"
	"github.com/paulojauregui/spark-model-eval/internal/sandbox"
	"github.com/paulojauregui/spark-model-eval/internal/stats"
	"github.com/paulojauregui/spark-model-eval/internal/vllmctl"
)

const tolerance = 1e-9

// tableSeparator matches a GFM header/body divider such as |---|---|.
var tableSeparator = regexp.MustCompile(`^\|(?:\s*:?-{2,}:?\s*\|)+$`)

// makeTrial builds a fully populated TrialRecord.
//
// Pre-conditions: profileID, modelID and taskID are caller supplied; pass
// selects the gate verdict and execution status; tpotMs == 0 selects the
// output-token/wall-clock decode fallback; oom flags the hardware summary.
// Post-conditions: the record uses TierSynthesis, the isolated contention
// regime and deterministic trace identifiers, and the caller owns it.
func makeTrial(profileID, modelID, taskID string, seed int, pass bool,
	wallSec float64, outTokens int, reasonRatio float64, tpotMs float64,
	tokPerStep float64, peakMem, minAvail, swapMiB float64, oom bool) report.TrialRecord {
	status := "failed"
	if pass {
		status = "passed"
	}
	return report.TrialRecord{
		TrialID:          profileID + "-" + taskID + "-" + status,
		ProfileID:        profileID,
		ModelID:          modelID,
		TaskID:           taskID,
		Tier:             manifest.TierSynthesis,
		Seed:             seed,
		ContentionRegime: report.ContentionIsolated,
		TraceID:          "trace-" + taskID,
		MLflowRunID:      "run-" + taskID,
		Execution: bridge.TrialExecution{
			Status:                 status,
			WallClockSec:           wallSec,
			ReasoningTokens:        int(float64(outTokens) * reasonRatio),
			TotalOutputTokens:      outTokens,
			ReasoningOverheadRatio: reasonRatio,
		},
		Gate:      sandbox.GateBreakdown{VerificationPassed: pass, ZeroEmojis: true, DbCCompliant: true, AbsoluteImportsClean: true, TargetScopeClean: true},
		SpecDelta: vllmctl.SpecDecodeDelta{MeanTokensPerStep: tokPerStep, MeanTPOTMs: tpotMs},
		Hardware: vllmctl.HardwareSummary{
			Samples: 4, PeakMemUsedGiB: peakMem, MinMemAvailableGiB: minAvail,
			MaxSwapDeltaMiB: swapMiB, OOMDetected: oom,
		},
	}
}

// roundTripEqual marshals in, asserts the expected snake_case keys are present,
// unmarshals and compares. Pre-conditions: in is JSON encodable.
// Post-conditions: the test fails on any codec error, missing key or drift.
func roundTripEqual[T any](t *testing.T, label string, in T, wantTags ...string) {
	t.Helper()
	raw, err := json.Marshal(in)
	if err != nil {
		t.Fatalf("%s: marshal: %v", label, err)
	}
	for _, tag := range wantTags {
		if !strings.Contains(string(raw), `"`+tag+`"`) {
			t.Errorf("%s: JSON missing key %q in %s", label, tag, raw)
		}
	}
	var out T
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("%s: unmarshal: %v", label, err)
	}
	if !reflect.DeepEqual(in, out) {
		t.Errorf("%s: round trip mismatch\ngot  %+v\nwant %+v", label, out, in)
	}
}

// assertFloat fails when got deviates from want beyond a relative tolerance.
func assertFloat(t *testing.T, name string, got, want float64) {
	t.Helper()
	scale := math.Max(1.0, math.Abs(want))
	if math.IsNaN(got) || math.Abs(got-want) > tolerance*scale {
		t.Errorf("%s = %v, want %v", name, got, want)
	}
}

// assertNoEmoji fails on any emoji rune in text.
func assertNoEmoji(t *testing.T, label, text string) {
	t.Helper()
	for _, r := range text {
		if (r >= 0x1F300 && r <= 0x1FAFF) || (r >= 0x2600 && r <= 0x27BF) || r == 0xFE0F {
			t.Fatalf("%s contains emoji rune U+%04X\n%s", label, r, text)
		}
	}
}

func TestJSONRoundTrip(t *testing.T) {
	record := makeTrial("iso", "model-a", "task-1", 7, true, 12.5, 320, 0.35, 25, 3.5, 6.5, 9.25, 128, false)
	record.TrialID = "trial-0001"
	record.ContentionRegime = report.ContentionCoResident
	roundTripEqual(t, "TrialRecord", record, "trial_id", "profile_id", "contention_regime", "mlflow_run_id")

	agg := report.ProfileAggregate{
		ProfileID: "iso", ModelID: "model-a", Tasks: 3, Trials: 9,
		PassAt1: 0.6666666666666666, PassAt3: 1, MedianTimeToGreenSec: 25,
		MeanOutputTokens: 200, MeanReasoningRatio: 0.4, MeanDecodeTokPerSec: 40.833333333333336,
		MeanTokensPerStep: 4.2, PeakMemUsedGiB: 8.125, MinMemAvailableGiB: 8.25,
	}
	roundTripEqual(t, "ProfileAggregate", agg, "pass_at_1", "pass_at_3", "median_time_to_green_sec", "mean_decode_tok_per_sec")

	verdict := report.HypothesisVerdict{ID: "H1", Title: "Spec decode speeds green", Supported: true, EffectSize: 0.8125, PValue: 0.03125, Summary: "paired bootstrap"}
	roundTripEqual(t, "HypothesisVerdict", verdict, "effect_size", "p_value", "supported")
}

func TestAggregateProfileInvalidInputs(t *testing.T) {
	for name, records := range map[string][]report.TrialRecord{"empty": {}, "nil": nil} {
		if _, err := report.AggregateProfile(records); !errors.Is(err, report.ErrEmptyRecords) {
			t.Fatalf("%s: err = %v, want %v", name, err, report.ErrEmptyRecords)
		}
	}

	base := func() report.TrialRecord {
		return makeTrial("iso", "model-a", "task-1", 1, true, 10, 100, 0.5, 20, 2, 4, 8, 0, false)
	}
	tests := []struct {
		name    string
		mutate  func(*report.TrialRecord)
		wantErr error
	}{
		{"blank profile id", func(r *report.TrialRecord) { r.ProfileID = "  " }, report.ErrInconsistentProfile},
		{"blank task id", func(r *report.TrialRecord) { r.TaskID = "" }, report.ErrInconsistentProfile},
		{"nan wall clock", func(r *report.TrialRecord) { r.Execution.WallClockSec = math.NaN() }, report.ErrInvalidMetricValue},
		{"negative output tokens", func(r *report.TrialRecord) { r.Execution.TotalOutputTokens = -1 }, report.ErrInvalidMetricValue},
		{"inf peak memory", func(r *report.TrialRecord) { r.Hardware.PeakMemUsedGiB = math.Inf(1) }, report.ErrInvalidMetricValue},
		{"bogus contention regime", func(r *report.TrialRecord) { r.ContentionRegime = "bogus" }, report.ErrInvalidMetricValue},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec := base()
			tc.mutate(&rec)
			if _, err := report.AggregateProfile([]report.TrialRecord{rec}); !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}
		})
	}

	t.Run("mixed profile id", func(t *testing.T) {
		other := makeTrial("co", "model-a", "task-1", 2, true, 10, 100, 0.5, 20, 2, 4, 8, 0, false)
		if _, err := report.AggregateProfile([]report.TrialRecord{base(), other}); !errors.Is(err, report.ErrInconsistentProfile) {
			t.Fatalf("err = %v, want %v", err, report.ErrInconsistentProfile)
		}
	})
}

func TestAggregateProfileMetrics(t *testing.T) {
	rec := func(taskID string, seed int, pass bool, wallSec float64, outTokens int, ratio, tpot, tps, peak, avail float64) report.TrialRecord {
		return makeTrial("iso", "model-a", taskID, seed, pass, wallSec, outTokens, ratio, tpot, tps, peak, avail, 128, false)
	}
	// Task 1 passes 3/3 (10s, 20s, 30s); task 2 passes 1/3 (40s) with two
	// 999s failures that must not pollute the time-to-green median.
	records := []report.TrialRecord{
		rec("task-1", 1, true, 10, 100, 0.2, 25, 2, 6.5, 12.5),
		rec("task-1", 2, true, 20, 200, 0.4, 50, 4, 7.25, 9.75),
		rec("task-1", 3, true, 30, 300, 0.6, 0, 8, 6.5, 11),
		rec("task-2", 1, true, 40, 400, 0.8, 20, 1.6, 8.125, 14),
		rec("task-2", 2, false, 999, 50, 0.1, 10, 3.2, 5.5, 8.25),
		rec("task-2", 3, false, 999, 150, 0.3, 40, 6.4, 6, 10),
	}
	original := make([]report.TrialRecord, len(records))
	copy(original, records)

	agg, err := report.AggregateProfile(records)
	if err != nil {
		t.Fatalf("AggregateProfile: %v", err)
	}
	if agg.ProfileID != "iso" || agg.ModelID != "model-a" {
		t.Errorf("identity = %q/%q, want iso/model-a", agg.ProfileID, agg.ModelID)
	}
	if agg.Tasks != 2 {
		t.Errorf("Tasks = %d, want 2", agg.Tasks)
	}
	if agg.Trials != 6 {
		t.Errorf("Trials = %d, want 6", agg.Trials)
	}
	assertFloat(t, "PassAt1", agg.PassAt1, 2.0/3.0)
	assertFloat(t, "PassAt3", agg.PassAt3, 1.0)
	assertFloat(t, "MedianTimeToGreenSec", agg.MedianTimeToGreenSec, 25.0)
	assertFloat(t, "MeanOutputTokens", agg.MeanOutputTokens, 200.0)
	assertFloat(t, "MeanReasoningRatio", agg.MeanReasoningRatio, 0.4)
	// 1000/MeanTPOTMs per trial, falling back to tokens/wall when TPOT is 0.
	assertFloat(t, "MeanDecodeTokPerSec", agg.MeanDecodeTokPerSec, (40+20+10+50+100+25)/6.0)
	assertFloat(t, "MeanTokensPerStep", agg.MeanTokensPerStep, 4.2)
	assertFloat(t, "PeakMemUsedGiB", agg.PeakMemUsedGiB, 8.125)
	assertFloat(t, "MinMemAvailableGiB", agg.MinMemAvailableGiB, 8.25)

	if !reflect.DeepEqual(original, records) {
		t.Errorf("input slice was modified by AggregateProfile")
	}

	t.Run("single seed", func(t *testing.T) {
		got, err := report.AggregateProfile([]report.TrialRecord{
			rec("task-1", 1, true, 10, 100, 0.2, 25, 2, 6.5, 12.5),
			rec("task-2", 1, false, 20, 200, 0.4, 50, 4, 7.25, 9.75),
		})
		if err != nil {
			t.Fatalf("AggregateProfile: %v", err)
		}
		if got.Tasks != 2 || got.Trials != 2 {
			t.Errorf("Tasks/Trials = %d/%d, want 2/2", got.Tasks, got.Trials)
		}
		assertFloat(t, "PassAt3", got.PassAt3, 0.0)
	})

	t.Run("zero passes", func(t *testing.T) {
		got, err := report.AggregateProfile([]report.TrialRecord{
			rec("task-1", 1, false, 999, 100, 0.2, 25, 2, 6.5, 12.5),
			rec("task-1", 2, false, 999, 200, 0.4, 0, 4, 7.25, 9.75),
		})
		if err != nil {
			t.Fatalf("AggregateProfile: %v", err)
		}
		assertFloat(t, "PassAt1", got.PassAt1, 0.0)
		assertFloat(t, "MedianTimeToGreenSec", got.MedianTimeToGreenSec, 0.0)
	})
}

// assertTablesWellFormed requires every pipe-delimited block to carry a GFM
// separator row and identical unescaped cell counts across its rows.
func assertTablesWellFormed(t *testing.T, out string) {
	t.Helper()
	lines := strings.Split(out, "\n")
	tables := 0
	for i := 0; i < len(lines); i++ {
		var block []string
		for i < len(lines) && strings.HasPrefix(strings.TrimSpace(lines[i]), "|") {
			block = append(block, strings.TrimSpace(lines[i]))
			i++
		}
		if len(block) == 0 {
			continue
		}
		tables++
		if len(block) < 2 || !tableSeparator.MatchString(block[1]) {
			t.Fatalf("table lacks a GFM separator row: %q", block)
		}
		want := strings.Count(strings.ReplaceAll(block[0], `\|`, ""), "|")
		if want < 3 {
			t.Fatalf("header too narrow to be a GFM table: %q", block[0])
		}
		for _, row := range block {
			if got := strings.Count(strings.ReplaceAll(row, `\|`, ""), "|"); got != want {
				t.Fatalf("broken table row (%d separators, want %d): %q", got, want, row)
			}
		}
	}
	if tables == 0 {
		t.Fatalf("report contains no GFM tables\n%s", out)
	}
}

func TestRenderMarkdownReport(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		out := report.RenderMarkdownReport("", nil, nil)
		for _, want := range []string{
			"# Experiment Report: Untitled Experiment",
			"## Profile Aggregates",
			"## Hypothesis Verdicts",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("empty report missing %q\n%s", want, out)
			}
		}
		if !strings.HasSuffix(out, "\n") {
			t.Errorf("empty report does not end with a newline")
		}
		assertNoEmoji(t, "empty report", out)
	})

	t.Run("populated", func(t *testing.T) {
		agg, err := report.AggregateProfile([]report.TrialRecord{
			makeTrial("iso", "model-a", "task-1", 1, true, 10, 100, 0.2, 25, 2, 6.5, 12.5, 64, false),
			makeTrial("iso", "model-a", "task-1", 2, false, 999, 200, 0.4, 50, 4, 7.25, 9.75, 128, false),
		})
		if err != nil {
			t.Fatalf("AggregateProfile: %v", err)
		}
		aggregates := []report.ProfileAggregate{agg}
		verdicts := []report.HypothesisVerdict{
			{ID: "H1", Title: "Isolated regime is faster", Supported: true, EffectSize: 1.25, PValue: 0.01, Summary: "gain of 1.25 sigma"},
			{ID: "H2", Title: "Spec decode | helps", Supported: false, EffectSize: -0.5, PValue: 0.42, Summary: "mixed | result\nsecond line"},
		}
		out := report.RenderMarkdownReport("Decode Study", aggregates, verdicts)
		if out != report.RenderMarkdownReport("Decode Study", aggregates, verdicts) {
			t.Errorf("RenderMarkdownReport is not deterministic")
		}
		for _, want := range []string{
			"# Experiment Report: Decode Study", "SUPPORTED", "NOT SUPPORTED", "H1", "H2", `\|`,
		} {
			if !strings.Contains(out, want) {
				t.Errorf("report missing %q\n%s", want, out)
			}
		}
		assertTablesWellFormed(t, out)
		assertNoEmoji(t, "populated report", out)
	})
}

// buildBaselineCohorts generates the four paired cohorts consumed by the
// hypothesis tests: M0 control, M1 bf16 reference, M2 NVFP4 candidate and the
// M2 co-resident contention cohort.
//
// Pre-conditions: nTasks >= 1.
//
// Post-conditions: every slice holds nTasks records named task-01..task-NN at
// seed 1, the TaskID order is identical across cohorts, every cohort passes all
// tasks but the last, and the co-resident records carry
// ContentionCoResident. The caller owns the returned slices.
func buildBaselineCohorts(nTasks int) (m0, m1, m2, coRes []report.TrialRecord) {
	for i := 1; i <= nTasks; i++ {
		taskID := fmt.Sprintf("task-%02d", i)
		pass := i < nTasks
		m0 = append(m0, makeTrial("M0", "qwen3.8", taskID, 1, pass, 20.0, 2000, 0.35, 25, 1.0, 40.0, 80.0, 0.0, false))
		m1 = append(m1, makeTrial("M1", "muse-bf16", taskID, 1, pass, 25.0, 1500, 0.35, 25, 1.0, 65.0, 55.0, 0.0, false))
		m2 = append(m2, makeTrial("M2", "muse-nvfp4", taskID, 1, pass, 22.0, 1200, 0.35, 25, 2.5, 35.0, 85.0, 0.0, false))
		co := makeTrial("M2-cores", "muse-nvfp4", taskID, 1, pass, 24.0, 1200, 0.35, 25, 2.3, 84.0, 38.0, 4.5, false)
		co.ContentionRegime = report.ContentionCoResident
		coRes = append(coRes, co)
	}
	return m0, m1, m2, coRes
}

// setPass flips a record's gate verdict and mirrors it in the execution status.
//
// Pre-conditions: r is non-nil and caller owned.
// Post-conditions: Gate.VerificationPassed == pass and Execution.Status is
// "passed" or "failed" accordingly.
func setPass(r *report.TrialRecord, pass bool) {
	r.Gate.VerificationPassed = pass
	r.Execution.Status = "failed"
	if pass {
		r.Execution.Status = "passed"
	}
}

// alignPairs joins two cohorts by TaskID, preserving control order.
//
// Pre-conditions: each cohort holds at most one record per TaskID.
// Post-conditions: every returned pair shares one TaskID present in both
// cohorts, so disjoint cohorts yield no pairs.
func alignPairs(control, candidate []report.TrialRecord) [][2]report.TrialRecord {
	byTask := make(map[string]report.TrialRecord, len(candidate))
	for _, r := range candidate {
		byTask[r.TaskID] = r
	}
	var pairs [][2]report.TrialRecord
	for _, c := range control {
		if k, ok := byTask[c.TaskID]; ok {
			pairs = append(pairs, [2]report.TrialRecord{c, k})
		}
	}
	return pairs
}

// pairedVerdicts projects aligned cohorts onto McNemar pass/fail pairs.
//
// Pre-conditions: control and candidate are record sets from one profile each.
// Post-conditions: len(result) equals the number of shared TaskID values.
func pairedVerdicts(control, candidate []report.TrialRecord) [][2]bool {
	pairs := alignPairs(control, candidate)
	out := make([][2]bool, len(pairs))
	for i, p := range pairs {
		out[i] = [2]bool{p[0].Gate.VerificationPassed, p[1].Gate.VerificationPassed}
	}
	return out
}

// pairedSeries projects aligned cohorts onto two index-aligned metric series.
//
// Pre-conditions: proj is total and finite on the supplied records.
// Post-conditions: the two slices have equal length and matching indices.
func pairedSeries(control, candidate []report.TrialRecord, proj func(report.TrialRecord) float64) (base, cand []float64) {
	for _, p := range alignPairs(control, candidate) {
		base = append(base, proj(p[0]))
		cand = append(cand, proj(p[1]))
	}
	return base, cand
}

func TestEvaluateHypothesesInvalidInputs(t *testing.T) {
	m0, m1, m2, coRes := buildBaselineCohorts(10)

	withSeed := func(rows []report.TrialRecord, seed int) []report.TrialRecord {
		out := slices.Clone(rows)
		for i := range out {
			out[i].Seed = seed
		}
		return out
	}
	relabelTasks := func(rows []report.TrialRecord) []report.TrialRecord {
		out := slices.Clone(rows)
		for i := range out {
			out[i].TaskID += "-solo"
		}
		return out
	}

	for name, call := range map[string]func() error{
		"empty_m0":    func() error { _, err := report.EvaluateHypotheses(nil, m1, m2, coRes); return err },
		"empty_m1":    func() error { _, err := report.EvaluateHypotheses(m0, []report.TrialRecord{}, m2, coRes); return err },
		"empty_m2":    func() error { _, err := report.EvaluateHypotheses(m0, m1, nil, coRes); return err },
		"empty_cores": func() error { _, err := report.EvaluateHypotheses(m0, m1, m2, []report.TrialRecord{}); return err },
	} {
		if err := call(); !errors.Is(err, report.ErrEmptyRecords) {
			t.Errorf("%s: err = %v, want %v", name, err, report.ErrEmptyRecords)
		}
	}

	for _, tc := range []struct {
		name           string
		m0, m1, m2, co []report.TrialRecord
	}{
		{"m1_m2_disjoint_tasks", m0, m1, relabelTasks(m2), coRes},
		{"m1_m2_disjoint_seeds", m0, withSeed(m1, 2), m2, coRes},
		{"m0_m2_disjoint_tasks", relabelTasks(m0), m1, m2, coRes},
	} {
		if _, err := report.EvaluateHypotheses(tc.m0, tc.m1, tc.m2, tc.co); !errors.Is(err, report.ErrInsufficientPairedTasks) {
			t.Errorf("%s: err = %v, want %v", tc.name, err, report.ErrInsufficientPairedTasks)
		}
	}
}

func TestEvaluateHypothesesAllSupportedAndBoundaries(t *testing.T) {
	t.Run("all_supported", func(t *testing.T) {
		m0, m1, m2, coRes := buildBaselineCohorts(10)
		verdicts, err := report.EvaluateHypotheses(m0, m1, m2, coRes)
		if err != nil {
			t.Fatalf("EvaluateHypotheses: %v", err)
		}
		if len(verdicts) != 4 {
			t.Fatalf("len(verdicts) = %d, want 4", len(verdicts))
		}
		wantIDs := []string{"H1", "H2", "H3", "H4"}
		for i, v := range verdicts {
			if v.ID != wantIDs[i] {
				t.Errorf("verdicts[%d].ID = %q, want %q", i, v.ID, wantIDs[i])
			}
			if !v.Supported {
				t.Errorf("verdicts[%d] (%s) Supported = false, want true", i, v.ID)
			}
		}

		mc, err := stats.McNemarExact(pairedVerdicts(m0, m2))
		if err != nil {
			t.Fatalf("McNemarExact: %v", err)
		}
		assertFloat(t, "H1.PValue vs McNemarExact", verdicts[0].PValue, mc.PValue)
		assertFloat(t, "H1.PValue", verdicts[0].PValue, 1.0)

		base, cand := pairedSeries(m0, m2, func(r report.TrialRecord) float64 {
			return float64(r.Execution.TotalOutputTokens)
		})
		wx, err := stats.WilcoxonSignedRank(base, cand)
		if err != nil {
			t.Fatalf("WilcoxonSignedRank: %v", err)
		}
		assertFloat(t, "H2.EffectSize", verdicts[1].EffectSize, 0.40)
		assertFloat(t, "H2.PValue vs WilcoxonSignedRank", verdicts[1].PValue, wx.PValueTwoSided)
		assertFloat(t, "H3.EffectSize", verdicts[2].EffectSize, 2.5)
		assertFloat(t, "H4.EffectSize", verdicts[3].EffectSize, 84.0)

		if _, err := json.Marshal(verdicts); err != nil {
			t.Fatalf("json.Marshal(verdicts): %v", err)
		}
	})

	t.Run("h1_boundary_and_reject", func(t *testing.T) {
		m0, m1, m2, coRes := buildBaselineCohorts(30)
		setPass(&m1[len(m1)-1], true) // M1 30/30 vs M2 29/30: drop 1/30 <= 0.034.
		verdicts, err := report.EvaluateHypotheses(m0, m1, m2, coRes)
		if err != nil {
			t.Fatalf("EvaluateHypotheses: %v", err)
		}
		if !verdicts[0].Supported {
			t.Errorf("H1 Supported = false at drop 1/30, want true")
		}
		mc, err := stats.McNemarExact(pairedVerdicts(m1, m2))
		if err != nil {
			t.Fatalf("McNemarExact: %v", err)
		}
		assertFloat(t, "H1.PValue vs McNemarExact", verdicts[0].PValue, mc.PValue)
		assertFloat(t, "H1.PValue (one discordant pair)", verdicts[0].PValue, 1.0)

		m0, m1, m2, coRes = buildBaselineCohorts(10)
		setPass(&m1[len(m1)-1], true) // M1 10/10 vs M2 9/10: drop 0.10 > 0.034.
		verdicts, err = report.EvaluateHypotheses(m0, m1, m2, coRes)
		if err != nil {
			t.Fatalf("EvaluateHypotheses: %v", err)
		}
		if verdicts[0].Supported {
			t.Errorf("H1 Supported = true at drop 0.10, want false")
		}
	})

	t.Run("h2_rejections", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			mutate func(m0, m2 []report.TrialRecord)
		}{
			{"lower_pass_at_1", func(_, m2 []report.TrialRecord) {
				setPass(&m2[0], false)
				setPass(&m2[len(m2)-2], false)
			}},
			{"token_reduction_20pct", func(_, m2 []report.TrialRecord) {
				for i := range m2 {
					m2[i].Execution.TotalOutputTokens = 1600
				}
			}},
			{"slow_ttg_1_20x", func(_, m2 []report.TrialRecord) {
				for i := range m2 {
					m2[i].Execution.WallClockSec = 24.0
				}
			}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				m0, m1, m2, coRes := buildBaselineCohorts(10)
				tc.mutate(m0, m2)
				verdicts, err := report.EvaluateHypotheses(m0, m1, m2, coRes)
				if err != nil {
					t.Fatalf("EvaluateHypotheses: %v", err)
				}
				if verdicts[1].Supported {
					t.Errorf("H2 Supported = true, want false")
				}
			})
		}
	})

	t.Run("h3_boundary_and_reject", func(t *testing.T) {
		for _, tc := range []struct {
			tokPerStep float64
			want       bool
		}{{2.2, true}, {2.19, false}} {
			m0, m1, m2, coRes := buildBaselineCohorts(10)
			for i := range m2 {
				m2[i].SpecDelta.MeanTokensPerStep = tc.tokPerStep
			}
			verdicts, err := report.EvaluateHypotheses(m0, m1, m2, coRes)
			if err != nil {
				t.Fatalf("EvaluateHypotheses: %v", err)
			}
			if verdicts[2].Supported != tc.want {
				t.Errorf("H3 Supported = %v at tok/step %v, want %v", verdicts[2].Supported, tc.tokPerStep, tc.want)
			}
		}
	})

	t.Run("h4_boundary_and_rejections", func(t *testing.T) {
		for _, tc := range []struct {
			name             string
			oom              bool
			swapMiB, peakMem float64
			want             bool
		}{
			{"boundary_ok", false, 9.99, 90.0, true},
			{"oom_detected", true, 9.99, 90.0, false},
			{"swap_at_limit", false, 10.0, 90.0, false},
			{"peak_mem_over_limit", false, 9.99, 90.01, false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				m0, m1, m2, coRes := buildBaselineCohorts(10)
				for i := range coRes {
					coRes[i].Hardware.OOMDetected = tc.oom
					coRes[i].Hardware.MaxSwapDeltaMiB = tc.swapMiB
					coRes[i].Hardware.PeakMemUsedGiB = tc.peakMem
				}
				verdicts, err := report.EvaluateHypotheses(m0, m1, m2, coRes)
				if err != nil {
					t.Fatalf("EvaluateHypotheses: %v", err)
				}
				if verdicts[3].Supported != tc.want {
					t.Errorf("H4 Supported = %v (oom=%v swap=%v peak=%v), want %v",
						verdicts[3].Supported, tc.oom, tc.swapMiB, tc.peakMem, tc.want)
				}
			})
		}
	})
}

func TestConcurrentReadOnlySafety(t *testing.T) {
	m0, m1, m2, coRes := buildBaselineCohorts(10)

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			agg, err := report.AggregateProfile(m2)
			if err != nil {
				t.Errorf("AggregateProfile: %v", err)
				return
			}
			if _, err := report.AggregateProfile(m0); err != nil {
				t.Errorf("AggregateProfile control: %v", err)
			}
			verdicts, err := report.EvaluateHypotheses(m0, m1, m2, coRes)
			if err != nil {
				t.Errorf("EvaluateHypotheses: %v", err)
				return
			}
			if out := report.RenderMarkdownReport("Concurrency", []report.ProfileAggregate{agg}, verdicts); out == "" {
				t.Errorf("RenderMarkdownReport returned empty output")
			}
		}()
	}
	wg.Wait()
}
