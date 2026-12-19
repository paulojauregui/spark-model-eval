package stats

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sync"
	"testing"
)

// summaryTol is the absolute tolerance used for exact Type 7 quantile and
// moment comparisons; the reference values below are analytically exact.
const summaryTol = 1e-12

// cloneFloats returns an independent copy of v.
// Pre-conditions: none; v may be nil. Post-conditions: same length and
// elements as v, no shared backing array.
func cloneFloats(v []float64) []float64 { return append([]float64(nil), v...) }

// clonePoints returns an independent copy of points.
// Pre-conditions: none; points may be nil. Post-conditions: element-wise equal
// to points, no shared backing array.
func clonePoints(points []CandidatePoint) []CandidatePoint {
	return append([]CandidatePoint(nil), points...)
}

// floatField pairs a field label with the got and want values for table checks.
type floatField struct {
	name string
	got  float64
	want float64
}

// checkSummary asserts got matches want field-wise and re-checks the ordering
// and sign invariants guaranteed for every Summary. Pre-conditions: want holds
// analytically exact reference values. Post-conditions: every mismatched field,
// every violation of Min <= Median <= P90 <= P95 <= Max and any negative IQR or
// StdDev is reported; neither argument is mutated.
func checkSummary(t *testing.T, got, want Summary) {
	t.Helper()
	if got.Count != want.Count {
		t.Errorf("Count = %d, want %d", got.Count, want.Count)
	}
	for _, f := range []floatField{
		{"Mean", got.Mean, want.Mean}, {"Median", got.Median, want.Median},
		{"StdDev", got.StdDev, want.StdDev}, {"Min", got.Min, want.Min},
		{"Max", got.Max, want.Max}, {"P90", got.P90, want.P90},
		{"P95", got.P95, want.P95}, {"IQR", got.IQR, want.IQR},
	} {
		if !almostEqual(f.got, f.want, summaryTol) {
			t.Errorf("%s = %.17g, want %.17g", f.name, f.got, f.want)
		}
	}
	if !(got.Min <= got.Median && got.Median <= got.P90 && got.P90 <= got.P95 && got.P95 <= got.Max) {
		t.Errorf("ordering violated: Min=%.17g Median=%.17g P90=%.17g P95=%.17g Max=%.17g", got.Min, got.Median, got.P90, got.P95, got.Max)
	}
	if got.IQR < 0.0 || got.StdDev < 0.0 {
		t.Errorf("IQR = %.17g, StdDev = %.17g, want both >= 0", got.IQR, got.StdDev)
	}
}

// checkCIFinite asserts every numeric field of a BootstrapCI is finite.
// Pre-conditions: got came from a successful PairedBootstrapMeanDiff call.
// Post-conditions: failures recorded for any NaN or infinite field.
func checkCIFinite(t *testing.T, got BootstrapCI) {
	t.Helper()
	for _, f := range []struct {
		name string
		v    float64
	}{
		{"PointEstimate", got.PointEstimate}, {"Lower", got.Lower}, {"Upper", got.Upper}, {"Confidence", got.Confidence},
	} {
		if math.IsNaN(f.v) || math.IsInf(f.v, 0) {
			t.Errorf("%s = %v, want finite", f.name, f.v)
		}
	}
}

// mustBootstrap calls PairedBootstrapMeanDiff and aborts the test on error.
// Pre-conditions: arguments are valid per the production contract.
// Post-conditions: returns the BootstrapCI of a successful call.
func mustBootstrap(t *testing.T, baseline, candidate []float64, seed int64, iterations int, confidence float64) BootstrapCI {
	t.Helper()
	got, err := PairedBootstrapMeanDiff(baseline, candidate, seed, iterations, confidence)
	if err != nil {
		t.Fatalf("PairedBootstrapMeanDiff(%v, %v, %d, %d, %v) unexpected error: %v", baseline, candidate, seed, iterations, confidence, err)
	}
	return got
}

// TestSummarize_ReferenceValues pins Type 7 linear-interpolated quantiles
// (h = (n-1)*p), sample StdDev with n-1 denominator, IQR = Q75 - Q25, the
// ordering invariants and input immutability.
func TestSummarize_ReferenceValues(t *testing.T) {
	tests := []struct {
		name string
		in   []float64
		want Summary
	}{
		{name: "single element", in: []float64{42.5}, want: Summary{Count: 1, Mean: 42.5, Median: 42.5, StdDev: 0, Min: 42.5, Max: 42.5, P90: 42.5, P95: 42.5, IQR: 0}},
		{name: "two elements unsorted", in: []float64{20, 10}, want: Summary{Count: 2, Mean: 15, Median: 15, StdDev: math.Sqrt(50), Min: 10, Max: 20, P90: 19, P95: 19.5, IQR: 5}},
		{name: "four elements unsorted", in: []float64{4, 1, 3, 2}, want: Summary{Count: 4, Mean: 2.5, Median: 2.5, StdDev: math.Sqrt(5.0 / 3.0), Min: 1, Max: 4, P90: 3.7, P95: 3.85, IQR: 1.5}},
		{name: "five elements unsorted", in: []float64{50, 10, 40, 20, 30}, want: Summary{Count: 5, Mean: 30, Median: 30, StdDev: math.Sqrt(250), Min: 10, Max: 50, P90: 46, P95: 48, IQR: 20}},
		{name: "constant negative", in: []float64{-3.5, -3.5, -3.5, -3.5}, want: Summary{Count: 4, Mean: -3.5, Median: -3.5, StdDev: 0, Min: -3.5, Max: -3.5, P90: -3.5, P95: -3.5, IQR: 0}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			before := cloneFloats(tc.in)
			got, err := Summarize(tc.in)
			if err != nil {
				t.Fatalf("Summarize(%v) unexpected error: %v", tc.in, err)
			}
			checkSummary(t, got, tc.want)
			if !reflect.DeepEqual(tc.in, before) {
				t.Errorf("input mutated: got %v, want %v", tc.in, before)
			}
		})
	}
}

// TestSummarize_InvalidInputs rejects empty and non-finite inputs with the
// package sentinels and a zero Summary.
func TestSummarize_InvalidInputs(t *testing.T) {
	tests := []struct {
		name    string
		in      []float64
		wantErr error
	}{
		{name: "nil", in: nil, wantErr: ErrEmptyInput},
		{name: "empty", in: []float64{}, wantErr: ErrEmptyInput},
		{name: "nan", in: []float64{1, math.NaN(), 3}, wantErr: ErrNonFiniteValue},
		{name: "positive inf", in: []float64{math.Inf(1), 2}, wantErr: ErrNonFiniteValue},
		{name: "negative inf", in: []float64{1, math.Inf(-1)}, wantErr: ErrNonFiniteValue},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := Summarize(tc.in)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Summarize(%v) error = %v, want %v", tc.in, err, tc.wantErr)
			}
			if got != (Summary{}) {
				t.Errorf("Summarize(%v) = %+v on invalid input, want zero value", tc.in, got)
			}
		})
	}
}

// TestPairedBootstrapMeanDiff_DeterminismAndBehavior covers degenerate and
// shifted inputs, fixed-seed reproducibility, seed sensitivity, confidence
// monotonicity and input immutability.
func TestPairedBootstrapMeanDiff_DeterminismAndBehavior(t *testing.T) {
	t.Run("constant difference", func(t *testing.T) {
		baseline, candidate := []float64{10, 20, 30, 40}, []float64{12.5, 22.5, 32.5, 42.5}
		baselineCopy, candidateCopy := cloneFloats(baseline), cloneFloats(candidate)
		got := mustBootstrap(t, baseline, candidate, 42, 500, 0.95)
		if want := (BootstrapCI{PointEstimate: 2.5, Lower: 2.5, Upper: 2.5, Confidence: 0.95, Iterations: 500}); got != want {
			t.Errorf("BootstrapCI = %+v, want %+v", got, want)
		}
		if !reflect.DeepEqual(baseline, baselineCopy) || !reflect.DeepEqual(candidate, candidateCopy) {
			t.Errorf("inputs mutated: baseline=%v candidate=%v", baseline, candidate)
		}
	})
	t.Run("single pair", func(t *testing.T) {
		got := mustBootstrap(t, []float64{10}, []float64{13}, 7, 200, 0.90)
		if got.PointEstimate != 3.0 || got.Lower != 3.0 || got.Upper != 3.0 {
			t.Errorf("degenerate CI = %+v, want PointEstimate, Lower and Upper all 3", got)
		}
	})
	t.Run("single iteration", func(t *testing.T) {
		got := mustBootstrap(t, []float64{0, 0, 0, 0}, []float64{1, 2, 3, 4}, 5, 1, 0.95)
		if got.Iterations != 1 {
			t.Errorf("Iterations = %d, want 1", got.Iterations)
		}
		if got.Lower != got.Upper {
			t.Errorf("Lower = %.17g, Upper = %.17g, want equal for a single replicate", got.Lower, got.Upper)
		}
		checkCIFinite(t, got)
	})

	variedBaseline, variedCandidate := []float64{0, 0, 0, 0, 0, 0, 0, 0}, []float64{1, 2, 3, 4, 5, 6, 7, 8}
	baselineCopy, candidateCopy := cloneFloats(variedBaseline), cloneFloats(variedCandidate)

	t.Run("positive shift point estimate and bounds", func(t *testing.T) {
		got := mustBootstrap(t, variedBaseline, variedCandidate, 12345, 1000, 0.95)
		checkCIFinite(t, got)
		if !almostEqual(got.PointEstimate, 4.5, 1e-12) {
			t.Errorf("PointEstimate = %.17g, want 4.5", got.PointEstimate)
		}
		if !(got.Lower > 0.0 && got.Lower < got.PointEstimate && got.PointEstimate < got.Upper && got.Upper <= 8.0) {
			t.Errorf("interval [%v, %v] does not bracket 4.5 inside (0, 8] for PointEstimate %.17g", got.Lower, got.Upper, got.PointEstimate)
		}
		if got.Iterations != 1000 || got.Confidence != 0.95 {
			t.Errorf("Iterations, Confidence = %d, %v, want 1000, 0.95", got.Iterations, got.Confidence)
		}
	})
	t.Run("same seed is exactly reproducible", func(t *testing.T) {
		got1 := mustBootstrap(t, variedBaseline, variedCandidate, 12345, 1000, 0.95)
		got2 := mustBootstrap(t, variedBaseline, variedCandidate, 12345, 1000, 0.95)
		if got1 != got2 {
			t.Errorf("seeded calls differ: %+v vs %+v", got1, got2)
		}
	})
	t.Run("different seed shifts quantiles", func(t *testing.T) {
		a := mustBootstrap(t, variedBaseline, variedCandidate, 12345, 200, 0.95)
		b := mustBootstrap(t, variedBaseline, variedCandidate, 99999, 200, 0.95)
		checkCIFinite(t, a)
		checkCIFinite(t, b)
		if !almostEqual(a.PointEstimate, 4.5, 1e-12) || !almostEqual(b.PointEstimate, 4.5, 1e-12) {
			t.Fatalf("PointEstimate = %.17g and %.17g, want both 4.5", a.PointEstimate, b.PointEstimate)
		}
		if !(a.Lower <= a.Upper && b.Lower <= b.Upper) {
			t.Fatalf("interval ordering violated: %+v %+v", a, b)
		}
		if a.Lower == b.Lower && a.Upper == b.Upper {
			t.Errorf("seeds 12345 and 99999 produced identical interval [%v, %v]", a.Lower, a.Upper)
		}
	})
	t.Run("wider confidence widens interval", func(t *testing.T) {
		ci80 := mustBootstrap(t, variedBaseline, variedCandidate, 12345, 1000, 0.80)
		ci95 := mustBootstrap(t, variedBaseline, variedCandidate, 12345, 1000, 0.95)
		if !(ci95.Lower <= ci80.Lower && ci95.Upper >= ci80.Upper) {
			t.Errorf("95 percent interval [%v, %v] is not at least as wide as 80 percent interval [%v, %v]", ci95.Lower, ci95.Upper, ci80.Lower, ci80.Upper)
		}
	})

	if !reflect.DeepEqual(variedBaseline, baselineCopy) {
		t.Errorf("baseline mutated: got %v, want %v", variedBaseline, baselineCopy)
	}
	if !reflect.DeepEqual(variedCandidate, candidateCopy) {
		t.Errorf("candidate mutated: got %v, want %v", variedCandidate, candidateCopy)
	}
}

// TestPairedBootstrapMeanDiff_InvalidInputs rejects empty, mismatched,
// non-finite or overflowing inputs and out-of-range iterations or confidence.
func TestPairedBootstrapMeanDiff_InvalidInputs(t *testing.T) {
	okBase, okCand := []float64{1, 2}, []float64{3, 4}
	tests := []struct {
		name       string
		baseline   []float64
		candidate  []float64
		iterations int
		confidence float64
		wantErr    error
	}{
		{name: "nil slices", baseline: nil, candidate: nil, iterations: 100, confidence: 0.95, wantErr: ErrEmptyInput},
		{name: "empty slices", baseline: []float64{}, candidate: []float64{}, iterations: 100, confidence: 0.95, wantErr: ErrEmptyInput},
		{name: "length mismatch", baseline: []float64{1, 2}, candidate: []float64{1}, iterations: 100, confidence: 0.95, wantErr: ErrLengthMismatch},
		{name: "nan baseline", baseline: []float64{math.NaN(), 2}, candidate: okCand, iterations: 100, confidence: 0.95, wantErr: ErrNonFiniteValue},
		{name: "positive inf candidate", baseline: okBase, candidate: []float64{math.Inf(1), 4}, iterations: 100, confidence: 0.95, wantErr: ErrNonFiniteValue},
		{name: "negative inf baseline", baseline: []float64{math.Inf(-1), 2}, candidate: okCand, iterations: 100, confidence: 0.95, wantErr: ErrNonFiniteValue},
		{name: "overflowing difference", baseline: []float64{-math.MaxFloat64}, candidate: []float64{math.MaxFloat64}, iterations: 100, confidence: 0.95, wantErr: ErrNonFiniteValue},
		{name: "zero iterations", baseline: okBase, candidate: okCand, iterations: 0, confidence: 0.95, wantErr: ErrInvalidBootstrapParams},
		{name: "negative iterations", baseline: okBase, candidate: okCand, iterations: -10, confidence: 0.95, wantErr: ErrInvalidBootstrapParams},
		{name: "confidence zero", baseline: okBase, candidate: okCand, iterations: 100, confidence: 0.0, wantErr: ErrInvalidBootstrapParams},
		{name: "confidence one", baseline: okBase, candidate: okCand, iterations: 100, confidence: 1.0, wantErr: ErrInvalidBootstrapParams},
		{name: "confidence negative", baseline: okBase, candidate: okCand, iterations: 100, confidence: -0.1, wantErr: ErrInvalidBootstrapParams},
		{name: "confidence above one", baseline: okBase, candidate: okCand, iterations: 100, confidence: 1.1, wantErr: ErrInvalidBootstrapParams},
		{name: "confidence nan", baseline: okBase, candidate: okCand, iterations: 100, confidence: math.NaN(), wantErr: ErrInvalidBootstrapParams},
		{name: "confidence inf", baseline: okBase, candidate: okCand, iterations: 100, confidence: math.Inf(1), wantErr: ErrInvalidBootstrapParams},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := PairedBootstrapMeanDiff(tc.baseline, tc.candidate, 1, tc.iterations, tc.confidence)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("PairedBootstrapMeanDiff error = %v, want %v", err, tc.wantErr)
			}
			if got != (BootstrapCI{}) {
				t.Errorf("PairedBootstrapMeanDiff = %+v on invalid input, want zero value", got)
			}
		})
	}
}

// dominatesRef is the test-local reference dominance predicate.
// Pre-conditions: a and b carry finite metrics. Post-conditions: true iff a is
// at least as good as b on PassAt1 (higher), MeanOutputTokens and
// MedianTimeToGreenSec (lower) with at least one strict improvement; exact ties
// never dominate each other.
func dominatesRef(a, b CandidatePoint) bool {
	atLeast := a.PassAt1 >= b.PassAt1 && a.MeanOutputTokens <= b.MeanOutputTokens && a.MedianTimeToGreenSec <= b.MedianTimeToGreenSec
	strict := a.PassAt1 > b.PassAt1 || a.MeanOutputTokens < b.MeanOutputTokens || a.MedianTimeToGreenSec < b.MedianTimeToGreenSec
	return atLeast && strict
}

// assertParetoInvariants checks the two universal frontier post-conditions.
// Pre-conditions: input is the unmodified caller slice and got came from
// ParetoOptimal(input). Post-conditions: failures recorded when a returned
// point dominates another returned point, or an omitted input point is
// dominated by no returned point.
func assertParetoInvariants(t *testing.T, input, got []CandidatePoint) {
	t.Helper()
	for _, a := range got {
		for _, b := range got {
			if a.ID != b.ID && dominatesRef(a, b) {
				t.Errorf("returned point %s dominates returned point %s", a.ID, b.ID)
			}
		}
	}
	for _, p := range input {
		returned, covered := false, false
		for _, g := range got {
			if g.ID == p.ID {
				returned = true
			}
			if dominatesRef(g, p) {
				covered = true
			}
		}
		if !returned && !covered {
			t.Errorf("omitted point %s is not dominated by any returned point", p.ID)
		}
	}
}

// TestParetoOptimal_DominanceAndOrder covers empty input, single point,
// single-axis dominance, exact ties and frontier order preservation.
func TestParetoOptimal_DominanceAndOrder(t *testing.T) {
	t.Run("nil and empty yield non-nil empty slice", func(t *testing.T) {
		for _, in := range [][]CandidatePoint{nil, {}} {
			if got := ParetoOptimal(in); got == nil || len(got) != 0 {
				t.Errorf("ParetoOptimal(%v) = %+v, want non-nil empty slice", in, got)
			}
		}
	})
	t.Run("single point", func(t *testing.T) {
		input := []CandidatePoint{{ID: "solo", PassAt1: 0.4, MeanOutputTokens: 90, MedianTimeToGreenSec: 7}}
		want := clonePoints(input)
		got := ParetoOptimal(input)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("ParetoOptimal = %+v, want %+v", got, want)
		}
		got[0].ID, got[0].PassAt1 = "mutated", 1.0
		if !reflect.DeepEqual(input, want) {
			t.Errorf("input aliased by result: got %+v, want %+v", input, want)
		}
	})
	axisCases := []struct {
		name string
		in   []CandidatePoint
	}{
		{name: "higher pass at one", in: []CandidatePoint{{ID: "win", PassAt1: 0.80, MeanOutputTokens: 100, MedianTimeToGreenSec: 10}, {ID: "lose", PassAt1: 0.70, MeanOutputTokens: 100, MedianTimeToGreenSec: 10}}},
		{name: "lower tokens", in: []CandidatePoint{{ID: "win", PassAt1: 0.80, MeanOutputTokens: 90, MedianTimeToGreenSec: 10}, {ID: "lose", PassAt1: 0.80, MeanOutputTokens: 120, MedianTimeToGreenSec: 10}}},
		{name: "lower time to green", in: []CandidatePoint{{ID: "win", PassAt1: 0.80, MeanOutputTokens: 100, MedianTimeToGreenSec: 8}, {ID: "lose", PassAt1: 0.80, MeanOutputTokens: 100, MedianTimeToGreenSec: 15}}},
	}
	for _, tc := range axisCases {
		t.Run(tc.name, func(t *testing.T) {
			got := ParetoOptimal(tc.in)
			if len(got) != 1 || got[0].ID != "win" {
				t.Errorf("ParetoOptimal = %+v, want single point win", got)
			}
			assertParetoInvariants(t, tc.in, got)
		})
	}
	t.Run("exact ties retained", func(t *testing.T) {
		input := []CandidatePoint{
			{ID: "tie-a", PassAt1: 0.5, MeanOutputTokens: 100, MedianTimeToGreenSec: 10},
			{ID: "tie-b", PassAt1: 0.5, MeanOutputTokens: 100, MedianTimeToGreenSec: 10},
			{ID: "dominated", PassAt1: 0.4, MeanOutputTokens: 120, MedianTimeToGreenSec: 12},
		}
		got := ParetoOptimal(input)
		if !reflect.DeepEqual(got, []CandidatePoint{input[0], input[1]}) {
			t.Errorf("ParetoOptimal = %+v, want both ties in input order", got)
		}
		assertParetoInvariants(t, input, got)
	})
	t.Run("multi point frontier order preserved", func(t *testing.T) {
		input := []CandidatePoint{
			{ID: "p0", PassAt1: 0.90, MeanOutputTokens: 100, MedianTimeToGreenSec: 10},
			{ID: "p1", PassAt1: 0.50, MeanOutputTokens: 200, MedianTimeToGreenSec: 20},
			{ID: "p2", PassAt1: 0.95, MeanOutputTokens: 150, MedianTimeToGreenSec: 15},
			{ID: "p3", PassAt1: 0.95, MeanOutputTokens: 200, MedianTimeToGreenSec: 15},
			{ID: "p4", PassAt1: 0.80, MeanOutputTokens: 160, MedianTimeToGreenSec: 16},
			{ID: "p5", PassAt1: 0.70, MeanOutputTokens: 80, MedianTimeToGreenSec: 30},
		}
		before := clonePoints(input)
		got := ParetoOptimal(input)
		want := []CandidatePoint{input[0], input[2], input[5]}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("ParetoOptimal = %+v, want %+v in input order", got, want)
		}
		if !reflect.DeepEqual(input, before) {
			t.Errorf("input mutated by ParetoOptimal: got %+v, want %+v", input, before)
		}
		assertParetoInvariants(t, input, got)
	})
}

// TestBootstrapAndPareto_ConcurrentSafety runs every entry point from 8
// goroutines x 20 rounds over shared read-only slices and requires each result
// to match the serial baseline (run with -race to detect data races).
func TestBootstrapAndPareto_ConcurrentSafety(t *testing.T) {
	const goroutines, rounds = 8, 20
	values := []float64{50, 10, 40, 20, 30, 5, 45, 25}
	baseline, candidate := []float64{0, 0, 0, 0, 0, 0, 0, 0}, []float64{1, 2, 3, 4, 5, 6, 7, 8}
	points := []CandidatePoint{
		{ID: "p0", PassAt1: 0.90, MeanOutputTokens: 100, MedianTimeToGreenSec: 10},
		{ID: "p1", PassAt1: 0.50, MeanOutputTokens: 200, MedianTimeToGreenSec: 20},
		{ID: "p2", PassAt1: 0.95, MeanOutputTokens: 150, MedianTimeToGreenSec: 15},
		{ID: "p3", PassAt1: 0.70, MeanOutputTokens: 80, MedianTimeToGreenSec: 30},
	}
	pointsCopy := clonePoints(points)

	wantSummary, err := Summarize(values)
	if err != nil {
		t.Fatalf("serial Summarize baseline failed: %v", err)
	}
	wantCI, err := PairedBootstrapMeanDiff(baseline, candidate, 12345, 200, 0.95)
	if err != nil {
		t.Fatalf("serial PairedBootstrapMeanDiff baseline failed: %v", err)
	}
	wantFrontier := ParetoOptimal(points)
	if len(wantFrontier) == 0 {
		t.Fatalf("serial ParetoOptimal baseline returned an empty frontier, got %+v", wantFrontier)
	}

	problems := make(chan string, goroutines*rounds*3)
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < rounds; i++ {
				if gotSummary, err := Summarize(values); err != nil || gotSummary != wantSummary {
					problems <- fmt.Sprintf("goroutine %d Summarize = %+v/%v, want %+v/<nil>", id, gotSummary, err, wantSummary)
				}
				if gotCI, err := PairedBootstrapMeanDiff(baseline, candidate, 12345, 200, 0.95); err != nil || gotCI != wantCI {
					problems <- fmt.Sprintf("goroutine %d PairedBootstrapMeanDiff = %+v/%v, want %+v/<nil>", id, gotCI, err, wantCI)
				}
				if gotFrontier := ParetoOptimal(points); !reflect.DeepEqual(gotFrontier, wantFrontier) {
					problems <- fmt.Sprintf("goroutine %d ParetoOptimal = %+v, want %+v", id, gotFrontier, wantFrontier)
				}
			}
		}(g)
	}
	wg.Wait()
	close(problems)
	for msg := range problems {
		t.Error(msg)
	}
	if !reflect.DeepEqual(points, pointsCopy) {
		t.Errorf("shared candidate slice mutated by ParetoOptimal: got %+v, want %+v", points, pointsCopy)
	}
}
