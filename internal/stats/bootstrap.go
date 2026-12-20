package stats

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

var (
	// ErrInvalidBootstrapParams signals iterations < 1 or confidence outside (0.0, 1.0).
	ErrInvalidBootstrapParams = errors.New("stats: invalid bootstrap parameters")
)

// Summary is an immutable descriptive-statistics snapshot of a finite sample.
//
// Pre-conditions: constructed only from a non-empty sample of finite float64
// values, i.e. Count == len(values) > 0 and no element is NaN, +Inf or -Inf.
//
// Post-conditions: every field is finite and internally consistent with the
// source sample. Median, P90 and P95 are quantiles computed with Type 7 linear
// interpolation (the default definition used by R, NumPy and pandas), i.e. for
// probability p the sorted sample is indexed at h = (n - 1) * p and the value is
// the linear interpolation between the elements bracketing h. IQR = Q75 - Q25,
// also using Type 7 linear interpolation for Q25 and Q75. StdDev is the sample
// standard deviation computed with the n - 1 denominator for Count >= 2 and is
// exactly 0.0 for Count == 1. Min <= Median <= Max and Min <= Max always hold.
// A zero-valued Summary is only meaningful for an error return.
type Summary struct {
	Count  int
	Mean   float64
	Median float64
	StdDev float64
	Min    float64
	Max    float64
	P90    float64
	P95    float64
	IQR    float64
}

// Summarize computes descriptive statistics for a non-empty slice of finite values.
//
// Pre-conditions: len(values) > 0 and every element of values is finite
// (not NaN, not +Inf, not -Inf).
//
// Post-conditions: values is not mutated in any way, including the backing
// array, and may be safely reused by the caller. On success the returned
// Summary has Count == len(values), the arithmetic Mean, the sample StdDev
// (n - 1 denominator, and 0.0 when Count == 1), Min, Max, the Type 7
// linear-interpolated Median (p=0.50), P90 (p=0.90), P95 (p=0.95) and
// IQR (p=0.75 minus p=0.25). On precondition violation a zero-valued Summary
// and a non-nil error are returned: ErrEmptyInput when len(values) == 0, or
// ErrNonFiniteValue when any element is NaN or infinite. No other error values
// are returned.
func Summarize(values []float64) (Summary, error) {
	if len(values) == 0 {
		return Summary{}, ErrEmptyInput
	}

	// Copy first so the caller's backing array is never reordered by the sort,
	// while Welford's online algorithm accumulates the mean and sum of squared
	// deviations in a single numerically stable pass.
	sorted := make([]float64, len(values))
	var mean, m2 float64
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return Summary{}, ErrNonFiniteValue
		}
		sorted[i] = v
		delta := v - mean
		mean += delta / float64(i+1)
		m2 += delta * (v - mean)
	}

	slices.Sort(sorted)

	stdDev := 0.0
	if len(values) > 1 {
		stdDev = math.Sqrt(m2 / float64(len(values)-1))
	}

	median := linearQuantile(sorted, 0.50)
	p90 := linearQuantile(sorted, 0.90)
	p95 := linearQuantile(sorted, 0.95)
	q25 := linearQuantile(sorted, 0.25)
	q75 := linearQuantile(sorted, 0.75)
	iqr := q75 - q25

	// Guard against float64 overflow in the accumulators turning a valid,
	// finite sample into non-finite reported statistics.
	for _, stat := range []float64{mean, median, stdDev, sorted[0], sorted[len(sorted)-1], p90, p95, iqr} {
		if math.IsNaN(stat) || math.IsInf(stat, 0) {
			return Summary{}, ErrNonFiniteValue
		}
	}

	return Summary{
		Count:  len(values),
		Mean:   mean,
		Median: median,
		StdDev: stdDev,
		Min:    sorted[0],
		Max:    sorted[len(sorted)-1],
		P90:    p90,
		P95:    p95,
		IQR:    iqr,
	}, nil
}

// BootstrapCI is an immutable percentile bootstrap confidence interval for the
// mean paired difference between a baseline and a candidate measurement series.
//
// Pre-conditions: constructed only from a successful PairedBootstrapMeanDiff
// call, so PointEstimate, Lower and Upper are finite, Lower <= Upper,
// Confidence is strictly inside (0.0, 1.0) and Iterations >= 1.
//
// Post-conditions: Lower and Upper are the alpha/2 and 1 - alpha/2 percentiles
// of the resampled mean-difference distribution obtained with Type 7 linear
// interpolation, where alpha = 1 - Confidence. PointEstimate is the observed
// (non-resampled) mean difference and always lies within [Lower, Upper] for
// degenerate inputs where every paired difference is identical. The struct
// carries no references to caller-owned slices.
type BootstrapCI struct {
	PointEstimate float64
	Lower         float64
	Upper         float64
	Confidence    float64
	Iterations    int
}

// PairedBootstrapMeanDiff computes a deterministic percentile bootstrap
// confidence interval for the mean of the paired differences candidate[i] -
// baseline[i].
//
// Pre-conditions: len(baseline) == len(candidate) > 0; every element of
// baseline and candidate is finite (not NaN, not +Inf, not -Inf), which
// implies every paired difference candidate[i] - baseline[i] is finite;
// iterations >= 1; and 0.0 < confidence < 1.0 with confidence finite.
//
// Post-conditions: baseline and candidate are not mutated in any way, including
// their backing arrays, and may be safely reused by the caller. Resampling of
// the paired differences candidate[i] - baseline[i] is performed with a local
// math/rand/v2 PCG PRNG seeded from seed, so identical arguments always yield
// identical results without touching global random state. The returned
// BootstrapCI has PointEstimate equal to the observed mean difference, the
// percentile interval [Lower, Upper] at alpha/2 and 1 - alpha/2 via Type 7
// linear interpolation where alpha = 1 - confidence, Lower <= Upper,
// Confidence == confidence and Iterations == iterations. On precondition
// violation a zero-valued BootstrapCI and a non-nil error are returned:
// ErrLengthMismatch when the lengths differ, ErrEmptyInput when both slices are
// empty, ErrNonFiniteValue when any element or paired difference is NaN or
// infinite, or ErrInvalidBootstrapParams when iterations < 1 or confidence is
// outside (0.0, 1.0) or is NaN or infinite. No other error values are returned.
func PairedBootstrapMeanDiff(baseline, candidate []float64, seed int64, iterations int, confidence float64) (BootstrapCI, error) {
	if len(baseline) != len(candidate) {
		return BootstrapCI{}, fmt.Errorf("%w: baseline=%d candidate=%d", ErrLengthMismatch, len(baseline), len(candidate))
	}
	if len(baseline) == 0 {
		return BootstrapCI{}, ErrEmptyInput
	}
	if iterations < 1 || math.IsNaN(confidence) || math.IsInf(confidence, 0) || confidence <= 0.0 || confidence >= 1.0 {
		return BootstrapCI{}, fmt.Errorf("%w: iterations=%d confidence=%g", ErrInvalidBootstrapParams, iterations, confidence)
	}

	n := len(baseline)
	diffs := make([]float64, n)
	var pointEstimate float64
	for i := range n {
		a, b := baseline[i], candidate[i]
		if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) {
			return BootstrapCI{}, ErrNonFiniteValue
		}
		d := b - a
		if math.IsNaN(d) || math.IsInf(d, 0) {
			return BootstrapCI{}, ErrNonFiniteValue
		}
		diffs[i] = d
		pointEstimate += (d - pointEstimate) / float64(i+1)
	}

	// Local PCG stream: deterministic for a given seed and free of any global
	// RNG state, so concurrent callers cannot perturb each other.
	s1 := uint64(seed)
	s2 := s1 ^ 0x9e3779b97f4a7c15
	rng := rand.New(rand.NewPCG(s1, s2))

	bootMeans := make([]float64, iterations)
	for b := 0; b < iterations; b++ {
		var bMean float64
		for j := 0; j < n; j++ {
			v := diffs[rng.IntN(n)]
			bMean += (v - bMean) / float64(j+1)
		}
		bootMeans[b] = bMean
	}

	slices.Sort(bootMeans)

	alpha := 1.0 - confidence
	return BootstrapCI{
		PointEstimate: pointEstimate,
		Lower:         linearQuantile(bootMeans, alpha/2.0),
		Upper:         linearQuantile(bootMeans, 1.0-alpha/2.0),
		Confidence:    confidence,
		Iterations:    iterations,
	}, nil
}

// CandidatePoint is an immutable evaluation data point for a single model
// candidate, ordered so that higher PassAt1 and lower cost and latency are
// better.
//
// Pre-conditions: ID identifies one candidate, and PassAt1, MeanOutputTokens
// and MedianTimeToGreenSec are expected to be finite (not NaN, not +Inf,
// not -Inf).
//
// Post-conditions: the three metrics are the only values considered during
// dominance comparisons; ID is carried through unchanged and never compared.
// The struct holds no references to caller-owned memory.
type CandidatePoint struct {
	ID                   string
	PassAt1              float64
	MeanOutputTokens     float64
	MedianTimeToGreenSec float64
}

// ParetoOptimal returns the non-dominated subset of points for the objectives
// "maximize PassAt1, minimize MeanOutputTokens, minimize MedianTimeToGreenSec".
//
// Pre-conditions: the metric fields of every element are expected to be finite;
// a nil or empty slice is accepted and needs no special handling by the caller.
//
// Post-conditions: points is not mutated in any way, including its backing
// array, and may be safely reused by the caller. The result is a newly
// allocated slice containing every non-dominated candidate in its original
// input order. Candidate A dominates candidate B iff A.PassAt1 >= B.PassAt1,
// A.MeanOutputTokens <= B.MeanOutputTokens and
// A.MedianTimeToGreenSec <= B.MedianTimeToGreenSec, with at least one strict
// inequality. Exact ties do not dominate each other and are all retained. An
// empty non-nil slice is returned when len(points) == 0. The result never
// aliases the input slice and this function never returns nil.
func ParetoOptimal(points []CandidatePoint) []CandidatePoint {
	if len(points) == 0 {
		return []CandidatePoint{}
	}

	frontier := make([]CandidatePoint, 0, len(points))
	for i, cand := range points {
		dominated := false
		for j, other := range points {
			if i != j && dominates(other, cand) {
				dominated = true
				break
			}
		}
		if !dominated {
			frontier = append(frontier, cand)
		}
	}
	return frontier
}

// linearQuantile returns the Hyndman and Fan Type 7 linear-interpolated
// quantile of a sorted sample at probability p.
//
// Pre-conditions: len(sorted) >= 1, sorted is non-decreasing, and p lies in
// [0.0, 1.0].
//
// Post-conditions: the result is one of the samples when p <= 0.0 or
// p >= 1.0 or n == 1; otherwise it is sorted[lo] + frac * (sorted[hi] -
// sorted[lo]) with h = p * (n - 1), lo = floor(h), hi = ceil(h) and
// frac = h - lo, so it always lies within [sorted[0], sorted[n-1]]. The
// backing array of sorted is only read, never mutated.
func linearQuantile(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 1 || p <= 0.0 {
		return sorted[0]
	}
	if p >= 1.0 {
		return sorted[n-1]
	}
	h := p * float64(n-1)
	lo := int(math.Floor(h))
	hi := int(math.Ceil(h))
	if lo == hi {
		return sorted[lo]
	}
	frac := h - float64(lo)
	return sorted[lo] + frac*(sorted[hi]-sorted[lo])
}

// dominates reports whether candidate a is at least as good as candidate b on
// every objective and strictly better on at least one.
//
// Pre-conditions: a and b carry the metric semantics of CandidatePoint, i.e.
// higher PassAt1 and lower MeanOutputTokens and MedianTimeToGreenSec are better.
//
// Post-conditions: returns true iff a.PassAt1 >= b.PassAt1,
// a.MeanOutputTokens <= b.MeanOutputTokens and a.MedianTimeToGreenSec <=
// b.MedianTimeToGreenSec with at least one strict inequality, so exact ties
// never dominate each other and the relation is irreflexive. ID is never
// compared and neither argument is mutated.
func dominates(a, b CandidatePoint) bool {
	atLeast := a.PassAt1 >= b.PassAt1 &&
		a.MeanOutputTokens <= b.MeanOutputTokens &&
		a.MedianTimeToGreenSec <= b.MedianTimeToGreenSec
	strict := a.PassAt1 > b.PassAt1 ||
		a.MeanOutputTokens < b.MeanOutputTokens ||
		a.MedianTimeToGreenSec < b.MedianTimeToGreenSec
	return atLeast && strict
}
