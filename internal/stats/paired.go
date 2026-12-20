// Package stats provides statistical helpers for comparing two models on
// shared evaluation items: the unbiased pass@k estimator, McNemar's exact
// test on paired binary outcomes, and the Wilcoxon signed-rank test on paired
// continuous scores.
package stats

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

const (
	// passAtKProductLimit caps the product-form term count before pass@k
	// switches to log-gamma space for very large sample counts.
	passAtKProductLimit = 10000
	// mcnemarTermEpsilon is the relative tail threshold that stops the
	// downward ratio summation of binomial terms early.
	mcnemarTermEpsilon = 1e-17
)

// Sentinel errors returned by this package. Callers may compare with
// errors.Is; wrapped variants are allowed as long as the sentinel is retained.
var (
	// ErrInvalidPassAtK signals n, c, or k outside the documented bounds.
	ErrInvalidPassAtK = errors.New("stats: invalid pass@k parameters")
	// ErrEmptyInput signals an empty slice where at least one element is required.
	ErrEmptyInput = errors.New("stats: input slice must not be empty")
	// ErrLengthMismatch signals baseline and candidate slices of differing length.
	ErrLengthMismatch = errors.New("stats: baseline and candidate slices must have equal length")
	// ErrNonFiniteValue signals NaN or +/-Inf inside an input slice.
	ErrNonFiniteValue = errors.New("stats: input contains NaN or infinite value")
)

// McNemarResult holds the 2x2 contingency counts for a paired binary
// comparison together with the exact two-sided binomial p-value computed on
// the discordant cells.
//
// Pre-conditions: Produced by McNemarExact from a non-empty slice of paired
// boolean outcomes [2]bool where index 0 is model A and index 1 is model B.
//
// Post-conditions: TotalPairs == BothPass + BothFail + AOnlyPass + BOnlyPass,
// all counts are non-negative, and PValue lies in [0.0, 1.0].
type McNemarResult struct {
	// TotalPairs is the number of pairs inspected.
	TotalPairs int
	// BothPass counts pairs where A and B both passed (concordant cell).
	BothPass int
	// BothFail counts pairs where A and B both failed (concordant cell).
	BothFail int
	// AOnlyPass counts pairs where A passed and B failed (discordant cell).
	AOnlyPass int
	// BOnlyPass counts pairs where A failed and B passed (discordant cell).
	BOnlyPass int
	// PValue is the exact two-sided binomial p-value on the discordant cells,
	// or 1.0 when there are no discordant pairs.
	PValue float64
}

// WilcoxonResult holds the signed-rank statistics for a paired continuous
// comparison using the tie-corrected normal approximation.
//
// Pre-conditions: Produced by WilcoxonSignedRank from equal-length non-empty
// finite baseline and candidate slices.
//
// Post-conditions: 0 <= NonZeroN <= N, WPlus >= 0, WMinus >= 0,
// WPlus + WMinus == float64(NonZeroN*(NonZeroN+1))/2.0, PValueTwoSided lies in
// [0.0, 1.0], and PValueOneSided lies in [0.0, 0.5].
type WilcoxonResult struct {
	// N is the number of pairs supplied (len(baseline) == len(candidate)).
	N int
	// NonZeroN is the number of pairs whose difference is not exactly zero.
	NonZeroN int
	// WPlus is the sum of ranks assigned to strictly positive differences.
	WPlus float64
	// WMinus is the sum of ranks assigned to strictly negative differences.
	WMinus float64
	// ZScore is the tie-corrected normal-approximation test statistic.
	ZScore float64
	// PValueTwoSided is the two-sided p-value, in [0.0, 1.0].
	PValueTwoSided float64
	// PValueOneSided is the one-sided p-value, in [0.0, 0.5].
	PValueOneSided float64
}

// PassAtK returns the unbiased Chen et al. pass@k estimator,
// 1 - C(n-c, k)/C(n, k), for n total samples of which c passed, evaluated at
// a cutoff of k samples.
//
// Pre-conditions: n >= 1, 1 <= k <= n, and 0 <= c <= n.
//
// Post-conditions: Returns the unbiased Chen et al. pass@k estimator
// 1 - C(n-c, k)/C(n, k) in [0.0, 1.0] computed without integer overflow, or
// wraps ErrInvalidPassAtK on invalid bounds.
func PassAtK(n, c, k int) (float64, error) {
	if n < 1 || k < 1 || k > n || c < 0 || c > n {
		return 0, fmt.Errorf("%w: n=%d c=%d k=%d", ErrInvalidPassAtK, n, c, k)
	}

	switch {
	case c == 0:
		return 0.0, nil
	case n-c < k:
		// Fewer than k failures exist, so every k-subset contains a success.
		return 1.0, nil
	case k == 1:
		return float64(c) / float64(n), nil
	}

	// Only min(k, c) factors are needed: the product telescices once either
	// the numerator or the denominator factor list is exhausted.
	steps := k
	if c < steps {
		steps = c
	}

	var val float64
	if steps <= passAtKProductLimit {
		prod := 1.0
		if k <= c {
			for i := 0; i < k; i++ {
				prod *= float64(n-c-i) / float64(n-i)
			}
		} else {
			for i := 0; i < c; i++ {
				prod *= float64(n-k-i) / float64(n-i)
			}
		}
		val = 1.0 - prod
	} else {
		// log C(n-c, k) - log C(n, k) in log-gamma space so huge binomial
		// coefficients never overflow or lose relative precision.
		lgNC, _ := math.Lgamma(float64(n - c + 1))
		lgNK, _ := math.Lgamma(float64(n - k + 1))
		lgN, _ := math.Lgamma(float64(n + 1))
		lgNCK, _ := math.Lgamma(float64(n - c - k + 1))
		logRatio := lgNC + lgNK - lgN - lgNCK
		// 1 - exp(logRatio) without cancellation when the ratio is near 1.
		val = -math.Expm1(logRatio)
	}

	return clampUnit(val), nil
}

// McNemarExact tallies paired pass/fail outcomes into a 2x2 contingency table
// and tests the marginal homogeneity hypothesis with an exact two-sided
// binomial test on the discordant cells.
//
// Pre-conditions: len(pairs) > 0. Each element p encodes
// (modelAPass=p[0], modelBPass=p[1]).
//
// Post-conditions: Returns exact 2x2 contingency counts and exact two-sided
// binomial p-value on discordant pairs (AOnlyPass, BOnlyPass) with
// PValue == 1.0 when AOnlyPass + BOnlyPass == 0, or returns ErrEmptyInput when
// len(pairs) == 0.
func McNemarExact(pairs [][2]bool) (McNemarResult, error) {
	if len(pairs) == 0 {
		return McNemarResult{}, ErrEmptyInput
	}

	res := McNemarResult{TotalPairs: len(pairs)}
	for _, p := range pairs {
		switch {
		case p[0] && p[1]:
			res.BothPass++
		case !p[0] && !p[1]:
			res.BothFail++
		case p[0]:
			res.AOnlyPass++
		default:
			res.BOnlyPass++
		}
	}

	b, c := res.AOnlyPass, res.BOnlyPass
	m := b + c
	if m == 0 || b == c {
		// No discordant evidence (or perfectly balanced discordance).
		res.PValue = 1.0
		return res, nil
	}

	// Under the null the discordant count follows Binomial(m, 0.5); the
	// two-sided p-value is 2 * P[X <= min(b, c)], so k < m/2 strictly.
	k := b
	if c < k {
		k = c
	}

	// log of the largest summed term, C(m, k) * 0.5^m, via log-gamma.
	lgM1, _ := math.Lgamma(float64(m + 1))
	lgK1, _ := math.Lgamma(float64(k + 1))
	lgMK1, _ := math.Lgamma(float64(m - k + 1))
	logPK := lgM1 - lgK1 - lgMK1 - float64(m)*math.Ln2

	// Sum C(m, i)/C(m, k) for i = k-1 down to 1 with the exact downward
	// ratio, stopping once the tail terms are negligible.
	term := 1.0
	sum := 1.0
	for i := k; i >= 1; i-- {
		term *= float64(i) / float64(m-i+1)
		sum += term
		if term < mcnemarTermEpsilon*sum {
			break
		}
	}

	pVal := math.Exp(logPK + math.Log(sum) + math.Ln2)
	res.PValue = clampUnit(pVal)
	return res, nil
}

// WilcoxonSignedRank tests whether paired baseline and candidate scores differ
// by a location shift, using the signed-rank statistic with average mid-ranks
// for ties and the tie-corrected normal approximation for p-values.
//
// Pre-conditions: len(baseline) > 0, len(baseline) == len(candidate), and all
// elements of both slices are finite (neither NaN nor Inf).
//
// Post-conditions: Computes paired differences d[i] = candidate[i] -
// baseline[i], discards exact zeros, assigns average mid-ranks to tied
// absolute differences, computes tie-corrected variance and
// normal-approximation Z-score and p-values via math.Erfc
// (PValueTwoSided = erfc(|Z|/sqrt(2)), PValueOneSided = 0.5 * PValueTwoSided;
// when NonZeroN == 0, returns WPlus=0, WMinus=0, ZScore=0,
// PValueTwoSided=1.0, PValueOneSided=0.5). Returns ErrEmptyInput,
// ErrLengthMismatch, or ErrNonFiniteValue on precondition violation.
func WilcoxonSignedRank(baseline, candidate []float64) (WilcoxonResult, error) {
	if len(baseline) != len(candidate) {
		return WilcoxonResult{}, fmt.Errorf("%w: baseline=%d candidate=%d",
			ErrLengthMismatch, len(baseline), len(candidate))
	}
	if len(baseline) == 0 {
		return WilcoxonResult{}, ErrEmptyInput
	}

	// Collect non-zero differences without touching the caller's slices.
	diffs := make([]signedDiff, 0, len(baseline))
	for i := range baseline {
		a, b := baseline[i], candidate[i]
		if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) {
			return WilcoxonResult{}, ErrNonFiniteValue
		}
		d := b - a
		if math.IsInf(d, 0) {
			return WilcoxonResult{}, ErrNonFiniteValue
		}
		if d == 0.0 {
			continue
		}
		diffs = append(diffs, signedDiff{absDiff: math.Abs(d), positive: d > 0.0})
	}

	if len(diffs) == 0 {
		return WilcoxonResult{
			N:              len(baseline),
			NonZeroN:       0,
			WPlus:          0.0,
			WMinus:         0.0,
			ZScore:         0.0,
			PValueTwoSided: 1.0,
			PValueOneSided: 0.5,
		}, nil
	}

	slices.SortFunc(diffs, func(x, y signedDiff) int {
		switch {
		case x.absDiff < y.absDiff:
			return -1
		case x.absDiff > y.absDiff:
			return 1
		default:
			return 0
		}
	})

	res := WilcoxonResult{N: len(baseline), NonZeroN: len(diffs)}

	// Walk groups of exactly tied absolute differences; each group of size t
	// spanning 1-based ranks [i+1, j] donates the shared mid-rank.
	var tieCorr float64
	for i := 0; i < len(diffs); {
		j := i + 1
		for j < len(diffs) && diffs[j].absDiff == diffs[i].absDiff {
			j++
		}
		t := j - i
		avgRank := float64(i+1+j) / 2.0
		for p := i; p < j; p++ {
			if diffs[p].positive {
				res.WPlus += avgRank
			} else {
				res.WMinus += avgRank
			}
		}
		if t > 1 {
			tf := float64(t)
			tieCorr += tf * (tf*tf - 1.0)
		}
		i = j
	}

	nf := float64(res.NonZeroN)
	mean := nf * (nf + 1.0) / 4.0
	variance := nf*(nf+1.0)*(2.0*nf+1.0)/24.0 - tieCorr/48.0

	var z float64
	if variance > 0.0 {
		z = (res.WPlus - mean) / math.Sqrt(variance)
	}
	pTwo := clampUnit(math.Erfc(math.Abs(z) / math.Sqrt2))

	res.ZScore = z
	res.PValueTwoSided = pTwo
	res.PValueOneSided = 0.5 * pTwo
	return res, nil
}

// signedDiff is one non-zero paired difference reduced to the information the
// signed-rank statistic needs: its magnitude and its sign.
//
// Pre-conditions: absDiff is finite and strictly positive.
//
// Post-conditions: Values are used only as local sort keys and sign flags;
// positive reports whether the difference is strictly greater than zero.
type signedDiff struct {
	// absDiff is the magnitude of the paired difference.
	absDiff float64
	// positive is true when the paired difference is strictly greater than 0.
	positive bool
}

// clampUnit confines v to the closed interval [0.0, 1.0].
//
// Pre-conditions: none; NaN is accepted and mapped to 0.0 so a statistical
// routine can never emit a NaN probability.
//
// Post-conditions: The result always lies in [0.0, 1.0].
func clampUnit(v float64) float64 {
	if math.IsNaN(v) || v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}
