package stats

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sync"
	"testing"
)

// almostEqual reports whether got and want differ by at most tol.
//
// Pre-conditions: tol >= 0.
//
// Post-conditions: Returns true iff |got-want| <= tol; NaN never compares
// equal, even to itself, and infinite values must match exactly in sign.
func almostEqual(got, want, tol float64) bool {
	if math.IsNaN(got) || math.IsNaN(want) {
		return false
	}
	return math.Abs(got-want) <= tol
}

// buildPairs materialises a paired contingency table as [2]bool pairs where
// index 0 is model A and index 1 is model B.
//
// Pre-conditions: bothPass, bothFail, aOnly, bOnly are all >= 0.
//
// Post-conditions: The returned slice has length bothPass+bothFail+aOnly+bOnly
// and tallies exactly to those four cells under McNemarExact.
func buildPairs(bothPass, bothFail, aOnly, bOnly int) [][2]bool {
	pairs := make([][2]bool, 0, bothPass+bothFail+aOnly+bOnly)
	for i := 0; i < bothPass; i++ {
		pairs = append(pairs, [2]bool{true, true})
	}
	for i := 0; i < bothFail; i++ {
		pairs = append(pairs, [2]bool{false, false})
	}
	for i := 0; i < aOnly; i++ {
		pairs = append(pairs, [2]bool{true, false})
	}
	for i := 0; i < bOnly; i++ {
		pairs = append(pairs, [2]bool{false, true})
	}
	return pairs
}

// sameError reports whether two errors are both nil or share one Error() text.
//
// Pre-conditions: none; nil is a valid value for either argument.
//
// Post-conditions: nil matches only nil, and non-nil errors compare by message,
// so the concurrency baseline stays independent of sentinel instance identity.
func sameError(got, want error) bool {
	if got == nil || want == nil {
		return got == want
	}
	return got.Error() == want.Error()
}

func TestPassAtK_ReferenceValues(t *testing.T) {
	tests := []struct {
		name string
		n    int
		c    int
		k    int
		want float64
	}{
		{name: "no successes", n: 10, c: 0, k: 1, want: 0.0},
		{name: "single cutoff", n: 10, c: 3, k: 1, want: 0.3},
		{name: "cutoff two", n: 10, c: 3, k: 2, want: 8.0 / 15.0},
		{name: "cutoff five", n: 10, c: 3, k: 5, want: 11.0 / 12.0},
		{name: "n minus c equals k boundary", n: 10, c: 3, k: 8, want: 1.0},
		{name: "all successes", n: 10, c: 10, k: 1, want: 1.0},
		{name: "large binomial", n: 200, c: 50, k: 10, want: 0.947906370595957},
		{name: "very large n", n: 100000, c: 100, k: 50, want: 0.048806039516742},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := PassAtK(tc.n, tc.c, tc.k)
			if err != nil {
				t.Fatalf("PassAtK(%d, %d, %d) unexpected error: %v", tc.n, tc.c, tc.k, err)
			}
			if !almostEqual(got, tc.want, 1e-12) {
				t.Errorf("PassAtK(%d, %d, %d) = %.17g, want %.17g", tc.n, tc.c, tc.k, got, tc.want)
			}
			if got < 0.0 || got > 1.0 {
				t.Errorf("PassAtK(%d, %d, %d) = %.17g outside [0,1]", tc.n, tc.c, tc.k, got)
			}
		})
	}
}

func TestPassAtK_InvalidInputs(t *testing.T) {
	tests := []struct {
		name string
		n    int
		c    int
		k    int
	}{
		{name: "zero n", n: 0, c: 0, k: 1},
		{name: "negative n", n: -5, c: 0, k: 1},
		{name: "zero k", n: 10, c: 3, k: 0},
		{name: "negative k", n: 10, c: 3, k: -1},
		{name: "k greater than n", n: 10, c: 3, k: 11},
		{name: "negative c", n: 10, c: -1, k: 1},
		{name: "c greater than n", n: 10, c: 11, k: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := PassAtK(tc.n, tc.c, tc.k)
			if !errors.Is(err, ErrInvalidPassAtK) {
				t.Fatalf("PassAtK(%d, %d, %d) error = %v, want ErrInvalidPassAtK", tc.n, tc.c, tc.k, err)
			}
			if got < 0.0 || got > 1.0 {
				t.Errorf("PassAtK(%d, %d, %d) = %.17g on invalid input, want value in [0,1]", tc.n, tc.c, tc.k, got)
			}
		})
	}
}

func TestMcNemarExact_ReferenceValues(t *testing.T) {
	tests := []struct {
		name     string
		bothPass int
		bothFail int
		aOnly    int
		bOnly    int
		wantP    float64
		tol      float64
	}{
		{name: "no discordant pairs", bothPass: 5, bothFail: 5, aOnly: 0, bOnly: 0, wantP: 1.0, tol: 1e-12},
		{name: "symmetric single discordant", bothPass: 10, bothFail: 2, aOnly: 1, bOnly: 1, wantP: 1.0, tol: 1e-12},
		{name: "symmetric five discordant", bothPass: 3, bothFail: 4, aOnly: 5, bOnly: 5, wantP: 1.0, tol: 1e-12},
		{name: "all pairs favour A", bothPass: 20, bothFail: 10, aOnly: 10, bOnly: 0, wantP: 2.0 / 1024.0, tol: 1e-12},
		{name: "all pairs favour B", bothPass: 20, bothFail: 10, aOnly: 0, bOnly: 10, wantP: 2.0 / 1024.0, tol: 1e-12},
		{name: "skewed nine discordant", bothPass: 5, bothFail: 5, aOnly: 1, bOnly: 9, wantP: 22.0 / 1024.0, tol: 1e-12},
		{name: "skewed fourteen discordant", bothPass: 4, bothFail: 6, aOnly: 2, bOnly: 12, wantP: 212.0 / 16384.0, tol: 1e-12},
		{name: "eighteen discordant", bothPass: 1, bothFail: 1, aOnly: 3, bOnly: 15, wantP: 0.007537841796875, tol: 1e-12},
		{name: "large discordant count", bothPass: 100, bothFail: 100, aOnly: 950, bOnly: 1050, wantP: 0.026824146240227, tol: 1e-9},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := McNemarExact(buildPairs(tc.bothPass, tc.bothFail, tc.aOnly, tc.bOnly))
			if err != nil {
				t.Fatalf("McNemarExact unexpected error: %v", err)
			}
			if got.BothPass != tc.bothPass {
				t.Errorf("BothPass = %d, want %d", got.BothPass, tc.bothPass)
			}
			if got.BothFail != tc.bothFail {
				t.Errorf("BothFail = %d, want %d", got.BothFail, tc.bothFail)
			}
			if got.AOnlyPass != tc.aOnly {
				t.Errorf("AOnlyPass = %d, want %d", got.AOnlyPass, tc.aOnly)
			}
			if got.BOnlyPass != tc.bOnly {
				t.Errorf("BOnlyPass = %d, want %d", got.BOnlyPass, tc.bOnly)
			}
			wantTotal := tc.bothPass + tc.bothFail + tc.aOnly + tc.bOnly
			if got.TotalPairs != wantTotal {
				t.Errorf("TotalPairs = %d, want %d", got.TotalPairs, wantTotal)
			}
			if got.TotalPairs != got.BothPass+got.BothFail+got.AOnlyPass+got.BOnlyPass {
				t.Errorf("TotalPairs = %d violates contingency invariant", got.TotalPairs)
			}
			if !almostEqual(got.PValue, tc.wantP, tc.tol) {
				t.Errorf("PValue = %.17g, want %.17g (tol %g)", got.PValue, tc.wantP, tc.tol)
			}
			if got.PValue < 0.0 || got.PValue > 1.0 {
				t.Errorf("PValue = %.17g outside [0,1]", got.PValue)
			}
		})
	}
}

func TestMcNemarExact_InvalidInputs(t *testing.T) {
	tests := []struct {
		name  string
		pairs [][2]bool
	}{
		{name: "nil pairs", pairs: nil},
		{name: "empty pairs", pairs: [][2]bool{}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := McNemarExact(tc.pairs)
			if !errors.Is(err, ErrEmptyInput) {
				t.Fatalf("McNemarExact error = %v, want ErrEmptyInput", err)
			}
			if got != (McNemarResult{}) {
				t.Errorf("McNemarExact result = %+v on invalid input, want zero value", got)
			}
		})
	}
}

func TestWilcoxonSignedRank_ReferenceValues(t *testing.T) {
	tests := []struct {
		name      string
		baseline  []float64
		candidate []float64
		want      WilcoxonResult
	}{
		{
			name: "textbook no ties", baseline: make([]float64, 10),
			candidate: []float64{1.8, 0.5, 2.3, -0.4, 3.1, 1.2, 2.0, -0.1, 1.5, 2.7},
			want: WilcoxonResult{N: 10, NonZeroN: 10, WPlus: 52.0, WMinus: 3.0, ZScore: 2.497271238044365,
				PValueTwoSided: 0.012515318690073982, PValueOneSided: 0.006257659345036991},
		},
		{
			name: "ties and exact zero differences", baseline: []float64{10, 10, 10, 10, 10, 10, 10},
			candidate: []float64{12, 12, 8, 14, 14, 10, 10},
			want: WilcoxonResult{N: 7, NonZeroN: 5, WPlus: 13.0, WMinus: 2.0, ZScore: 1.5181442305531794,
				PValueTwoSided: 0.1289780429919643, PValueOneSided: 0.06448902149598215},
		},
		{
			name: "all non-zero differences tied", baseline: []float64{0, 0, 0, 0},
			candidate: []float64{5, 5, 5, -5},
			want: WilcoxonResult{N: 4, NonZeroN: 4, WPlus: 7.5, WMinus: 2.5, ZScore: 1.0,
				PValueTwoSided: 0.31731050786291415, PValueOneSided: 0.15865525393145707},
		},
		{
			name: "negative shift", baseline: []float64{10, 20, 30, 40, 50, 60},
			candidate: []float64{8, 17, 25, 34, 42, 51},
			want: WilcoxonResult{N: 6, NonZeroN: 6, WPlus: 0.0, WMinus: 21.0, ZScore: -2.2013981571160284,
				PValueTwoSided: 0.027707849358079864, PValueOneSided: 0.013853924679039932},
		},
		{
			name: "single non-zero difference", baseline: []float64{1.0, 2.0},
			candidate: []float64{1.0, 5.0},
			want: WilcoxonResult{N: 2, NonZeroN: 1, WPlus: 1.0, WMinus: 0.0, ZScore: 1.0,
				PValueTwoSided: 0.31731050786291415, PValueOneSided: 0.15865525393145707},
		},
		{
			name: "all zero differences", baseline: []float64{1.5, 2.5, 3.5},
			candidate: []float64{1.5, 2.5, 3.5},
			want: WilcoxonResult{N: 3, NonZeroN: 0, WPlus: 0.0, WMinus: 0.0, ZScore: 0.0,
				PValueTwoSided: 1.0, PValueOneSided: 0.5},
		},
	}
	const tol = 1e-9
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := WilcoxonSignedRank(tc.baseline, tc.candidate)
			if err != nil {
				t.Fatalf("WilcoxonSignedRank unexpected error: %v", err)
			}
			if got.N != tc.want.N {
				t.Errorf("N = %d, want %d", got.N, tc.want.N)
			}
			if got.NonZeroN != tc.want.NonZeroN {
				t.Errorf("NonZeroN = %d, want %d", got.NonZeroN, tc.want.NonZeroN)
			}
			for _, f := range []struct {
				field string
				got   float64
				want  float64
			}{
				{"WPlus", got.WPlus, tc.want.WPlus},
				{"WMinus", got.WMinus, tc.want.WMinus},
				{"ZScore", got.ZScore, tc.want.ZScore},
				{"PValueTwoSided", got.PValueTwoSided, tc.want.PValueTwoSided},
				{"PValueOneSided", got.PValueOneSided, tc.want.PValueOneSided},
			} {
				if !almostEqual(f.got, f.want, tol) {
					t.Errorf("%s = %.17g, want %.17g", f.field, f.got, f.want)
				}
			}
			n := float64(got.NonZeroN)
			if sum := got.WPlus + got.WMinus; sum != n*(n+1.0)/2.0 {
				t.Errorf("WPlus+WMinus = %.17g, want %.17g", sum, n*(n+1.0)/2.0)
			}
			if !almostEqual(got.PValueTwoSided, 2.0*got.PValueOneSided, 1e-12) {
				t.Errorf("PValueTwoSided = %.17g, want 2*PValueOneSided = %.17g",
					got.PValueTwoSided, 2.0*got.PValueOneSided)
			}
			if got.PValueTwoSided < 0.0 || got.PValueTwoSided > 1.0 {
				t.Errorf("PValueTwoSided = %.17g outside [0,1]", got.PValueTwoSided)
			}
			if got.PValueOneSided < 0.0 || got.PValueOneSided > 0.5 {
				t.Errorf("PValueOneSided = %.17g outside [0,0.5]", got.PValueOneSided)
			}
		})
	}
}

func TestWilcoxonSignedRank_InvalidInputs(t *testing.T) {
	tests := []struct {
		name      string
		baseline  []float64
		candidate []float64
		wantErr   error
	}{
		{name: "nil slices", baseline: nil, candidate: nil, wantErr: ErrEmptyInput},
		{name: "empty slices", baseline: []float64{}, candidate: []float64{}, wantErr: ErrEmptyInput},
		{name: "length mismatch", baseline: []float64{1, 2}, candidate: []float64{1}, wantErr: ErrLengthMismatch},
		{name: "nan baseline", baseline: []float64{math.NaN(), 2}, candidate: []float64{1, 2}, wantErr: ErrNonFiniteValue},
		{name: "nan candidate", baseline: []float64{1, 2}, candidate: []float64{1, math.NaN()}, wantErr: ErrNonFiniteValue},
		{name: "positive inf baseline", baseline: []float64{math.Inf(1), 2}, candidate: []float64{1, 2}, wantErr: ErrNonFiniteValue},
		{name: "negative inf candidate", baseline: []float64{1, 2}, candidate: []float64{1, math.Inf(-1)}, wantErr: ErrNonFiniteValue},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := WilcoxonSignedRank(tc.baseline, tc.candidate)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("WilcoxonSignedRank error = %v, want %v", err, tc.wantErr)
			}
			if got != (WilcoxonResult{}) {
				t.Errorf("WilcoxonSignedRank result = %+v on invalid input, want zero value", got)
			}
		})
	}
}

func TestWilcoxonSignedRank_InputImmutabilityAndSymmetry(t *testing.T) {
	baseline := []float64{10, 20, 30, 40, 50, 60}
	candidate := []float64{12, 23, 35, 46, 58, 71}
	baselineCopy := append([]float64(nil), baseline...)
	candidateCopy := append([]float64(nil), candidate...)

	forward, err := WilcoxonSignedRank(baseline, candidate)
	if err != nil {
		t.Fatalf("WilcoxonSignedRank(baseline, candidate) unexpected error: %v", err)
	}
	if !reflect.DeepEqual(baseline, baselineCopy) {
		t.Errorf("baseline mutated by call: got %v, want %v", baseline, baselineCopy)
	}
	if !reflect.DeepEqual(candidate, candidateCopy) {
		t.Errorf("candidate mutated by call: got %v, want %v", candidate, candidateCopy)
	}

	swapped, err := WilcoxonSignedRank(candidate, baseline)
	if err != nil {
		t.Fatalf("WilcoxonSignedRank(candidate, baseline) unexpected error: %v", err)
	}
	if !almostEqual(swapped.WPlus, forward.WMinus, 1e-12) {
		t.Errorf("swapped WPlus = %.17g, want WMinus %.17g", swapped.WPlus, forward.WMinus)
	}
	if !almostEqual(swapped.WMinus, forward.WPlus, 1e-12) {
		t.Errorf("swapped WMinus = %.17g, want WPlus %.17g", swapped.WMinus, forward.WPlus)
	}
	if !almostEqual(swapped.ZScore, -forward.ZScore, 1e-12) {
		t.Errorf("swapped ZScore = %.17g, want %.17g", swapped.ZScore, -forward.ZScore)
	}
	if !almostEqual(swapped.PValueTwoSided, forward.PValueTwoSided, 1e-12) {
		t.Errorf("swapped PValueTwoSided = %.17g, want %.17g", swapped.PValueTwoSided, forward.PValueTwoSided)
	}
	if !almostEqual(swapped.PValueOneSided, forward.PValueOneSided, 1e-12) {
		t.Errorf("swapped PValueOneSided = %.17g, want %.17g", swapped.PValueOneSided, forward.PValueOneSided)
	}
	if swapped.N != forward.N || swapped.NonZeroN != forward.NonZeroN {
		t.Errorf("swapped (N, NonZeroN) = (%d, %d), want (%d, %d)",
			swapped.N, swapped.NonZeroN, forward.N, forward.NonZeroN)
	}
}

func TestStats_ConcurrentSafety(t *testing.T) {
	const goroutines = 8
	const iterations = 50

	baseline := []float64{10, 20, 30, 40, 50, 60, 70, 80}
	candidate := []float64{12, 19, 33, 38, 52, 61, 69, 84}
	pairs := buildPairs(5, 4, 7, 3)

	wantPass, wantPassErr := PassAtK(10, 4, 3)
	wantMcN, wantMcNErr := McNemarExact(pairs)
	wantWil, wantWilErr := WilcoxonSignedRank(baseline, candidate)

	problems := make(chan string, goroutines*iterations*3)
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				gotPass, err := PassAtK(10, 4, 3)
				if !sameError(err, wantPassErr) || gotPass != wantPass {
					problems <- fmt.Sprintf("goroutine %d PassAtK = %.17g/%v, want %.17g/%v",
						id, gotPass, err, wantPass, wantPassErr)
				}
				gotMcN, err := McNemarExact(pairs)
				if !sameError(err, wantMcNErr) || !reflect.DeepEqual(gotMcN, wantMcN) {
					problems <- fmt.Sprintf("goroutine %d McNemarExact = %+v/%v, want %+v/%v",
						id, gotMcN, err, wantMcN, wantMcNErr)
				}
				gotWil, err := WilcoxonSignedRank(baseline, candidate)
				if !sameError(err, wantWilErr) || !reflect.DeepEqual(gotWil, wantWil) {
					problems <- fmt.Sprintf("goroutine %d WilcoxonSignedRank = %+v/%v, want %+v/%v",
						id, gotWil, err, wantWil, wantWilErr)
				}
			}
		}(g)
	}
	wg.Wait()
	close(problems)
	for msg := range problems {
		t.Error(msg)
	}
}
