package vllmctl_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/paulojauregui/spark-model-eval/internal/vllmctl"
)

const (
	museModel    = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
	museLabels   = `model_name="meta-models/Muse-Glimmer-1.5-30B-NVFP4",engine="0"`
	numPositions = 15
	epsilon      = 1e-9
)

// beforeAcceptedByPos is the cumulative per-position accepted profile of the
// before scrape; it sums to beforeCounters.accepted (450).
var beforeAcceptedByPos = []float64{65, 42, 40, 38, 35, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14}

// acceptedDeltasByPos is the accepted-token growth between scrapes: positions
// 0..7 sum to 900 and positions 8..14 sum to 300 (1200 total).
var acceptedDeltasByPos = []float64{200, 150, 120, 100, 90, 80, 80, 80, 80, 60, 50, 40, 30, 25, 15}

type museCounters struct {
	running     int
	drafts      float64
	draftTokens float64
	accepted    float64
	ttftCount   float64
	ttftSum     float64
	tpotCount   float64
	tpotSum     float64
}

type chatCompletionResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Index   int                       `json:"index"`
		Message vllmctl.ChatChoiceMessage `json:"message"`
	} `json:"choices"`
}

var (
	beforeCounters = museCounters{running: 3, drafts: 100, draftTokens: 1500, accepted: 450, ttftCount: 10, ttftSum: 1.5, tpotCount: 500, tpotSum: 5.0}
	afterCounters  = museCounters{running: 7, drafts: 300, draftTokens: 4500, accepted: 1650, ttftCount: 30, ttftSum: 4.5, tpotCount: 1700, tpotSum: 17.0}

	beforeFixture = buildMuseFixture(beforeCounters, beforeAcceptedByPos, uniformPositions(100))
	afterFixture  = buildMuseFixture(afterCounters, afterAcceptedProfile(), uniformPositions(300))
)

// uniformPositions returns one identical value per DFlash-2 draft position.
func uniformPositions(v float64) []float64 {
	out := make([]float64, numPositions)
	for i := range out {
		out[i] = v
	}
	return out
}

func afterAcceptedProfile() []float64 {
	out := make([]float64, numPositions)
	for i := range out {
		out[i] = beforeAcceptedByPos[i] + acceptedDeltasByPos[i]
	}
	return out
}

func sumFloats(vals []float64) float64 {
	var total float64
	for _, v := range vals {
		total += v
	}
	return total
}

// buildMuseFixture renders a realistic vLLM Prometheus exposition body.
//
// Pre-conditions: accByPos and draftByPos hold exactly numPositions entries.
// Post-conditions: Body carries HELP/TYPE headers, ignored *_created and
// unrelated samples, and one engine="0" series per target metric.
func buildMuseFixture(c museCounters, accByPos, draftByPos []float64) string {
	var b strings.Builder
	b.WriteString("# HELP vllm:num_requests_running Requests currently running.\n")
	b.WriteString("# TYPE vllm:num_requests_running gauge\n")
	fmt.Fprintf(&b, "vllm:num_requests_running{%s} %d\n", museLabels, c.running)
	b.WriteString("# HELP vllm:time_to_first_token_seconds Time to first token.\n")
	b.WriteString("# TYPE vllm:time_to_first_token_seconds histogram\n")
	fmt.Fprintf(&b, "vllm:time_to_first_token_seconds_bucket{le=\"0.1\",%s} %d\n", museLabels, c.running)
	fmt.Fprintf(&b, "vllm:time_to_first_token_seconds_bucket{le=\"+Inf\",%s} %v\n", museLabels, c.ttftCount)
	scalar := func(name, typ, help string, v float64) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, typ)
		fmt.Fprintf(&b, "%s_created{%s} 1.766154e+09\n", name, museLabels)
		fmt.Fprintf(&b, "%s{%s} %v\n", name, museLabels, v)
	}
	perPos := func(name string, profile []float64) {
		fmt.Fprintf(&b, "# HELP %s Per draft position totals.\n# TYPE %s counter\n", name, name)
		fmt.Fprintf(&b, "%s_created{%s} 1.766154e+09\n", name, museLabels)
		for i, v := range profile {
			fmt.Fprintf(&b, "%s{%s,position=\"%d\"} %v\n", name, museLabels, i, v)
		}
	}
	scalar("vllm:spec_decode_num_drafts_total", "counter", "Speculative draft steps.", c.drafts)
	scalar("vllm:spec_decode_num_draft_tokens_total", "counter", "Drafted tokens.", c.draftTokens)
	scalar("vllm:spec_decode_num_accepted_tokens_total", "counter", "Accepted tokens.", c.accepted)
	perPos("vllm:spec_decode_num_accepted_tokens_per_pos_total", accByPos)
	perPos("vllm:spec_decode_num_draft_tokens_per_pos_total", draftByPos)
	scalar("vllm:time_to_first_token_seconds_count", "counter", "TTFT observations.", c.ttftCount)
	scalar("vllm:time_to_first_token_seconds_sum", "counter", "TTFT seconds.", c.ttftSum)
	scalar("vllm:time_per_output_token_seconds_count", "counter", "TPOT observations.", c.tpotCount)
	scalar("vllm:time_per_output_token_seconds_sum", "counter", "TPOT seconds.", c.tpotSum)
	return b.String()
}

func expectedSnapshot(c museCounters, accByPos, draftByPos []float64) vllmctl.SpecDecodeSnapshot {
	acc := make(map[int]float64, len(accByPos))
	draft := make(map[int]float64, len(draftByPos))
	for i, v := range accByPos {
		acc[i] = v
	}
	for i, v := range draftByPos {
		draft[i] = v
	}
	return vllmctl.SpecDecodeSnapshot{
		NumDrafts: c.drafts, NumDraftTokens: c.draftTokens, NumAcceptedTokens: c.accepted,
		AcceptedByPos: acc, DraftByPos: draft,
		TTFTCount: c.ttftCount, TTFTSumSec: c.ttftSum, TPOTCount: c.tpotCount, TPOTSumSec: c.tpotSum,
	}
}

func expectedMuseDelta() vllmctl.SpecDecodeDelta {
	return vllmctl.SpecDecodeDelta{
		DraftSteps: 200, DraftTokens: 3000, AcceptedTokens: 1200, AcceptanceRate: 0.4,
		MeanTokensPerStep: 7.0, EarlyPosShare0To7: 0.75, MeanTTFTMs: 150.0, MeanTPOTMs: 10.0,
	}
}

func nearly(got, want float64) bool {
	if math.IsNaN(got) || math.IsInf(got, 0) {
		return false
	}
	return math.Abs(got-want) <= epsilon*math.Max(1.0, math.Abs(want))
}

func snapshotMismatches(got, want vllmctl.SpecDecodeSnapshot) []string {
	fields := []struct {
		name      string
		got, want float64
	}{
		{"NumDrafts", got.NumDrafts, want.NumDrafts},
		{"NumDraftTokens", got.NumDraftTokens, want.NumDraftTokens},
		{"NumAcceptedTokens", got.NumAcceptedTokens, want.NumAcceptedTokens},
		{"TTFTCount", got.TTFTCount, want.TTFTCount},
		{"TTFTSumSec", got.TTFTSumSec, want.TTFTSumSec},
		{"TPOTCount", got.TPOTCount, want.TPOTCount},
		{"TPOTSumSec", got.TPOTSumSec, want.TPOTSumSec},
	}
	var bad []string
	for _, f := range fields {
		if !nearly(f.got, f.want) {
			bad = append(bad, fmt.Sprintf("%s = %v, want %v", f.name, f.got, f.want))
		}
	}
	if !maps.Equal(got.AcceptedByPos, want.AcceptedByPos) {
		bad = append(bad, fmt.Sprintf("AcceptedByPos = %v, want %v", got.AcceptedByPos, want.AcceptedByPos))
	}
	if !maps.Equal(got.DraftByPos, want.DraftByPos) {
		bad = append(bad, fmt.Sprintf("DraftByPos = %v, want %v", got.DraftByPos, want.DraftByPos))
	}
	return bad
}

func deltaMismatches(got, want vllmctl.SpecDecodeDelta) []string {
	fields := []struct {
		name      string
		got, want float64
	}{
		{"DraftSteps", got.DraftSteps, want.DraftSteps},
		{"DraftTokens", got.DraftTokens, want.DraftTokens},
		{"AcceptedTokens", got.AcceptedTokens, want.AcceptedTokens},
		{"AcceptanceRate", got.AcceptanceRate, want.AcceptanceRate},
		{"MeanTokensPerStep", got.MeanTokensPerStep, want.MeanTokensPerStep},
		{"EarlyPosShare0To7", got.EarlyPosShare0To7, want.EarlyPosShare0To7},
		{"MeanTTFTMs", got.MeanTTFTMs, want.MeanTTFTMs},
		{"MeanTPOTMs", got.MeanTPOTMs, want.MeanTPOTMs},
	}
	var bad []string
	for _, f := range fields {
		if !nearly(f.got, f.want) {
			bad = append(bad, fmt.Sprintf("%s = %v, want %v", f.name, f.got, f.want))
		}
	}
	return bad
}

func checkSnapshot(t *testing.T, got, want vllmctl.SpecDecodeSnapshot) {
	t.Helper()
	for _, m := range snapshotMismatches(got, want) {
		t.Error(m)
	}
}

func checkDelta(t *testing.T, got, want vllmctl.SpecDecodeDelta) {
	t.Helper()
	for _, m := range deltaMismatches(got, want) {
		t.Error(m)
	}
}

func TestFixturesAreInternallyConsistent(t *testing.T) {
	if got := sumFloats(beforeAcceptedByPos); got != 450 {
		t.Errorf("before per-pos accepted sum = %v, want 450", got)
	}
	if got := sumFloats(acceptedDeltasByPos[:8]); got != 900 {
		t.Errorf("early per-pos accepted delta sum = %v, want 900", got)
	}
	if got := sumFloats(acceptedDeltasByPos[8:]); got != 300 {
		t.Errorf("late per-pos accepted delta sum = %v, want 300", got)
	}
	if got := sumFloats(uniformPositions(100)); got != 1500 {
		t.Errorf("before per-pos draft sum = %v, want 1500", got)
	}
	for _, f := range []string{beforeFixture, afterFixture} {
		for _, want := range []string{"# HELP", "# TYPE", "_created{", "vllm:num_requests_running", "le=\"0.1\"", "position=\"14\""} {
			if !strings.Contains(f, want) {
				t.Errorf("fixture missing %q", want)
			}
		}
	}
}

func TestParsePrometheusMetricsMuseGlimmerFixtures(t *testing.T) {
	cases := []struct {
		name     string
		raw      string
		counters museCounters
		accByPos []float64
		draft    []float64
	}{
		{"before scrape", beforeFixture, beforeCounters, beforeAcceptedByPos, uniformPositions(100)},
		{"after scrape", afterFixture, afterCounters, afterAcceptedProfile(), uniformPositions(300)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := vllmctl.ParsePrometheusMetrics(tc.raw)
			if err != nil {
				t.Fatalf("ParsePrometheusMetrics() err = %v, want nil", err)
			}
			checkSnapshot(t, got, expectedSnapshot(tc.counters, tc.accByPos, tc.draft))
			if len(got.AcceptedByPos) != numPositions || len(got.DraftByPos) != numPositions {
				t.Errorf("per-pos map sizes = %d/%d, want %d/%d", len(got.AcceptedByPos), len(got.DraftByPos), numPositions, numPositions)
			}
		})
	}
}

func TestComputeMetricsDeltaMuseGlimmer(t *testing.T) {
	before, err := vllmctl.ParsePrometheusMetrics(beforeFixture)
	if err != nil {
		t.Fatalf("parse before: %v", err)
	}
	after, err := vllmctl.ParsePrometheusMetrics(afterFixture)
	if err != nil {
		t.Fatalf("parse after: %v", err)
	}
	checkDelta(t, vllmctl.ComputeMetricsDelta(before, after), expectedMuseDelta())
}

func TestParsePrometheusMetricsOverHTTPServer(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		if r.URL.Query().Get("scrape") == "after" {
			fmt.Fprint(w, afterFixture)
			return
		}
		fmt.Fprint(w, beforeFixture)
	}))
	defer srv.Close()

	client := srv.Client()
	scrape := func(query string) vllmctl.SpecDecodeSnapshot {
		resp, err := client.Get(srv.URL + "/metrics" + query)
		if err != nil {
			t.Fatalf("GET /metrics%s: %v", query, err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET /metrics%s status = %v, want 200", query, resp.StatusCode)
		}
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read body: %v", err)
		}
		snap, err := vllmctl.ParsePrometheusMetrics(string(body))
		if err != nil {
			t.Fatalf("ParsePrometheusMetrics: %v", err)
		}
		return snap
	}

	before := scrape("")
	checkSnapshot(t, before, expectedSnapshot(beforeCounters, beforeAcceptedByPos, uniformPositions(100)))
	after := scrape("?scrape=after")
	checkSnapshot(t, after, expectedSnapshot(afterCounters, afterAcceptedProfile(), uniformPositions(300)))
	checkDelta(t, vllmctl.ComputeMetricsDelta(before, after), expectedMuseDelta())
}

func TestParsePrometheusMetricsRejectsMalformedLines(t *testing.T) {
	cases := []struct {
		name string
		raw  string
	}{
		{"unclosed label block", "vllm:spec_decode_num_drafts_total{model_name=\"" + museModel + "\",engine=\"0\" 5\n"},
		{"missing value", "vllm:spec_decode_num_drafts_total\n"},
		{"non numeric value", "vllm:spec_decode_num_drafts_total{engine=\"0\"} abc\n"},
		{"nan value", "vllm:spec_decode_num_drafts_total{engine=\"0\"} NaN\n"},
		{"positive infinity value", "vllm:spec_decode_num_drafts_total{engine=\"0\"} +Inf\n"},
		{"negative infinity value", "vllm:spec_decode_num_drafts_total{engine=\"0\"} -Inf\n"},
		{"per-pos missing position label", "vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name=\"" + museModel + "\",engine=\"0\"} 5\n"},
		{"per-pos negative position", "vllm:spec_decode_num_accepted_tokens_per_pos_total{engine=\"0\",position=\"-1\"} 5\n"},
		{"per-pos non integer position", "vllm:spec_decode_num_draft_tokens_per_pos_total{engine=\"0\",position=\"two\"} 5\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := vllmctl.ParsePrometheusMetrics(tc.raw)
			if !errors.Is(err, vllmctl.ErrMalformedPrometheusMetric) {
				t.Fatalf("ParsePrometheusMetrics(%q) err = %v, want ErrMalformedPrometheusMetric", tc.raw, err)
			}
		})
	}
}

func TestParsePrometheusMetricsIgnoresNonTargetInput(t *testing.T) {
	ignorable := "# HELP vllm:num_requests_running Requests running.\n" +
		"# TYPE vllm:num_requests_running gauge\n" +
		"vllm:num_requests_running{engine=\"0\"} 4\n" +
		"# TYPE vllm:spec_decode_num_drafts_total counter\n" +
		"vllm:spec_decode_num_drafts_total_created{engine=\"0\"} 1.766154e+09\n" +
		"vllm:time_to_first_token_seconds_bucket{le=\"0.1\",engine=\"0\"} 2\n"
	for _, raw := range []string{"", "\n", "   \n\t\n", ignorable} {
		got, err := vllmctl.ParsePrometheusMetrics(raw)
		if err != nil {
			t.Fatalf("ParsePrometheusMetrics(%q) err = %v, want nil", raw, err)
		}
		if got.AcceptedByPos == nil || got.DraftByPos == nil {
			t.Fatalf("ParsePrometheusMetrics(%q) per-pos maps = %v/%v, want non-nil", raw, got.AcceptedByPos, got.DraftByPos)
		}
		checkSnapshot(t, got, vllmctl.SpecDecodeSnapshot{})
	}
}

func TestParsePrometheusMetricsAcceptsExoticEncodings(t *testing.T) {
	raw := strings.Join([]string{
		"# TYPE vllm:spec_decode_num_drafts_total counter",
		"vllm:spec_decode_num_drafts_total 1.5e+03",
		"# a bare comment line",
		"vllm:spec_decode_num_draft_tokens_total 12 1766154000",
		`vllm:spec_decode_num_accepted_tokens_total{model_name="meta-models/Muse, v1.5"} 7 1766154001`,
		`vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="3"} 1e2`,
		`vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",position="3"} 4E2 1766154002`,
		`vllm:time_to_first_token_seconds_count{model_name="m \"q\" 1"} 4`,
		"vllm:time_to_first_token_seconds_sum 0.5",
		"vllm:time_per_output_token_seconds_count 10",
		"vllm:time_per_output_token_seconds_sum 0.25",
	}, "\n") + "\n"
	got, err := vllmctl.ParsePrometheusMetrics(raw)
	if err != nil {
		t.Fatalf("ParsePrometheusMetrics() err = %v, want nil", err)
	}
	want := vllmctl.SpecDecodeSnapshot{
		NumDrafts: 1500, NumDraftTokens: 12, NumAcceptedTokens: 7,
		AcceptedByPos: map[int]float64{3: 100}, DraftByPos: map[int]float64{3: 400},
		TTFTCount: 4, TTFTSumSec: 0.5, TPOTCount: 10, TPOTSumSec: 0.25,
	}
	checkSnapshot(t, got, want)
}

func TestParsePrometheusMetricsAggregatesMultipleEngines(t *testing.T) {
	raw := "vllm:spec_decode_num_drafts_total{engine=\"0\"} 10\n" +
		"vllm:spec_decode_num_drafts_total{engine=\"1\"} 5\n" +
		"vllm:spec_decode_num_draft_tokens_per_pos_total{engine=\"0\",position=\"1\"} 30\n" +
		"vllm:spec_decode_num_draft_tokens_per_pos_total{engine=\"1\",position=\"1\"} 20\n" +
		"vllm:spec_decode_num_accepted_tokens_per_pos_total{engine=\"0\",position=\"1\"} 12\n" +
		"vllm:spec_decode_num_accepted_tokens_per_pos_total{engine=\"1\",position=\"1\"} 8\n"
	got, err := vllmctl.ParsePrometheusMetrics(raw)
	if err != nil {
		t.Fatalf("ParsePrometheusMetrics() err = %v, want nil", err)
	}
	want := vllmctl.SpecDecodeSnapshot{
		NumDrafts:     15,
		AcceptedByPos: map[int]float64{1: 20},
		DraftByPos:    map[int]float64{1: 50},
	}
	checkSnapshot(t, got, want)
}

func TestComputeMetricsDeltaEdgeCases(t *testing.T) {
	base := vllmctl.SpecDecodeSnapshot{
		NumDrafts: 100, NumDraftTokens: 1500, NumAcceptedTokens: 450,
		AcceptedByPos: map[int]float64{0: 65, 7: 28, 8: 26, 14: 14},
		DraftByPos:    map[int]float64{0: 100, 7: 100, 8: 100, 14: 100},
		TTFTCount:     10, TTFTSumSec: 1.5, TPOTCount: 500, TPOTSumSec: 5.0,
	}
	cases := []struct {
		name          string
		before, after vllmctl.SpecDecodeSnapshot
		want          vllmctl.SpecDecodeDelta
	}{
		{
			name: "identical snapshots yield all zero derived metrics", before: base, after: base,
			want: vllmctl.SpecDecodeDelta{},
		},
		{
			name: "counter reset clamps every counter and derived metric", before: base, after: vllmctl.SpecDecodeSnapshot{},
			want: vllmctl.SpecDecodeDelta{},
		},
		{
			name:   "counter reset with nil after maps clamps per-position deltas",
			before: base,
			after:  vllmctl.SpecDecodeSnapshot{NumDrafts: 40, NumDraftTokens: 600, NumAcceptedTokens: 100},
			want:   vllmctl.SpecDecodeDelta{},
		},
		{
			name:   "nil per-position maps on both sides are safe",
			before: vllmctl.SpecDecodeSnapshot{},
			after: vllmctl.SpecDecodeSnapshot{NumDrafts: 10, NumDraftTokens: 150, NumAcceptedTokens: 60,
				TTFTCount: 5, TTFTSumSec: 0.75, TPOTCount: 50, TPOTSumSec: 0.25},
			want: vllmctl.SpecDecodeDelta{DraftSteps: 10, DraftTokens: 150, AcceptedTokens: 60,
				AcceptanceRate: 0.4, MeanTokensPerStep: 7.0, EarlyPosShare0To7: 0.0, MeanTTFTMs: 150.0, MeanTPOTMs: 5.0},
		},
		{
			name:   "position 7 counted and position 8 excluded at boundary",
			before: vllmctl.SpecDecodeSnapshot{},
			after: vllmctl.SpecDecodeSnapshot{NumDrafts: 10, NumDraftTokens: 150, NumAcceptedTokens: 100,
				AcceptedByPos: map[int]float64{7: 30, 8: 70}, DraftByPos: map[int]float64{7: 15, 8: 15}},
			want: vllmctl.SpecDecodeDelta{DraftSteps: 10, DraftTokens: 150, AcceptedTokens: 100,
				AcceptanceRate: 2.0 / 3.0, MeanTokensPerStep: 11.0, EarlyPosShare0To7: 0.3},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			checkDelta(t, vllmctl.ComputeMetricsDelta(tc.before, tc.after), tc.want)
		})
	}
}

func TestExtractReasoningText(t *testing.T) {
	cases := []struct {
		name string
		msg  vllmctl.ChatChoiceMessage
		want string
	}{
		{
			name: "reasoning wins when both fields are set",
			msg:  vllmctl.ChatChoiceMessage{Role: "assistant", Content: "42", Reasoning: "plan: 6*7", ReasoningContent: "legacy trace"},
			want: "plan: 6*7",
		},
		{
			name: "falls back to reasoning_content",
			msg:  vllmctl.ChatChoiceMessage{Role: "assistant", Content: "42", ReasoningContent: "legacy trace"},
			want: "legacy trace",
		},
		{
			name: "empty when both reasoning fields are empty",
			msg:  vllmctl.ChatChoiceMessage{Role: "assistant", Content: "only content"},
			want: "",
		},
		{
			name: "reasoning whitespace preserved verbatim",
			msg:  vllmctl.ChatChoiceMessage{Role: "assistant", Reasoning: "  step 1\n\n\tstep 2 "},
			want: "  step 1\n\n\tstep 2 ",
		},
		{
			name: "reasoning_content whitespace preserved verbatim",
			msg:  vllmctl.ChatChoiceMessage{Role: "assistant", ReasoningContent: "\n legacy\n"},
			want: "\n legacy\n",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			original := tc.msg
			if got := vllmctl.ExtractReasoningText(tc.msg); got != tc.want {
				t.Errorf("ExtractReasoningText(%+v) = %q, want %q", tc.msg, got, tc.want)
			}
			if tc.msg != original {
				t.Errorf("ExtractReasoningText mutated message: got %+v, want %+v", tc.msg, original)
			}
		})
	}
}

func TestChatChoiceMessageJSONUnmarshal(t *testing.T) {
	cases := []struct {
		name string
		body string
		want vllmctl.ChatChoiceMessage
		text string
	}{
		{
			name: "vllm 0.36 reasoning field",
			body: `{"id":"cmpl-1","model":"Muse-Glimmer-1.5","choices":[{"index":0,"message":{"role":"assistant","content":"42","reasoning":"  plan: 6*7 ","reasoning_content":""}}]}`,
			want: vllmctl.ChatChoiceMessage{Role: "assistant", Content: "42", Reasoning: "  plan: 6*7 "},
			text: "  plan: 6*7 ",
		},
		{
			name: "legacy reasoning_content field",
			body: `{"id":"cmpl-2","model":"Muse-Glimmer-1.5","choices":[{"index":0,"message":{"role":"assistant","content":"42","reasoning_content":"\n chain of thought \n"}}]}`,
			want: vllmctl.ChatChoiceMessage{Role: "assistant", Content: "42", ReasoningContent: "\n chain of thought \n"},
			text: "\n chain of thought \n",
		},
		{
			name: "both fields populated prefers reasoning",
			body: `{"choices":[{"index":0,"message":{"role":"assistant","content":"","reasoning":"new","reasoning_content":"old"}}]}`,
			want: vllmctl.ChatChoiceMessage{Role: "assistant", Reasoning: "new", ReasoningContent: "old"},
			text: "new",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var payload chatCompletionResponse
			if err := json.Unmarshal([]byte(tc.body), &payload); err != nil {
				t.Fatalf("json.Unmarshal: %v", err)
			}
			if len(payload.Choices) != 1 {
				t.Fatalf("choices len = %d, want 1", len(payload.Choices))
			}
			msg := payload.Choices[0].Message
			if msg != tc.want {
				t.Errorf("message = %+v, want %+v", msg, tc.want)
			}
			if got := vllmctl.ExtractReasoningText(msg); got != tc.text {
				t.Errorf("ExtractReasoningText = %q, want %q", got, tc.text)
			}
		})
	}
}

func TestConcurrentUseIsDeterministicAndRaceFree(t *testing.T) {
	sharedBefore := expectedSnapshot(beforeCounters, beforeAcceptedByPos, uniformPositions(100))
	sharedAfter := expectedSnapshot(afterCounters, afterAcceptedProfile(), uniformPositions(300))
	sharedMsg := vllmctl.ChatChoiceMessage{Role: "assistant", Content: "42", Reasoning: " plan ", ReasoningContent: " legacy "}
	want := expectedMuseDelta()

	const workers = 8
	errs := make(chan error, workers*8)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for rep := 0; rep < 32; rep++ {
				b, err := vllmctl.ParsePrometheusMetrics(beforeFixture)
				if err != nil {
					errs <- fmt.Errorf("worker %d parse before: %w", id, err)
					return
				}
				a, err := vllmctl.ParsePrometheusMetrics(afterFixture)
				if err != nil {
					errs <- fmt.Errorf("worker %d parse after: %w", id, err)
					return
				}
				for _, m := range append(snapshotMismatches(b, sharedBefore), snapshotMismatches(a, sharedAfter)...) {
					errs <- fmt.Errorf("worker %d: %s", id, m)
				}
				if got := vllmctl.ExtractReasoningText(sharedMsg); got != sharedMsg.Reasoning {
					errs <- fmt.Errorf("worker %d reasoning = %q, want %q", id, got, sharedMsg.Reasoning)
				}
				for _, pair := range [][2]vllmctl.SpecDecodeSnapshot{{b, a}, {sharedBefore, sharedAfter}} {
					for _, m := range deltaMismatches(vllmctl.ComputeMetricsDelta(pair[0], pair[1]), want) {
						errs <- fmt.Errorf("worker %d: %s", id, m)
					}
				}
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}
