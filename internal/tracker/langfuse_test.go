package tracker

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
)

// lfAuthB64 is a CR/LF-free Basic Auth header value accepted by the contract.
const lfAuthB64 = "dXNlcjpwYXNz"

// lfJSON writes v as a JSON document from a stub Langfuse endpoint.
// Pre: v is JSON-encodable. Post: Content-Type is application/json and the body is written.
func lfJSON(t *testing.T, w http.ResponseWriter, v any) {
	t.Helper()
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(v); err != nil {
		http.Error(w, "encode: "+err.Error(), http.StatusInternalServerError)
	}
}

// lfServer starts an httptest.Server routing only /api/public/observations.
// Pre: handler is non-nil. Post: server is registered for shutdown and returned.
func lfServer(t *testing.T, handler http.HandlerFunc) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/api/public/observations", handler)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

// lfClient builds a LangfuseClient against baseURL with the given auth token.
// Pre: baseURL is a reachable server URL. Post: returns a client or fails the test.
func lfClient(t *testing.T, baseURL, basicAuthB64 string) *LangfuseClient {
	t.Helper()
	c, err := NewLangfuseClient(baseURL, basicAuthB64, nil)
	if err != nil {
		t.Fatalf("NewLangfuseClient(%q, %q) error = %v", baseURL, basicAuthB64, err)
	}
	return c
}

// lfPage renders one observations response page; totalPages < 0 omits meta entirely.
// Pre: data may be nil. Post: returns a JSON document accepted by the client contract.
func lfPage(data []map[string]any, totalPages int) map[string]any {
	if data == nil {
		data = []map[string]any{}
	}
	out := map[string]any{"data": data}
	if totalPages >= 0 {
		out["meta"] = map[string]any{"totalPages": totalPages}
	}
	return out
}

// lfGen builds an observation record carrying top-level token fields.
// Pre: id, traceID and model are raw Langfuse field values. Post: returns a
// JSON-encodable map matching the observation schema.
func lfGen(id, traceID, model string, prompt, completion int, latency float64) map[string]any {
	return map[string]any{"id": id, "traceId": traceID, "model": model,
		"promptTokens": prompt, "completionTokens": completion, "latency": latency}
}

// lfFullPages builds pages pages each carrying one llama generation.
// Pre: pages >= 1. Post: returns a page table keyed by 1-based page number.
func lfFullPages(pages, totalPages int) map[int]map[string]any {
	out := make(map[int]map[string]any, pages)
	for p := 1; p <= pages; p++ {
		out[p] = lfPage([]map[string]any{lfGen(fmt.Sprintf("gen-%d", p), fmt.Sprintf("trace-%d", p), "llama", p, p*2, 1.0)}, totalPages)
	}
	return out
}

func TestNewLangfuseClientAndAuth(t *testing.T) {
	t.Parallel()

	const goodURL = "https://langfuse.example.com"
	// Rejected inputs: every baseURL form the contract forbids, plus CR/LF-bearing
	// (and therefore header-injectable) auth values.
	for _, tc := range []struct{ url, auth string }{
		{"", lfAuthB64}, {"   ", lfAuthB64}, {"not-a-url", lfAuthB64},
		{"ftp://langfuse.local", lfAuthB64}, {"http://", lfAuthB64}, {"://bad", lfAuthB64},
		{goodURL, "dXNlcjpwYXNz\r\n"}, {goodURL, "dXNlcjpwYXNz\n"},
		{goodURL, "a\rb"}, {goodURL, "ok\nnope"},
	} {
		c, err := NewLangfuseClient(tc.url, tc.auth, nil)
		if !errors.Is(err, ErrInvalidInput) {
			t.Errorf("NewLangfuseClient(baseURL=%q, basicAuthB64=%q) error = %v, want ErrInvalidInput", tc.url, tc.auth, err)
		}
		if c != nil {
			t.Errorf("NewLangfuseClient(baseURL=%q, basicAuthB64=%q) client = %v, want nil", tc.url, tc.auth, c)
		}
	}

	var gotAuth []string
	srv := lfServer(t, func(w http.ResponseWriter, r *http.Request) {
		gotAuth = append(gotAuth, r.Header.Get("Authorization"))
		lfJSON(t, w, lfPage(nil, 1))
	})

	// Trailing slashes are trimmed; a token sends Basic auth, an empty one omits it.
	for _, tc := range []struct{ baseURL, auth, want string }{
		{srv.URL + "///", lfAuthB64, "Basic " + lfAuthB64},
		{srv.URL, "", ""},
	} {
		gotAuth = nil
		if _, err := lfClient(t, tc.baseURL, tc.auth).FetchGenerations(context.Background(), "", 1); err != nil {
			t.Fatalf("FetchGenerations(baseURL=%q) error = %v", tc.baseURL, err)
		}
		if len(gotAuth) != 1 {
			t.Fatalf("baseURL %q: captured %d requests, want 1", tc.baseURL, len(gotAuth))
		}
		if gotAuth[0] != tc.want {
			t.Errorf("baseURL %q: Authorization = %q, want %q", tc.baseURL, gotAuth[0], tc.want)
		}
	}

	if nilHTTP := lfClient(t, srv.URL, lfAuthB64); nilHTTP == nil {
		t.Fatal("NewLangfuseClient(httpClient=nil) returned nil client")
	} else if _, err := nilHTTP.FetchGenerations(context.Background(), "", 1); err != nil {
		t.Fatalf("FetchGenerations with httpClient=nil error = %v", err)
	}
}

// lfRequest captures one observations request as seen by the stub server.
type lfRequest struct {
	method, path string
	typ, limit   string
	page         int
}

// lfPageRecorder serves a page table and records every observations request.
// Pre: pages is keyed by 1-based page number; totalPages < 0 omits meta; wantMax
// is the maxPages the client must honour. Post: returns a shutdown-registered
// server plus the captured requests; pages beyond wantMax are reported as errors.
func lfPageRecorder(t *testing.T, pages map[int]map[string]any, totalPages, wantMax int) (*httptest.Server, *[]lfRequest) {
	t.Helper()
	var mu sync.Mutex
	var seen []lfRequest
	srv := lfServer(t, func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		page, err := strconv.Atoi(q.Get("page"))
		if err != nil {
			page = 0
		}
		mu.Lock()
		seen = append(seen, lfRequest{method: r.Method, path: r.URL.Path, typ: q.Get("type"), limit: q.Get("limit"), page: page})
		mu.Unlock()
		if totalPages >= 0 && page > wantMax {
			t.Errorf("requested page %d beyond maxPages %d", page, wantMax)
		}
		body, ok := pages[page]
		if !ok {
			body = lfPage(nil, totalPages)
		}
		lfJSON(t, w, body)
	})
	return srv, &seen
}

// lfCheckRequests asserts each call is GET /api/public/observations with
// type=GENERATION, limit=50 and sequential page numbers starting at 1.
// Pre: seen holds the requests in issue order. Post: one error per bad field.
func lfCheckRequests(t *testing.T, seen []lfRequest) {
	t.Helper()
	for i, req := range seen {
		if req.method != http.MethodGet || req.path != "/api/public/observations" {
			t.Errorf("request %d: %s %s, want GET /api/public/observations", i, req.method, req.path)
		}
		if req.typ != "GENERATION" || req.limit != "50" {
			t.Errorf("request %d: type=%q limit=%q, want GENERATION/50", i, req.typ, req.limit)
		}
		if req.page != i+1 {
			t.Errorf("request %d: page = %d, want %d", i, req.page, i+1)
		}
	}
}

func TestFetchGenerationsPaginationAndFilter(t *testing.T) {
	t.Parallel()

	// meta.totalPages == 3 with maxPages == 5 -> pages 1..3 then stop.
	srv, seen := lfPageRecorder(t, lfFullPages(3, 3), 3, 5)
	recs, err := lfClient(t, srv.URL, "").FetchGenerations(context.Background(), "", 5)
	if err != nil {
		t.Fatalf("FetchGenerations error = %v", err)
	}
	if len(recs) != 3 {
		t.Fatalf("len(records) = %d, want 3", len(recs))
	}
	if len(*seen) != 3 {
		t.Fatalf("len(requests) = %d, want 3", len(*seen))
	}
	lfCheckRequests(t, *seen)

	// meta.totalPages == 5 with maxPages == 2 -> pages 1..2 only.
	srv5, seen5 := lfPageRecorder(t, lfFullPages(5, 5), 5, 2)
	if _, err := lfClient(t, srv5.URL, "").FetchGenerations(context.Background(), "", 2); err != nil {
		t.Fatalf("FetchGenerations(maxPages=2) error = %v", err)
	}
	if len(*seen5) != 2 {
		t.Fatalf("len(requests) = %d, want 2", len(*seen5))
	}
	lfCheckRequests(t, *seen5)

	// Empty data page terminates early at page 2.
	srvEmpty, seenEmpty := lfPageRecorder(t, map[int]map[string]any{
		1: lfPage([]map[string]any{lfGen("g1", "t1", "llama", 3, 4, 1.0)}, 9),
		2: lfPage(nil, 9),
	}, 9, 9)
	recsEmpty, err := lfClient(t, srvEmpty.URL, "").FetchGenerations(context.Background(), "", 9)
	if err != nil {
		t.Fatalf("FetchGenerations(empty page 2) error = %v", err)
	}
	if len(recsEmpty) != 1 || len(*seenEmpty) != 2 {
		t.Errorf("records=%d requests=%d, want 1/2", len(recsEmpty), len(*seenEmpty))
	}

	// Short page with meta omitted stops after page 1.
	shortRows := make([]map[string]any, 0, 10)
	for i := 0; i < 10; i++ {
		shortRows = append(shortRows, lfGen(fmt.Sprintf("s-%d", i), "t", "mixtral", 1, 1, 1.0))
	}
	srvShort, seenShort := lfPageRecorder(t, map[int]map[string]any{1: lfPage(shortRows, -1)}, -1, 9)
	recsShort, err := lfClient(t, srvShort.URL, "").FetchGenerations(context.Background(), "", 9)
	if err != nil {
		t.Fatalf("FetchGenerations(short page) error = %v", err)
	}
	if len(recsShort) != 10 || len(*seenShort) != 1 {
		t.Errorf("records=%d requests=%d, want 10/1", len(recsShort), len(*seenShort))
	}

	// Model filter across pages keeps exact matches only.
	srvMix, _ := lfPageRecorder(t, map[int]map[string]any{
		1: lfPage([]map[string]any{
			lfGen("a", "ta", "llama", 1, 1, 1.0),
			lfGen("b", "tb", "mixtral", 1, 1, 1.0),
			lfGen("c", "tc", "llama-2-70b", 1, 1, 1.0),
		}, 2),
		2: lfPage([]map[string]any{
			lfGen("d", "td", "llama", 1, 1, 1.0),
			lfGen("e", "te", "gemma", 1, 1, 1.0),
		}, 2),
	}, 2, 5)
	mix := lfClient(t, srvMix.URL, "")
	all, err := mix.FetchGenerations(context.Background(), "", 5)
	if err != nil {
		t.Fatalf("FetchGenerations(no filter) error = %v", err)
	}
	if len(all) != 5 {
		t.Errorf("unfiltered records = %d, want 5", len(all))
	}
	filtered, err := mix.FetchGenerations(context.Background(), "llama", 5)
	if err != nil {
		t.Fatalf("FetchGenerations(filter=llama) error = %v", err)
	}
	if len(filtered) != 2 {
		t.Fatalf("filtered records = %d, want 2", len(filtered))
	}
	for _, rec := range filtered {
		if rec.Model != "llama" {
			t.Errorf("filtered record model = %q, want llama", rec.Model)
		}
	}
}

// lfLookup returns the record for id, indexed by GenerationRecord.ID.
// Pre: byID is the index built from a FetchGenerations result. Post: returns the
// record or fails the test when id is absent.
func lfLookup(t *testing.T, byID map[string]GenerationRecord, id string) GenerationRecord {
	t.Helper()
	rec, ok := byID[id]
	if !ok {
		t.Fatalf("missing record %s", id)
	}
	return rec
}

func TestFetchGenerationsUsageParsingAndErrors(t *testing.T) {
	t.Parallel()

	srv := lfServer(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Query().Get("page") {
		case "2":
			lfJSON(t, w, lfPage([]map[string]any{{
				"id": "g2", "traceId": "t2", "model": "llama",
				"usage": map[string]any{"input": 150, "output": 75}, "latency": 1.5,
			}}, 3))
		case "3":
			lfJSON(t, w, lfPage([]map[string]any{{
				"id": "g3", "traceId": "t3", "model": "llama",
				"usage": map[string]any{"promptTokens": 80, "completionTokens": 40}, "latency": 1.0,
			}}, 3))
		default:
			lfJSON(t, w, lfPage([]map[string]any{
				lfGen("g1", "t1", "llama", 100, 50, 2.0),
				{"id": "g4", "traceId": "t4", "model": "llama", "promptTokens": 10, "completionTokens": 5, "latency": 0},
				{"id": "g5", "traceId": "t5", "model": "llama", "promptTokens": 10, "completionTokens": 5, "latency": -1.0},
				{"id": "g6", "traceId": "t6", "model": "llama", "promptTokens": 12, "completionTokens": 10,
					"latency": 0, "startTime": "2026-12-19T00:00:00Z", "endTime": "2026-12-19T00:00:02.5Z"},
			}, 3))
		}
	})

	got, err := lfClient(t, srv.URL, "").FetchGenerations(context.Background(), "", 3)
	if err != nil {
		t.Fatalf("FetchGenerations error = %v", err)
	}
	byID := map[string]GenerationRecord{}
	for _, rec := range got {
		byID[rec.ID] = rec
	}

	// g1 top-level, g2 usage.{input,output}, g3 usage.{prompt,completion}Tokens,
	// g6 latency derived from startTime/endTime.
	for _, tc := range []struct {
		id, trace, model   string
		prompt, completion int
		latency, effective float64
	}{
		{"g1", "t1", "llama", 100, 50, 2.0, 25.0},
		{"g2", "t2", "llama", 150, 75, 1.5, 50.0},
		{"g3", "t3", "llama", 80, 40, 1.0, 40.0},
		{"g6", "t6", "llama", 12, 10, 2.5, 4.0},
	} {
		rec := lfLookup(t, byID, tc.id)
		if rec.PromptTokens != tc.prompt || rec.CompletionTokens != tc.completion ||
			rec.TraceID != tc.trace || rec.Model != tc.model {
			t.Errorf("%s = %+v, want tokens %d/%d, trace %s, model %s",
				tc.id, rec, tc.prompt, tc.completion, tc.trace, tc.model)
		}
		if rec.LatencySec != tc.latency {
			t.Errorf("%s latency = %v, want %v", tc.id, rec.LatencySec, tc.latency)
		}
		if rec.EffectiveTokPerSec != tc.effective {
			t.Errorf("%s effective = %v, want %v", tc.id, rec.EffectiveTokPerSec, tc.effective)
		}
	}

	// Zero and negative latency must yield effective 0, never NaN/Inf.
	for _, id := range []string{"g4", "g5"} {
		rec := lfLookup(t, byID, id)
		if math.IsNaN(rec.EffectiveTokPerSec) || math.IsInf(rec.EffectiveTokPerSec, 0) {
			t.Errorf("%s effective = %v, want finite", id, rec.EffectiveTokPerSec)
		}
		if rec.EffectiveTokPerSec != 0 {
			t.Errorf("%s effective = %v, want 0", id, rec.EffectiveTokPerSec)
		}
	}

	// Invalid inputs must fail before any HTTP request is issued.
	var hits int
	counting := lfServer(t, func(w http.ResponseWriter, r *http.Request) {
		hits++
		lfJSON(t, w, lfPage(nil, 1))
	})
	countingClient := lfClient(t, counting.URL, "")

	var nilReceiver *LangfuseClient
	for _, tc := range []struct {
		name string
		run  func() error
	}{
		{"nil receiver", func() error { _, err := nilReceiver.FetchGenerations(context.Background(), "", 1); return err }},
		{"nil context", func() error { _, err := countingClient.FetchGenerations(nil, "", 1); return err }},
		{"maxPages zero", func() error { _, err := countingClient.FetchGenerations(context.Background(), "", 0); return err }},
		{"maxPages negative", func() error { _, err := countingClient.FetchGenerations(context.Background(), "", -2); return err }},
	} {
		if err := tc.run(); !errors.Is(err, ErrInvalidInput) {
			t.Errorf("%s: error = %v, want ErrInvalidInput", tc.name, err)
		}
	}
	if hits != 0 {
		t.Errorf("invalid inputs issued %d HTTP requests, want 0", hits)
	}

	fail500 := lfServer(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	})
	if _, err := lfClient(t, fail500.URL, "").FetchGenerations(context.Background(), "", 1); !errors.Is(err, ErrAPIError) {
		t.Errorf("HTTP 500 error = %v, want ErrAPIError", err)
	}

	badJSON := lfServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if _, err := io.WriteString(w, "{bad"); err != nil {
			t.Errorf("write: %v", err)
		}
	})
	if _, err := lfClient(t, badJSON.URL, "").FetchGenerations(context.Background(), "", 1); !errors.Is(err, ErrAPIError) {
		t.Errorf("malformed JSON error = %v, want ErrAPIError", err)
	}
}

// lfScoreRequest captures one POST /api/public/scores call.
type lfScoreRequest struct {
	method, path, contentType, auth, raw string
	body                                 map[string]json.RawMessage
}

// lfScoreServer starts a score endpoint and records each request body.
// Pre: status is the HTTP status the endpoint answers with. Post: server is
// registered for shutdown; captured holds one entry per decoded request.
func lfScoreServer(t *testing.T, status int) (*httptest.Server, *[]lfScoreRequest) {
	t.Helper()
	var mu sync.Mutex
	var seen []lfScoreRequest
	mux := http.NewServeMux()
	mux.HandleFunc("/api/public/scores", func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read: "+err.Error(), http.StatusInternalServerError)
			return
		}
		body := map[string]json.RawMessage{}
		if err := json.Unmarshal(raw, &body); err != nil {
			http.Error(w, "unmarshal: "+err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		seen = append(seen, lfScoreRequest{method: r.Method, path: r.URL.Path,
			contentType: r.Header.Get("Content-Type"), auth: r.Header.Get("Authorization"),
			body: body, raw: string(raw)})
		mu.Unlock()
		if status != http.StatusOK {
			http.Error(w, "upstream", status)
			return
		}
		lfJSON(t, w, map[string]any{"id": "score-1"})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, &seen
}

func TestPostScore(t *testing.T) {
	t.Parallel()

	srv, seen := lfScoreServer(t, http.StatusOK)
	c := lfClient(t, srv.URL, lfAuthB64)

	if err := c.PostScore(context.Background(), "trace-123", "tok_per_sec", 42.5, "steady"); err != nil {
		t.Fatalf("PostScore error = %v", err)
	}
	if len(*seen) != 1 {
		t.Fatalf("len(requests) = %d, want 1", len(*seen))
	}
	got := (*seen)[0]
	if got.method != http.MethodPost || got.path != "/api/public/scores" {
		t.Errorf("request = %s %s, want POST /api/public/scores", got.method, got.path)
	}
	if !strings.HasPrefix(got.contentType, "application/json") {
		t.Errorf("Content-Type = %q, want application/json", got.contentType)
	}
	if want := "Basic " + lfAuthB64; got.auth != want {
		t.Errorf("Authorization = %q, want %q", got.auth, want)
	}
	for key, want := range map[string]string{
		"traceId": `"trace-123"`, "name": `"tok_per_sec"`, "value": `42.5`, "comment": `"steady"`,
	} {
		raw, ok := got.body[key]
		if !ok {
			t.Errorf("body missing %q (body=%s)", key, got.raw)
			continue
		}
		if strings.TrimSpace(string(raw)) != want {
			t.Errorf("body[%q] = %s, want %s", key, raw, want)
		}
	}

	if err := c.PostScore(context.Background(), "trace-456", "latency_score", 1.25, ""); err != nil {
		t.Fatalf("PostScore(empty comment) error = %v", err)
	}
	if len(*seen) != 2 {
		t.Fatalf("len(requests) = %d, want 2", len(*seen))
	}
	if _, ok := (*seen)[1].body["comment"]; ok {
		t.Errorf("body contains comment key: %s", (*seen)[1].raw)
	}

	// Invalid inputs must fail before any HTTP request is issued.
	var hits int
	counting := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		lfJSON(t, w, map[string]any{"id": "score"})
	}))
	t.Cleanup(counting.Close)
	countingClient := lfClient(t, counting.URL, "")

	var nilReceiver *LangfuseClient
	for _, tc := range []struct {
		name string
		run  func() error
	}{
		{"nil receiver", func() error { return nilReceiver.PostScore(context.Background(), "t", "n", 1, "") }},
		{"nil context", func() error { return countingClient.PostScore(nil, "t", "n", 1, "") }},
		{"empty traceID", func() error { return countingClient.PostScore(context.Background(), "", "n", 1, "") }},
		{"whitespace traceID", func() error { return countingClient.PostScore(context.Background(), "  \t ", "n", 1, "") }},
		{"empty name", func() error { return countingClient.PostScore(context.Background(), "t", "", 1, "") }},
		{"whitespace name", func() error { return countingClient.PostScore(context.Background(), "t", " \n ", 1, "") }},
		{"NaN value", func() error { return countingClient.PostScore(context.Background(), "t", "n", math.NaN(), "") }},
		{"positive Inf value", func() error { return countingClient.PostScore(context.Background(), "t", "n", math.Inf(1), "") }},
		{"negative Inf value", func() error { return countingClient.PostScore(context.Background(), "t", "n", math.Inf(-1), "") }},
	} {
		if err := tc.run(); !errors.Is(err, ErrInvalidInput) {
			t.Errorf("%s: error = %v, want ErrInvalidInput", tc.name, err)
		}
	}
	if hits != 0 {
		t.Errorf("invalid inputs issued %d HTTP requests, want 0", hits)
	}

	for _, status := range []int{http.StatusBadRequest, http.StatusBadGateway} {
		bad, _ := lfScoreServer(t, status)
		if err := lfClient(t, bad.URL, "").PostScore(context.Background(), "trace", "score", 1.0, "note"); !errors.Is(err, ErrAPIError) {
			t.Errorf("HTTP %d error = %v, want ErrAPIError", status, err)
		}
	}
}

func TestDualPlaneLinks(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name                            string
		lfBase, trace, mfBase, exp, run string
		want                            map[string]string
	}{
		{"full", " https://langfuse.example.com/// ", " trace-123 ", " https://mlflow.example.com/ ", " 42 ", " run-abc ",
			map[string]string{TagLangfuseTraceID: "trace-123", TagLangfuseTraceURL: "https://langfuse.example.com/trace/trace-123",
				TagMLflowRunID: "run-abc", TagMLflowRunURL: "https://mlflow.example.com/#/experiments/42/runs/run-abc"}},
		{"url-escaping", "https://langfuse.example.com", "trace/with space", "https://mlflow.example.com", "7", "run abc",
			map[string]string{TagLangfuseTraceID: "trace/with space", TagLangfuseTraceURL: "https://langfuse.example.com/trace/trace%2Fwith%20space",
				TagMLflowRunID: "run abc", TagMLflowRunURL: "https://mlflow.example.com/#/experiments/7/runs/run%20abc"}},
		{"no-langfuse-base", "", "trace-only", "https://mlflow.example.com", "1", "r",
			map[string]string{TagLangfuseTraceID: "trace-only",
				TagMLflowRunID: "r", TagMLflowRunURL: "https://mlflow.example.com/#/experiments/1/runs/r"}},
		{"no-experiment", "https://langfuse.example.com", "t", "https://mlflow.example.com", "  ", "run-x",
			map[string]string{TagLangfuseTraceID: "t", TagLangfuseTraceURL: "https://langfuse.example.com/trace/t",
				TagMLflowRunID: "run-x"}},
		{"no-run", "https://langfuse.example.com", "t", "https://mlflow.example.com", "42", "",
			map[string]string{TagLangfuseTraceID: "t", TagLangfuseTraceURL: "https://langfuse.example.com/trace/t"}},
		{"all-empty", "  ", " ", "", "   ", "\t", map[string]string{}},
	} {
		got := DualPlaneLinks(tc.lfBase, tc.trace, tc.mfBase, tc.exp, tc.run)
		if got == nil {
			t.Fatalf("%s: DualPlaneLinks returned nil, want non-nil map", tc.name)
		}
		if len(got) != len(tc.want) {
			t.Fatalf("%s: len(links) = %d (%v), want %d", tc.name, len(got), got, len(tc.want))
		}
		for k, want := range tc.want {
			if got[k] != want {
				t.Errorf("%s: links[%q] = %q, want %q", tc.name, k, got[k], want)
			}
		}
	}

	// Exported tag constants must match the documented dotted keys.
	for k, want := range map[string]string{
		TagLangfuseTraceID: "langfuse.trace_id", TagLangfuseTraceURL: "langfuse.trace_url",
		TagMLflowRunID: "mlflow.run_id", TagMLflowRunURL: "mlflow.run_url",
	} {
		if k != want {
			t.Errorf("tag constant = %q, want %q", k, want)
		}
	}
}

func TestLangfuseClientConcurrencyAndCancellation(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var requests int
	mux := http.NewServeMux()
	handler := func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		requests++
		mu.Unlock()
		lfJSON(t, w, map[string]any{"data": []map[string]any{lfGen("g", "t", "llama", 10, 5, 1.0)},
			"meta": map[string]any{"totalPages": 1}, "id": "score"})
	}
	mux.HandleFunc("/api/public/observations", handler)
	mux.HandleFunc("/api/public/scores", handler)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	c := lfClient(t, srv.URL, lfAuthB64)

	const goroutines = 8
	var wg sync.WaitGroup
	errCh := make(chan error, goroutines*2)
	for i := 0; i < goroutines; i++ {
		wg.Add(2)
		go func(i int) {
			defer wg.Done()
			recs, err := c.FetchGenerations(context.Background(), "llama", 1)
			if err != nil {
				errCh <- fmt.Errorf("goroutine %d FetchGenerations: %w", i, err)
				return
			}
			if len(recs) != 1 {
				errCh <- fmt.Errorf("goroutine %d: len(records) = %d, want 1", i, len(recs))
			}
		}(i)
		go func(i int) {
			defer wg.Done()
			if err := c.PostScore(context.Background(), fmt.Sprintf("trace-%d", i), "tok_per_sec", float64(i), "concurrent"); err != nil {
				errCh <- fmt.Errorf("goroutine %d PostScore: %w", i, err)
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
	if requests < goroutines*2 {
		t.Errorf("server saw %d requests, want at least %d", requests, goroutines*2)
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := c.FetchGenerations(canceled, "", 1); !errors.Is(err, context.Canceled) {
		t.Errorf("FetchGenerations(canceled) error = %v, want context.Canceled", err)
	}
	if err := c.PostScore(canceled, "trace", "score", 1.0, ""); !errors.Is(err, context.Canceled) {
		t.Errorf("PostScore(canceled) error = %v, want context.Canceled", err)
	}
}
