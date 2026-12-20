// Package tracker permanent unit tests for the MLflow REST client.
package tracker

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"sync"
	"testing"
)

const (
	pExpGet      = "/api/2.0/mlflow/experiments/get-by-name"
	pExpCreate   = "/api/2.0/mlflow/experiments/create"
	pRunCreate   = "/api/2.0/mlflow/runs/create"
	pRunLogBatch = "/api/2.0/mlflow/runs/log-batch"
	pRunUpdate   = "/api/2.0/mlflow/runs/update"
	pArtifacts   = "/api/2.0/mlflow-artifacts/artifacts"
	uriRoot      = "mlflow-artifacts:/1/run-abc/artifacts"
	errBody      = `{"error_code":"E","message":"boom"}`
)

// mfRequest is a strict snapshot of one inbound test-server request.
type mfRequest struct {
	method, path, raw, auth, user, pass, ctype string
	query                                      url.Values
	basic                                      bool
	body                                       []byte
}

// mfRecorder snapshots requests received by a test server; safe under -race.
type mfRecorder struct {
	mu   sync.Mutex
	reqs []mfRequest
}

// capture records r's method, path, query, auth, content type, and body.
//
// Pre-conditions: r is non-nil. Post-conditions: one snapshot appended.
func (rec *mfRecorder) capture(r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	user, pass, ok := r.BasicAuth()
	rec.mu.Lock()
	rec.reqs = append(rec.reqs, mfRequest{method: r.Method, path: r.URL.Path, raw: r.URL.RawQuery,
		query: r.URL.Query(), auth: r.Header.Get("Authorization"), user: user, pass: pass,
		basic: ok, ctype: r.Header.Get("Content-Type"), body: body})
	rec.mu.Unlock()
}

// all returns a copy of every captured request; Post-conditions: caller-owned.
func (rec *mfRecorder) all() []mfRequest {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	return append([]mfRequest(nil), rec.reqs...)
}

// last returns the newest snapshot, failing the test when none was captured.
func (rec *mfRecorder) last(t *testing.T) mfRequest {
	t.Helper()
	reqs := rec.all()
	if len(reqs) == 0 {
		t.Fatalf("expected at least one request to reach the test server")
	}
	return reqs[len(reqs)-1]
}

// mfServer starts an httptest.Server driven by h, closed when the test ends.
//
// Pre-conditions: h is non-nil. Post-conditions: srv closed via t.Cleanup.
func mfServer(t *testing.T, h func(http.ResponseWriter, *http.Request, *mfRecorder)) (*httptest.Server, *mfRecorder) {
	t.Helper()
	rec := &mfRecorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { h(w, r, rec) }))
	t.Cleanup(srv.Close)
	return srv, rec
}

func mfJSON(w http.ResponseWriter, code int, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_, _ = w.Write([]byte(body))
}

// mfMux answers every client endpoint with a success payload matching the
// MLflow v3.18.2 wire schemas (run metadata nested under run.info).
func mfMux(w http.ResponseWriter, r *http.Request, rec *mfRecorder) {
	rec.capture(r)
	switch r.URL.Path {
	case pExpGet:
		mfJSON(w, http.StatusOK, `{"experiment":{"experiment_id":"42"}}`)
	case pExpCreate:
		mfJSON(w, http.StatusOK, `{"experiment_id":"42"}`)
	case pRunCreate:
		mfJSON(w, http.StatusOK, `{"run":{"info":{"run_id":"run-abc","experiment_id":"7","artifact_uri":"`+uriRoot+`"}}}`)
	default:
		mfJSON(w, http.StatusOK, `{}`)
	}
}

// mfSilent answers with JSON 200 but never records: used for cancellation.
func mfSilent(w http.ResponseWriter, _ *http.Request, _ *mfRecorder) { mfJSON(w, http.StatusOK, `{}`) }

// mfErrorHandler answers every endpoint with an MLflow HTTP 500 error body.
func mfErrorHandler(w http.ResponseWriter, _ *http.Request, _ *mfRecorder) {
	mfJSON(w, http.StatusInternalServerError, errBody)
}

// mf500 starts a server answering every endpoint with an HTTP 500 API error.
func mf500(t *testing.T) *httptest.Server {
	t.Helper()
	srv, _ := mfServer(t, mfErrorHandler)
	return srv
}

// mfClient builds a client, failing the test when construction returns error.
//
// Pre-conditions: baseURL, user, pass are the values under test.
// Post-conditions: a non-nil client is returned, else the test fails.
func mfClient(t *testing.T, baseURL, user, pass string) *MLflowClient {
	t.Helper()
	c, err := NewMLflowClient(baseURL, user, pass, nil)
	if err != nil {
		t.Fatalf("NewMLflowClient(%q) failed: %v", baseURL, err)
	}
	if c == nil {
		t.Fatalf("NewMLflowClient(%q) returned a nil client", baseURL)
	}
	return c
}

// mfIs fails the test unless errors.Is(err, target).
func mfIs(t *testing.T, err error, target error, label string) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("%s: err = %v, want errors.Is(err, %v)", label, err, target)
	}
}

// mfRejects asserts every call returns target without touching the server.
//
// Pre-conditions: c is built against a server returned by mfUnreachable.
func mfRejects(t *testing.T, c *MLflowClient, target error, calls ...func(*MLflowClient) error) {
	t.Helper()
	for i, call := range calls {
		mfIs(t, call(c), target, fmt.Sprintf("call %d", i))
	}
}

// mfUnreachable returns a server that fails the test if the client calls it.
func mfUnreachable(t *testing.T) *httptest.Server {
	t.Helper()
	srv, _ := mfServer(t, func(w http.ResponseWriter, r *http.Request, _ *mfRecorder) {
		t.Errorf("client must not reach the server: %s %s", r.Method, r.URL.Path)
		mfJSON(w, http.StatusOK, `{}`)
	})
	return srv
}

// --- typed wire structs (no unchecked any casts) -----------------------------

type mfKV struct {
	Key   string `json:"key"`
	Value string `json:"value"`
}

type mfMetric struct {
	Key   string  `json:"key"`
	Value float64 `json:"value"`
	TS    int64   `json:"timestamp"`
	Step  int64   `json:"step"`
}

type mfLogBatch struct {
	RunID   string     `json:"run_id"`
	Params  []mfKV     `json:"params"`
	Metrics []mfMetric `json:"metrics"`
	Tags    []mfKV     `json:"tags"`
}

type mfCreateRun struct {
	ExperimentID string `json:"experiment_id"`
	RunName      string `json:"run_name"`
	Tags         []mfKV `json:"tags"`
}

type mfUpdateRun struct {
	RunID     string `json:"run_id"`
	Status    string `json:"status"`
	EndTimeMs int64  `json:"end_time"`
}

type mfExpName struct {
	Name string `json:"name"`
}

// mfDecode fails the test when body is not valid JSON for typed target v.
func mfDecode(t *testing.T, body []byte, v any, label string) {
	t.Helper()
	if err := json.Unmarshal(body, v); err != nil {
		t.Fatalf("%s: cannot decode request body %q: %v", label, string(body), err)
	}
}

// mfKVLookup returns the value stored under key in kvs.
func mfKVLookup(t *testing.T, kvs []mfKV, key string) (string, bool) {
	t.Helper()
	for _, kv := range kvs {
		if kv.Key == key {
			return kv.Value, true
		}
	}
	return "", false
}

// mfMetricMap indexes metrics by key for order-insensitive comparison.
func mfMetricMap(ms []mfMetric) map[string]mfMetric {
	out := make(map[string]mfMetric, len(ms))
	for _, m := range ms {
		out[m.Key] = m
	}
	return out
}

// --- 1. constructor and auth header ------------------------------------------

func TestNewMLflowClientAndAuth(t *testing.T) {
	for _, bad := range []string{"", "not-a-url", "ftp://example.com", "http://"} {
		if _, err := NewMLflowClient(bad, "", "", nil); !errors.Is(err, ErrInvalidInput) {
			t.Errorf("NewMLflowClient(%q): err = %v, want ErrInvalidInput", bad, err)
		}
	}
	srv, rec := mfServer(t, mfMux)
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("mlflow-user:s3cr3t"))

	c := mfClient(t, srv.URL+"/", "mlflow-user", "s3cr3t")
	if id, err := c.EnsureExperiment(context.Background(), "alpha"); err != nil || id != "42" {
		t.Fatalf("EnsureExperiment = (%q, %v), want (\"42\", nil)", id, err)
	}
	req := rec.last(t)
	if req.path != pExpGet || strings.Contains(req.path, "//") {
		t.Errorf("trailing-slash baseURL produced path %q, want %q with no double slash", req.path, pExpGet)
	}
	if !req.basic || req.user != "mlflow-user" || req.pass != "s3cr3t" || req.auth != wantAuth {
		t.Errorf("auth = (%q, %q, %q, %v), want (mlflow-user, s3cr3t, %q, true)", req.user, req.pass, req.auth, req.basic, wantAuth)
	}

	anon := mfClient(t, srv.URL, "", "")
	if err := anon.LogBatch(context.Background(), "run-abc", nil, nil, nil); err != nil {
		t.Fatalf("LogBatch: %v", err)
	}
	if got := rec.last(t).auth; got != "" {
		t.Errorf("Authorization = %q, want absent when username is empty", got)
	}
}

// --- 2. EnsureExperiment ------------------------------------------------------

func TestEnsureExperiment(t *testing.T) {
	srv, rec := mfServer(t, mfMux)
	c := mfClient(t, srv.URL, "", "")

	id, err := c.EnsureExperiment(context.Background(), "exp 2024/v1")
	if err != nil || id != "42" {
		t.Fatalf("EnsureExperiment existing = (%q, %v), want (\"42\", nil)", id, err)
	}
	req := rec.last(t)
	if req.method != http.MethodGet || req.path != pExpGet {
		t.Errorf("existing lookup = %s %s, want GET %s", req.method, req.path, pExpGet)
	}
	if got := req.query.Get("experiment_name"); got != "exp 2024/v1" {
		t.Errorf("experiment_name = %q, want %q", got, "exp 2024/v1")
	}
	if strings.Contains(req.raw, " ") {
		t.Errorf("query %q is not URL-escaped", req.raw)
	}
	if n := len(rec.all()); n != 1 {
		t.Fatalf("existing experiment hit %d endpoints, want 1 (no /create)", n)
	}

	for _, tc := range []struct {
		label string
		code  int
		body  string
	}{
		{"http 404", http.StatusNotFound, ""},
		{"400 RESOURCE_DOES_NOT_EXIST", http.StatusBadRequest, `{"error_code":"RESOURCE_DOES_NOT_EXIST","message":"nope"}`},
		{"404 RESOURCE_DOES_NOT_EXIST", http.StatusNotFound, `{"error_code":"RESOURCE_DOES_NOT_EXIST","message":"nope"}`},
	} {
		srv, rec := mfServer(t, func(w http.ResponseWriter, r *http.Request, rec *mfRecorder) {
			rec.capture(r)
			if r.URL.Path == pExpCreate {
				mfJSON(w, http.StatusOK, `{"experiment_id":"99"}`)
				return
			}
			mfJSON(w, tc.code, tc.body)
		})
		id, err := mfClient(t, srv.URL, "", "").EnsureExperiment(context.Background(), "fresh")
		if err != nil || id != "99" {
			t.Fatalf("EnsureExperiment %s = (%q, %v), want (\"99\", nil)", tc.label, id, err)
		}
		reqs := rec.all()
		if len(reqs) != 2 || reqs[0].path != pExpGet || reqs[1].method != http.MethodPost || reqs[1].path != pExpCreate {
			t.Fatalf("%s: requests = %+v, want GET %s then POST %s", tc.label, reqs, pExpGet, pExpCreate)
		}
		var payload mfExpName
		mfDecode(t, reqs[1].body, &payload, tc.label+" create body")
		if payload.Name != "fresh" {
			t.Errorf("%s: create name = %q, want \"fresh\"", tc.label, payload.Name)
		}
	}

	_, err = mfClient(t, mf500(t).URL, "", "").EnsureExperiment(context.Background(), "alpha")
	mfIs(t, err, ErrAPIError, "EnsureExperiment 500")

	var nilCtx context.Context
	mfRejects(t, mfClient(t, mfUnreachable(t).URL, "", ""), ErrInvalidInput,
		func(c *MLflowClient) error { _, err := c.EnsureExperiment(nilCtx, "alpha"); return err },
		func(c *MLflowClient) error { _, err := c.EnsureExperiment(context.Background(), ""); return err },
		func(c *MLflowClient) error { _, err := c.EnsureExperiment(context.Background(), "   "); return err },
	)
}

// --- 3. CreateRun -------------------------------------------------------------

func TestCreateRun(t *testing.T) {
	srv, rec := mfServer(t, mfMux)
	c := mfClient(t, srv.URL, "", "")
	tags := map[string]string{"stage": "eval", "model": "spark"}
	want := map[string]string{"stage": "eval", "model": "spark"}

	info, err := c.CreateRun(context.Background(), "7", "root-run", "", tags)
	if err != nil {
		t.Fatalf("CreateRun root: %v", err)
	}
	req := rec.last(t)
	if req.method != http.MethodPost || req.path != pRunCreate {
		t.Fatalf("CreateRun = %s %s, want POST %s", req.method, req.path, pRunCreate)
	}
	var payload mfCreateRun
	mfDecode(t, req.body, &payload, "create run body")
	if payload.ExperimentID != "7" {
		t.Errorf("experiment_id = %q, want \"7\"", payload.ExperimentID)
	}
	if got, ok := mfKVLookup(t, payload.Tags, "mlflow.runName"); !ok || got != "root-run" {
		t.Errorf("mlflow.runName = (%q, %v), want (root-run, true)", got, ok)
	}
	if _, ok := mfKVLookup(t, payload.Tags, "mlflow.parentRunId"); ok {
		t.Errorf("mlflow.parentRunId must be absent for a root run")
	}
	for k, w := range want {
		if got, ok := mfKVLookup(t, payload.Tags, k); !ok || got != w {
			t.Errorf("tag %s = (%q, %v), want (%q, true)", k, got, ok, w)
		}
	}
	if !reflect.DeepEqual(tags, want) {
		t.Errorf("caller tags mutated to %v, want %v", tags, want)
	}
	if info.RunID != "run-abc" || info.ExperimentID != "7" || info.ArtifactURI != uriRoot {
		t.Errorf("MLflowRunInfo = %+v, want {run-abc 7 %s}", info, uriRoot)
	}

	if _, err := c.CreateRun(context.Background(), "7", "child-run", "parent-1", tags); err != nil {
		t.Fatalf("CreateRun child: %v", err)
	}
	mfDecode(t, rec.last(t).body, &payload, "child run body")
	for key, exp := range map[string]string{"mlflow.runName": "child-run", "mlflow.parentRunId": "parent-1", "stage": "eval"} {
		if got, ok := mfKVLookup(t, payload.Tags, key); !ok || got != exp {
			t.Errorf("child tag %s = (%q, %v), want (%q, true)", key, got, ok, exp)
		}
	}

	_, err = mfClient(t, mf500(t).URL, "", "").CreateRun(context.Background(), "7", "r", "", nil)
	mfIs(t, err, ErrAPIError, "CreateRun 500")

	srvNoID, _ := mfServer(t, func(w http.ResponseWriter, _ *http.Request, _ *mfRecorder) {
		mfJSON(w, http.StatusOK, `{"run":{"info":{}}}`)
	})
	_, err = mfClient(t, srvNoID.URL, "", "").CreateRun(context.Background(), "7", "r", "", nil)
	mfIs(t, err, ErrAPIError, "CreateRun missing run_id")

	var nilCtx context.Context
	mfRejects(t, mfClient(t, mfUnreachable(t).URL, "", ""), ErrInvalidInput,
		func(c *MLflowClient) error { _, err := c.CreateRun(nilCtx, "7", "r", "", nil); return err },
		func(c *MLflowClient) error { _, err := c.CreateRun(context.Background(), "", "r", "", nil); return err },
	)
}

// --- 4. LogBatch --------------------------------------------------------------

func TestLogBatch(t *testing.T) {
	srv, rec := mfServer(t, mfMux)
	c := mfClient(t, srv.URL, "", "")
	metrics := []MLflowMetric{
		{Key: "loss", Value: 0.25, TimestampMs: 1700000000000, Step: 3},
		{Key: "acc", Value: 0.9, TimestampMs: 1700000000001, Step: 4},
	}

	if err := c.LogBatch(context.Background(), "run-abc",
		map[string]string{"zeta": "z", "alpha": "a"}, metrics, map[string]string{"t2": "B", "t1": "A"}); err != nil {
		t.Fatalf("LogBatch: %v", err)
	}
	req := rec.last(t)
	if req.method != http.MethodPost || req.path != pRunLogBatch {
		t.Fatalf("LogBatch = %s %s, want POST %s", req.method, req.path, pRunLogBatch)
	}
	var payload mfLogBatch
	mfDecode(t, req.body, &payload, "log-batch body")
	if payload.RunID != "run-abc" {
		t.Errorf("run_id = %q, want \"run-abc\"", payload.RunID)
	}
	if !reflect.DeepEqual(payload.Params, []mfKV{{"alpha", "a"}, {"zeta", "z"}}) {
		t.Errorf("params = %+v, want sorted by key [alpha zeta]", payload.Params)
	}
	if !reflect.DeepEqual(payload.Tags, []mfKV{{"t1", "A"}, {"t2", "B"}}) {
		t.Errorf("tags = %+v, want sorted by key [t1 t2]", payload.Tags)
	}
	want := map[string]mfMetric{
		"loss": {"loss", 0.25, 1700000000000, 3},
		"acc":  {"acc", 0.9, 1700000000001, 4},
	}
	if len(payload.Metrics) != 2 || !reflect.DeepEqual(mfMetricMap(payload.Metrics), want) {
		t.Errorf("metrics = %+v, want %+v", payload.Metrics, want)
	}

	mfIs(t, mfClient(t, mf500(t).URL, "", "").LogBatch(context.Background(), "run-abc", nil, metrics, nil), ErrAPIError, "LogBatch 500")

	var nilCtx context.Context
	nan := []MLflowMetric{{Key: "l", Value: math.NaN()}}
	inf := []MLflowMetric{{Key: "l", Value: math.Inf(1)}}
	noKey := []MLflowMetric{{Value: 1}}
	mfRejects(t, mfClient(t, mfUnreachable(t).URL, "", ""), ErrInvalidInput,
		func(c *MLflowClient) error { return c.LogBatch(nilCtx, "run-abc", nil, metrics, nil) },
		func(c *MLflowClient) error { return c.LogBatch(context.Background(), "", nil, metrics, nil) },
		func(c *MLflowClient) error { return c.LogBatch(context.Background(), "run-abc", nil, noKey, nil) },
		func(c *MLflowClient) error { return c.LogBatch(context.Background(), "run-abc", nil, nan, nil) },
		func(c *MLflowClient) error { return c.LogBatch(context.Background(), "run-abc", nil, inf, nil) },
	)
}

// --- 5. FinishRun -------------------------------------------------------------

func TestFinishRun(t *testing.T) {
	srv, rec := mfServer(t, mfMux)
	c := mfClient(t, srv.URL, "", "")

	if err := c.FinishRun(context.Background(), "run-abc", "FINISHED", 1700000009999); err != nil {
		t.Fatalf("FinishRun: %v", err)
	}
	req := rec.last(t)
	if req.method != http.MethodPost || req.path != pRunUpdate {
		t.Fatalf("FinishRun = %s %s, want POST %s", req.method, req.path, pRunUpdate)
	}
	var payload mfUpdateRun
	mfDecode(t, req.body, &payload, "runs/update body")
	if payload.RunID != "run-abc" || payload.Status != "FINISHED" || payload.EndTimeMs != 1700000009999 {
		t.Errorf("payload = %+v, want {run-abc FINISHED 1700000009999}", payload)
	}

	if err := c.FinishRun(context.Background(), "run-abc", "FINISHED", 0); err != nil {
		t.Fatalf("FinishRun auto end time: %v", err)
	}
	mfDecode(t, rec.last(t).body, &payload, "runs/update auto body")
	if payload.EndTimeMs <= 0 {
		t.Errorf("end_time = %d, want > 0 when endTimeMs is 0", payload.EndTimeMs)
	}

	mfIs(t, mfClient(t, mf500(t).URL, "", "").FinishRun(context.Background(), "run-abc", "FINISHED", 1), ErrAPIError, "FinishRun 500")

	var nilCtx context.Context
	mfRejects(t, mfClient(t, mfUnreachable(t).URL, "", ""), ErrInvalidInput,
		func(c *MLflowClient) error { return c.FinishRun(nilCtx, "run-abc", "FINISHED", 1) },
		func(c *MLflowClient) error { return c.FinishRun(context.Background(), "", "FINISHED", 1) },
		func(c *MLflowClient) error { return c.FinishRun(context.Background(), "run-abc", "", 1) },
		func(c *MLflowClient) error { return c.FinishRun(context.Background(), "run-abc", "BOGUS", 1) },
		func(c *MLflowClient) error { return c.FinishRun(context.Background(), "run-abc", "FINISHED", -1) },
	)
}

// --- 6. UploadProxiedArtifact --------------------------------------------------

func TestUploadProxiedArtifact(t *testing.T) {
	payload := []byte{0x00, 0x01, 0x02, 0xff, 'j', '{'}
	srv, rec := mfServer(t, func(w http.ResponseWriter, r *http.Request, rec *mfRecorder) {
		rec.capture(r)
		mfJSON(w, http.StatusOK, `{}`)
	})
	c := mfClient(t, srv.URL, "mlflow-user", "s3cr3t")

	if err := c.UploadProxiedArtifact(context.Background(), uriRoot, "eval/report.json", payload); err != nil {
		t.Fatalf("UploadProxiedArtifact: %v", err)
	}
	req := rec.last(t)
	if req.method != http.MethodPut || req.path != pArtifacts+"/1/run-abc/artifacts/eval/report.json" {
		t.Fatalf("upload = %s %s, want PUT %s/1/run-abc/artifacts/eval/report.json", req.method, req.path, pArtifacts)
	}
	if req.ctype != "application/octet-stream" {
		t.Errorf("Content-Type = %q, want application/octet-stream", req.ctype)
	}
	if !reflect.DeepEqual(req.body, payload) {
		t.Errorf("body = %v, want %v", req.body, payload)
	}
	if !req.basic || req.user != "mlflow-user" || req.pass != "s3cr3t" {
		t.Errorf("BasicAuth = (%q, %q, %v), want (mlflow-user, s3cr3t, true)", req.user, req.pass, req.basic)
	}

	if err := c.UploadProxiedArtifact(context.Background(), "mlflow-artifacts:///7/run-xyz/artifacts/", "/nested/empty.bin", []byte{}); err != nil {
		t.Fatalf("UploadProxiedArtifact empty payload: %v", err)
	}
	req = rec.last(t)
	if req.path != pArtifacts+"/7/run-xyz/artifacts/nested/empty.bin" {
		t.Errorf("path = %q, want normalised nested path", req.path)
	}
	if len(req.body) != 0 {
		t.Errorf("body = %q, want 0 bytes", string(req.body))
	}

	mfIs(t, mfClient(t, mf500(t).URL, "", "").UploadProxiedArtifact(context.Background(), uriRoot, "a.txt", payload), ErrAPIError, "Upload 500")

	var nilCtx context.Context
	mfRejects(t, mfClient(t, mfUnreachable(t).URL, "", ""), ErrInvalidInput,
		func(c *MLflowClient) error { return c.UploadProxiedArtifact(nilCtx, uriRoot, "a.txt", payload) },
		func(c *MLflowClient) error {
			return c.UploadProxiedArtifact(context.Background(), "s3://bucket/key", "a.txt", payload)
		},
		func(c *MLflowClient) error {
			return c.UploadProxiedArtifact(context.Background(), uriRoot, "", payload)
		},
		func(c *MLflowClient) error {
			return c.UploadProxiedArtifact(context.Background(), uriRoot, "../secret.txt", payload)
		},
		func(c *MLflowClient) error {
			return c.UploadProxiedArtifact(context.Background(), uriRoot, "a/../b", payload)
		},
	)
}

// --- 7. concurrency and cancellation ------------------------------------------

func TestMLflowClientConcurrencyAndCancellation(t *testing.T) {
	srv, _ := mfServer(t, mfMux)
	c := mfClient(t, srv.URL, "mlflow-user", "s3cr3t")

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ctx := context.Background()
			if _, err := c.EnsureExperiment(ctx, "alpha"); err != nil {
				t.Errorf("goroutine %d EnsureExperiment: %v", i, err)
			}
			if _, err := c.CreateRun(ctx, "7", "run", "parent-1", map[string]string{"k": "v"}); err != nil {
				t.Errorf("goroutine %d CreateRun: %v", i, err)
			}
			if err := c.LogBatch(ctx, "run-abc", map[string]string{"p": "1"},
				[]MLflowMetric{{Key: "loss", Value: 0.5, TimestampMs: 1, Step: 1}}, map[string]string{"t": "1"}); err != nil {
				t.Errorf("goroutine %d LogBatch: %v", i, err)
			}
			if err := c.FinishRun(ctx, "run-abc", "FINISHED", 2); err != nil {
				t.Errorf("goroutine %d FinishRun: %v", i, err)
			}
			if err := c.UploadProxiedArtifact(ctx, uriRoot, "eval/report.json", []byte("x")); err != nil {
				t.Errorf("goroutine %d UploadProxiedArtifact: %v", i, err)
			}
		}(i)
	}
	wg.Wait()

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	defer cancel()
	srvDead, _ := mfServer(t, mfSilent)
	_, err := mfClient(t, srvDead.URL, "", "").EnsureExperiment(canceled, "alpha")
	mfIs(t, err, context.Canceled, "EnsureExperiment canceled ctx")
}
