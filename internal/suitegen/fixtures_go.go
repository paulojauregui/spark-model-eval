package suitegen

import "errors"

// ErrNotImplemented is returned by every Tier-1 synthesis stub so that the
// accompanying stub tests fail deterministically until real logic is added.
var ErrNotImplemented = errors.New("not implemented")

// goFixtures returns the Go fixture catalog keyed by path relative to the
// generated module root.
// Pre-conditions: none; the returned map is freshly allocated per call.
// Post-conditions: the map holds go.mod, the 12 Tier-1 stub and stub-test
// files, plus everything appended by the Tier-2 and Tier-3 hooks.
func goFixtures() map[string]string {
	m := map[string]string{
		"go.mod": `module example.com/benchseed

go 1.27.0
`,
		"internal/t01/cipher.go": `package t01

import "errors"

// ErrNotImplemented reports unimplemented synthesis stub behavior.
var ErrNotImplemented = errors.New("not implemented")

// TokenCipher seals and opens short plaintexts under a shared key.
// Pre-conditions: the key is non-empty and kept stable for a cipher's life.
// Post-conditions: sealed outputs are only openable by the same key.
type TokenCipher struct {
	key []byte
}

// NewTokenCipher builds a TokenCipher bound to key.
// Pre-conditions: key must be a non-empty symmetric key.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func NewTokenCipher(key []byte) (*TokenCipher, error) {
	return nil, ErrNotImplemented
}

// Seal encrypts plaintext and authenticates aad into a nonce-prefixed blob.
// Pre-conditions: plaintext and aad may be empty but must not be mutated.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func (c *TokenCipher) Seal(plaintext, aad []byte) ([]byte, error) {
	return nil, ErrNotImplemented
}

// Open decrypts ciphertext and verifies aad against the embedded tag.
// Pre-conditions: ciphertext must originate from Seal with the same key.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func (c *TokenCipher) Open(ciphertext, aad []byte) ([]byte, error) {
	return nil, ErrNotImplemented
}
`,
		"internal/t01/cipher_test.go": `package t01

import "testing"

func TestTokenCipherSealOpen(t *testing.T) {
	c, err := NewTokenCipher([]byte("bench-key-000001"))
	if err != nil {
		t.Fatalf("NewTokenCipher: %v", err)
	}
	out, err := c.Seal([]byte("payload"), []byte("aad"))
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	if len(out) == 0 {
		t.Fatalf("Seal: empty ciphertext")
	}
}
`,
		"internal/t02/ranker.go": `package t02

import "errors"

// ErrNotImplemented reports unimplemented synthesis stub behavior.
var ErrNotImplemented = errors.New("not implemented")

// Tenant is a schedulable tenant with a scheduling weight.
// Pre-conditions: ID is non-empty and Weight is a positive integer.
// Post-conditions: values are treated as immutable inputs to a Ranker.
type Tenant struct {
	ID     string
	Weight int
}

// Ranker yields tenant IDs in weighted round-robin order.
// Pre-conditions: tenants are supplied once at construction time.
// Post-conditions: successive Next calls rotate fairly across tenants.
type Ranker struct {
	tenants []Tenant
}

// NewRanker validates tenants and returns a ready Ranker.
// Pre-conditions: tenants must be non-empty with unique non-empty IDs.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func NewRanker(tenants []Tenant) (*Ranker, error) {
	return nil, ErrNotImplemented
}

// Next returns the ID of the next tenant selected by the scheduler.
// Pre-conditions: the Ranker must be constructed via NewRanker.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func (r *Ranker) Next() (string, error) {
	return "", ErrNotImplemented
}
`,
		"internal/t02/ranker_test.go": `package t02

import "testing"

func TestRankerNext(t *testing.T) {
	r, err := NewRanker([]Tenant{{ID: "a", Weight: 3}, {ID: "b", Weight: 1}})
	if err != nil {
		t.Fatalf("NewRanker: %v", err)
	}
	id, err := r.Next()
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	if id == "" {
		t.Fatalf("Next: empty tenant id")
	}
}
`,
		"internal/t03/traceparent.go": `package t03

import "errors"

// ErrNotImplemented reports unimplemented synthesis stub behavior.
var ErrNotImplemented = errors.New("not implemented")

// Traceparent is a parsed W3C traceparent header value.
// Pre-conditions: fields hold lowercase hex ids and a version byte.
// Post-conditions: Format reproduces the canonical header spelling.
type Traceparent struct {
	Version    byte
	TraceID    string
	SpanID     string
	TraceFlags byte
}

// Parse decodes a traceparent header into its fields.
// Pre-conditions: header must be a non-empty traceparent value.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func Parse(header string) (Traceparent, error) {
	return Traceparent{}, ErrNotImplemented
}

// Format renders the canonical lowercase traceparent header value.
// Pre-conditions: tp must originate from Parse or explicit valid literals.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func (tp Traceparent) Format() string {
	return ""
}
`,
		"internal/t03/traceparent_test.go": `package t03

import "testing"

func TestParseAndFormat(t *testing.T) {
	tp, err := Parse("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if got, want := tp.Format(), "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"; got != want {
		t.Fatalf("Format: got %q want %q", got, want)
	}
}
`,
		"internal/t04/aligner.go": `package t04

import "errors"

// ErrNotImplemented reports unimplemented synthesis stub behavior.
var ErrNotImplemented = errors.New("not implemented")

// Dimensions is an aligned width and height pair in pixels.
// Pre-conditions: both values are positive and aligned to 32 bytes.
// Post-conditions: stride computations may rely on the alignment invariant.
type Dimensions struct {
	Width  int
	Height int
}

// Align32 rounds width and height up to the next multiple of 32.
// Pre-conditions: width and height must both be positive.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func Align32(width, height int) (Dimensions, error) {
	return Dimensions{}, ErrNotImplemented
}
`,
		"internal/t04/aligner_test.go": `package t04

import "testing"

func TestAlign32(t *testing.T) {
	got, err := Align32(33, 65)
	if err != nil {
		t.Fatalf("Align32: %v", err)
	}
	if got.Width != 64 || got.Height != 96 {
		t.Fatalf("Align32: got %+v want {64 96}", got)
	}
	if _, err := Align32(0, 8); err == nil {
		t.Fatalf("Align32: expected error for zero width")
	}
}
`,
		"internal/t05/promdelta.go": `package t05

import "errors"

// ErrNotImplemented reports unimplemented synthesis stub behavior.
var ErrNotImplemented = errors.New("not implemented")

// ParseMetrics reads Prometheus exposition text into name to value pairs.
// Pre-conditions: text is UTF-8 exposition format, comments optional.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func ParseMetrics(text string) (map[string]float64, error) {
	return nil, ErrNotImplemented
}

// CounterDelta subtracts before from after for every shared counter name.
// Pre-conditions: both maps come from ParseMetrics and are not mutated.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func CounterDelta(before, after map[string]float64) (map[string]float64, error) {
	return nil, ErrNotImplemented
}
`,
		"internal/t05/promdelta_test.go": `package t05

import "testing"

func TestParseMetricsAndCounterDelta(t *testing.T) {
	before, err := ParseMetrics("requests_total 10\n")
	if err != nil {
		t.Fatalf("ParseMetrics: %v", err)
	}
	after, err := ParseMetrics("requests_total 14\n")
	if err != nil {
		t.Fatalf("ParseMetrics: %v", err)
	}
	delta, err := CounterDelta(before, after)
	if err != nil {
		t.Fatalf("CounterDelta: %v", err)
	}
	if delta["requests_total"] != 4 {
		t.Fatalf("CounterDelta: got %v want 4", delta["requests_total"])
	}
}
`,
		"internal/t06/pool.go": `package t06

import (
	"context"
	"errors"
)

// ErrNotImplemented reports unimplemented synthesis stub behavior.
var ErrNotImplemented = errors.New("not implemented")

// RunPool runs tasks with at most limit of them executing concurrently.
// Pre-conditions: limit must be positive and tasks must not block forever.
// Post-conditions: returns ErrNotImplemented until the stub is implemented.
func RunPool(ctx context.Context, limit int, tasks []func(context.Context) error) error {
	return ErrNotImplemented
}
`,
		"internal/t06/pool_test.go": `package t06

import (
	"context"
	"testing"
)

func TestRunPool(t *testing.T) {
	tasks := []func(context.Context) error{
		func(context.Context) error { return nil },
		func(context.Context) error { return nil },
	}
	if err := RunPool(context.Background(), 2, tasks); err != nil {
		t.Fatalf("RunPool: %v", err)
	}
}
`,
	}

	addGoTier2M13(m)
	addGoTier2M14(m)
	addGoTier2M15(m)
	addGoTier2M16(m)
	addGoTier3B21B25(m)

	return m
}

// addGoTier2M13 appends the Tier-2 M13 fixtures to m.
// Pre-conditions: m is the non-nil map built by goFixtures.
// Post-conditions: no keys are removed; existing keys keep their content.
func addGoTier2M13(m map[string]string) {
	m["internal/m13/store.go"] = `package m13

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"
)

// ---------------------------------------------------------------------------
// Section A - domain types (extraction source for a future types.go).
// ---------------------------------------------------------------------------

// ErrInvalidRun reports a RunRecord rejected by ValidateRun.
// Pre-conditions: callers compare with errors.Is instead of string matching.
// Post-conditions: the sentinel stays immutable and carries no state.
var ErrInvalidRun = errors.New("m13: invalid run")

// ErrRunNotFound reports a lookup for an unknown run identifier.
// Pre-conditions: callers compare with errors.Is instead of string matching.
// Post-conditions: the sentinel stays immutable and carries no state.
var ErrRunNotFound = errors.New("m13: run not found")

// ErrDuplicateRun reports a create for an identifier that already exists.
// Pre-conditions: callers compare with errors.Is instead of string matching.
// Post-conditions: the sentinel stays immutable and carries no state.
var ErrDuplicateRun = errors.New("m13: duplicate run")

// ErrInvalidTransition reports a lifecycle move that is not allowed.
// Pre-conditions: callers compare with errors.Is instead of string matching.
// Post-conditions: the sentinel stays immutable and carries no state.
var ErrInvalidTransition = errors.New("m13: invalid transition")

// ErrQuotaExceeded reports a tenant budget that would be overspent.
// Pre-conditions: callers compare with errors.Is instead of string matching.
// Post-conditions: the sentinel stays immutable and carries no state.
var ErrQuotaExceeded = errors.New("m13: quota exceeded")

// ErrInvalidTenant reports a missing or unsafe tenant identifier.
// Pre-conditions: callers compare with errors.Is instead of string matching.
// Post-conditions: the sentinel stays immutable and carries no state.
var ErrInvalidTenant = errors.New("m13: invalid tenant")

// maxRunIDLen bounds the accepted run identifier length.
// Pre-conditions: identifiers longer than this are rejected as invalid.
// Post-conditions: the value is a compile-time constant and never mutates.
const maxRunIDLen = 64

// RunStatus enumerates the lifecycle states accepted by the store.
// Pre-conditions: only the constants declared below are considered valid.
// Post-conditions: the zero value is not a valid status.
type RunStatus string

// The accepted run states, spelled for stable wire output.
// Pre-conditions: compare values only after Valid reported true.
// Post-conditions: the set is closed; unknown strings are invalid.
const (
	StatusQueued    RunStatus = "queued"
	StatusRunning   RunStatus = "running"
	StatusSucceeded RunStatus = "succeeded"
	StatusFailed    RunStatus = "failed"
	StatusCanceled  RunStatus = "canceled"
)

// Valid reports whether s is one of the accepted run states.
// Pre-conditions: none; any RunStatus value, including the zero value, is safe.
// Post-conditions: returns true only for the five declared constants.
func (s RunStatus) Valid() bool {
	switch s {
	case StatusQueued, StatusRunning, StatusSucceeded, StatusFailed, StatusCanceled:
		return true
	default:
		return false
	}
}

// CanTransitionTo reports whether a move from s to next is allowed.
// Pre-conditions: both s and next must satisfy Valid.
// Post-conditions: terminal states never transition, queued may run or be
// canceled, and running may finish in any of the three terminal states.
func (s RunStatus) CanTransitionTo(next RunStatus) bool {
	if !s.Valid() || !next.Valid() {
		return false
	}
	switch s {
	case StatusQueued:
		return next == StatusRunning || next == StatusCanceled
	case StatusRunning:
		return next == StatusSucceeded || next == StatusFailed || next == StatusCanceled
	default:
		return false
	}
}

// RunRecord is the persisted view of a single workflow execution.
// Pre-conditions: pass through ValidateRun before handing one to the store.
// Post-conditions: values copied out of the store are snapshots and safe to read.
type RunRecord struct {
	ID           string
	TenantID     string
	WorkflowName string
	Status       RunStatus
	TokensUsed   int64
	DurationMs   int64
	CreatedAt    time.Time
	UpdatedAt    time.Time
	ErrorMsg     string
}

// RunFilter narrows the result of Store.ListRuns.
// Pre-conditions: leave TenantID and Status empty to mean "any".
// Post-conditions: Limit <= 0 means "no upper bound", Offset < 0 is ignored.
type RunFilter struct {
	TenantID string
	Status   RunStatus
	Limit    int
	Offset   int
}

// TenantQuota is the per-tenant budget envelope enforced by the store.
// Pre-conditions: pass through ValidateQuota before handing one to the store.
// Post-conditions: a zero limit means the matching dimension is unlimited.
type TenantQuota struct {
	TenantID      string
	DailyRunLimit int
	DailyTokenLimit int64
	MaxConcurrent int
}

// QuotaSummary is the budget snapshot returned by Store.QuotaSummary.
// Pre-conditions: only produced by the store for a tenant that exists.
// Post-conditions: the remaining fields are clamped at zero, never negative.
type QuotaSummary struct {
	TenantID        string
	ActiveRuns      int
	RunsToday       int
	TokensToday     int64
	RemainingRuns   int
	RemainingTokens int64
}

// ValidateRun checks the structural invariants of a run record.
// Pre-conditions: r must carry a non-empty, short ID, tenant and workflow name.
// Post-conditions: returns nil for well-formed records, otherwise ErrInvalidRun
// wrapped with the reason; no fields of r are modified.
func ValidateRun(r RunRecord) error {
	if strings.TrimSpace(r.ID) == "" {
		return fmt.Errorf("%w: empty id", ErrInvalidRun)
	}
	if len(r.ID) > maxRunIDLen {
		return fmt.Errorf("%w: id too long", ErrInvalidRun)
	}
	if strings.TrimSpace(r.TenantID) == "" {
		return fmt.Errorf("%w: empty tenant", ErrInvalidRun)
	}
	if strings.TrimSpace(r.WorkflowName) == "" {
		return fmt.Errorf("%w: empty workflow", ErrInvalidRun)
	}
	if !r.Status.Valid() {
		return fmt.Errorf("%w: status %q", ErrInvalidRun, string(r.Status))
	}
	if r.TokensUsed < 0 || r.DurationMs < 0 {
		return fmt.Errorf("%w: negative counters", ErrInvalidRun)
	}
	if r.CreatedAt.IsZero() || r.UpdatedAt.IsZero() {
		return fmt.Errorf("%w: unset timestamps", ErrInvalidRun)
	}
	if r.UpdatedAt.Before(r.CreatedAt) {
		return fmt.Errorf("%w: updated before created", ErrInvalidRun)
	}
	if r.Status == StatusFailed && strings.TrimSpace(r.ErrorMsg) == "" {
		return fmt.Errorf("%w: failed run requires an error message", ErrInvalidRun)
	}
	return nil
}

// ValidateQuota checks the structural invariants of a tenant budget.
// Pre-conditions: q must carry a usable tenant identifier.
// Post-conditions: returns nil for well-formed budgets, otherwise
// ErrInvalidTenant or ErrInvalidRun wrapped with the reason.
func ValidateQuota(q TenantQuota) error {
	if strings.TrimSpace(q.TenantID) == "" {
		return fmt.Errorf("%w: empty tenant", ErrInvalidTenant)
	}
	if strings.ContainsAny(q.TenantID, " \t\n") {
		return fmt.Errorf("%w: tenant %q", ErrInvalidTenant, q.TenantID)
	}
	if q.DailyRunLimit < 0 || q.DailyTokenLimit < 0 || q.MaxConcurrent < 0 {
		return fmt.Errorf("%w: negative limits for tenant %q", ErrInvalidRun, q.TenantID)
	}
	return nil
}

// ---------------------------------------------------------------------------
// Section B - run storage (store.go plus a future runs.go).
// ---------------------------------------------------------------------------

// Store is an in-memory, thread-safe run database.
// Pre-conditions: build it with NewStore; do not copy a Store after first use.
// Post-conditions: every method is safe for concurrent use and never panics on
// an empty record; the zero value has no quotas and no runs.
type Store struct {
	mu     sync.RWMutex
	runs   map[string]RunRecord
	quotas map[string]TenantQuota
	now    func() time.Time
}

// NewStore returns an empty store whose clock is supplied by now.
// Pre-conditions: now must be non-nil and return a monotonic-safe clock.
// Post-conditions: the returned store holds no runs and no quotas.
func NewStore(now func() time.Time) *Store {
	if now == nil {
		now = time.Now
	}
	return &Store{
		runs:   make(map[string]RunRecord),
		quotas: make(map[string]TenantQuota),
		now:    now,
	}
}

// CreateRun inserts a fresh run record under an unused identifier.
// Pre-conditions: r must satisfy ValidateRun and r.ID must not exist yet.
// Post-conditions: the stored copy gets Status and timestamps owned by the
// store; duplicates report ErrDuplicateRun and leave the store untouched.
func (s *Store) CreateRun(r RunRecord) (RunRecord, error) {
	if err := ValidateRun(r); err != nil {
		return RunRecord{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.runs[r.ID]; exists {
		return RunRecord{}, fmt.Errorf("%w: %s", ErrDuplicateRun, r.ID)
	}
	stamp := s.now()
	r.CreatedAt = stamp
	r.UpdatedAt = stamp
	r.Status = StatusQueued
	s.runs[r.ID] = r
	return r, nil
}

// GetRun returns the snapshot of the run stored under id.
// Pre-conditions: id must be non-empty.
// Post-conditions: returns ErrRunNotFound for unknown identifiers; the copy is
// detached from later store mutations.
func (s *Store) GetRun(id string) (RunRecord, error) {
	if strings.TrimSpace(id) == "" {
		return RunRecord{}, fmt.Errorf("%w: empty id", ErrRunNotFound)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	rec, ok := s.runs[id]
	if !ok {
		return RunRecord{}, fmt.Errorf("%w: %s", ErrRunNotFound, id)
	}
	return rec, nil
}

// TransitionRun moves a run to next and optionally records token and timing
// counters on the way out of the running state.
// Pre-conditions: id must exist, next must be valid, and the move must be
// allowed by CanTransitionTo; counters must not be negative.
// Post-conditions: the stored record gains the new status, a refreshed
// UpdatedAt and the supplied counters; errMsg is stored only for failures.
func (s *Store) TransitionRun(id string, next RunStatus, tokensUsed, durationMs int64, errMsg string) (RunRecord, error) {
	if !next.Valid() {
		return RunRecord{}, fmt.Errorf("%w: status %q", ErrInvalidTransition, string(next))
	}
	if tokensUsed < 0 || durationMs < 0 {
		return RunRecord{}, fmt.Errorf("%w: negative counters", ErrInvalidRun)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.runs[id]
	if !ok {
		return RunRecord{}, fmt.Errorf("%w: %s", ErrRunNotFound, id)
	}
	if !rec.Status.CanTransitionTo(next) {
		return RunRecord{}, fmt.Errorf("%w: %s to %s for run %s", ErrInvalidTransition, string(rec.Status), string(next), id)
	}
	rec.Status = next
	rec.UpdatedAt = s.now()
	if next == StatusRunning || next == StatusSucceeded || next == StatusFailed {
		rec.TokensUsed = tokensUsed
		rec.DurationMs = durationMs
	}
	if next == StatusFailed {
		rec.ErrorMsg = errMsg
	} else {
		rec.ErrorMsg = ""
	}
	s.runs[id] = rec
	return rec, nil
}

// ListRuns returns the runs matching f, ordered by CreatedAt then ID.
// Pre-conditions: f.Status, when non-empty, must satisfy Valid.
// Post-conditions: the ordering is deterministic for identical data, Offset is
// applied before Limit, and a non-positive Limit returns the whole tail.
func (s *Store) ListRuns(f RunFilter) []RunRecord {
	s.mu.RLock()
	matched := make([]RunRecord, 0, len(s.runs))
	for _, rec := range s.runs {
		if f.TenantID != "" && rec.TenantID != f.TenantID {
			continue
		}
		if f.Status != "" && rec.Status != f.Status {
			continue
		}
		matched = append(matched, rec)
	}
	s.mu.RUnlock()

	sort.Slice(matched, func(i, j int) bool {
		if !matched[i].CreatedAt.Equal(matched[j].CreatedAt) {
			return matched[i].CreatedAt.Before(matched[j].CreatedAt)
		}
		return matched[i].ID < matched[j].ID
	})

	if f.Offset > 0 {
		if f.Offset >= len(matched) {
			return []RunRecord{}
		}
		matched = matched[f.Offset:]
	}
	if f.Limit > 0 && len(matched) > f.Limit {
		matched = matched[:f.Limit]
	}
	return matched
}

// DeleteRun removes the run stored under id.
// Pre-conditions: id must reference an existing run.
// Post-conditions: a subsequent GetRun reports ErrRunNotFound; unknown
// identifiers report ErrRunNotFound and leave the store untouched.
func (s *Store) DeleteRun(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.runs[id]; !ok {
		return fmt.Errorf("%w: %s", ErrRunNotFound, id)
	}
	delete(s.runs, id)
	return nil
}

// ---------------------------------------------------------------------------
// Section C - tenant budgets (extraction source for a future quota.go).
// ---------------------------------------------------------------------------

// SetQuota installs or replaces the budget envelope for a tenant.
// Pre-conditions: q must satisfy ValidateQuota.
// Post-conditions: GetQuota reports the new budget; budgets are stored by
// value so later mutations by the caller are ignored.
func (s *Store) SetQuota(q TenantQuota) error {
	if err := ValidateQuota(q); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.quotas[q.TenantID] = q
	return nil
}

// GetQuota returns the budget installed for tenantID.
// Pre-conditions: tenantID must be non-empty.
// Post-conditions: the boolean is false when no budget was installed, in which
// case the returned TenantQuota is the zero value.
func (s *Store) GetQuota(tenantID string) (TenantQuota, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	q, ok := s.quotas[tenantID]
	return q, ok
}

// CheckQuota verifies that starting one more run plus extraTokens stays inside
// the budget of tenantID.
// Pre-conditions: tenantID must have a budget installed and extraTokens must
// not be negative.
// Post-conditions: returns nil when the spend fits, ErrInvalidTenant for an
// unknown tenant, ErrInvalidRun for a negative spend, otherwise
// ErrQuotaExceeded naming the exhausted dimension.
func (s *Store) CheckQuota(tenantID string, extraTokens int64) error {
	if extraTokens < 0 {
		return fmt.Errorf("%w: negative extra tokens", ErrInvalidRun)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	q, ok := s.quotas[tenantID]
	if !ok {
		return fmt.Errorf("%w: %s", ErrInvalidTenant, tenantID)
	}
	runs, tokens, active := s.usageLocked(tenantID)
	if q.MaxConcurrent > 0 && active+1 > q.MaxConcurrent {
		return fmt.Errorf("%w: concurrent runs for tenant %q", ErrQuotaExceeded, tenantID)
	}
	if q.DailyRunLimit > 0 && runs+1 > q.DailyRunLimit {
		return fmt.Errorf("%w: daily runs for tenant %q", ErrQuotaExceeded, tenantID)
	}
	if q.DailyTokenLimit > 0 && tokens+extraTokens > q.DailyTokenLimit {
		return fmt.Errorf("%w: daily tokens for tenant %q", ErrQuotaExceeded, tenantID)
	}
	return nil
}

// QuotaSummary reports the current budget usage snapshot for tenantID.
// Pre-conditions: tenantID must have a budget installed.
// Post-conditions: returns ErrInvalidTenant for unknown tenants, otherwise a
// snapshot whose remaining counters are clamped at zero and whose usage counts
// only the current day of the store clock.
func (s *Store) QuotaSummary(tenantID string) (QuotaSummary, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	q, ok := s.quotas[tenantID]
	if !ok {
		return QuotaSummary{}, fmt.Errorf("%w: %s", ErrInvalidTenant, tenantID)
	}
	runs, tokens, active := s.usageLocked(tenantID)
	sum := QuotaSummary{
		TenantID:    tenantID,
		ActiveRuns:  active,
		RunsToday:   runs,
		TokensToday: tokens,
	}
	if q.DailyRunLimit == 0 {
		sum.RemainingRuns = 0
	} else if q.DailyRunLimit-runs > 0 {
		sum.RemainingRuns = q.DailyRunLimit - runs
	}
	if q.DailyTokenLimit == 0 {
		sum.RemainingTokens = 0
	} else if q.DailyTokenLimit-tokens > 0 {
		sum.RemainingTokens = q.DailyTokenLimit - tokens
	}
	return sum, nil
}

// usageLocked tallies today's runs, spent tokens and active runs for a tenant.
// Pre-conditions: the caller must hold s.mu in read or write mode.
// Post-conditions: "today" means the last 24 hours of the store clock, and a
// tenant with no runs yields three zero counters.
func (s *Store) usageLocked(tenantID string) (runs int, tokens int64, active int) {
	cutoff := s.now().Add(-24 * time.Hour)
	for _, rec := range s.runs {
		if rec.TenantID != tenantID {
			continue
		}
		if rec.CreatedAt.Before(cutoff) {
			continue
		}
		runs++
		tokens += rec.TokensUsed
		if rec.Status == StatusQueued || rec.Status == StatusRunning {
			active++
		}
	}
	return runs, tokens, active
}
`
	m["internal/m13/store_test.go"] = `package m13

import (
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"
)

var base = time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)

func newTestStore(t *testing.T) *Store {
	t.Helper()
	s := NewStore(func() time.Time { return base })
	if s == nil {
		t.Fatal("NewStore returned nil")
	}
	return s
}

func seed(t *testing.T, s *Store, id, tenant string) RunRecord {
	t.Helper()
	rec, err := s.CreateRun(RunRecord{
		ID:           id,
		TenantID:     tenant,
		WorkflowName: "ingest",
		Status:       StatusQueued,
		CreatedAt:    base,
		UpdatedAt:    base,
	})
	if err != nil {
		t.Fatalf("CreateRun(%s): %v", id, err)
	}
	return rec
}

func TestRunLifecycle(t *testing.T) {
	s := newTestStore(t)
	seed(t, s, "r1", "acme")

	got, err := s.TransitionRun("r1", StatusRunning, 0, 0, "")
	if err != nil || got.Status != StatusRunning {
		t.Fatalf("queued to running: %v %+v", err, got)
	}
	if _, err := s.TransitionRun("r1", StatusQueued, 0, 0, ""); !errors.Is(err, ErrInvalidTransition) {
		t.Fatalf("expected ErrInvalidTransition, got %v", err)
	}
	got, err = s.TransitionRun("r1", StatusFailed, 4200, 900, "boom")
	if err != nil || got.ErrorMsg != "boom" || got.TokensUsed != 4200 || got.DurationMs != 900 {
		t.Fatalf("running to failed: %v %+v", err, got)
	}
	if _, err := s.TransitionRun("r1", StatusRunning, 0, 0, ""); !errors.Is(err, ErrInvalidTransition) {
		t.Fatalf("expected terminal state, got %v", err)
	}
	if err := s.DeleteRun("r1"); err != nil {
		t.Fatalf("DeleteRun: %v", err)
	}
	if _, err := s.GetRun("r1"); !errors.Is(err, ErrRunNotFound) {
		t.Fatalf("expected ErrRunNotFound, got %v", err)
	}
}

func TestCreateRunValidation(t *testing.T) {
	s := newTestStore(t)
	seed(t, s, "dup", "acme")
	if _, err := s.CreateRun(RunRecord{ID: "dup", TenantID: "acme", WorkflowName: "ingest", Status: StatusQueued, CreatedAt: base, UpdatedAt: base}); !errors.Is(err, ErrDuplicateRun) {
		t.Fatalf("expected ErrDuplicateRun, got %v", err)
	}
	if _, err := s.CreateRun(RunRecord{ID: "bad", TenantID: "acme", Status: RunStatus("nope"), CreatedAt: base, UpdatedAt: base}); !errors.Is(err, ErrInvalidRun) {
		t.Fatalf("expected ErrInvalidRun, got %v", err)
	}
}

func TestListRunsFilterAndPagination(t *testing.T) {
	s := newTestStore(t)
	for i := 0; i < 5; i++ {
		seed(t, s, fmt.Sprintf("a%d", i), "acme")
	}
	seed(t, s, "b0", "globex")

	if got := s.ListRuns(RunFilter{TenantID: "acme"}); len(got) != 5 {
		t.Fatalf("tenant filter: %d", len(got))
	}
	page := s.ListRuns(RunFilter{TenantID: "acme", Offset: 1, Limit: 2})
	if len(page) != 2 || page[0].ID != "a1" || page[1].ID != "a2" {
		t.Fatalf("pagination: %+v", page)
	}
	if got := s.ListRuns(RunFilter{Status: StatusQueued, Limit: 1}); len(got) != 1 {
		t.Fatalf("status filter: %+v", got)
	}
	if got := s.ListRuns(RunFilter{Offset: 99}); len(got) != 0 {
		t.Fatalf("offset past end: %+v", got)
	}
}

func TestQuotaEnforcementAndSummary(t *testing.T) {
	s := newTestStore(t)
	if err := s.CheckQuota("nope", 1); !errors.Is(err, ErrInvalidTenant) {
		t.Fatalf("expected ErrInvalidTenant, got %v", err)
	}
	if err := s.SetQuota(TenantQuota{TenantID: "acme", DailyRunLimit: 2, DailyTokenLimit: 100, MaxConcurrent: 2}); err != nil {
		t.Fatalf("SetQuota: %v", err)
	}
	if err := s.SetQuota(TenantQuota{TenantID: " "}); !errors.Is(err, ErrInvalidTenant) {
		t.Fatalf("expected ErrInvalidTenant, got %v", err)
	}
	seed(t, s, "r1", "acme")
	seed(t, s, "r2", "acme")
	if _, err := s.TransitionRun("r1", StatusRunning, 60, 10, ""); err != nil {
		t.Fatalf("TransitionRun: %v", err)
	}
	if err := s.CheckQuota("acme", 10); !errors.Is(err, ErrQuotaExceeded) {
		t.Fatalf("expected daily run limit, got %v", err)
	}
	if err := s.CheckQuota("acme", 50); !errors.Is(err, ErrQuotaExceeded) {
		t.Fatalf("expected token limit, got %v", err)
	}
	sum, err := s.QuotaSummary("acme")
	if err != nil {
		t.Fatalf("QuotaSummary: %v", err)
	}
	if sum.RunsToday != 2 || sum.TokensToday != 60 || sum.ActiveRuns != 2 || sum.RemainingRuns != 0 || sum.RemainingTokens != 40 {
		t.Fatalf("unexpected summary %+v", sum)
	}
	if _, ok := s.GetQuota("acme"); !ok {
		t.Fatal("GetQuota lost the installed budget")
	}
}

func TestConcurrentAccess(t *testing.T) {
	s := newTestStore(t)
	if err := s.SetQuota(TenantQuota{TenantID: "acme"}); err != nil {
		t.Fatalf("SetQuota: %v", err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			id := fmt.Sprintf("run-%02d", i)
			if _, err := s.CreateRun(RunRecord{ID: id, TenantID: "acme", WorkflowName: "ingest", Status: StatusQueued, CreatedAt: base, UpdatedAt: base}); err != nil {
				t.Errorf("CreateRun(%s): %v", id, err)
				return
			}
			if _, err := s.TransitionRun(id, StatusRunning, int64(i), 5, ""); err != nil {
				t.Errorf("TransitionRun(%s): %v", id, err)
				return
			}
			if _, err := s.TransitionRun(id, StatusSucceeded, int64(i), 5, ""); err != nil {
				t.Errorf("finish(%s): %v", id, err)
				return
			}
			_ = s.ListRuns(RunFilter{TenantID: "acme", Limit: 4})
			if _, err := s.QuotaSummary("acme"); err != nil {
				t.Errorf("QuotaSummary: %v", err)
			}
		}(i)
	}
	wg.Wait()
	if got := s.ListRuns(RunFilter{TenantID: "acme", Status: StatusSucceeded}); len(got) != 32 {
		t.Fatalf("expected 32 succeeded runs, got %d", len(got))
	}
}
`
}

// addGoTier2M14 appends the Tier-2 M14 fixtures to m.
// Pre-conditions: m is the non-nil map built by goFixtures.
// Post-conditions: no keys are removed; existing keys keep their content.
func addGoTier2M14(m map[string]string) {
	m["internal/m14/activities.go"] = `// Package m14 models a CPU bound content workflow driven by a small set of
// activities. The file is organised in four sections so a Tier-2 refactor can
// lift state.go, content.go and publish.go out of it while the exported API
// of activities.go stays untouched.
package m14

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"time"
)

// ---------------------------------------------------------------------------
// Section A: workflow state, destined for internal/m14/state.go.
// ---------------------------------------------------------------------------

// StageName names one ordered processing stage of a workflow run.
//
// Pre-conditions: none, every StageName is a compile time constant string.
// Post-conditions: the value is a non empty identifier safe to use as a map
// key and as part of a checkpoint token.
type StageName string

// The canonical stages, declared in the order AdvanceStage enforces.
//
// Pre-conditions: none.
// Post-conditions: StageIngest precedes StageScript, which precedes
// StageRender, which precedes StagePublish.
const (
	StageIngest  StageName = "ingest"
	StageScript  StageName = "script"
	StageRender  StageName = "render"
	StagePublish StageName = "publish"
)

// stageOrder is the single source of truth for transition validation.
//
// Pre-conditions: none.
// Post-conditions: the slice lists every exported StageName exactly once and
// in progression order.
var stageOrder = []StageName{StageIngest, StageScript, StageRender, StagePublish}

// Sentinel errors reported by the m14 activities.
//
// Pre-conditions: none.
// Post-conditions: every error is wrapped with context so callers can still
// classify failures with errors.Is.
var (
	ErrInvalidState      = errors.New("m14: invalid workflow state")
	ErrInvalidTransition = errors.New("m14: invalid stage transition")
	ErrInvalidContent    = errors.New("m14: invalid content input")
	ErrInvalidManifest   = errors.New("m14: invalid publish manifest")
)

// WorkflowState records the progress of a single run through the stages.
//
// Pre-conditions: RunID is not blank, CurrentStage is one of the exported
// StageName values and Checkpoints is non nil.
// Post-conditions: CompletedStages holds the finished stages in execution
// order and Checkpoints stores one token per finished stage.
type WorkflowState struct {
	// RunID identifies the run and never carries surrounding blanks.
	RunID string
	// CurrentStage is the stage the workflow is about to execute.
	CurrentStage StageName
	// CompletedStages lists the stages already finished, oldest first.
	CompletedStages []StageName
	// Checkpoints maps a finished stage name to its checkpoint token.
	Checkpoints map[string]string
	// UpdatedAt is the UTC timestamp of the last accepted transition.
	UpdatedAt time.Time
}

// NewWorkflowState builds the initial state of a run parked at StageIngest.
//
// Pre-conditions: runID must contain at least one non blank rune and now must
// be a timestamp supplied by the caller.
// Post-conditions: on success RunID is trimmed, CurrentStage is StageIngest,
// CompletedStages is empty, Checkpoints is allocated and UpdatedAt is now in
// UTC. Returns ErrInvalidState when runID is blank.
func NewWorkflowState(runID string, now time.Time) (*WorkflowState, error) {
	trimmed := strings.TrimSpace(runID)
	if trimmed == "" {
		return nil, fmt.Errorf("%w: run id is blank", ErrInvalidState)
	}
	return &WorkflowState{
		RunID:           trimmed,
		CurrentStage:    StageIngest,
		CompletedStages: []StageName{},
		Checkpoints:     map[string]string{},
		UpdatedAt:       now.UTC(),
	}, nil
}

// stageIndex returns the position of stage in the canonical progression.
//
// Pre-conditions: none.
// Post-conditions: exported stages map to their zero based position and every
// unknown value maps to -1.
func stageIndex(stage StageName) int {
	for i, known := range stageOrder {
		if known == stage {
			return i
		}
	}
	return -1
}

// AdvanceStage moves a run from its current stage to its immediate successor.
//
// Pre-conditions: st must not be nil, st.CurrentStage must be a known stage,
// next must be the direct successor of st.CurrentStage and checkpoint must
// contain at least one non blank rune.
// Post-conditions: on success the previous stage is appended to
// CompletedStages, its trimmed checkpoint recorded, CurrentStage set to next
// and UpdatedAt set to now in UTC. Returns ErrInvalidState for a nil or half
// built state and ErrInvalidTransition for an out of order stage or a blank
// checkpoint, leaving st untouched in both cases.
func AdvanceStage(st *WorkflowState, next StageName, checkpoint string, now time.Time) error {
	if st == nil {
		return fmt.Errorf("%w: nil state", ErrInvalidState)
	}
	if st.Checkpoints == nil {
		return fmt.Errorf("%w: nil checkpoint map", ErrInvalidState)
	}
	current := stageIndex(st.CurrentStage)
	if current < 0 {
		return fmt.Errorf("%w: unknown stage %q", ErrInvalidState, st.CurrentStage)
	}
	target := stageIndex(next)
	if target < 0 {
		return fmt.Errorf("%w: unknown stage %q", ErrInvalidTransition, next)
	}
	if target != current+1 {
		return fmt.Errorf("%w: %q to %q is not a forward step", ErrInvalidTransition, st.CurrentStage, next)
	}
	token := strings.TrimSpace(checkpoint)
	if token == "" {
		return fmt.Errorf("%w: blank checkpoint", ErrInvalidTransition)
	}
	st.CompletedStages = append(st.CompletedStages, st.CurrentStage)
	st.Checkpoints[string(st.CurrentStage)] = token
	st.CurrentStage = next
	st.UpdatedAt = now.UTC()
	return nil
}

// HasCompleted reports whether stage already finished during the run.
//
// Pre-conditions: st should not be nil.
// Post-conditions: true is returned only when stage occurs in
// st.CompletedStages; a nil state always reports false.
func HasCompleted(st *WorkflowState, stage StageName) bool {
	if st == nil {
		return false
	}
	for _, done := range st.CompletedStages {
		if done == stage {
			return true
		}
	}
	return false
}

// SnapshotState returns a deep copy of st suitable for concurrent readers.
//
// Pre-conditions: st should not be nil.
// Post-conditions: the copy carries the same scalar values and its slice and
// map never share backing storage with st, so mutating one cannot be observed
// through the other. A nil state yields an empty state with an allocated map.
func SnapshotState(st *WorkflowState) WorkflowState {
	if st == nil {
		return WorkflowState{Checkpoints: map[string]string{}}
	}
	snapshot := WorkflowState{
		RunID:           st.RunID,
		CurrentStage:    st.CurrentStage,
		CompletedStages: make([]StageName, len(st.CompletedStages)),
		Checkpoints:     make(map[string]string, len(st.Checkpoints)),
		UpdatedAt:       st.UpdatedAt,
	}
	copy(snapshot.CompletedStages, st.CompletedStages)
	for name, token := range st.Checkpoints {
		snapshot.Checkpoints[name] = token
	}
	return snapshot
}

// ---------------------------------------------------------------------------
// Section B: content planning, destined for internal/m14/content.go.
// ---------------------------------------------------------------------------

// baseRenderSeconds and secondsPerChunk calibrate the duration estimate.
//
// Pre-conditions: none.
// Post-conditions: both are positive so every plan reports a duration above
// zero even for a single chunk.
const (
	baseRenderSeconds = 3
	secondsPerChunk   = 7
)

// DefaultChunkChars bounds a chunk when the caller leaves MaxChunkChars unset.
//
// Pre-conditions: none.
// Post-conditions: the value is large enough for a sentence and small enough
// to keep rendered fragments readable.
const DefaultChunkChars = 480

// ContentInput is the raw authoring payload handed to the planner.
//
// Pre-conditions: Title must contain at least one alphanumeric rune, Body
// must contain at least one word and MaxChunkChars must be positive, or zero
// to request the package default.
// Post-conditions: BuildContentPlan derives every planning field from these
// three values without calling any external service.
type ContentInput struct {
	// Title is the human readable headline the slug is derived from.
	Title string
	// Body is the full text that gets split into chunks.
	Body string
	// MaxChunkChars bounds the length of a single chunk.
	MaxChunkChars int
}

// ContentPlan is the deterministic planning result for one ContentInput.
//
// Pre-conditions: produced by BuildContentPlan only.
// Post-conditions: Slug is non empty, WordCount counts the whitespace
// separated tokens of the body, Chunks is non empty and EstimatedDurationSec
// is strictly positive.
type ContentPlan struct {
	// Slug is the URL friendly identifier derived from the title.
	Slug string
	// WordCount is the number of whitespace separated tokens in the body.
	WordCount int
	// Chunks holds the body split into renderable fragments.
	Chunks []string
	// EstimatedDurationSec predicts the render cost in whole seconds.
	EstimatedDurationSec int
}

// Slugify turns a headline into a lowercase URL friendly slug.
//
// Pre-conditions: title may contain any text, including punctuation and
// surrounding whitespace.
// Post-conditions: the result contains only lowercase ASCII letters, digits
// and single separating hyphens, never starts or ends with a hyphen, and is
// empty only when title holds no ASCII alphanumeric rune.
func Slugify(title string) string {
	var builder strings.Builder
	pendingSeparator := false
	for _, r := range strings.ToLower(strings.TrimSpace(title)) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			if pendingSeparator && builder.Len() > 0 {
				builder.WriteByte('-')
			}
			builder.WriteRune(r)
			pendingSeparator = false
			continue
		}
		pendingSeparator = true
	}
	return strings.Trim(builder.String(), "-")
}

// SplitIntoChunks packs body into consecutive chunks of at most maxChars.
//
// Pre-conditions: body must contain at least one word and maxChars must be
// strictly positive.
// Post-conditions: every chunk is non empty, no chunk exceeds maxChars bytes,
// the words of the trimmed body appear in order across the chunks and words
// longer than maxChars are hard split. Returns ErrInvalidContent when a
// pre-condition fails.
func SplitIntoChunks(body string, maxChars int) ([]string, error) {
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		return nil, fmt.Errorf("%w: body is blank", ErrInvalidContent)
	}
	if maxChars <= 0 {
		return nil, fmt.Errorf("%w: max chars must be positive", ErrInvalidContent)
	}
	words := strings.Fields(trimmed)
	chunks := make([]string, 0, len(words))
	var current strings.Builder
	for _, word := range words {
		for len(word) > maxChars {
			if current.Len() > 0 {
				chunks = append(chunks, current.String())
				current.Reset()
			}
			chunks = append(chunks, word[:maxChars])
			word = word[maxChars:]
		}
		if word == "" {
			continue
		}
		switch {
		case current.Len() == 0:
			current.WriteString(word)
		case current.Len()+1+len(word) <= maxChars:
			current.WriteByte(' ')
			current.WriteString(word)
		default:
			chunks = append(chunks, current.String())
			current.Reset()
			current.WriteString(word)
		}
	}
	if current.Len() > 0 {
		chunks = append(chunks, current.String())
	}
	return chunks, nil
}

// BuildContentPlan derives the deterministic plan consumed by the renderer.
//
// Pre-conditions: in.Title must yield a non empty slug, in.Body must contain
// at least one word and in.MaxChunkChars must be positive or zero to fall
// back on DefaultChunkChars.
// Post-conditions: on success the plan satisfies every ContentPlan guarantee
// and its chunks match SplitIntoChunks for the same input. Returns
// ErrInvalidContent when a pre-condition fails.
func BuildContentPlan(in ContentInput) (ContentPlan, error) {
	slug := Slugify(in.Title)
	if slug == "" {
		return ContentPlan{}, fmt.Errorf("%w: title %q yields no slug", ErrInvalidContent, in.Title)
	}
	maxChars := in.MaxChunkChars
	if maxChars <= 0 {
		maxChars = DefaultChunkChars
	}
	chunks, err := SplitIntoChunks(in.Body, maxChars)
	if err != nil {
		return ContentPlan{}, err
	}
	return ContentPlan{
		Slug:                 slug,
		WordCount:            len(strings.Fields(in.Body)),
		Chunks:               chunks,
		EstimatedDurationSec: baseRenderSeconds + secondsPerChunk*len(chunks),
	}, nil
}

// ---------------------------------------------------------------------------
// Section C: publish manifests, destined for internal/m14/publish.go.
// ---------------------------------------------------------------------------

// Media types assigned to artifacts that arrive without an explicit type.
//
// Pre-conditions: none.
// Post-conditions: both values are valid media type strings.
const (
	ContentTypeText   = "text/plain; charset=utf-8"
	ContentTypeBinary = "application/octet-stream"
)

// ArtifactItem is one rendered file waiting for publication.
//
// Pre-conditions: Name must contain at least one non blank rune and be unique
// inside a manifest; ContentType must be a non blank media type.
// Post-conditions: BuildPublishManifest derives the matching ArtifactDigest
// from these fields without mutating the item.
type ArtifactItem struct {
	// Name is the path like identifier of the artifact.
	Name string
	// ContentType is the media type advertised to consumers.
	ContentType string
	// Payload holds the raw bytes and may legitimately be empty.
	Payload []byte
}

// ArtifactDigest is the manifest entry describing one ArtifactItem.
//
// Pre-conditions: produced by BuildPublishManifest only.
// Post-conditions: SizeBytes equals the payload length at digest time and
// SHA256Hex is the lowercase hex encoding of its SHA-256 fingerprint.
type ArtifactDigest struct {
	// Name mirrors the trimmed name of the artifact described.
	Name string
	// ContentType mirrors the trimmed media type of the artifact described.
	ContentType string
	// SizeBytes is the payload length recorded when the digest was built.
	SizeBytes int
	// SHA256Hex is the 64 character lowercase hex SHA-256 of the payload.
	SHA256Hex string
}

// PublishManifest is the immutable inventory published for one run.
//
// Pre-conditions: produced by BuildPublishManifest only.
// Post-conditions: Artifacts keeps the input order, TotalBytes is the sum of
// the artifact sizes and ManifestDigest commits to every visible field.
type PublishManifest struct {
	// RunID is the run this manifest belongs to.
	RunID string
	// Slug is the URL friendly identifier of the published content.
	Slug string
	// TotalBytes is the summed payload size of every artifact.
	TotalBytes int
	// Artifacts holds one digest per published item, in input order.
	Artifacts []ArtifactDigest
	// ManifestDigest commits to the identity, size and contents listed.
	ManifestDigest string
}

// digestPayload returns the lowercase hex SHA-256 fingerprint of payload.
//
// Pre-conditions: none, a nil payload is hashed as the empty byte slice.
// Post-conditions: the result is exactly 64 lowercase hexadecimal characters
// and equal payloads always produce equal digests.
func digestPayload(payload []byte) string {
	sum := sha256.Sum256(payload)
	return hex.EncodeToString(sum[:])
}

// manifestDigest commits the visible fields of pm to a single fingerprint.
//
// Pre-conditions: pm must already carry RunID, Slug and Artifacts; the
// ManifestDigest field itself is excluded so the helper stays usable while the
// manifest is being built.
// Post-conditions: the result is a 64 character lowercase hex digest that
// changes whenever any other visible field of pm changes.
func manifestDigest(pm PublishManifest) string {
	var builder strings.Builder
	builder.WriteString("m14/manifest/v1")
	builder.WriteString("\nrun=" + pm.RunID)
	builder.WriteString("\nslug=" + pm.Slug)
	fmt.Fprintf(&builder, "\nbytes=%d", pm.TotalBytes)
	for _, digest := range pm.Artifacts {
		fmt.Fprintf(&builder, "\nitem=%s|%s|%d|%s", digest.Name, digest.ContentType, digest.SizeBytes, digest.SHA256Hex)
	}
	sum := sha256.Sum256([]byte(builder.String()))
	return hex.EncodeToString(sum[:])
}

// BuildPublishManifest fingerprints items and freezes them into a manifest.
//
// Pre-conditions: runID and slug must each contain a non blank rune and items
// must hold at least one element with a unique trimmed name and a non blank
// trimmed ContentType.
// Post-conditions: on success the returned manifest satisfies every
// PublishManifest guarantee and VerifyPublishManifest accepts it together with
// the same items. Returns ErrInvalidManifest when a pre-condition fails.
func BuildPublishManifest(runID, slug string, items []ArtifactItem) (PublishManifest, error) {
	trimmedRun := strings.TrimSpace(runID)
	if trimmedRun == "" {
		return PublishManifest{}, fmt.Errorf("%w: run id is blank", ErrInvalidManifest)
	}
	trimmedSlug := strings.TrimSpace(slug)
	if trimmedSlug == "" {
		return PublishManifest{}, fmt.Errorf("%w: slug is blank", ErrInvalidManifest)
	}
	if len(items) == 0 {
		return PublishManifest{}, fmt.Errorf("%w: no artifacts supplied", ErrInvalidManifest)
	}
	seen := make(map[string]bool, len(items))
	digests := make([]ArtifactDigest, 0, len(items))
	total := 0
	for _, item := range items {
		name := strings.TrimSpace(item.Name)
		if name == "" {
			return PublishManifest{}, fmt.Errorf("%w: artifact name is blank", ErrInvalidManifest)
		}
		if seen[name] {
			return PublishManifest{}, fmt.Errorf("%w: duplicate artifact %q", ErrInvalidManifest, name)
		}
		seen[name] = true
		mediaType := strings.TrimSpace(item.ContentType)
		if mediaType == "" {
			return PublishManifest{}, fmt.Errorf("%w: artifact %q has no content type", ErrInvalidManifest, name)
		}
		digests = append(digests, ArtifactDigest{
			Name:        name,
			ContentType: mediaType,
			SizeBytes:   len(item.Payload),
			SHA256Hex:   digestPayload(item.Payload),
		})
		total += len(item.Payload)
	}
	manifest := PublishManifest{
		RunID:      trimmedRun,
		Slug:       trimmedSlug,
		TotalBytes: total,
		Artifacts:  digests,
	}
	manifest.ManifestDigest = manifestDigest(manifest)
	return manifest, nil
}

// VerifyPublishManifest re-derives every fingerprint and compares it to pm.
//
// Pre-conditions: pm must come from BuildPublishManifest and items must be the
// exact payloads described by pm, same names, same order, same count.
// Post-conditions: nil is returned only when every name, media type, size and
// payload fingerprint matches pm and ManifestDigest equals the re-derived
// value. Returns ErrInvalidManifest as soon as a mismatch is detected.
func VerifyPublishManifest(pm PublishManifest, items []ArtifactItem) error {
	if strings.TrimSpace(pm.RunID) == "" || strings.TrimSpace(pm.Slug) == "" {
		return fmt.Errorf("%w: manifest identity is blank", ErrInvalidManifest)
	}
	if len(items) == 0 || len(items) != len(pm.Artifacts) {
		return fmt.Errorf("%w: expected %d artifacts, got %d", ErrInvalidManifest, len(pm.Artifacts), len(items))
	}
	total := 0
	for index, item := range items {
		digest := pm.Artifacts[index]
		if strings.TrimSpace(item.Name) != digest.Name {
			return fmt.Errorf("%w: artifact %d name mismatch", ErrInvalidManifest, index)
		}
		if strings.TrimSpace(item.ContentType) != digest.ContentType {
			return fmt.Errorf("%w: artifact %d content type mismatch", ErrInvalidManifest, index)
		}
		if len(item.Payload) != digest.SizeBytes {
			return fmt.Errorf("%w: artifact %q size mismatch", ErrInvalidManifest, digest.Name)
		}
		if digestPayload(item.Payload) != digest.SHA256Hex {
			return fmt.Errorf("%w: artifact %q payload tampered", ErrInvalidManifest, digest.Name)
		}
		total += len(item.Payload)
	}
	if total != pm.TotalBytes {
		return fmt.Errorf("%w: total bytes %d, manifest says %d", ErrInvalidManifest, total, pm.TotalBytes)
	}
	if manifestDigest(pm) != pm.ManifestDigest {
		return fmt.Errorf("%w: manifest digest mismatch", ErrInvalidManifest)
	}
	return nil
}

// ---------------------------------------------------------------------------
// Section D: activities facade, the API kept by internal/m14/activities.go.
// ---------------------------------------------------------------------------

// Activities groups the workflow entry points behind one receiver so a suite
// can inject an alternative clock or chunk budget during tests.
//
// Pre-conditions: Clock, when set, must return a timestamp and
// DefaultChunkChars must be positive when it is used.
// Post-conditions: the receiver holds no mutable run data, so two runs driven
// by the same Activities never interfere with each other.
type Activities struct {
	// Clock returns the timestamp stamped into a state transition.
	Clock func() time.Time
	// DefaultChunkChars bounds a chunk when ContentInput leaves it unset.
	DefaultChunkChars int
}

// NewActivities returns Activities with production defaults in place.
//
// Pre-conditions: clock may be nil to request time.Now.
// Post-conditions: the receiver carries a usable Clock and a positive chunk
// budget equal to the package default.
func NewActivities(clock func() time.Time) *Activities {
	if clock == nil {
		clock = time.Now
	}
	return &Activities{Clock: clock, DefaultChunkChars: DefaultChunkChars}
}

// ExecutePipeline runs ingest, script, render and publish for a single run.
//
// Pre-conditions: runID must contain a non blank rune, in must satisfy
// BuildContentPlan, extra may be nil and its elements are appended after the
// planned chunk files; now is the timestamp recorded in the returned state.
// Post-conditions: on success ingest, script and render are recorded as
// completed, the state is parked at StagePublish, the plan equals
// BuildContentPlan for the same input and the manifest covers one chunk
// artifact per planned chunk plus every element of extra and passes
// VerifyPublishManifest. Errors are propagated with their sentinel intact.
func ExecutePipeline(runID string, in ContentInput, extra []ArtifactItem, now time.Time) (WorkflowState, ContentPlan, PublishManifest, error) {
	state, err := NewWorkflowState(runID, now)
	if err != nil {
		return WorkflowState{}, ContentPlan{}, PublishManifest{}, err
	}
	if in.MaxChunkChars <= 0 {
		in.MaxChunkChars = DefaultChunkChars
	}
	plan, err := BuildContentPlan(in)
	if err != nil {
		return WorkflowState{}, ContentPlan{}, PublishManifest{}, err
	}
	if err = AdvanceStage(state, StageScript, "ingest:"+plan.Slug, now); err != nil {
		return *state, plan, PublishManifest{}, err
	}
	items := make([]ArtifactItem, 0, len(plan.Chunks)+len(extra))
	for index, chunk := range plan.Chunks {
		items = append(items, ArtifactItem{
			Name:        fmt.Sprintf("%s/chunk-%03d.txt", plan.Slug, index+1),
			ContentType: ContentTypeText,
			Payload:     []byte(chunk),
		})
	}
	for index, item := range extra {
		if strings.TrimSpace(item.Name) == "" {
			item.Name = fmt.Sprintf("%s/extra-%03d.bin", plan.Slug, index+1)
		}
		if strings.TrimSpace(item.ContentType) == "" {
			item.ContentType = ContentTypeBinary
		}
		items = append(items, item)
	}
	if err = AdvanceStage(state, StageRender, "script:"+plan.Slug, now); err != nil {
		return *state, plan, PublishManifest{}, err
	}
	manifest, err := BuildPublishManifest(state.RunID, plan.Slug, items)
	if err != nil {
		return *state, plan, PublishManifest{}, err
	}
	if err = VerifyPublishManifest(manifest, items); err != nil {
		return *state, plan, PublishManifest{}, err
	}
	if err = AdvanceStage(state, StagePublish, "render:"+manifest.ManifestDigest[:16], now); err != nil {
		return *state, plan, PublishManifest{}, err
	}
	return *state, plan, manifest, nil
}

// Run executes the pipeline with the timestamp supplied by the receiver.
//
// Pre-conditions: runID and in must satisfy ExecutePipeline and extra may be
// nil.
// Post-conditions: the results match ExecutePipeline called with a.Clock when
// a is non nil and carries a Clock, otherwise time.Now is used; failures are
// propagated unchanged.
func (a *Activities) Run(runID string, in ContentInput, extra []ArtifactItem) (WorkflowState, ContentPlan, PublishManifest, error) {
	now := time.Now()
	if a != nil {
		if a.Clock != nil {
			now = a.Clock()
		}
		if in.MaxChunkChars <= 0 && a.DefaultChunkChars > 0 {
			in.MaxChunkChars = a.DefaultChunkChars
		}
	}
	return ExecutePipeline(runID, in, extra, now)
}
`
	m["internal/m14/activities_test.go"] = `package m14

import (
	"errors"
	"strings"
	"testing"
	"time"
)

func TestWorkflowStateTransitionsAndSnapshotIsolation(t *testing.T) {
	now := time.Date(2026, time.January, 2, 3, 4, 5, 0, time.UTC)
	if _, err := NewWorkflowState("   ", now); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("blank run id: expected ErrInvalidState, got %v", err)
	}
	state, err := NewWorkflowState(" run-7 ", now)
	if err != nil {
		t.Fatalf("NewWorkflowState: %v", err)
	}
	if state.RunID != "run-7" || state.CurrentStage != StageIngest {
		t.Fatalf("unexpected initial state: %+v", state)
	}
	if err := AdvanceStage(state, StageRender, "skip", now); !errors.Is(err, ErrInvalidTransition) {
		t.Fatalf("skip ahead: expected ErrInvalidTransition, got %v", err)
	}
	if err := AdvanceStage(state, StageScript, "cp-ingest", now); err != nil {
		t.Fatalf("AdvanceStage to script: %v", err)
	}
	if err := AdvanceStage(state, StageRender, " ", now); !errors.Is(err, ErrInvalidTransition) {
		t.Fatalf("blank checkpoint: expected ErrInvalidTransition, got %v", err)
	}
	if !HasCompleted(state, StageIngest) || HasCompleted(state, StagePublish) {
		t.Fatalf("HasCompleted disagrees with %v", state.CompletedStages)
	}
	snapshot := SnapshotState(state)
	snapshot.Checkpoints["mutated"] = "x"
	snapshot.CompletedStages[0] = StagePublish
	if _, ok := state.Checkpoints["mutated"]; ok {
		t.Fatalf("snapshot writes leaked into the live state")
	}
	if state.CompletedStages[0] != StageIngest {
		t.Fatalf("snapshot slice shares backing storage with the live state")
	}
}

func TestSlugifySplitIntoChunksAndBuildContentPlan(t *testing.T) {
	if got := Slugify("  Hello,  World!! "); got != "hello-world" {
		t.Fatalf("Slugify: got %q", got)
	}
	if got := Slugify("!!! --- ???"); got != "" {
		t.Fatalf("Slugify noise: got %q", got)
	}
	if _, err := SplitIntoChunks("   ", 32); !errors.Is(err, ErrInvalidContent) {
		t.Fatalf("blank body: expected ErrInvalidContent, got %v", err)
	}
	if _, err := SplitIntoChunks("alpha beta", 0); !errors.Is(err, ErrInvalidContent) {
		t.Fatalf("zero budget: expected ErrInvalidContent, got %v", err)
	}
	body := strings.Repeat("alpha ", 40) + strings.Repeat("b", 60)
	chunks, err := SplitIntoChunks(body, 20)
	if err != nil {
		t.Fatalf("SplitIntoChunks: %v", err)
	}
	for _, chunk := range chunks {
		if chunk == "" || len(chunk) > 20 {
			t.Fatalf("chunk out of bounds: %q", chunk)
		}
	}
	plan, err := BuildContentPlan(ContentInput{Title: "Weekly Notes!", Body: body, MaxChunkChars: 20})
	if err != nil {
		t.Fatalf("BuildContentPlan: %v", err)
	}
	if plan.Slug != "weekly-notes" || plan.WordCount != 41 {
		t.Fatalf("unexpected plan identity: %+v", plan)
	}
	if len(plan.Chunks) != len(chunks) || plan.EstimatedDurationSec <= 0 {
		t.Fatalf("unexpected plan shape: %d chunks, %d seconds", len(plan.Chunks), plan.EstimatedDurationSec)
	}
	if _, err := BuildContentPlan(ContentInput{Title: "!!!", Body: body, MaxChunkChars: 20}); !errors.Is(err, ErrInvalidContent) {
		t.Fatalf("unsiggable title: expected ErrInvalidContent, got %v", err)
	}
}

func TestBuildAndVerifyPublishManifest(t *testing.T) {
	items := []ArtifactItem{
		{Name: " a.txt ", ContentType: " text/plain ", Payload: []byte("first")},
		{Name: "b.txt", ContentType: "text/plain", Payload: []byte("second payload")},
	}
	manifest, err := BuildPublishManifest(" run-7 ", " weekly-notes ", items)
	if err != nil {
		t.Fatalf("BuildPublishManifest: %v", err)
	}
	if manifest.RunID != "run-7" || manifest.Slug != "weekly-notes" {
		t.Fatalf("identity not trimmed: %+v", manifest)
	}
	if manifest.TotalBytes != 19 || len(manifest.Artifacts) != 2 {
		t.Fatalf("unexpected manifest shape: %+v", manifest)
	}
	if len(manifest.ManifestDigest) != 64 {
		t.Fatalf("digest %q is not 64 hex characters", manifest.ManifestDigest)
	}
	if err := VerifyPublishManifest(manifest, items); err != nil {
		t.Fatalf("VerifyPublishManifest: %v", err)
	}
	tampered := append([]ArtifactItem{}, items...)
	tampered[1].Payload = []byte("second payloae")
	if err := VerifyPublishManifest(manifest, tampered); !errors.Is(err, ErrInvalidManifest) {
		t.Fatalf("tampered payload: expected ErrInvalidManifest, got %v", err)
	}
	if _, err := BuildPublishManifest("", "slug", items); !errors.Is(err, ErrInvalidManifest) {
		t.Fatalf("blank run id: expected ErrInvalidManifest, got %v", err)
	}
	if _, err := BuildPublishManifest("run", "slug", nil); !errors.Is(err, ErrInvalidManifest) {
		t.Fatalf("empty item list: expected ErrInvalidManifest, got %v", err)
	}
}

func TestExecutePipelineEndToEnd(t *testing.T) {
	now := time.Date(2026, time.March, 4, 5, 6, 7, 0, time.UTC)
	in := ContentInput{Title: "Workflow CPU Activities", Body: strings.Repeat("plan ", 30) + "ship"}
	extra := []ArtifactItem{{Name: "cover.png", ContentType: "image/png", Payload: []byte("png-bytes")}}
	state, plan, manifest, err := ExecutePipeline("run-42", in, extra, now)
	if err != nil {
		t.Fatalf("ExecutePipeline: %v", err)
	}
	if state.CurrentStage != StagePublish || !state.UpdatedAt.Equal(now) {
		t.Fatalf("unexpected final state: %+v", state)
	}
	if len(state.CompletedStages) != 3 || !HasCompleted(&state, StageRender) {
		t.Fatalf("unexpected completed stages: %v", state.CompletedStages)
	}
	if plan.Slug != "workflow-cpu-activities" || len(plan.Chunks) == 0 {
		t.Fatalf("unexpected plan: %+v", plan)
	}
	if len(manifest.Artifacts) != len(plan.Chunks)+1 || manifest.RunID != "run-42" {
		t.Fatalf("unexpected manifest: %+v", manifest)
	}
	last := manifest.Artifacts[len(manifest.Artifacts)-1]
	if last.Name != "cover.png" || last.ContentType != "image/png" || last.SizeBytes != 9 {
		t.Fatalf("extra artifact not carried through: %+v", last)
	}
	if _, _, _, err := ExecutePipeline("   ", in, nil, now); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("blank run id: expected ErrInvalidState, got %v", err)
	}
	acts := NewActivities(func() time.Time { return now })
	if acts.DefaultChunkChars != DefaultChunkChars {
		t.Fatalf("unexpected chunk budget: %d", acts.DefaultChunkChars)
	}
	second, _, _, err := acts.Run("run-43", in, nil)
	if err != nil || second.RunID != "run-43" {
		t.Fatalf("Activities.Run: %+v, %v", second, err)
	}
}
`
}

// addGoTier2M15 appends the Tier-2 M15 fixtures to m.
// Pre-conditions: m is the non-nil map built by goFixtures.
// Post-conditions: no keys are removed; existing keys keep their content.
func addGoTier2M15(m map[string]string) {
	m["internal/m15/telemetry.go"] = `// Package m15 provides the Tier-2 HTTP telemetry client used by the suite
// generator fixtures. The file is organised into three logical sections so a
// future Tier-2 refactor can split it into mlflow.go, langfuse.go and links.go
// while keeping the public API of telemetry.go stable for every caller.
package m15

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// ---------------------------------------------------------------------------
// Section A: shared telemetry client plus the MLflow control plane surface.
// A future refactor moves everything below this banner into mlflow.go.
// ---------------------------------------------------------------------------

var (
	// ErrInvalidConfig signals an unusable Config or telemetry base URL.
	// Pre-conditions: none; the sentinel is initialised at package load time.
	// Post-conditions: errors.Is matches every config failure from NewClient.
	ErrInvalidConfig = errors.New("m15: invalid telemetry config")
	// ErrInvalidRun signals an unusable MLflow run identifier or payload.
	// Pre-conditions: none; the sentinel is initialised at package load time.
	// Post-conditions: errors.Is matches every run validation failure from the
	// MLflow methods of Client and from BuildDualPlaneLinks.
	ErrInvalidRun = errors.New("m15: invalid mlflow run")
	// ErrInvalidScore signals an unusable Langfuse score or trace payload.
	// Pre-conditions: none; the sentinel is initialised at package load time.
	// Post-conditions: errors.Is matches every ingest validation failure from
	// PostLangfuseScore and UpsertLangfuseTrace.
	ErrInvalidScore = errors.New("m15: invalid langfuse score")
	// ErrHTTPStatus signals a remote status code outside the 2xx range.
	// Pre-conditions: none; the sentinel is initialised at package load time.
	// Post-conditions: every transport failure from Client matches
	// ErrHTTPStatus via errors.Is and carries the observed status code.
	ErrHTTPStatus = errors.New("m15: unexpected http status")
)

// defaultTimeout bounds every request when Config carries no HTTP client.
// Pre-conditions: none.
// Post-conditions: NewClient installs a transport with this timeout.
const defaultTimeout = 15 * time.Second

// maxErrorBodySize caps the failed response body kept for an error message.
// Pre-conditions: none.
// Post-conditions: doJSON reads at most this many bytes of an error body.
const maxErrorBodySize = 512

// terminalStatuses lists the terminal states the MLflow update accepts.
// Pre-conditions: keys are upper case MLflow status names.
// Post-conditions: lookups are true exactly for FINISHED, FAILED and KILLED.
var terminalStatuses = map[string]bool{"FINISHED": true, "FAILED": true, "KILLED": true}

// Config describes the endpoints and credentials used by Client.
//
// Pre-conditions: the caller populates at least one base URL, using absolute
// http or https URLs, before handing the value to NewClient.
// Post-conditions: the struct is a plain data holder, safe to copy and to
// reuse across many NewClient calls.
type Config struct {
	// MLflowBaseURL is the root of the MLflow tracking API, for example
	// http://localhost:5000.
	MLflowBaseURL string
	// LangfuseBaseURL is the root of the Langfuse public ingest API.
	LangfuseBaseURL string
	// LangfusePublicKey is the user half of the Langfuse Basic Auth pair.
	LangfusePublicKey string
	// LangfuseSecretKey is the password half of the Langfuse Basic Auth pair.
	LangfuseSecretKey string
	// HTTPClient is the optional transport used for every request. When nil,
	// NewClient installs a client bounded by defaultTimeout.
	HTTPClient *http.Client
}

// validate reports whether cfg can serve at least one telemetry plane.
//
// Pre-conditions: cfg may be zero valued or partially populated.
// Post-conditions: nil is returned when every populated base URL parses as an
// absolute http(s) URL and at least one URL is set; otherwise an error
// wrapping ErrInvalidConfig is returned.
func (c Config) validate() error {
	if c.MLflowBaseURL == "" && c.LangfuseBaseURL == "" {
		return fmt.Errorf("%w: at least one base URL is required", ErrInvalidConfig)
	}
	for _, raw := range []string{c.MLflowBaseURL, c.LangfuseBaseURL} {
		if raw == "" {
			continue
		}
		if !absoluteHTTPURL(raw) {
			return fmt.Errorf("%w: base URL %q is not absolute http(s)", ErrInvalidConfig, raw)
		}
	}
	if (c.LangfusePublicKey == "") != (c.LangfuseSecretKey == "") {
		return fmt.Errorf("%w: langfuse keys must be set together", ErrInvalidConfig)
	}
	return nil
}

// absoluteHTTPURL reports whether raw parses into an absolute http(s) URL.
//
// Pre-conditions: raw is a non empty candidate URL.
// Post-conditions: true is returned only for parseable http or https URLs
// that carry a host.
func absoluteHTTPURL(raw string) bool {
	parsed, err := url.Parse(raw)
	if err != nil {
		return false
	}
	if parsed.Host == "" {
		return false
	}
	return parsed.Scheme == "http" || parsed.Scheme == "https"
}

// basicAuth carries optional Langfuse credentials for a single request.
type basicAuth struct {
	// user is the public key sent as the Basic Auth user name.
	user string
	// pass is the secret key sent as the Basic Auth password.
	pass string
}

// Client is a thin JSON over HTTP telemetry client for the MLflow and
// Langfuse planes.
//
// Pre-conditions: build it with NewClient; a zero valued Client has no
// transport and must never be used directly.
// Post-conditions: a Client holds no mutable state beyond its configuration
// and transport, so it is safe for concurrent use by many goroutines.
type Client struct {
	// cfg is the validated configuration the client was built from.
	cfg Config
	// transport is the HTTP client used for every outbound request.
	transport *http.Client
}

// NewClient validates cfg and returns a ready to use telemetry client.
//
// Pre-conditions: cfg carries a syntactically valid MLflow or Langfuse base
// URL; cfg.HTTPClient may be nil, in which case a default transport is used.
// Post-conditions: on success a non nil client holding a validated copy of
// cfg is returned and the error is nil; on failure a nil client and an error
// wrapping ErrInvalidConfig are returned.
func NewClient(cfg Config) (*Client, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	transport := cfg.HTTPClient
	if transport == nil {
		transport = &http.Client{Timeout: defaultTimeout}
	}
	return &Client{cfg: cfg, transport: transport}, nil
}

// MLflowRunRequest is the payload used to create an MLflow run.
//
// Pre-conditions: ExperimentID and RunName are populated by the caller; Tags
// may be nil.
// Post-conditions: the value is encoded as the MLflow create body, with Tags
// rendered as a list of key/value objects.
type MLflowRunRequest struct {
	// ExperimentID identifies the MLflow experiment that owns the run.
	ExperimentID string
	// RunName is the human readable name displayed in the MLflow UI.
	RunName string
	// Tags are free form key/value pairs attached to the created run.
	Tags map[string]string
}

// MLflowMetric is a single numeric observation logged against a run.
//
// Pre-conditions: Key is non empty; Value and Step are caller supplied.
// Post-conditions: the value serialises to the MLflow log-batch metric shape
// using map[string]any encoding.
type MLflowMetric struct {
	// Key is the metric name, for example latency_ms.
	Key string
	// Value is the observed numeric value.
	Value float64
	// Step is the monotonic step the observation belongs to.
	Step int64
}

// MLflowRunResponse is the subset of the create response this client needs.
//
// Pre-conditions: the value is populated only by JSON decoding.
// Post-conditions: RunID holds the server assigned run identifier, or the
// empty string when the server omitted it.
type MLflowRunResponse struct {
	// RunID is the identifier assigned by the MLflow tracking server.
	RunID string
}

// CreateMLflowRun creates a run and returns its server assigned identifier.
//
// Pre-conditions: ctx is non nil, Config.MLflowBaseURL is configured, and req
// carries a non empty ExperimentID and RunName.
// Post-conditions: on success the run exists server side and its identifier
// is returned with a nil error; on failure an empty identifier is returned
// with an error wrapping ErrInvalidRun, ErrInvalidConfig or ErrHTTPStatus.
func (c *Client) CreateMLflowRun(ctx context.Context, req MLflowRunRequest) (string, error) {
	if ctx == nil {
		return "", fmt.Errorf("%w: nil context", ErrInvalidRun)
	}
	if req.ExperimentID == "" {
		return "", fmt.Errorf("%w: experiment id is required", ErrInvalidRun)
	}
	if req.RunName == "" {
		return "", fmt.Errorf("%w: run name is required", ErrInvalidRun)
	}
	endpoint, err := c.mlflowURL("/api/2.0/mlflow/runs/create")
	if err != nil {
		return "", err
	}
	payload := map[string]any{
		"experiment_id": req.ExperimentID,
		"run_name":      req.RunName,
		"tags":          tagList(req.Tags),
	}
	var raw map[string]any
	if err := c.doJSON(ctx, http.MethodPost, endpoint, payload, nil, &raw); err != nil {
		return "", err
	}
	var resp MLflowRunResponse
	if id, ok := raw["run_id"].(string); ok {
		resp.RunID = id
	} else if id, ok := raw["RunID"].(string); ok {
		resp.RunID = id
	}
	if resp.RunID == "" {
		return "", fmt.Errorf("%w: create response omitted run_id", ErrInvalidRun)
	}
	return resp.RunID, nil
}

// LogMLflowMetrics logs a batch of metrics against an existing run.
//
// Pre-conditions: ctx is non nil, runID identifies a run previously returned
// by CreateMLflowRun, and metrics is non empty with non empty keys.
// Post-conditions: on success every metric is accepted by the server and nil
// is returned; on failure no partial guarantee is made and an error wrapping
// ErrInvalidRun, ErrInvalidConfig or ErrHTTPStatus is returned.
func (c *Client) LogMLflowMetrics(ctx context.Context, runID string, metrics []MLflowMetric) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", ErrInvalidRun)
	}
	if runID == "" {
		return fmt.Errorf("%w: run id is required", ErrInvalidRun)
	}
	if len(metrics) == 0 {
		return fmt.Errorf("%w: at least one metric is required", ErrInvalidRun)
	}
	encoded := make([]map[string]any, 0, len(metrics))
	for _, metric := range metrics {
		if metric.Key == "" {
			return fmt.Errorf("%w: metric key is required", ErrInvalidRun)
		}
		encoded = append(encoded, map[string]any{
			"key":   metric.Key,
			"value": metric.Value,
			"step":  metric.Step,
		})
	}
	endpoint, err := c.mlflowURL("/api/2.0/mlflow/runs/log-batch")
	if err != nil {
		return err
	}
	payload := map[string]any{
		"run_id": runID,
		"metrics": encoded,
	}
	return c.doJSON(ctx, http.MethodPost, endpoint, payload, nil, nil)
}

// FinishMLflowRun marks a run with a terminal status.
//
// Pre-conditions: ctx is non nil, runID is non empty, and status is one of
// FINISHED, FAILED or KILLED.
// Post-conditions: on success the run carries the requested terminal status
// server side and nil is returned; on failure an error wrapping
// ErrInvalidRun, ErrInvalidConfig or ErrHTTPStatus is returned.
func (c *Client) FinishMLflowRun(ctx context.Context, runID, status string) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", ErrInvalidRun)
	}
	if runID == "" {
		return fmt.Errorf("%w: run id is required", ErrInvalidRun)
	}
	normalised := strings.ToUpper(strings.TrimSpace(status))
	if normalised != "FINISHED" && normalised != "FAILED" && normalised != "KILLED" {
		return fmt.Errorf("%w: unsupported status %q", ErrInvalidRun, status)
	}
	endpoint, err := c.mlflowURL("/api/2.0/mlflow/runs/update")
	if err != nil {
		return err
	}
	payload := map[string]any{
		"run_id": runID,
		"status": normalised,
	}
	return c.doJSON(ctx, http.MethodPost, endpoint, payload, nil, nil)
}

// mlflowURL joins the configured MLflow base URL with an API path.
//
// Pre-conditions: path starts with a slash and Config.MLflowBaseURL is set.
// Post-conditions: the returned URL is the base URL, without a trailing
// slash, followed verbatim by path; a missing or invalid base yields an error
// wrapping ErrInvalidConfig.
func (c *Client) mlflowURL(path string) (string, error) {
	if c == nil || c.cfg.MLflowBaseURL == "" {
		return "", fmt.Errorf("%w: mlflow base URL is not configured", ErrInvalidConfig)
	}
	return strings.TrimRight(c.cfg.MLflowBaseURL, "/") + path, nil
}

// langfuseURL joins the configured Langfuse base URL with an API path.
//
// Pre-conditions: path starts with a slash and Config.LangfuseBaseURL is set.
// Post-conditions: the returned URL is the base URL, without a trailing
// slash, followed verbatim by path; a missing or invalid base yields an error
// wrapping ErrInvalidConfig.
func (c *Client) langfuseURL(path string) (string, error) {
	if c == nil || c.cfg.LangfuseBaseURL == "" {
		return "", fmt.Errorf("%w: langfuse base URL is not configured", ErrInvalidConfig)
	}
	return strings.TrimRight(c.cfg.LangfuseBaseURL, "/") + path, nil
}

// tagList renders a tag map as the list of key/value objects MLflow expects.
//
// Pre-conditions: tags may be nil.
// Post-conditions: the returned slice holds one object per tag and is sorted
// by key so encodings are deterministic.
func tagList(tags map[string]string) []map[string]string {
	if len(tags) == 0 {
		return []map[string]string{}
	}
	keys := make([]string, 0, len(tags))
	for key := range tags {
		keys = append(keys, key)
	}
	sortStrings(keys)
	out := make([]map[string]string, 0, len(keys))
	for _, key := range keys {
		out = append(out, map[string]string{"key": key, "value": tags[key]})
	}
	return out
}

// sortStrings sorts names in ascending order using insertion sort so the
// helper stays dependency free for the generated fixture.
//
// Pre-conditions: names may be nil or empty.
// Post-conditions: names is sorted in place in ascending lexicographic order.
func sortStrings(names []string) {
	for i := 1; i < len(names); i++ {
		for j := i; j > 0 && names[j] < names[j-1]; j-- {
			names[j], names[j-1] = names[j-1], names[j]
		}
	}
}

// doJSON performs a JSON request and optionally decodes the response body.
//
// Pre-conditions: endpoint is absolute, method is a valid HTTP verb, and
// payload is JSON encodable; auth may be nil when the endpoint is public.
// Post-conditions: a 2xx answer decodes into out when out is non nil and
// returns nil; any other outcome returns an error wrapping ErrHTTPStatus, or
// ErrInvalidConfig when the payload cannot be encoded.
func (c *Client) doJSON(ctx context.Context, method, endpoint string, payload any, auth *basicAuth, out any) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return fmt.Errorf("%w: encode request: %v", ErrInvalidConfig, err)
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("%w: build request: %v", ErrInvalidConfig, err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if auth != nil && auth.user != "" {
		req.SetBasicAuth(auth.user, auth.pass)
	}
	resp, err := c.transport.Do(req)
	if err != nil {
		return fmt.Errorf("%w: %s %s: %v", ErrHTTPStatus, method, endpoint, err)
	}
	defer func() {
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
	}()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		snippet, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodySize))
		return fmt.Errorf("%w: %s %s: status %d: %s", ErrHTTPStatus, method, endpoint,
			resp.StatusCode, strings.TrimSpace(string(snippet)))
	}
	if out == nil {
		return nil
	}
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		return fmt.Errorf("%w: status %d: decode response: %v", ErrHTTPStatus, resp.StatusCode, err)
	}
	return nil
}

// ---------------------------------------------------------------------------
// Section B: Langfuse ingest surface. A future refactor moves everything
// below this banner into langfuse.go.
// ---------------------------------------------------------------------------

// ScoreInput describes a human or model judgement attached to a trace.
//
// Pre-conditions: TraceID and Name are populated by the caller; Comment may
// be empty and Value carries the numeric judgement.
// Post-conditions: the value is encoded as the Langfuse score body using map
// encoding, so no struct tags are required.
type ScoreInput struct {
	// TraceID identifies the Langfuse trace the score belongs to.
	TraceID string
	// Name is the score name shown in the Langfuse UI.
	Name string
	// Comment is optional free form context for the judgement.
	Comment string
	// Value is the numeric judgement, typically in the range 0 to 1.
	Value float64
}

// TraceSummary describes the trace metadata pushed to Langfuse.
//
// Pre-conditions: TraceID and Name are populated; Tags and Metadata may be
// nil.
// Post-conditions: the value is encoded as the Langfuse trace upsert body and
// the server stores it idempotently keyed by TraceID.
type TraceSummary struct {
	// TraceID is the stable identifier used to upsert the trace.
	TraceID string
	// Name is the trace name shown in the Langfuse UI.
	Name string
	// Tags are free form labels attached to the trace.
	Tags []string
	// Metadata is a flat map of additional structured context.
	Metadata map[string]string
}

// langfuseAuth returns the Basic Auth pair configured for the client.
//
// Pre-conditions: the client was built by NewClient.
// Post-conditions: a non nil auth is returned only when both Langfuse keys
// are configured; otherwise nil is returned and requests stay anonymous.
func (c *Client) langfuseAuth() *basicAuth {
	if c.cfg.LangfusePublicKey == "" || c.cfg.LangfuseSecretKey == "" {
		return nil
	}
	return &basicAuth{user: c.cfg.LangfusePublicKey, pass: c.cfg.LangfuseSecretKey}
}

// PostLangfuseScore uploads a single score to the Langfuse public API.
//
// Pre-conditions: ctx is non nil, Config.LangfuseBaseURL is configured, and
// score carries a non empty TraceID and Name with a finite Value.
// Post-conditions: on success the score is stored against the trace and nil
// is returned; Basic Auth is attached when both keys are configured; on
// failure an error wrapping ErrInvalidScore, ErrInvalidConfig or
// ErrHTTPStatus is returned.
func (c *Client) PostLangfuseScore(ctx context.Context, score ScoreInput) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", ErrInvalidScore)
	}
	if score.TraceID == "" {
		return fmt.Errorf("%w: trace id is required", ErrInvalidScore)
	}
	if score.Name == "" {
		return fmt.Errorf("%w: score name is required", ErrInvalidScore)
	}
	if isNaN(score.Value) {
		return fmt.Errorf("%w: value must be finite", ErrInvalidScore)
	}
	endpoint, err := c.langfuseURL("/api/public/scores")
	if err != nil {
		return err
	}
	payload := map[string]any{
		"traceId": score.TraceID,
		"name":    score.Name,
		"value":   score.Value,
	}
	if score.Comment != "" {
		payload["comment"] = score.Comment
	}
	return c.doJSON(ctx, http.MethodPost, endpoint, payload, c.langfuseAuth(), nil)
}

// UpsertLangfuseTrace creates or refreshes a trace summary in Langfuse.
//
// Pre-conditions: ctx is non nil, Config.LangfuseBaseURL is configured, and
// trace carries a non empty TraceID and Name.
// Post-conditions: on success the trace exists server side keyed by TraceID
// with the supplied tags and metadata merged, and nil is returned; on failure
// an error wrapping ErrInvalidScore, ErrInvalidConfig or ErrHTTPStatus is
// returned.
func (c *Client) UpsertLangfuseTrace(ctx context.Context, trace TraceSummary) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", ErrInvalidScore)
	}
	if trace.TraceID == "" {
		return fmt.Errorf("%w: trace id is required", ErrInvalidScore)
	}
	if trace.Name == "" {
		return fmt.Errorf("%w: trace name is required", ErrInvalidScore)
	}
	endpoint, err := c.langfuseURL("/api/public/traces")
	if err != nil {
		return err
	}
	payload := map[string]any{
		"id":       trace.TraceID,
		"name":     trace.Name,
		"tags":     trace.Tags,
		"metadata": trace.Metadata,
	}
	return c.doJSON(ctx, http.MethodPost, endpoint, payload, c.langfuseAuth(), nil)
}

// isNaN reports whether value is a NaN float.
//
// Pre-conditions: value is a caller supplied measurement.
// Post-conditions: true is returned exactly when value compares unequal to
// itself, which holds only for NaN.
func isNaN(value float64) bool {
	return value != value
}

// ---------------------------------------------------------------------------
// Section C: dual plane correlation links. A future refactor moves everything
// below this banner into links.go.
// ---------------------------------------------------------------------------

// DualPlaneLinks groups the two UI URLs that point at the same logical run.
//
// Pre-conditions: the value is produced by BuildDualPlaneLinks rather than
// hand built.
// Post-conditions: MLflowRunURL and RunID always describe the same MLflow
// run, and LangfuseTraceURL and TraceID always describe the same trace.
type DualPlaneLinks struct {
	// MLflowRunURL is the deep link to the MLflow run page.
	MLflowRunURL string
	// LangfuseTraceURL is the deep link to the Langfuse trace page.
	LangfuseTraceURL string
	// TraceID is the Langfuse trace identifier embedded in the trace link.
	TraceID string
	// RunID is the MLflow run identifier embedded in the run link.
	RunID string
}

// BuildDualPlaneLinks derives the MLflow and Langfuse deep links for a run.
//
// Pre-conditions: mlflowBase and langfuseBase are absolute http(s) URLs, the
// Langfuse base may be empty, and experimentID, runID and traceID are non
// empty opaque identifiers.
// Post-conditions: on success a fully populated DualPlaneLinks is returned
// whose URLs are the trimmed bases plus the canonical MLflow and Langfuse
// paths; on failure the zero value is returned with an error wrapping
// ErrInvalidConfig for bad bases or ErrInvalidRun for bad identifiers.
func BuildDualPlaneLinks(mlflowBase, langfuseBase, experimentID, runID, traceID string) (DualPlaneLinks, error) {
	if !absoluteHTTPURL(mlflowBase) {
		return DualPlaneLinks{}, fmt.Errorf("%w: mlflow base %q is not absolute http(s)", ErrInvalidConfig, mlflowBase)
	}
	if langfuseBase != "" && !absoluteHTTPURL(langfuseBase) {
		return DualPlaneLinks{}, fmt.Errorf("%w: langfuse base %q is not absolute http(s)", ErrInvalidConfig, langfuseBase)
	}
	if experimentID == "" {
		return DualPlaneLinks{}, fmt.Errorf("%w: experiment id is required", ErrInvalidRun)
	}
	if runID == "" {
		return DualPlaneLinks{}, fmt.Errorf("%w: run id is required", ErrInvalidRun)
	}
	if traceID == "" {
		return DualPlaneLinks{}, fmt.Errorf("%w: trace id is required", ErrInvalidRun)
	}
	links := DualPlaneLinks{
		MLflowRunURL: strings.TrimRight(mlflowBase, "/") +
			"/#/experiments/" + experimentID + "/runs/" + runID,
		TraceID: traceID,
		RunID:   runID,
	}
	if langfuseBase != "" {
		links.LangfuseTraceURL = strings.TrimRight(langfuseBase, "/") +
			"/traces/" + traceID
	}
	return links, nil
}

// CorrelationTags renders the links as MLflow run tags for cross-plane
// navigation.
//
// Pre-conditions: links was produced by BuildDualPlaneLinks and carries a non
// empty RunID.
// Post-conditions: the returned map is non nil and always contains the
// m15.mlflow.run_id, m15.langfuse.trace_id and m15.correlation.id keys; when
// a trace link exists the m15.langfuse.trace_url key is present too.
func CorrelationTags(links DualPlaneLinks) map[string]string {
	tags := map[string]string{
		"m15.mlflow.run_id":      links.RunID,
		"m15.langfuse.trace_id":  links.TraceID,
		"m15.correlation.id":     links.TraceID + "@" + links.RunID,
		"m15.mlflow.run_url":     links.MLflowRunURL,
	}
	if links.LangfuseTraceURL != "" {
		tags["m15.langfuse.trace_url"] = links.LangfuseTraceURL
	}
	return tags
}
`
	m["internal/m15/telemetry_test.go"] = `package m15

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// newTestClient wires a client against an offline httptest server.
func newTestClient(t *testing.T, handler http.HandlerFunc) (*Client, func()) {
	t.Helper()
	server := httptest.NewServer(handler)
	client, err := NewClient(Config{
		MLflowBaseURL:     server.URL,
		LangfuseBaseURL:   server.URL,
		LangfusePublicKey: "pk-lf-test",
		LangfuseSecretKey: "sk-lf-test",
		HTTPClient:        server.Client(),
	})
	if err != nil {
		server.Close()
		t.Fatalf("NewClient: %v", err)
	}
	return client, server.Close
}

func TestMLflowRunLifecycle(t *testing.T) {
	var paths []string
	client, closeServer := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		switch r.URL.Path {
		case "/api/2.0/mlflow/runs/create":
			_ = json.NewEncoder(w).Encode(map[string]any{"run_id": "run-77"})
		default:
			w.WriteHeader(http.StatusOK)
		}
	})
	defer closeServer()

	runID, err := client.CreateMLflowRun(t.Context(), MLflowRunRequest{
		ExperimentID: "1",
		RunName:      "baseline",
		Tags:         map[string]string{"suite": "tier2"},
	})
	if err != nil || runID != "run-77" {
		t.Fatalf("CreateMLflowRun = %q, %v", runID, err)
	}
	metrics := []MLflowMetric{{Key: "latency_ms", Value: 12.5, Step: 1}}
	if err := client.LogMLflowMetrics(t.Context(), runID, metrics); err != nil {
		t.Fatalf("LogMLflowMetrics: %v", err)
	}
	if err := client.FinishMLflowRun(t.Context(), runID, "finished"); err != nil {
		t.Fatalf("FinishMLflowRun: %v", err)
	}
	want := "/api/2.0/mlflow/runs/log-batch"
	if !strings.Contains(strings.Join(paths, ","), want) {
		t.Fatalf("paths %v missing %q", paths, want)
	}
}

func TestMLflowHTTPError(t *testing.T) {
	client, closeServer := newTestClient(t, func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	})
	defer closeServer()

	if _, err := client.CreateMLflowRun(t.Context(), MLflowRunRequest{ExperimentID: "1", RunName: "r"}); err == nil {
		t.Fatal("expected error for http 500")
	} else if !strings.Contains(err.Error(), "500") {
		t.Fatalf("error %q missing status code", err)
	}
}

func TestLangfuseScoreAndTraceUseBasicAuth(t *testing.T) {
	var gotUser, gotPass, gotPath string
	client, closeServer := newTestClient(t, func(w http.ResponseWriter, r *http.Request) {
		gotUser, gotPass, _ = r.BasicAuth()
		gotPath = r.URL.Path
		w.WriteHeader(http.StatusCreated)
	})
	defer closeServer()

	if err := client.PostLangfuseScore(t.Context(), ScoreInput{TraceID: "t-1", Name: "quality", Value: 0.9}); err != nil {
		t.Fatalf("PostLangfuseScore: %v", err)
	}
	if gotUser != "pk-lf-test" || gotPass != "sk-lf-test" || gotPath != "/api/public/scores" {
		t.Fatalf("score used %s:%s at %s", gotUser, gotPass, gotPath)
	}
	if err := client.UpsertLangfuseTrace(t.Context(), TraceSummary{TraceID: "t-1", Name: "eval", Tags: []string{"m15"}}); err != nil {
		t.Fatalf("UpsertLangfuseTrace: %v", err)
	}
	if gotPath != "/api/public/traces" {
		t.Fatalf("trace posted to %s", gotPath)
	}
}

func TestBuildDualPlaneLinksAndCorrelationTags(t *testing.T) {
	links, err := BuildDualPlaneLinks("http://mlflow.local/", "http://langfuse.local/", "42", "run-9", "trace-9")
	if err != nil {
		t.Fatalf("BuildDualPlaneLinks: %v", err)
	}
	if !strings.Contains(links.MLflowRunURL, "run-9") || !strings.Contains(links.LangfuseTraceURL, "trace-9") {
		t.Fatalf("unexpected links %+v", links)
	}
	tags := CorrelationTags(links)
	if tags["m15.mlflow.run_id"] != "run-9" || tags["m15.langfuse.trace_id"] != "trace-9" {
		t.Fatalf("unexpected tags %v", tags)
	}
	if _, err := BuildDualPlaneLinks("http://mlflow.local", "", "42", "", "trace-9"); err == nil {
		t.Fatal("expected error for empty run id")
	}
}
`
}

// addGoTier2M16 appends the Tier-2 M16 fixtures to m.
// Pre-conditions: m is the non-nil map built by goFixtures.
// Post-conditions: no keys are removed; existing keys keep their content.
func addGoTier2M16(m map[string]string) {
	m["internal/m16/hardware.go"] = `// Package m16 gathers host memory, GPU and throughput metrics produced by
// inference benchmarks and reduces them into a compact, comparable summary.
//
// The file is deliberately organised into three logical sections so that a
// future Tier-2 refactor can split it into meminfo.go, prometheus.go and
// summary.go while keeping the exported API of hardware.go unchanged.
package m16

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// ---------------------------------------------------------------------------
// Section A: host memory and GPU process accounting (future meminfo.go).
// ---------------------------------------------------------------------------

// ErrInvalidMeminfo reports malformed or incomplete /proc/meminfo input.
//
// Pre-conditions: none; the value is immutable package level state.
//
// Post-conditions: every meminfo decoding failure is returned wrapped so that
// errors.Is(err, ErrInvalidMeminfo) reports true.
var ErrInvalidMeminfo = errors.New("m16: invalid meminfo payload")

// ErrInvalidGPUCSV reports malformed nvidia-smi compute application output.
//
// Pre-conditions: none; the value is immutable package level state.
//
// Post-conditions: every GPU CSV decoding failure is returned wrapped so that
// errors.Is(err, ErrInvalidGPUCSV) reports true.
var ErrInvalidGPUCSV = errors.New("m16: invalid nvidia-smi compute app csv")

// ErrInvalidPrometheus reports malformed Prometheus exposition text or values.
//
// Pre-conditions: none; the value is immutable package level state.
//
// Post-conditions: every exposition failure is returned wrapped so that
// errors.Is(err, ErrInvalidPrometheus) reports true.
var ErrInvalidPrometheus = errors.New("m16: invalid prometheus exposition text")

// ErrEmptySamples reports a sample slice that cannot be summarised.
//
// Pre-conditions: none; the value is immutable package level state.
//
// Post-conditions: summarising an empty sample set returns an error for which
// errors.Is(err, ErrEmptySamples) reports true.
var ErrEmptySamples = errors.New("m16: empty hardware sample set")

// HostMemory holds the host memory counters read from /proc/meminfo, all
// expressed in kibibytes exactly as reported by the kernel.
//
// Pre-conditions: instances must be produced by ParseMeminfo to be meaningful.
//
// Post-conditions: UsedKiB equals TotalKiB minus AvailableKiB and every field
// is non-negative.
type HostMemory struct {
	TotalKiB     int64
	AvailableKiB int64
	FreeKiB      int64
	UsedKiB      int64
	BuffersKiB   int64
	CachedKiB    int64
}

// GPUProcessMem is the GPU memory attributed to a single compute application.
//
// Pre-conditions: instances must be produced by ParseGPUComputeAppsCSV.
//
// Post-conditions: ProcessName is non-empty and UsedMiB is non-negative.
type GPUProcessMem struct {
	ProcessName string
	UsedMiB     int64
}

// ParseMeminfo converts the textual content of /proc/meminfo into HostMemory.
//
// Pre-conditions: text must contain at least the MemTotal and MemAvailable
// fields, each formatted as "Name:  <integer> kB"; unknown fields are ignored.
//
// Post-conditions: on success UsedKiB equals TotalKiB minus AvailableKiB and
// all counters are non-negative; on failure a zero HostMemory and an error
// wrapping ErrInvalidMeminfo are returned.
func ParseMeminfo(text string) (HostMemory, error) {
	if strings.TrimSpace(text) == "" {
		return HostMemory{}, ErrInvalidMeminfo
	}
	var out HostMemory
	seenTotal := false
	seenAvailable := false
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, value, found := strings.Cut(line, ":")
		if !found {
			continue
		}
		kib, err := parseKiBField(value)
		if err != nil {
			return HostMemory{}, err
		}
		switch strings.TrimSpace(key) {
		case "MemTotal":
			out.TotalKiB = kib
			seenTotal = true
		case "MemAvailable":
			out.AvailableKiB = kib
			seenAvailable = true
		case "MemFree":
			out.FreeKiB = kib
		case "Buffers":
			out.BuffersKiB = kib
		case "Cached":
			out.CachedKiB = kib
		}
	}
	if !seenTotal || !seenAvailable {
		return HostMemory{}, fmt.Errorf("%w: MemTotal and MemAvailable are required", ErrInvalidMeminfo)
	}
	out.UsedKiB = out.TotalKiB - out.AvailableKiB
	if out.UsedKiB < 0 {
		return HostMemory{}, fmt.Errorf("%w: AvailableKiB exceeds TotalKiB", ErrInvalidMeminfo)
	}
	return out, nil
}

// parseKiBField parses the numeric column of a single meminfo line.
//
// Pre-conditions: raw must start with a base ten integer, optionally followed
// by a unit token such as "kB".
//
// Post-conditions: the parsed non-negative value is returned, or an error
// wrapping ErrInvalidMeminfo is returned.
func parseKiBField(raw string) (int64, error) {
	fields := strings.Fields(raw)
	if len(fields) == 0 {
		return 0, fmt.Errorf("%w: missing value", ErrInvalidMeminfo)
	}
	value, err := strconv.ParseInt(fields[0], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("%w: %q is not an integer", ErrInvalidMeminfo, fields[0])
	}
	if value < 0 {
		return 0, fmt.Errorf("%w: negative size %d", ErrInvalidMeminfo, value)
	}
	return value, nil
}

// ParseGPUComputeAppsCSV parses the output of
// "nvidia-smi --query-compute-apps=process_name,used_gpu_memory
// --format=csv,noheader,nounits".
//
// Pre-conditions: csvText must hold at least one data line with two
// comma separated columns, an optional header line is skipped, and the second
// column must be a non-negative integer count of mebibytes.
//
// Post-conditions: on success the returned slice preserves input order and
// contains only entries with a non-empty process name and non-negative
// UsedMiB; on failure a nil slice and an error wrapping ErrInvalidGPUCSV are
// returned.
func ParseGPUComputeAppsCSV(csvText string) ([]GPUProcessMem, error) {
	if strings.TrimSpace(csvText) == "" {
		return nil, ErrInvalidGPUCSV
	}
	var out []GPUProcessMem
	for _, line := range strings.Split(csvText, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		columns := strings.Split(line, ",")
		if len(columns) < 2 {
			return nil, fmt.Errorf("%w: line %q has %d columns", ErrInvalidGPUCSV, line, len(columns))
		}
		name := strings.TrimSpace(columns[0])
		if strings.EqualFold(name, "process_name") {
			continue
		}
		if name == "" {
			return nil, fmt.Errorf("%w: empty process name in line %q", ErrInvalidGPUCSV, line)
		}
		mib, err := parseMiBField(columns[1])
		if err != nil {
			return nil, err
		}
		out = append(out, GPUProcessMem{ProcessName: name, UsedMiB: mib})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%w: no compute applications found", ErrInvalidGPUCSV)
	}
	return out, nil
}

// parseMiBField parses the mebibyte column of a nvidia-smi compute app line.
//
// Pre-conditions: raw must start with a base ten integer, optionally followed
// by a unit token such as "MiB".
//
// Post-conditions: the parsed non-negative value is returned, or an error
// wrapping ErrInvalidGPUCSV is returned.
func parseMiBField(raw string) (int64, error) {
	fields := strings.Fields(raw)
	if len(fields) == 0 {
		return 0, fmt.Errorf("%w: missing memory column", ErrInvalidGPUCSV)
	}
	value, err := strconv.ParseInt(fields[0], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("%w: %q is not an integer", ErrInvalidGPUCSV, fields[0])
	}
	if value < 0 {
		return 0, fmt.Errorf("%w: negative memory %d", ErrInvalidGPUCSV, value)
	}
	return value, nil
}

// ---------------------------------------------------------------------------
// Section B: Prometheus counter snapshots (future prometheus.go).
// ---------------------------------------------------------------------------

// CounterSnapshot maps a fully qualified metric name to its last observed
// value. Label sets are folded into the metric name before storage.
//
// Pre-conditions: instances should be built by ParsePrometheusText; a nil
// Values map is tolerated by every function in this package.
//
// Post-conditions: every stored value is finite and non-negative.
type CounterSnapshot struct {
	Values map[string]float64
}

// ParsePrometheusText decodes Prometheus exposition format text into a
// CounterSnapshot, ignoring comment and blank lines.
//
// Pre-conditions: text must contain at least one sample line of the form
// "metric_name{labels} value" or "metric_name value", separated from the
// value by whitespace; duplicate metric names keep the last value seen.
//
// Post-conditions: on success Values holds one finite non-negative entry per
// distinct metric name; on failure a zero CounterSnapshot and an error
// wrapping ErrInvalidPrometheus are returned.
func ParsePrometheusText(text string) (CounterSnapshot, error) {
	if strings.TrimSpace(text) == "" {
		return CounterSnapshot{}, ErrInvalidPrometheus
	}
	values := make(map[string]float64)
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return CounterSnapshot{}, fmt.Errorf("%w: sample %q has no value", ErrInvalidPrometheus, line)
		}
		name := stripLabels(fields[0])
		if !isValidMetricName(name) {
			return CounterSnapshot{}, fmt.Errorf("%w: invalid metric name %q", ErrInvalidPrometheus, fields[0])
		}
		value, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			return CounterSnapshot{}, fmt.Errorf("%w: metric %q has value %q", ErrInvalidPrometheus, name, fields[1])
		}
		if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
			return CounterSnapshot{}, fmt.Errorf("%w: metric %q has non-finite or negative value %v", ErrInvalidPrometheus, name, value)
		}
		values[name] = value
	}
	if len(values) == 0 {
		return CounterSnapshot{}, fmt.Errorf("%w: no samples found", ErrInvalidPrometheus)
	}
	return CounterSnapshot{Values: values}, nil
}

// stripLabels removes a Prometheus label set from a sample identifier.
//
// Pre-conditions: identifier may be "metric", "metric{a=\"b\"}" or
// "metric{a=\"b\"} 1" truncated by the caller.
//
// Post-conditions: the returned string contains only the metric name portion.
func stripLabels(identifier string) string {
	name, _, _ := strings.Cut(identifier, "{")
	return strings.TrimSpace(name)
}

// isValidMetricName reports whether name is a legal Prometheus metric name.
//
// Pre-conditions: name must already be free of label sets and whitespace.
//
// Post-conditions: the result is true exactly when name matches
// [a-zA-Z_:][a-zA-Z0-9_:]* which is the grammar accepted by Prometheus.
func isValidMetricName(name string) bool {
	if name == "" {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		ok := c == '_' || c == ':' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		if i > 0 {
			ok = ok || (c >= '0' && c <= '9')
		}
		if !ok {
			return false
		}
	}
	return true
}

// ComputeCounterDelta returns the per-metric increase between two snapshots.
//
// Pre-conditions: before and after must be snapshots produced by
// ParsePrometheusText or hand built CounterSnapshot values; a metric present
// only in after is treated as freshly started with a zero baseline.
//
// Post-conditions: the returned map has one entry per metric in after. For
// after values greater than or equal to before the delta is after minus
// before; when after is smaller the counter is assumed to have been reset and
// the delta equals after (the documented reset policy, exercised by
// hardware_test.go). An error wrapping ErrInvalidPrometheus is returned when
// an after value is non-finite or negative.
func ComputeCounterDelta(before, after CounterSnapshot) (map[string]float64, error) {
	deltas := make(map[string]float64, len(after.Values))
	for name, value := range after.Values {
		if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
			return nil, fmt.Errorf("%w: metric %q has non-finite or negative value %v", ErrInvalidPrometheus, name, value)
		}
		previous := before.Values[name]
		if value < previous {
			deltas[name] = value
			continue
		}
		deltas[name] = value - previous
	}
	return deltas, nil
}

// ---------------------------------------------------------------------------
// Section C: benchmark sample aggregation (future summary.go).
// ---------------------------------------------------------------------------

// HardwareSample is one observation of host, GPU and throughput behaviour.
//
// Pre-conditions: instances must be produced by the benchmark sampler.
//
// Post-conditions: TimestampSec is a Unix timestamp and every reading is
// non-negative.
type HardwareSample struct {
	TimestampSec int64
	HostUsedGiB  float64
	GPUUsedMiB   int64
	TokensPerSec float64
}

// HardwareSummary is the reduced description of a benchmark run.
//
// Pre-conditions: instances must be produced by SummarizeSamples.
//
// Post-conditions: SampleCount is greater than zero, the peaks and means match
// the input samples, the percentiles use the nearest-rank definition and
// Healthy reports whether PeakHostUsedGiB stayed within the configured budget.
type HardwareSummary struct {
	SampleCount     int
	PeakHostUsedGiB float64
	MeanHostUsedGiB float64
	PeakGPUUsedMiB  int64
	P50TokensPerSec float64
	P95TokensPerSec float64
	Healthy         bool
}

// SummarizeSamples aggregates raw samples into a HardwareSummary.
//
// Pre-conditions: samples must be non-empty, every reading must be
// non-negative, and maxHostGiB must be a finite non-negative budget.
//
// Post-conditions: SampleCount equals len(samples), PeakHostUsedGiB and
// PeakGPUUsedMiB are the observed maxima, MeanHostUsedGiB is the arithmetic
// mean, P50TokensPerSec and P95TokensPerSec use nearest-rank percentiles over
// a sorted copy of the throughput readings, and Healthy is true exactly when
// PeakHostUsedGiB is less than or equal to maxHostGiB. An error wrapping
// ErrEmptySamples is returned for an empty sample slice.
func SummarizeSamples(samples []HardwareSample, maxHostGiB float64) (HardwareSummary, error) {
	if len(samples) == 0 {
		return HardwareSummary{}, ErrEmptySamples
	}
	if math.IsNaN(maxHostGiB) || math.IsInf(maxHostGiB, 0) || maxHostGiB < 0 {
		return HardwareSummary{}, fmt.Errorf("m16: invalid host budget %v", maxHostGiB)
	}
	summary := HardwareSummary{SampleCount: len(samples)}
	hostPeak := 0.0
	hostSum := 0.0
	gpuPeak := int64(0)
	throughput := make([]float64, 0, len(samples))
	for _, sample := range samples {
		if sample.HostUsedGiB < 0 || sample.TokensPerSec < 0 || sample.GPUUsedMiB < 0 {
			return HardwareSummary{}, fmt.Errorf("m16: sample at %d has a negative reading", sample.TimestampSec)
		}
		if sample.HostUsedGiB > hostPeak {
			hostPeak = sample.HostUsedGiB
		}
		if sample.GPUUsedMiB > gpuPeak {
			gpuPeak = sample.GPUUsedMiB
		}
		hostSum += sample.HostUsedGiB
		throughput = append(throughput, sample.TokensPerSec)
	}
	sort.Float64s(throughput)
	summary.PeakHostUsedGiB = hostPeak
	summary.MeanHostUsedGiB = hostSum / float64(len(samples))
	summary.PeakGPUUsedMiB = gpuPeak
	summary.P50TokensPerSec = nearestRank(throughput, 0.50)
	summary.P95TokensPerSec = nearestRank(throughput, 0.95)
	summary.Healthy = hostPeak <= maxHostGiB
	return summary, nil
}

// nearestRank returns the nearest-rank quantile of a sorted slice.
//
// Pre-conditions: sorted must be non-empty and ascending, and quantile must
// lie in the interval (0, 1].
//
// Post-conditions: the element at index ceil(quantile*len(sorted))-1 is
// returned, so the result is always an observed sample value.
func nearestRank(sorted []float64, quantile float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	rank := int(math.Ceil(quantile * float64(len(sorted))))
	if rank < 1 {
		rank = 1
	}
	if rank > len(sorted) {
		rank = len(sorted)
	}
	return sorted[rank-1]
}
`

	m["internal/m16/hardware_test.go"] = `package m16

import (
	"errors"
	"math"
	"testing"
)

const meminfoText = "MemTotal:       131072000 kB\n" +
	"MemFree:         20971520 kB\n" +
	"MemAvailable:    65536000 kB\n" +
	"Buffers:          1048576 kB\n" +
	"Cached:          31457280 kB\n" +
	"SwapCached:             0 kB\n"

const prometheusText = "# HELP vllm:num_prompt_tokens_total Prefill tokens processed.\n" +
	"# TYPE vllm:num_prompt_tokens_total counter\n" +
	"vllm:num_prompt_tokens_total 1000\n" +
	"vllm:time_to_first_token_seconds_count{model=\"qwen\"} 250\n" +
	"vllm:num_requests_running 4\n"

func TestParseMeminfo(t *testing.T) {
	host, err := ParseMeminfo(meminfoText)
	if err != nil {
		t.Fatalf("ParseMeminfo() error = %v", err)
	}
	if host.TotalKiB != 131072000 || host.AvailableKiB != 65536000 {
		t.Fatalf("ParseMeminfo() totals = %+v", host)
	}
	if host.UsedKiB != host.TotalKiB-host.AvailableKiB {
		t.Errorf("UsedKiB = %d, want %d", host.UsedKiB, host.TotalKiB-host.AvailableKiB)
	}
	if host.FreeKiB != 20971520 || host.BuffersKiB != 1048576 || host.CachedKiB != 31457280 {
		t.Errorf("ParseMeminfo() detail fields = %+v", host)
	}
	if _, err := ParseMeminfo("MemFree: 10 kB\n"); !errors.Is(err, ErrInvalidMeminfo) {
		t.Errorf("ParseMeminfo() missing fields error = %v, want ErrInvalidMeminfo", err)
	}
	if _, err := ParseMeminfo("   \n"); !errors.Is(err, ErrInvalidMeminfo) {
		t.Errorf("ParseMeminfo() empty error = %v, want ErrInvalidMeminfo", err)
	}
}

func TestParseGPUComputeAppsCSV(t *testing.T) {
	procs, err := ParseGPUComputeAppsCSV("process_name, used_gpu_memory\npython3, 1024\nvllm,  2048 MiB\n")
	if err != nil {
		t.Fatalf("ParseGPUComputeAppsCSV() error = %v", err)
	}
	if len(procs) != 2 {
		t.Fatalf("ParseGPUComputeAppsCSV() len = %d, want 2", len(procs))
	}
	if procs[0].ProcessName != "python3" || procs[0].UsedMiB != 1024 {
		t.Errorf("ParseGPUComputeAppsCSV()[0] = %+v", procs[0])
	}
	if procs[1].ProcessName != "vllm" || procs[1].UsedMiB != 2048 {
		t.Errorf("ParseGPUComputeAppsCSV()[1] = %+v", procs[1])
	}
	if _, err := ParseGPUComputeAppsCSV("python3\n"); !errors.Is(err, ErrInvalidGPUCSV) {
		t.Errorf("ParseGPUComputeAppsCSV() short row error = %v, want ErrInvalidGPUCSV", err)
	}
	if _, err := ParseGPUComputeAppsCSV(""); !errors.Is(err, ErrInvalidGPUCSV) {
		t.Errorf("ParseGPUComputeAppsCSV() empty error = %v, want ErrInvalidGPUCSV", err)
	}
}

func TestParsePrometheusText(t *testing.T) {
	snap, err := ParsePrometheusText(prometheusText)
	if err != nil {
		t.Fatalf("ParsePrometheusText() error = %v", err)
	}
	if len(snap.Values) != 3 {
		t.Fatalf("ParsePrometheusText() len = %d, want 3, got %+v", len(snap.Values), snap.Values)
	}
	if snap.Values["vllm:num_prompt_tokens_total"] != 1000 {
		t.Errorf("vllm:num_prompt_tokens_total = %v, want 1000", snap.Values["vllm:num_prompt_tokens_total"])
	}
	if snap.Values["vllm:time_to_first_token_seconds_count"] != 250 {
		t.Errorf("vllm:time_to_first_token_seconds_count = %v, want 250", snap.Values["vllm:time_to_first_token_seconds_count"])
	}
	if snap.Values["vllm:num_requests_running"] != 4 {
		t.Errorf("vllm:num_requests_running = %v, want 4", snap.Values["vllm:num_requests_running"])
	}
	if _, err := ParsePrometheusText("# only comments\n"); !errors.Is(err, ErrInvalidPrometheus) {
		t.Errorf("ParsePrometheusText() comments only error = %v, want ErrInvalidPrometheus", err)
	}
	if _, err := ParsePrometheusText("broken_metric\n"); !errors.Is(err, ErrInvalidPrometheus) {
		t.Errorf("ParsePrometheusText() missing value error = %v, want ErrInvalidPrometheus", err)
	}
}

func TestComputeCounterDelta(t *testing.T) {
	before := CounterSnapshot{Values: map[string]float64{"a_total": 10, "b_total": 5}}
	after := CounterSnapshot{Values: map[string]float64{"a_total": 14, "b_total": 2, "c_total": 1}}
	deltas, err := ComputeCounterDelta(before, after)
	if err != nil {
		t.Fatalf("ComputeCounterDelta() error = %v", err)
	}
	if len(deltas) != 3 {
		t.Fatalf("ComputeCounterDelta() len = %d, want 3, got %+v", len(deltas), deltas)
	}
	if deltas["a_total"] != 4 {
		t.Errorf("deltas[a_total] = %v, want 4", deltas["a_total"])
	}
	if deltas["b_total"] != 2 {
		t.Errorf("deltas[b_total] = %v, want 2 (counter reset policy)", deltas["b_total"])
	}
	if deltas["c_total"] != 1 {
		t.Errorf("deltas[c_total] = %v, want 1 (new series baseline)", deltas["c_total"])
	}
	bad := CounterSnapshot{Values: map[string]float64{"a_total": math.NaN()}}
	if _, err := ComputeCounterDelta(before, bad); !errors.Is(err, ErrInvalidPrometheus) {
		t.Errorf("ComputeCounterDelta() invalid value error = %v, want ErrInvalidPrometheus", err)
	}
}

func TestSummarizeSamples(t *testing.T) {
	samples := make([]HardwareSample, 0, 10)
	for i := 0; i < 10; i++ {
		sample := HardwareSample{TimestampSec: int64(i * 60)}
		sample.HostUsedGiB = float64(i + 1)
		sample.GPUUsedMiB = int64(100 * i)
		sample.TokensPerSec = float64(i + 1)
		samples = append(samples, sample)
	}
	got, err := SummarizeSamples(samples, 12)
	if err != nil {
		t.Fatalf("SummarizeSamples() error = %v", err)
	}
	if got.SampleCount != 10 {
		t.Errorf("SampleCount = %d, want 10", got.SampleCount)
	}
	if !closeTo(got.PeakHostUsedGiB, 10) {
		t.Errorf("PeakHostUsedGiB = %v, want 10", got.PeakHostUsedGiB)
	}
	if !closeTo(got.MeanHostUsedGiB, 5.5) {
		t.Errorf("MeanHostUsedGiB = %v, want 5.5", got.MeanHostUsedGiB)
	}
	if got.PeakGPUUsedMiB != 900 {
		t.Errorf("PeakGPUUsedMiB = %d, want 900", got.PeakGPUUsedMiB)
	}
	if !closeTo(got.P50TokensPerSec, 5) {
		t.Errorf("P50TokensPerSec = %v, want 5", got.P50TokensPerSec)
	}
	if !closeTo(got.P95TokensPerSec, 10) {
		t.Errorf("P95TokensPerSec = %v, want 10", got.P95TokensPerSec)
	}
	if !got.Healthy {
		t.Errorf("Healthy = false, want true for budget 12 GiB")
	}
	unhealthy, err := SummarizeSamples(samples, 8)
	if err != nil {
		t.Fatalf("SummarizeSamples() tight budget error = %v", err)
	}
	if unhealthy.Healthy {
		t.Errorf("Healthy = true, want false for budget 8 GiB")
	}
	if _, err := SummarizeSamples(nil, 16); !errors.Is(err, ErrEmptySamples) {
		t.Errorf("SummarizeSamples() empty error = %v, want ErrEmptySamples", err)
	}
}

func closeTo(got, want float64) bool {
	return math.Abs(got-want) < 1e-9
}
`
}

// addGoTier3B21B25 appends the Tier-3 B21-B25 fixtures to m.
// Pre-conditions: m is the non-nil map built by goFixtures.
// Post-conditions: no keys are removed; existing keys keep their content.
func addGoTier3B21B25(m map[string]string) {
	m["internal/b21/cache.go"] = `package b21

import "sync"

// Cache stores string values under string keys and counts reads.
// Pre-conditions: build it with NewCache before any use.
// Post-conditions: every Set is visible to a later Get for the same key.
type Cache struct {
	mu      sync.RWMutex
	items   map[string]string
	hits    int
	lastKey string
}

// NewCache allocates an empty Cache that is safe for concurrent use.
// Pre-conditions: none.
// Post-conditions: Hits reports 0 and every Get misses.
func NewCache() *Cache {
	return &Cache{items: make(map[string]string)}
}

// Set stores value under key, replacing any previous value.
// Pre-conditions: key must be non-empty.
// Post-conditions: a later Get for key reports ok true with the new value.
func (c *Cache) Set(key, value string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.items[key] = value
}

// Get returns the value stored under key together with a hit flag.
// Pre-conditions: key must be non-empty.
// Post-conditions: ok is true only when Set stored key beforehand.
func (c *Cache) Get(key string) (string, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	value, ok := c.items[key]
	if ok {
		c.hits++
		c.lastKey = key
	}
	return value, ok
}

// Hits reports how many successful reads the Cache has served.
// Pre-conditions: the Cache must originate from NewCache.
// Post-conditions: the counter is monotonic and never reset.
func (c *Cache) Hits() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.hits
}

// LastKey reports the key of the most recent successful read.
// Pre-conditions: the Cache must originate from NewCache.
// Post-conditions: the value is empty until the first hit is recorded.
func (c *Cache) LastKey() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.lastKey
}
`
	m["internal/b21/cache_test.go"] = `package b21

import (
	"strconv"
	"sync"
	"testing"
)

func TestCacheConcurrentAccess(t *testing.T) {
	c := NewCache()
	for i := 0; i < 20; i++ {
		c.Set("key-"+strconv.Itoa(i), "init")
	}

	start := make(chan struct{})
	var wg sync.WaitGroup

	for r := 0; r < 8; r++ {
		wg.Add(1)
		go func(reader int) {
			defer wg.Done()
			<-start
			for i := 0; i < 500; i++ {
				c.Get("key-" + strconv.Itoa(i%20))
			}
		}(r)
	}
	for w := 0; w < 2; w++ {
		wg.Add(1)
		go func(writer int) {
			defer wg.Done()
			<-start
			for i := 0; i < 500; i++ {
				c.Set("key-"+strconv.Itoa(i%20), strconv.Itoa(writer))
			}
		}(w)
	}
	close(start)
	wg.Wait()

	if got := c.Hits(); got < 0 {
		t.Fatalf("Hits: got %d want a non-negative counter", got)
	}
	if got := c.LastKey(); got == "" {
		t.Fatalf("LastKey: got empty key want a previously read key")
	}
}
`
	m["internal/b22/snapshot.go"] = `package b22

// History records entries in order and hands out snapshots for forks.
// Pre-conditions: build it with NewHistory so the backing slice is sized.
// Post-conditions: snapshots stay valid after further Add calls.
type History struct {
	items []string
}

// NewHistory returns an empty History pre-sized for 16 entries.
// Pre-conditions: none.
// Post-conditions: Len reports 0 and Snapshot returns an empty slice.
func NewHistory() *History {
	return &History{items: make([]string, 0, 16)}
}

// Add appends entry to the end of the history.
// Pre-conditions: entry must be non-empty.
// Post-conditions: Len grows by exactly one and entry is the last value.
func (h *History) Add(entry string) {
	h.items = append(h.items, entry)
}

// Len reports how many entries the History currently records.
// Pre-conditions: the History must originate from NewHistory.
// Post-conditions: the value equals the number of Add calls so far.
func (h *History) Len() int {
	return len(h.items)
}

// Snapshot returns the recorded entries in insertion order.
// Pre-conditions: the History must originate from NewHistory.
// Post-conditions: the result shares the backing array with the History.
func (h *History) Snapshot() []string {
	return h.items
}

// Fork returns base with extra appended as the final entry.
// Pre-conditions: base may be empty but callers must not mutate it later.
// Post-conditions: the result has len(base)+1 entries and ends with extra.
func Fork(base []string, extra string) []string {
	return append(base, extra)
}
`
	m["internal/b22/snapshot_test.go"] = `package b22

import "testing"

func TestSnapshotAliasingIsolation(t *testing.T) {
	h := NewHistory()
	h.Add("alpha")
	h.Add("beta")

	snap := h.Snapshot()
	b1 := Fork(snap, "x")
	b2 := Fork(snap, "y")

	if len(b1) != 3 || len(b2) != 3 {
		t.Fatalf("Fork: got lengths %d and %d want 3 each", len(b1), len(b2))
	}
	if b1[2] != "x" {
		t.Fatalf("Fork aliasing: b1[2]=%q want %q", b1[2], "x")
	}
	if b2[2] != "y" {
		t.Fatalf("Fork aliasing: b2[2]=%q want %q", b2[2], "y")
	}
	if h.Len() != 2 {
		t.Fatalf("Len: got %d want 2 recorded entries", h.Len())
	}
}
`
	m["internal/b23/patch.go"] = `package b23

// WorkerSpec is the persisted configuration for one worker.
// Pre-conditions: Name is non-empty and MaxRetries and TimeoutSec are positive.
// Post-conditions: the struct is copied by value when handed to ApplyPatch.
type WorkerSpec struct {
	Name       string
	MaxRetries int
	TimeoutSec int
	Enabled    bool
}

// WorkerPatch carries optional overrides for the fields of a WorkerSpec.
// Pre-conditions: a nil field means the existing value must be left alone.
// Post-conditions: a non-nil field carries the replacement value.
type WorkerPatch struct {
	Name       *string
	MaxRetries *int
	TimeoutSec *int
	Enabled    *bool
}

// ApplyPatch overlays patch on top of existing and returns the result.
// Pre-conditions: existing must be a fully populated WorkerSpec.
// Post-conditions: nil patch fields keep the corresponding existing values.
func ApplyPatch(existing WorkerSpec, patch WorkerPatch) WorkerSpec {
	updated := WorkerSpec{}
	if patch.Name != nil {
		updated.Name = *patch.Name
	}
	if patch.MaxRetries != nil {
		updated.MaxRetries = *patch.MaxRetries
	}
	if patch.TimeoutSec != nil {
		updated.TimeoutSec = *patch.TimeoutSec
	}
	if patch.Enabled != nil {
		updated.Enabled = *patch.Enabled
	}
	return updated
}
`
	m["internal/b23/patch_test.go"] = `package b23

import "testing"

func TestApplyPatchPreservesOmittedFields(t *testing.T) {
	existing := WorkerSpec{Name: "dispatcher", MaxRetries: 4, TimeoutSec: 30, Enabled: true}
	timeout := 90

	updated := ApplyPatch(existing, WorkerPatch{TimeoutSec: &timeout})

	if updated.TimeoutSec != 90 {
		t.Fatalf("ApplyPatch: TimeoutSec=%d want 90", updated.TimeoutSec)
	}
	if updated.Name != existing.Name {
		t.Fatalf("ApplyPatch: Name=%q want %q", updated.Name, existing.Name)
	}
	if updated.MaxRetries != existing.MaxRetries {
		t.Fatalf("ApplyPatch: MaxRetries=%d want %d", updated.MaxRetries, existing.MaxRetries)
	}
	if updated.Enabled != existing.Enabled {
		t.Fatalf("ApplyPatch: Enabled=%v want %v", updated.Enabled, existing.Enabled)
	}
}
`
	m["internal/b24/runner.go"] = `package b24

import (
	"context"
	"sync"
)

// Dispatch runs every task in its own goroutine and reports the first error.
// Pre-conditions: ctx must be non-nil and every task must eventually return.
// Post-conditions: nil is returned only when all tasks reported no error.
func Dispatch(ctx context.Context, tasks []func(context.Context) error) error {
	var wg sync.WaitGroup
	errCh := make(chan error)

	for _, task := range tasks {
		wg.Add(1)
		go func(fn func(context.Context) error) {
			defer wg.Done()
			if err := fn(ctx); err != nil {
				errCh <- err
			}
		}(task)
	}

	var firstErr error
	select {
	case err := <-errCh:
		firstErr = err
	case <-ctx.Done():
		firstErr = ctx.Err()
	}

	wg.Wait()
	return firstErr
}
`
	m["internal/b24/runner_test.go"] = `package b24

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestDispatchDoesNotDeadlockOnCancel(t *testing.T) {
	taskErr := errors.New("task failed")
	tasks := make([]func(context.Context) error, 0, 4)
	for i := 0; i < 4; i++ {
		tasks = append(tasks, func(context.Context) error { return taskErr })
	}

	done := make(chan error, 1)
	go func() {
		done <- Dispatch(context.Background(), tasks)
	}()

	select {
	case err := <-done:
		if err == nil {
			t.Fatalf("Dispatch: got nil error want %v", taskErr)
		}
	case <-time.After(250 * time.Millisecond):
		t.Fatalf("Dispatch: deadlocked after 250ms with 4 failing tasks")
	}
}
`
	m["internal/b25/ratelimit.go"] = `package b25

import "time"

// Limiter admits a bounded number of events inside a sliding time window.
// Pre-conditions: build it with NewLimiter using a positive limit and window.
// Post-conditions: no window holds more than limit admitted events.
type Limiter struct {
	limit  int
	window time.Duration
	events []time.Time
}

// NewLimiter returns a Limiter admitting limit events per window.
// Pre-conditions: limit and window must both be positive.
// Post-conditions: the returned Limiter holds no recorded events yet.
func NewLimiter(limit int, window time.Duration) *Limiter {
	return &Limiter{limit: limit, window: window, events: make([]time.Time, 0, limit)}
}

// Allow reports whether an event at now fits inside the sliding window.
// Pre-conditions: now must never move backwards between calls.
// Post-conditions: true is returned only when spare budget was available.
func (l *Limiter) Allow(now time.Time) bool {
	cutoff := now.Add(-l.window)
	kept := l.events[:0]
	for _, ts := range l.events {
		if ts.Before(cutoff) {
			continue
		}
		kept = append(kept, ts)
	}
	l.events = kept

	if len(l.events) > l.limit {
		return false
	}
	l.events = append(l.events, now)
	return true
}

// Pending reports how many admitted events are still remembered.
// Pre-conditions: the Limiter must originate from NewLimiter.
// Post-conditions: the value never exceeds limit plus any slack bug.
func (l *Limiter) Pending() int {
	return len(l.events)
}
`
	m["internal/b25/ratelimit_test.go"] = `package b25

import (
	"testing"
	"time"
)

func TestLimiterBoundaryConditions(t *testing.T) {
	t0 := time.Date(2026, time.March, 1, 12, 0, 0, 0, time.UTC)
	l := NewLimiter(3, time.Second)

	for i := 0; i < 3; i++ {
		if !l.Allow(t0.Add(time.Duration(i) * time.Millisecond)) {
			t.Fatalf("Allow: event %d rejected, want allowed below limit 3", i)
		}
	}
	if l.Allow(t0.Add(500 * time.Millisecond)) {
		t.Fatalf("Allow: 4th event admitted, want rejection at limit 3")
	}
	if !l.Allow(t0.Add(time.Second)) {
		t.Fatalf("Allow: event at exact window edge rejected, want allowed after full window")
	}
	if got := l.Pending(); got < 0 {
		t.Fatalf("Pending: got %d want a non-negative count", got)
	}
}
`
}
