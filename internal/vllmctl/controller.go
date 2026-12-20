package vllmctl

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/paulojauregui/spark-model-eval/internal/manifest"
)

// DefaultProductionService is the systemd unit hosting the always-on production
// workload when no explicit service is supplied.
//
// Pre-conditions: none; this is a compile-time constant.
// Post-conditions: callers omitting a service name resolve to this value, so
// production teardown and restore always target the same unit.
const DefaultProductionService = "vllm-qwen38.service"

// DefaultPollInterval is the delay between successive health probes issued while
// waiting for a workload to become ready.
//
// Pre-conditions: none; this is a compile-time constant.
// Post-conditions: a zero ProfileController.PollInterval behaves as if set to
// this value, bounding probe load at two requests per second.
const DefaultPollInterval = 2 * time.Second

// Sentinel errors reported by the profile controller. Failures are wrapped, not
// replaced, so callers classify them with errors.Is and keep cause detail.
//
// Pre-conditions: none; these values are immutable package-level sentinels.
// Post-conditions: every error returned by this package satisfies exactly one of
// these sentinels, or wraps a lower-level runner or prober failure.
var (
	// ErrInvalidController reports a ProfileController that is not usable.
	//
	// Pre-conditions: returned when Runner is nil, Prober is nil, or HealthURL is
	// blank.
	// Post-conditions: no command ran and no probe was issued, so host state is
	// unchanged.
	ErrInvalidController = errors.New("vllmctl: invalid profile controller configuration")

	// ErrInvalidProfileActivation reports a ModelProfile that cannot be activated.
	//
	// Pre-conditions: returned when p.Validate() fails, when neither the systemd
	// path nor the Compose path is fully specified, or when an identifier holds
	// unsafe shell metacharacters.
	// Post-conditions: no command ran and no probe was issued, so host state is
	// unchanged.
	ErrInvalidProfileActivation = errors.New("vllmctl: invalid model profile for activation")

	// ErrProfileActivationFailed reports a failure stopping or starting the
	// workloads required to activate a profile.
	//
	// Pre-conditions: returned only after controller and profile validation
	// succeeded and a CommandRunner invocation reported a failure.
	// Post-conditions: the host may be partially transitioned and production may
	// already be stopped; callers should restore production.
	ErrProfileActivationFailed = errors.New("vllmctl: profile activation failed")

	// ErrHealthCheckTimeout reports that HealthURL never returned HTTP 200.
	//
	// Pre-conditions: returned when polling exhausts the available time or ctx is
	// cancelled before an HTTP 200 response is observed.
	// Post-conditions: the started workload remains running but is not ready to
	// serve; this package performs no rollback.
	ErrHealthCheckTimeout = errors.New("vllmctl: health check timed out")

	// ErrRestoreFailed reports a failure returning the host to production.
	//
	// Pre-conditions: returned when controller validation fails or a
	// CommandRunner invocation during teardown or production start fails.
	// Post-conditions: the host may be left with no workload running; production
	// is not guaranteed to be active.
	ErrRestoreFailed = errors.New("vllmctl: production restore failed")
)

// CommandRunner executes one shell command string on the target host and returns
// its combined output.
//
// Pre-conditions: ctx must be non-nil; command must already be validated as safe
// to hand to a shell and contain no unquoted user input.
// Post-conditions: on success the command exited zero and the string holds its
// captured output; on failure the error describes a non-zero exit or execution
// fault and the output may be partial.
type CommandRunner interface {
	Run(ctx context.Context, command string) (string, error)
}

// HTTPProber issues a single HTTP GET and reports the status code and body,
// without blocking on retries.
//
// Pre-conditions: ctx must be non-nil; url must be an absolute http or https URL.
// Post-conditions: when err is nil status is the response code and body holds the
// (possibly truncated) payload; transport faults are reported via err with a zero
// status and empty body.
type HTTPProber interface {
	Get(ctx context.Context, url string) (int, string, error)
}

// HTTPClientProber is the production HTTPProber backed by net/http.
//
// Pre-conditions: Client must be non-nil before Get is called and must carry a
// Timeout or be driven by a cancellable context.
// Post-conditions: the type holds no mutable state, so one instance is safe for
// concurrent use by multiple controllers.
type HTTPClientProber struct {
	Client *http.Client // Client performs the underlying requests.
}

// maxProberBodyBytes bounds the payload read by Get at 1 MiB so a misconfigured
// HealthURL cannot exhaust memory through an unbounded response body.
//
// Pre-conditions: none; this is a compile-time constant.
// Post-conditions: Get never retains more than this many bytes of a response body.
const maxProberBodyBytes = 1 << 20

// Get performs one HTTP GET against url.
//
// Pre-conditions: p and p.Client must be non-nil; ctx must be non-nil; url must
// be an absolute http or https URL.
// Post-conditions: a nil p or p.Client yields 0, "", and an ErrInvalidController
// wrapped error without issuing a request. Otherwise the response status and at
// most maxProberBodyBytes bytes of body are returned for any HTTP reply, and a
// non-nil error with 0 and "" is returned for request-build, transport, or read
// faults including ctx cancellation. The response body is always closed.
func (p *HTTPClientProber) Get(ctx context.Context, url string) (int, string, error) {
	if p == nil || p.Client == nil {
		return 0, "", fmt.Errorf("%w: HTTPClientProber.Client must not be nil", ErrInvalidController)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, "", err
	}
	resp, err := p.Client.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(io.LimitReader(resp.Body, maxProberBodyBytes))
	if err != nil {
		return 0, "", err
	}
	return resp.StatusCode, string(data), nil
}

// ProfileController transitions a host between the production workload and a
// single model profile, gating every transition on a health check.
//
// Pre-conditions: Runner and Prober must be non-nil and HealthURL must be a
// non-blank absolute URL; every ComposeDirs entry must be an existing directory
// when Compose teardown is expected. A zero PollInterval means
// DefaultPollInterval and a blank ProductionService means
// DefaultProductionService.
// Post-conditions: the type holds no mutable state, so a controller is safe for
// concurrent use provided its Runner and Prober are. The at-most-one-workload
// invariant is enforced by the stop-then-start ordering of ActivateProfile and
// RestoreProduction, never by field state.
type ProfileController struct {
	Runner            CommandRunner // Runner executes systemctl and docker compose commands.
	Prober            HTTPProber    // Prober polls HealthURL until the workload reports readiness.
	HealthURL         string        // HealthURL is the absolute readiness endpoint of the running workload.
	PollInterval      time.Duration // PollInterval is the delay between probes; zero means DefaultPollInterval.
	ProductionService string        // ProductionService is the unit stopped before activation and started on restore; blank means DefaultProductionService.
	ComposeDirs       []string      // ComposeDirs are directories whose Compose profiles are stopped before a new workload starts.
}

// isSafeShellToken reports whether s is safe to interpolate unquoted into a shell
// command line.
//
// Pre-conditions: none; s may be any string, including the empty string.
// Post-conditions: true is returned exactly when s is non-empty and every rune is
// ASCII alphanumeric or one of '-', '_', '.', '/', ':', '@', '+'; that set rejects
// whitespace, control characters, quotes, ';', '&', '|', '$', backticks,
// parentheses, and glob characters. The check is pure and mutates nothing.
func isSafeShellToken(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9':
		case r == '-' || r == '_' || r == '.' || r == '/' || r == ':' || r == '@' || r == '+':
		default:
			return false
		}
	}
	return true
}

// dedupeNonEmptyDirs normalises a list of Compose directories for teardown.
//
// Pre-conditions: dirs may be nil and may hold blank or duplicated entries; extra
// may be any string.
// Post-conditions: the result holds the trimmed non-empty entries of dirs in
// first-seen order with duplicates removed, followed by the trimmed extra when it
// is non-empty and not already present. The input slice is never mutated, and nil
// dirs with blank extra yield an empty result.
func dedupeNonEmptyDirs(dirs []string, extra string) []string {
	seen := make(map[string]struct{}, len(dirs)+1)
	out := make([]string, 0, len(dirs)+1)
	for _, d := range dirs {
		trimmed := strings.TrimSpace(d)
		if trimmed == "" {
			continue
		}
		if _, dup := seen[trimmed]; dup {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	if trimmed := strings.TrimSpace(extra); trimmed != "" {
		if _, dup := seen[trimmed]; !dup {
			out = append(out, trimmed)
		}
	}
	return out
}

// validateConfig reports whether c is usable to drive a host transition.
//
// Pre-conditions: none; c may be nil.
// Post-conditions: nil is returned exactly when c, c.Runner, and c.Prober are
// non-nil and c.HealthURL is non-blank; otherwise an ErrInvalidController wrapped
// error is returned, and no command or probe is ever issued by this helper.
func (c *ProfileController) validateConfig() error {
	switch {
	case c == nil:
		return fmt.Errorf("%w: controller must not be nil", ErrInvalidController)
	case c.Runner == nil:
		return fmt.Errorf("%w: Runner must not be nil", ErrInvalidController)
	case c.Prober == nil:
		return fmt.Errorf("%w: Prober must not be nil", ErrInvalidController)
	case strings.TrimSpace(c.HealthURL) == "":
		return fmt.Errorf("%w: HealthURL must not be blank", ErrInvalidController)
	}
	return nil
}

// ActivateProfile stops the production workload and running Compose profiles,
// starts the workload described by p, and blocks until it is healthy.
//
// Pre-conditions: ctx must be non-nil; c.Runner and c.Prober must be non-nil;
// c.HealthURL must be non-blank; p.Validate() must succeed; and either
// p.SystemdService is non-blank or p.ComposeDir, p.ComposeProfile and
// p.ContainerName are all non-blank. Identifiers and directories must contain no
// unsafe shell metacharacters. Zero c.PollInterval means DefaultPollInterval and
// blank c.ProductionService means DefaultProductionService.
// Post-conditions: on success the production service and the Compose profiles in
// c.ComposeDirs (plus p.ComposeDir when p.SystemdService is blank) are stopped,
// exactly one of `systemctl start <p.SystemdService>` or `cd <p.ComposeDir> &&
// docker compose --profile <p.ComposeProfile> up -d <p.ContainerName>` has been
// issued, and c.HealthURL returned HTTP 200. Failures wrap
// ErrInvalidController/ErrInvalidProfileActivation when validation failed before
// any command ran, ErrProfileActivationFailed when a stop or start command
// failed, or ErrHealthCheckTimeout when readiness was never observed or ctx was
// cancelled. Partial teardown may have occurred, so callers should then call
// RestoreProduction.
func (c *ProfileController) ActivateProfile(ctx context.Context, p manifest.ModelProfile) error {
	if err := c.validateConfig(); err != nil {
		return err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := p.Validate(); err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidProfileActivation, err)
	}

	systemdSvc := strings.TrimSpace(p.SystemdService)
	composeDir := strings.TrimSpace(p.ComposeDir)
	composeProfile := strings.TrimSpace(p.ComposeProfile)
	containerName := strings.TrimSpace(p.ContainerName)

	if systemdSvc == "" && (composeDir == "" || composeProfile == "" || containerName == "") {
		return fmt.Errorf("%w: requires systemd_service or compose_dir, compose_profile, and container_name", ErrInvalidProfileActivation)
	}

	prodSvc := strings.TrimSpace(c.ProductionService)
	if prodSvc == "" {
		prodSvc = DefaultProductionService
	}

	extraDir := ""
	if systemdSvc == "" {
		extraDir = composeDir
	}
	stopDirs := dedupeNonEmptyDirs(c.ComposeDirs, extraDir)

	identifiers := append([]string{prodSvc}, stopDirs...)
	if systemdSvc != "" {
		identifiers = append(identifiers, systemdSvc)
	} else {
		identifiers = append(identifiers, composeDir, composeProfile, containerName)
	}
	for _, id := range identifiers {
		if !isSafeShellToken(id) {
			return fmt.Errorf("%w: unsafe shell identifier", ErrInvalidProfileActivation)
		}
	}

	if _, err := c.Runner.Run(ctx, fmt.Sprintf("systemctl stop %s", prodSvc)); err != nil {
		return fmt.Errorf("%w: %v", ErrProfileActivationFailed, err)
	}
	if systemdSvc != "" && systemdSvc != prodSvc {
		if _, err := c.Runner.Run(ctx, fmt.Sprintf("systemctl stop %s", systemdSvc)); err != nil {
			return fmt.Errorf("%w: %v", ErrProfileActivationFailed, err)
		}
	}
	for _, dir := range stopDirs {
		cmd := fmt.Sprintf("cd %s && docker compose --profile '*' down --remove-orphans", dir)
		if _, err := c.Runner.Run(ctx, cmd); err != nil {
			return fmt.Errorf("%w: %v", ErrProfileActivationFailed, err)
		}
	}

	if systemdSvc != "" {
		if _, err := c.Runner.Run(ctx, fmt.Sprintf("systemctl start %s", systemdSvc)); err != nil {
			return fmt.Errorf("%w: %v", ErrProfileActivationFailed, err)
		}
	} else {
		cmd := fmt.Sprintf("cd %s && docker compose --profile %s up -d %s", composeDir, composeProfile, containerName)
		if _, err := c.Runner.Run(ctx, cmd); err != nil {
			return fmt.Errorf("%w: %v", ErrProfileActivationFailed, err)
		}
	}

	return c.waitForHealthy(ctx)
}

// RestoreProduction stops evaluation workloads and returns the host to the
// production systemd service, blocking until the service is healthy.
//
// Pre-conditions: ctx must be non-nil; c.Runner and c.Prober must be non-nil;
// c.HealthURL must be non-blank; systemdService must contain no unsafe shell
// metacharacters, and when it is blank c.ProductionService must resolve, else
// DefaultProductionService is used. Zero c.PollInterval means
// DefaultPollInterval.
// Post-conditions: on success the Compose profiles in c.ComposeDirs are stopped,
// `systemctl start <service>` has been issued with service equal to
// systemdService, c.ProductionService, or DefaultProductionService in that
// precedence order, and c.HealthURL returned HTTP 200. Failures wrap
// ErrInvalidController for invalid configuration, or ErrRestoreFailed for a
// failed command or a health check that timed out or saw ctx cancelled;
// production is not guaranteed to be active afterwards.
func (c *ProfileController) RestoreProduction(ctx context.Context, systemdService string) error {
	if err := c.validateConfig(); err != nil {
		return err
	}
	if ctx == nil {
		ctx = context.Background()
	}

	svc := strings.TrimSpace(systemdService)
	if svc == "" {
		svc = strings.TrimSpace(c.ProductionService)
	}
	if svc == "" {
		svc = DefaultProductionService
	}
	stopDirs := dedupeNonEmptyDirs(c.ComposeDirs, "")

	if !isSafeShellToken(svc) {
		return fmt.Errorf("%w: unsafe shell identifier", ErrInvalidProfileActivation)
	}
	for _, dir := range stopDirs {
		if !isSafeShellToken(dir) {
			return fmt.Errorf("%w: unsafe shell identifier", ErrInvalidProfileActivation)
		}
	}

	for _, dir := range stopDirs {
		cmd := fmt.Sprintf("cd %s && docker compose --profile '*' down --remove-orphans", dir)
		if _, err := c.Runner.Run(ctx, cmd); err != nil {
			return fmt.Errorf("%w: %v", ErrRestoreFailed, err)
		}
	}
	if _, err := c.Runner.Run(ctx, fmt.Sprintf("systemctl start %s", svc)); err != nil {
		return fmt.Errorf("%w: %v", ErrRestoreFailed, err)
	}
	if err := c.waitForHealthy(ctx); err != nil {
		return fmt.Errorf("%w: %w", ErrRestoreFailed, err)
	}
	return nil
}

// waitForHealthy polls HealthURL until it answers HTTP 200 or ctx ends.
//
// Pre-conditions: c and c.Prober must be non-nil, c.HealthURL must be non-blank,
// and ctx must be non-nil. A zero or negative c.PollInterval means
// DefaultPollInterval.
// Post-conditions: nil is returned as soon as a probe reports HTTP 200. Otherwise,
// once ctx is cancelled or its deadline passes, an error wrapping
// ErrHealthCheckTimeout and the ctx fault is returned. A transient probe error or
// non-200 status only delays the next attempt, and no command is ever issued.
func (c *ProfileController) waitForHealthy(ctx context.Context) error {
	if ctx.Err() != nil {
		return fmt.Errorf("%w: %w", ErrHealthCheckTimeout, ctx.Err())
	}
	interval := c.PollInterval
	if interval <= 0 {
		interval = DefaultPollInterval
	}
	for {
		status, _, err := c.Prober.Get(ctx, c.HealthURL)
		if err == nil && status == http.StatusOK {
			return nil
		}
		if ctx.Err() != nil {
			return fmt.Errorf("%w: %w", ErrHealthCheckTimeout, ctx.Err())
		}
		timer := time.NewTimer(interval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return fmt.Errorf("%w: %w", ErrHealthCheckTimeout, ctx.Err())
		case <-timer.C:
		}
	}
}
