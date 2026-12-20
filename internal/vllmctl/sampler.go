package vllmctl

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path"
	"strconv"
	"strings"
	"time"
)

// Command strings issued by HardwareSampler. They are declared here so the
// production code owns the exact verbs the harness asserts on.
//
// Pre-conditions: none; these are compile-time constants.
// Post-conditions: SampleOnce issues sampleCmdMeminfo first and sampleCmdNvidia
// second, matching the command strings the test fixtures replay.
const (
	sampleCmdMeminfo = "cat /proc/meminfo"
	sampleCmdNvidia  = "nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv,noheader,nounits"
)

// Unit conversions and textual tokens recognized in /proc/meminfo and the
// nvidia-smi compute-apps CSV.
//
// Pre-conditions: none; these are compile-time constants.
// Post-conditions: kB convert to MiB by dividing by meminfoKiBPerMiB and to GiB
// by dividing by meminfoKiBPerGiB; gpuMemoryMiBSuffix is the optional unit
// suffix stripped before parsing a GPU memory value.
const (
	meminfoKiBPerMiB   = 1024.0
	meminfoKiBPerGiB   = 1024.0 * 1024.0
	gpuMemoryMiBSuffix = "MiB"
	engineCoreToken    = "VLLM::EngineCore"
	python3Exact       = "python3"
	python3Prefix      = "python3."
	processNameHeader  = "process_name"
)

// gpuMemorySentinels are the nvidia-smi placeholders that mean "no readable
// memory value" and therefore contribute 0 MiB.
//
// Pre-conditions: none; this is a package-level immutable table.
// Post-conditions: isGPUMemorySentinel reports membership using a
// case-insensitive comparison against exactly these three tokens.
var gpuMemorySentinels = []string{"[N/A]", "N/A", "[Not Supported]"}

// DefaultSampleInterval is the sampling period used by HardwareSampler.Run when
// HardwareSampler.Interval is unset (zero).
//
// Pre-conditions: none; this is a package-level constant.
// Post-conditions: always exactly one second (time.Second).
const DefaultSampleInterval = time.Second

// OOMMinAvailableGiB is the memory-available threshold, in GiB, below which a
// run is considered to be heading toward an out-of-memory condition.
//
// Pre-conditions: none; this is a package-level constant.
// Post-conditions: always 1.0 GiB and is the comparison bound used for the
// HardwareSummary.MinMemAvailableGiB field.
const OOMMinAvailableGiB = 1.0

// OOMSwapDeltaThresholdMiB is the swap-growth threshold, in MiB, at or above
// which a run is considered to be thrashing and heading toward OOM.
//
// Pre-conditions: none; this is a package-level constant.
// Post-conditions: always 4096.0 MiB and is the comparison bound used for the
// HardwareSummary.MaxSwapDeltaMiB field.
const OOMSwapDeltaThresholdMiB = 4096.0

// Sentinel errors reported by this file. Callers may compare with
// errors.Is to classify failures without string matching.
//
// Pre-conditions: none; these are package-level values.
// Post-conditions: each error is a distinct immutable sentinel whose message is
// prefixed with "vllmctl:" for identification in aggregated logs.
var (
	// ErrMalformedMeminfo is returned when /proc/meminfo text cannot be parsed
	// into the required memory fields.
	//
	// Pre-conditions: none; this is a package-level sentinel.
	// Post-conditions: returned by ParseHardwareSample when MemTotal or
	// MemAvailable is missing/unparsable/out of range, or when exactly one of
	// SwapTotal and SwapFree is present, or when SwapFree > SwapTotal.
	ErrMalformedMeminfo = errors.New("vllmctl: malformed /proc/meminfo")

	// ErrMalformedNvidiaSMI is returned when nvidia-smi compute-apps CSV text
	// cannot be parsed.
	//
	// Pre-conditions: none; this is a package-level sentinel.
	// Post-conditions: returned by ParseHardwareSample when a non-blank,
	// non-header CSV line is malformed or carries a non-numeric, non-sentinel
	// memory value.
	ErrMalformedNvidiaSMI = errors.New("vllmctl: malformed nvidia-smi output")

	// ErrInvalidContentionInput is returned when ContentionFactor receives
	// non-finite or non-positive durations.
	//
	// Pre-conditions: none; this is a package-level sentinel.
	// Post-conditions: returned by ContentionFactor whenever either argument is
	// NaN, +/-Inf, or <= 0.
	ErrInvalidContentionInput = errors.New("vllmctl: invalid contention duration")

	// ErrInvalidSampler is returned when a HardwareSampler is unusable.
	//
	// Pre-conditions: none; this is a package-level sentinel.
	// Post-conditions: returned by HardwareSampler.SampleOnce and
	// HardwareSampler.Run when the receiver is nil or its Runner is nil.
	ErrInvalidSampler = errors.New("vllmctl: invalid hardware sampler configuration")
)

// HardwareSample is a single point-in-time snapshot of host memory and the GPU
// memory attributed to vLLM engine-core processes.
//
// Pre-conditions: values originate from ParseHardwareSample or an equivalent
// producer; MemAvailableGiB is within [0, MemTotalGiB] and the swap and GPU
// fields are non-negative.
// Post-conditions: the struct is a pure value type with JSON tags for the
// snake_case wire format, and it is safe to copy concurrently once produced.
type HardwareSample struct {
	TimestampUnixMs  int64   `json:"timestamp_unix_ms"`
	Step             int64   `json:"step"`
	MemTotalGiB      float64 `json:"mem_total_gib"`
	MemUsedGiB       float64 `json:"mem_used_gib"`
	MemAvailableGiB  float64 `json:"mem_available_gib"`
	SwapUsedMiB      float64 `json:"swap_used_mib"`
	EngineCoreGPUMiB float64 `json:"engine_core_gpu_mib"`
}

// HardwareSummary aggregates a slice of HardwareSample values into the
// diagnostics reported for a single evaluation run.
//
// Pre-conditions: the summary is produced by SummarizeHardware from a sample
// slice; an empty slice yields the zero value with OOMDetected false.
// Post-conditions: the struct is a pure value type with JSON tags for the
// snake_case wire format, and its fields are monotone aggregates (max/min) of
// the input samples rather than instantaneous readings.
type HardwareSummary struct {
	Samples              int     `json:"samples"`
	PeakMemUsedGiB       float64 `json:"peak_mem_used_gib"`
	MinMemAvailableGiB   float64 `json:"min_mem_available_gib"`
	MaxSwapDeltaMiB      float64 `json:"max_swap_delta_mib"`
	PeakEngineCoreGPUMiB float64 `json:"peak_engine_core_gpu_mib"`
	OOMDetected          bool    `json:"oom_detected"`
}

// HardwareSampler collects HardwareSample values by shelling out through a
// CommandRunner at a fixed cadence.
//
// Pre-conditions: Runner must be non-nil for SampleOnce and Run to proceed;
// Interval <= 0 means "use DefaultSampleInterval".
// Post-conditions: the struct holds no internal mutable state beyond its
// configuration, so a single value may be shared by multiple goroutines.
type HardwareSampler struct {
	Runner   CommandRunner
	Interval time.Duration
}

// ParseHardwareSample converts raw /proc/meminfo text and nvidia-smi
// compute-apps CSV output into a HardwareSample.
//
// Pre-conditions: procMeminfo is the verbatim contents of /proc/meminfo with
// "Name: Value kB" lines; it must contain MemTotal and MemAvailable with
// MemTotal > 0 and 0 <= MemAvailable <= MemTotal. SwapTotal and SwapFree are
// optional but, if exactly one is present, the input is malformed; when both
// are present 0 <= SwapFree <= SwapTotal. kB are converted to GiB by dividing
// by (1024*1024) and to MiB by dividing by 1024, with
// MemUsedGiB = MemTotalGiB - MemAvailableGiB and
// SwapUsedMiB = (SwapTotalKB - SwapFreeKB) / 1024. nvidiaSmiProcessesCSV holds
// "process_name, used_gpu_memory [MiB]" lines; blank lines and an optional
// "process_name,..." header are skipped, "[N/A]", "N/A" and
// "[Not Supported]" count as 0 MiB, and lines are summed when the process name
// contains "VLLM::EngineCore" or the executable basename equals "python3" or
// starts with "python3.". step and tsMs are caller-supplied labels.
// Post-conditions: on success returns a HardwareSample with Step == step,
// TimestampUnixMs == tsMs, the derived memory/swap fields and the summed
// EngineCoreGPUMiB, and a nil error. Returns zero HardwareSample{} with
// ErrMalformedMeminfo for bad meminfo input and zero HardwareSample{} with
// ErrMalformedNvidiaSMI for malformed CSV lines or unparsable memory values.
func ParseHardwareSample(procMeminfo string, nvidiaSmiProcessesCSV string, step int64, tsMs int64) (HardwareSample, error) {
	memTotalKB, memAvailableKB, swapUsedMiB, err := parseMeminfoKibibytes(procMeminfo)
	if err != nil {
		return HardwareSample{}, err
	}
	engineCoreGPUMiB, err := parseEngineCoreGPUMiB(nvidiaSmiProcessesCSV)
	if err != nil {
		return HardwareSample{}, err
	}
	memTotalGiB := memTotalKB / meminfoKiBPerGiB
	memAvailableGiB := memAvailableKB / meminfoKiBPerGiB
	return HardwareSample{
		TimestampUnixMs:  tsMs,
		Step:             step,
		MemTotalGiB:      memTotalGiB,
		MemUsedGiB:       memTotalGiB - memAvailableGiB,
		MemAvailableGiB:  memAvailableGiB,
		SwapUsedMiB:      swapUsedMiB,
		EngineCoreGPUMiB: engineCoreGPUMiB,
	}, nil
}

// parseMeminfoKibibytes scans /proc/meminfo text and returns the required
// MemTotal and MemAvailable values in kB plus the derived swap usage in MiB.
//
// Pre-conditions: procMeminfo holds "Name: Value kB" lines, one per line, with
// optional blank or whitespace-only lines. MemTotal must be present and > 0 and
// MemAvailable must be present and within [0, MemTotal]. SwapTotal and SwapFree
// are optional but must appear together, with SwapFree <= SwapTotal.
// Post-conditions: on success memTotalKB > 0, 0 <= memAvailableKB <= memTotalKB,
// swapUsedMiB >= 0, and the error is nil; swapUsedMiB is 0 when neither swap key
// appeared. Any missing, unparsable, negative, NaN or Inf value returns 0/0/0
// with an error wrapping ErrMalformedMeminfo. Unknown keys are ignored and the
// input string is never mutated.
func parseMeminfoKibibytes(procMeminfo string) (memTotalKB, memAvailableKB, swapUsedMiB float64, err error) {
	var (
		seenTotal, seenAvail, seenSwapTotal, seenSwapFree bool
		swapTotalKB, swapFreeKB                           float64
	)
	for _, line := range strings.Split(procMeminfo, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		key, rest, found := strings.Cut(line, ":")
		if !found {
			continue
		}
		switch strings.TrimSpace(key) {
		case "MemTotal":
			if memTotalKB, err = parseMeminfoValue(rest); err != nil {
				return 0, 0, 0, err
			}
			seenTotal = true
		case "MemAvailable":
			if memAvailableKB, err = parseMeminfoValue(rest); err != nil {
				return 0, 0, 0, err
			}
			seenAvail = true
		case "SwapTotal":
			if swapTotalKB, err = parseMeminfoValue(rest); err != nil {
				return 0, 0, 0, err
			}
			seenSwapTotal = true
		case "SwapFree":
			if swapFreeKB, err = parseMeminfoValue(rest); err != nil {
				return 0, 0, 0, err
			}
			seenSwapFree = true
		}
	}
	if !seenTotal || !seenAvail || memTotalKB <= 0 || memAvailableKB < 0 || memAvailableKB > memTotalKB {
		return 0, 0, 0, fmt.Errorf("%w: MemTotal=%v (seen %v) MemAvailable=%v (seen %v)",
			ErrMalformedMeminfo, memTotalKB, seenTotal, memAvailableKB, seenAvail)
	}
	switch {
	case !seenSwapTotal && !seenSwapFree:
		swapUsedMiB = 0
	case seenSwapTotal != seenSwapFree || swapFreeKB > swapTotalKB:
		return 0, 0, 0, fmt.Errorf("%w: SwapTotal=%v (seen %v) SwapFree=%v (seen %v)",
			ErrMalformedMeminfo, swapTotalKB, seenSwapTotal, swapFreeKB, seenSwapFree)
	default:
		swapUsedMiB = (swapTotalKB - swapFreeKB) / meminfoKiBPerMiB
	}
	return memTotalKB, memAvailableKB, swapUsedMiB, nil
}

// parseMeminfoValue reads the first whitespace-delimited field of a meminfo
// value remainder as a non-negative finite kB quantity.
//
// Pre-conditions: rest is the text following the ':' of a meminfo line, e.g.
// "  134217728 kB"; it may carry surrounding whitespace.
// Post-conditions: returns the parsed value in kB, or 0 with an error wrapping
// ErrMalformedMeminfo when the field is missing, non-numeric, negative, NaN or
// +/-Inf.
func parseMeminfoValue(rest string) (float64, error) {
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return 0, fmt.Errorf("%w: missing value", ErrMalformedMeminfo)
	}
	value, parseErr := strconv.ParseFloat(fields[0], 64)
	if parseErr != nil || math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
		return 0, fmt.Errorf("%w: bad kB value %q", ErrMalformedMeminfo, fields[0])
	}
	return value, nil
}

// parseEngineCoreGPUMiB sums the GPU memory of vLLM engine-core and python3
// processes listed in nvidia-smi compute-apps CSV output.
//
// Pre-conditions: nvidiaSmiProcessesCSV holds "process_name, used_gpu_memory"
// lines, optionally preceded by a "process_name,..." header and optionally
// containing blank lines. Each data line carries exactly two comma-separated
// fields, and the memory field is either a numeric value with an optional "MiB"
// suffix or one of the "[N/A]", "N/A", "[Not Supported]" sentinels.
// Post-conditions: returns the non-negative sum, in MiB, of every line accepted
// by isVLLMOrPython3Process, and a nil error. Returns 0 with an error wrapping
// ErrMalformedNvidiaSMI when a data line lacks exactly two fields, carries an
// empty memory field, or holds a non-numeric, negative, NaN or +/-Inf memory
// value. The input string is never mutated.
func parseEngineCoreGPUMiB(nvidiaSmiProcessesCSV string) (float64, error) {
	var total float64
	for _, line := range strings.Split(nvidiaSmiProcessesCSV, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) != 2 {
			return 0, fmt.Errorf("%w: expected 2 fields, got %d in %q", ErrMalformedNvidiaSMI, len(parts), line)
		}
		procName := strings.TrimSpace(parts[0])
		memField := strings.TrimSpace(parts[1])
		if strings.EqualFold(procName, processNameHeader) {
			continue
		}
		if memField == "" {
			return 0, fmt.Errorf("%w: empty memory field for process %q", ErrMalformedNvidiaSMI, procName)
		}
		memMiB, err := parseGpuMemoryMiB(memField)
		if err != nil {
			return 0, err
		}
		if isVLLMOrPython3Process(procName) {
			total += memMiB
		}
	}
	return total, nil
}

// parseGpuMemoryMiB converts one nvidia-smi used_gpu_memory field into MiB.
//
// Pre-conditions: memField is a trimmed, non-empty memory field, either a
// sentinel token or a numeric value with an optional trailing "MiB" unit.
// Post-conditions: returns 0 for a sentinel token, otherwise the parsed value;
// returns 0 with an error wrapping ErrMalformedNvidiaSMI for a non-numeric,
// negative, NaN or +/-Inf value.
func parseGpuMemoryMiB(memField string) (float64, error) {
	for _, sentinel := range gpuMemorySentinels {
		if strings.EqualFold(memField, sentinel) {
			return 0, nil
		}
	}
	numeric := memField
	if len(numeric) >= len(gpuMemoryMiBSuffix) &&
		strings.EqualFold(numeric[len(numeric)-len(gpuMemoryMiBSuffix):], gpuMemoryMiBSuffix) {
		numeric = numeric[:len(numeric)-len(gpuMemoryMiBSuffix)]
	}
	numeric = strings.TrimSpace(numeric)
	value, err := strconv.ParseFloat(numeric, 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
		return 0, fmt.Errorf("%w: bad memory value %q", ErrMalformedNvidiaSMI, memField)
	}
	return value, nil
}

// isVLLMOrPython3Process reports whether a process name belongs to the workload
// whose GPU memory should be attributed to the engine core.
//
// Pre-conditions: procName is a trimmed process_name field as reported by
// nvidia-smi; it may use Windows backslash separators.
// Post-conditions: returns true iff procName contains "VLLM::EngineCore", or its
// executable basename equals "python3" or starts with "python3."; all other
// names return false.
func isVLLMOrPython3Process(procName string) bool {
	if strings.Contains(procName, engineCoreToken) {
		return true
	}
	base := path.Base(strings.ReplaceAll(procName, "\\", "/"))
	return base == python3Exact || strings.HasPrefix(base, python3Prefix)
}

// SummarizeHardware aggregates samples into the run-level HardwareSummary.
//
// Pre-conditions: samples may be empty or unordered; the slice is read-only and
// must not be mutated (not sorted, truncated, or reallocated in place).
// Post-conditions: returns zero HardwareSummary{} when len(samples) == 0.
// Otherwise Samples == len(samples), PeakMemUsedGiB is the maximum
// MemUsedGiB, MinMemAvailableGiB is the minimum MemAvailableGiB,
// MaxSwapDeltaMiB is the maximum of max(0, s.SwapUsedMiB -
// samples[0].SwapUsedMiB) over all samples, PeakEngineCoreGPUMiB is the maximum
// EngineCoreGPUMiB, and OOMDetected is true iff MinMemAvailableGiB <
// OOMMinAvailableGiB or MaxSwapDeltaMiB >= OOMSwapDeltaThresholdMiB. The input
// slice contents are unchanged.
func SummarizeHardware(samples []HardwareSample) HardwareSummary {
	if len(samples) == 0 {
		return HardwareSummary{}
	}
	var (
		peakMem      = samples[0].MemUsedGiB
		minAvail     = samples[0].MemAvailableGiB
		baseSwap     = samples[0].SwapUsedMiB
		maxSwapDelta = 0.0
		peakGPU      = samples[0].EngineCoreGPUMiB
	)
	for _, s := range samples {
		if s.MemUsedGiB > peakMem {
			peakMem = s.MemUsedGiB
		}
		if s.MemAvailableGiB < minAvail {
			minAvail = s.MemAvailableGiB
		}
		if d := s.SwapUsedMiB - baseSwap; d > maxSwapDelta {
			maxSwapDelta = d
		}
		if s.EngineCoreGPUMiB > peakGPU {
			peakGPU = s.EngineCoreGPUMiB
		}
	}
	return HardwareSummary{
		Samples:              len(samples),
		PeakMemUsedGiB:       peakMem,
		MinMemAvailableGiB:   minAvail,
		MaxSwapDeltaMiB:      maxSwapDelta,
		PeakEngineCoreGPUMiB: peakGPU,
		OOMDetected:          minAvail < OOMMinAvailableGiB || maxSwapDelta >= OOMSwapDeltaThresholdMiB,
	}
}

// ContentionFactor returns the slowdown ratio of co-resident to isolated run
// duration.
//
// Pre-conditions: isolatedSec and coResidentSec must both be finite (not NaN or
// +/-Inf) and strictly greater than 0.
// Post-conditions: on valid input returns coResidentSec / isolatedSec with a
// nil error; otherwise returns 0 and ErrInvalidContentionInput.
func ContentionFactor(isolatedSec, coResidentSec float64) (float64, error) {
	if math.IsNaN(isolatedSec) || math.IsInf(isolatedSec, 0) || isolatedSec <= 0 ||
		math.IsNaN(coResidentSec) || math.IsInf(coResidentSec, 0) || coResidentSec <= 0 {
		return 0, fmt.Errorf("%w: isolated=%v coResident=%v", ErrInvalidContentionInput, isolatedSec, coResidentSec)
	}
	return coResidentSec / isolatedSec, nil
}

// SampleOnce collects exactly one HardwareSample from the host.
//
// Pre-conditions: s != nil and s.Runner != nil; ctx must be non-nil. Commands
// executed are "cat /proc/meminfo" and "nvidia-smi
// --query-compute-apps=process_name,used_gpu_memory --format=csv,noheader,nounits"
// via s.Runner.Run, and their outputs are handed to ParseHardwareSample with
// the supplied step.
// Post-conditions: on success returns a HardwareSample whose Step == step with
// a nil error. Returns zero HardwareSample{} with ErrInvalidSampler for an
// unusable receiver, and propagates Runner.Run or ParseHardwareSample errors
// (including ErrMalformedMeminfo and ErrMalformedNvidiaSMI) with a zero sample.
// Performs at most one Run call per command and mutates no shared state.
func (s *HardwareSampler) SampleOnce(ctx context.Context, step int64) (HardwareSample, error) {
	if s == nil || s.Runner == nil {
		return HardwareSample{}, ErrInvalidSampler
	}
	if ctx == nil {
		ctx = context.Background()
	}
	memOut, err := s.Runner.Run(ctx, sampleCmdMeminfo)
	if err != nil {
		return HardwareSample{}, fmt.Errorf("vllmctl: sample meminfo: %w", err)
	}
	gpuOut, err := s.Runner.Run(ctx, sampleCmdNvidia)
	if err != nil {
		return HardwareSample{}, fmt.Errorf("vllmctl: sample nvidia-smi: %w", err)
	}
	return ParseHardwareSample(memOut, gpuOut, step, time.Now().UnixMilli())
}

// Run samples continuously until the context is cancelled.
//
// Pre-conditions: s != nil and s.Runner != nil; ctx must be non-nil. Sampling
// starts immediately at step 0 and then repeats every Interval, defaulting to
// DefaultSampleInterval when Interval <= 0.
// Post-conditions: returns the samples collected in chronological order with a
// nil error when ctx is cancelled normally, or the samples collected so far
// with the underlying non-context error when a SampleOnce or timer failure
// occurs. The returned slice is never nil on success paths that collected at
// least one sample, and the sampler holds no state beyond its configuration.
func (s *HardwareSampler) Run(ctx context.Context) ([]HardwareSample, error) {
	if s == nil || s.Runner == nil {
		return nil, ErrInvalidSampler
	}
	if ctx == nil {
		ctx = context.Background()
	}
	interval := s.Interval
	if interval <= 0 {
		interval = DefaultSampleInterval
	}
	samples := []HardwareSample{}
	if ctx.Err() != nil {
		return samples, nil
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	var step int64
	for {
		sample, err := s.SampleOnce(ctx, step)
		if err != nil {
			if ctx.Err() != nil {
				return samples, nil
			}
			return samples, err
		}
		samples = append(samples, sample)
		step++

		select {
		case <-ctx.Done():
			return samples, nil
		case <-ticker.C:
		}
	}
}
