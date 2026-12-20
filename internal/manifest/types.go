// Package manifest defines the declarative data contracts for benchmark
// profiles, tasks, and experiment manifests. The types are data holders plus
// validation entry points whose tags mirror the on-disk documents consumed by
// the loader and whose Validate methods own their own invariants.
package manifest

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// Sentinel errors reported by the validation entry points in this package.
// Each is a stable, comparable value; callers classify with errors.Is and must
// not depend on the message text.
var (
	// ErrInvalidModelProfile signals a ModelProfile violating a required field.
	//
	// Pre-conditions: A ModelProfile has been decoded or constructed.
	// Post-conditions: Immutable and comparable; ModelProfile.Validate wraps it
	// naming the first offending field; the receiver stays unmodified.
	ErrInvalidModelProfile = errors.New("invalid model profile")

	// ErrInvalidBenchmarkTask signals a BenchmarkTask violating a required
	// field.
	//
	// Pre-conditions: A BenchmarkTask has been decoded or constructed.
	// Post-conditions: Immutable and comparable; BenchmarkTask.Validate wraps it
	// naming the first offending field; the receiver stays unmodified.
	ErrInvalidBenchmarkTask = errors.New("invalid benchmark task")

	// ErrInvalidExperimentManifest signals an ExperimentManifest violating a
	// required field.
	//
	// Pre-conditions: An ExperimentManifest has been decoded or constructed.
	// Post-conditions: Immutable and comparable;
	// ExperimentManifest.Validate wraps it naming the first offending field;
	// the receiver stays unmodified.
	ErrInvalidExperimentManifest = errors.New("invalid experiment manifest")

	// ErrEmptyDocument signals that a YAML source contained no document.
	//
	// Pre-conditions: A YAML source has been read and split into documents.
	// Post-conditions: Immutable and comparable; the loader returns it when no
	// decodable document exists, returning no partial value.
	ErrEmptyDocument = errors.New("empty YAML document")

	// ErrMultipleDocuments signals more than one document where exactly one is
	// permitted.
	//
	// Pre-conditions: A YAML source has been read and split into documents.
	// Post-conditions: Immutable and comparable; the loader returns it for input
	// with two or more separators, returning no partial value.
	ErrMultipleDocuments = errors.New("multiple YAML documents not permitted")
)

// TaskTier enumerates the capability band a BenchmarkTask exercises. The zero
// value is intentionally not a valid tier so an omitted or mistyped tier field
// is caught by validation instead of passing silently.
//
// Pre-conditions: Values come from a decoded tier field or an exported Tier
// constant in this package.
// Post-conditions: Holds either a recognized tier literal or an unrecognized
// string that Valid reports as invalid.
type TaskTier string

// Recognized task tiers, ordered from generation-only work to defect repair.
//
// Pre-conditions: These constants are the only accepted TaskTier literals when
// constructing or validating tasks.
// Post-conditions: Each constant maps one-to-one onto the YAML scalar written
// in task documents, so encoded and decoded forms stay symmetric, and a task
// carrying any of them satisfies TaskTier.Valid.
const (
	// TierSynthesis marks tasks that generate new code from a specification.
	TierSynthesis TaskTier = "tier1_synthesis"

	// TierRefactor marks tasks that restructure existing code while preserving
	// observable behavior.
	TierRefactor TaskTier = "tier2_refactor"

	// TierDebug marks tasks that repair a defect introduced at BaseCommit.
	TierDebug TaskTier = "tier3_debug"
)

// Valid reports whether t is one of the recognized task tiers.
//
// Pre-conditions: t is any TaskTier value, including the empty string and
// values decoded from untrusted YAML input.
// Post-conditions: Returns true for exactly TierSynthesis, TierRefactor, and
// TierDebug, and false for every other value including the empty string;
// comparison is exact and case sensitive, and nothing is mutated.
func (t TaskTier) Valid() bool {
	return t == TierSynthesis || t == TierRefactor || t == TierDebug
}

// blankEntry reports whether elems is empty or holds a blank element.
//
// Pre-conditions: elems may be nil or contain arbitrary strings.
// Post-conditions: Returns true when len(elems) == 0 or any element is empty
// after trimming; mutates nothing.
func blankEntry(elems []string) bool {
	if len(elems) == 0 {
		return true
	}

	for _, elem := range elems {
		if strings.TrimSpace(elem) == "" {
			return true
		}
	}

	return false
}

// ModelProfile describes one deployable model configuration and the runtime
// knobs needed to serve and sample from it. Tags mirror the profile documents
// under profiles/ exactly, so a decoded profile round-trips byte-identically.
// Pre-conditions: A ModelProfile is unmarshalled from a profile document or
// assembled field-by-field by a caller.
// Post-conditions: Fields reflect the source document verbatim, with absent
// optional fields left as Go zero values. After a nil Validate return, ID,
// ModelID, and ContainerName are non-blank, GPUMemoryUtilization is finite and
// within (0, 1], and MaxModelLen is strictly positive. Every other field
// (DisplayName, Quantization, SystemdService, ComposeDir, ComposeProfile,
// VLLMImage, SpecDecode*, ReasoningEffort, TopK and the remaining sampling,
// parameter-count and residency fields) is optional and deliberately
// unconstrained.
type ModelProfile struct {
	// ID is the stable local identifier used to reference this profile.
	ID string `yaml:"id" json:"id"`

	// DisplayName is the human-readable label shown in reports.
	DisplayName string `yaml:"display_name" json:"display_name"`

	// ModelID is the upstream model identifier passed to the serving runtime.
	ModelID string `yaml:"model_id" json:"model_id"`

	// Quantization names the weight format in effect, for example "fp8".
	Quantization string `yaml:"quantization" json:"quantization"`

	// ActiveParamsBillions is the parameter count activated per token.
	ActiveParamsBillions float64 `yaml:"active_params_billions" json:"active_params_billions"`

	// TotalParamsBillions is the full parameter count including inactive
	// experts.
	TotalParamsBillions float64 `yaml:"total_params_billions" json:"total_params_billions"`

	// SystemdService names the systemd unit that starts this model, set only
	// for unit-managed deployments.
	SystemdService string `yaml:"systemd_service,omitempty" json:"systemd_service,omitempty"`

	// ComposeDir is the directory holding the compose file, set only for
	// compose-managed deployments.
	ComposeDir string `yaml:"compose_dir,omitempty" json:"compose_dir,omitempty"`

	// ComposeProfile is the compose profile selector applied at start time,
	// paired with ComposeDir.
	ComposeProfile string `yaml:"compose_profile,omitempty" json:"compose_profile,omitempty"`

	// ContainerName is the runtime container identifier for this model.
	ContainerName string `yaml:"container_name" json:"container_name"`

	// VLLMImage is the container image used to serve the model.
	VLLMImage string `yaml:"vllm_image" json:"vllm_image"`

	// GPUMemoryUtilization is the fraction of device memory vLLM may reserve.
	GPUMemoryUtilization float64 `yaml:"gpu_memory_utilization" json:"gpu_memory_utilization"`

	// MaxModelLen is the maximum context length in tokens.
	MaxModelLen int `yaml:"max_model_len" json:"max_model_len"`

	// SpecDecodeMethod names the speculative decoding strategy, when enabled.
	SpecDecodeMethod string `yaml:"spec_decode_method,omitempty" json:"spec_decode_method,omitempty"`

	// SpecDecodeDraftModel names the draft model used for speculative
	// decoding, paired with SpecDecodeMethod.
	SpecDecodeDraftModel string `yaml:"spec_decode_draft_model,omitempty" json:"spec_decode_draft_model,omitempty"`

	// SpecDecodeTokens is the number of draft tokens proposed per step.
	SpecDecodeTokens int `yaml:"spec_decode_tokens,omitempty" json:"spec_decode_tokens,omitempty"`

	// Temperature is the sampling temperature.
	Temperature float64 `yaml:"temperature" json:"temperature"`

	// TopP is the nucleus sampling probability mass.
	TopP float64 `yaml:"top_p" json:"top_p"`

	// TopK is the number of highest-probability tokens considered.
	TopK int `yaml:"top_k" json:"top_k"`

	// ReasoningEffort selects the reasoning budget, set only when the model
	// exposes reasoning modes.
	ReasoningEffort string `yaml:"reasoning_effort,omitempty" json:"reasoning_effort,omitempty"`

	// CoResidencyEligible reports whether this model may share a device with
	// another model.
	CoResidencyEligible bool `yaml:"co_residency_eligible" json:"co_residency_eligible"`
}

// Validate checks the profile's required field invariants.
//
// Pre-conditions: p has been decoded from a profile document or constructed by
// a caller; the receiver is a value copy, so the stored profile is never
// mutated.
// Post-conditions: Returns nil exactly when ID, ModelID, and ContainerName are
// non-blank after trimming, GPUMemoryUtilization is neither NaN nor infinite
// and sits in (0, 1], and MaxModelLen is strictly positive. Otherwise the first
// violated rule is reported as an error wrapping ErrInvalidModelProfile naming
// the offending field. Optional fields are never rejected.
func (p ModelProfile) Validate() error {
	switch {
	case strings.TrimSpace(p.ID) == "":
		return fmt.Errorf("%w: id must not be blank", ErrInvalidModelProfile)
	case strings.TrimSpace(p.ModelID) == "":
		return fmt.Errorf("%w: model_id must not be blank", ErrInvalidModelProfile)
	case strings.TrimSpace(p.ContainerName) == "":
		return fmt.Errorf("%w: container_name must not be blank", ErrInvalidModelProfile)
	case math.IsNaN(p.GPUMemoryUtilization) || math.IsInf(p.GPUMemoryUtilization, 0) ||
		p.GPUMemoryUtilization <= 0 || p.GPUMemoryUtilization > 1:
		return fmt.Errorf("%w: gpu_memory_utilization must be in the range (0, 1]", ErrInvalidModelProfile)
	case p.MaxModelLen <= 0:
		return fmt.Errorf("%w: max_model_len must be positive", ErrInvalidModelProfile)
	}

	return nil
}

// BenchmarkTask describes a single unit of scored engineering work: a
// repository state, the files the model may touch, and the command that decides
// success. Tags mirror the task documents under tasks/ exactly, so a decoded
// task round-trips to byte-identical YAML and JSON.
//
// Pre-conditions: A BenchmarkTask is produced by unmarshalling a task document
// or assembled field-by-field by a caller.
// Post-conditions: Fields reflect the source document verbatim, with absent
// slice fields left nil; no invariant beyond tag fidelity holds until Validate
// returns nil. After a nil return, ID, Title, RepoPath, SpecMarkdown, and
// VerificationCommand are non-blank, Tier is a recognized TaskTier, Language
// is "go" or "python", TargetFiles is non-empty with no blank entries, and
// TimeoutSec is strictly positive. BaseCommit and Calibration are optional and
// unconstrained.
type BenchmarkTask struct {
	// ID is the stable local identifier used to reference this task.
	ID string `yaml:"id" json:"id"`

	// Title is the short human-readable summary of the work.
	Title string `yaml:"title" json:"title"`

	// Tier is the capability band the task exercises.
	Tier TaskTier `yaml:"tier" json:"tier"`

	// Language names the primary implementation language.
	Language string `yaml:"language" json:"language"`

	// RepoPath is the repository location the task runs against.
	RepoPath string `yaml:"repo_path" json:"repo_path"`

	// BaseCommit is the revision the workspace is reset to before the run.
	BaseCommit string `yaml:"base_commit" json:"base_commit"`

	// TargetFiles lists the paths the model is permitted to modify.
	TargetFiles []string `yaml:"target_files" json:"target_files"`

	// SpecMarkdown is the path to the specification handed to the model.
	SpecMarkdown string `yaml:"spec_markdown" json:"spec_markdown"`

	// VerificationCommand is the shell command whose exit status decides
	// success.
	VerificationCommand string `yaml:"verification_command" json:"verification_command"`

	// TimeoutSec bounds a single verification run.
	TimeoutSec int `yaml:"timeout_sec" json:"timeout_sec"`

	// Calibration marks the task as calibration-only, excluded from headline
	// scores.
	Calibration bool `yaml:"calibration" json:"calibration"`
}

// Validate checks the task's required field invariants.
//
// Pre-conditions: t has been decoded from a task document or constructed by a
// caller; the receiver is a value copy, so the stored task is never mutated.
// Post-conditions: Returns nil exactly when ID, Title, RepoPath, SpecMarkdown,
// and VerificationCommand are non-blank after trimming, Tier reports true from
// TaskTier.Valid, Language is "go" or "python", TargetFiles is non-empty and
// free of blank entries, and TimeoutSec is strictly positive. Otherwise the
// first violated rule is reported as an error wrapping ErrInvalidBenchmarkTask
// naming the offending field. BaseCommit may be empty.
func (t BenchmarkTask) Validate() error {
	switch {
	case strings.TrimSpace(t.ID) == "":
		return fmt.Errorf("%w: id must not be blank", ErrInvalidBenchmarkTask)
	case strings.TrimSpace(t.Title) == "":
		return fmt.Errorf("%w: title must not be blank", ErrInvalidBenchmarkTask)
	case !t.Tier.Valid():
		return fmt.Errorf("%w: tier %q is not recognized", ErrInvalidBenchmarkTask, string(t.Tier))
	case t.Language != "go" && t.Language != "python":
		return fmt.Errorf("%w: language %q must be go or python", ErrInvalidBenchmarkTask, t.Language)
	case strings.TrimSpace(t.RepoPath) == "":
		return fmt.Errorf("%w: repo_path must not be blank", ErrInvalidBenchmarkTask)
	case blankEntry(t.TargetFiles):
		return fmt.Errorf("%w: target_files must be non-empty without blank entries", ErrInvalidBenchmarkTask)
	case strings.TrimSpace(t.SpecMarkdown) == "":
		return fmt.Errorf("%w: spec_markdown must not be blank", ErrInvalidBenchmarkTask)
	case strings.TrimSpace(t.VerificationCommand) == "":
		return fmt.Errorf("%w: verification_command must not be blank", ErrInvalidBenchmarkTask)
	case t.TimeoutSec <= 0:
		return fmt.Errorf("%w: timeout_sec must be positive", ErrInvalidBenchmarkTask)
	}

	return nil
}

// ExperimentManifest describes a run: which profiles and tasks participate,
// which seeds are repeated, and where results are recorded. Tags mirror the
// manifest documents under manifests/ exactly, so a decoded manifest
// round-trips to byte-identical YAML and JSON.
//
// Pre-conditions: An ExperimentManifest is produced by unmarshalling a manifest
// document or assembled field-by-field by a caller.
// Post-conditions: Fields reflect the source document verbatim, with absent
// slice fields left nil; no invariant beyond tag fidelity holds until Validate
// returns nil. After a nil return, ID, Name, and MLflowExperiment are
// non-blank, Seeds is non-empty, and ProfilePaths and TaskPaths are non-empty
// and free of blank entries. Description is optional.
type ExperimentManifest struct {
	// ID is the stable local identifier used to reference this experiment.
	ID string `yaml:"id" json:"id"`

	// Name is the human-readable label shown in reports.
	Name string `yaml:"name" json:"name"`

	// Description is optional free-form context about the experiment purpose.
	Description string `yaml:"description,omitempty" json:"description,omitempty"`

	// MLflowExperiment names the tracking experiment receiving results.
	MLflowExperiment string `yaml:"mlflow_experiment" json:"mlflow_experiment"`

	// Seeds lists the random seeds each profile and task pair is repeated
	// with.
	Seeds []int `yaml:"seeds" json:"seeds"`

	// ProfilePaths lists the profile documents participating in the run.
	ProfilePaths []string `yaml:"profile_paths" json:"profile_paths"`

	// TaskPaths lists the task documents participating in the run.
	TaskPaths []string `yaml:"task_paths" json:"task_paths"`
}

// Validate checks the manifest's required field invariants.
//
// Pre-conditions: m has been decoded from a manifest document or constructed
// by a caller; the receiver is a value copy, so the stored manifest is never
// mutated.
// Post-conditions: Returns nil exactly when ID, Name, and MLflowExperiment are
// non-blank after trimming, Seeds is non-empty, and ProfilePaths and TaskPaths
// are each non-empty and free of blank entries. Otherwise the first violated
// rule is reported as an error wrapping ErrInvalidExperimentManifest naming the
// offending field. Description is never rejected.
func (m ExperimentManifest) Validate() error {
	switch {
	case strings.TrimSpace(m.ID) == "":
		return fmt.Errorf("%w: id must not be blank", ErrInvalidExperimentManifest)
	case strings.TrimSpace(m.Name) == "":
		return fmt.Errorf("%w: name must not be blank", ErrInvalidExperimentManifest)
	case strings.TrimSpace(m.MLflowExperiment) == "":
		return fmt.Errorf("%w: mlflow_experiment must not be blank", ErrInvalidExperimentManifest)
	case len(m.Seeds) == 0:
		return fmt.Errorf("%w: seeds must not be empty", ErrInvalidExperimentManifest)
	case blankEntry(m.ProfilePaths):
		return fmt.Errorf("%w: profile_paths must be non-empty without blank entries", ErrInvalidExperimentManifest)
	case blankEntry(m.TaskPaths):
		return fmt.Errorf("%w: task_paths must be non-empty without blank entries", ErrInvalidExperimentManifest)
	}

	return nil
}
