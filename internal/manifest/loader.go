package manifest

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"gopkg.in/yaml.v3"
)

// decodeStrictYAML decodes exactly one YAML document from the file at path into dst.
//
// Pre-conditions:
//   - path is a non-empty, non-whitespace-only filesystem path to a readable file.
//   - dst is a non-nil pointer to a value decodable by gopkg.in/yaml.v3.
//
// Post-conditions:
//   - On success (nil error), dst holds the decoded contents of the single YAML
//     document and unknown keys were rejected (KnownFields(true)).
//   - On failure, a wrapped error is returned:
//     empty path -> "load yaml: path must be non-empty";
//     unreadable file -> "read %q: %w" wrapping the os error;
//     empty document -> "decode %q: %w" wrapping ErrEmptyDocument;
//     malformed YAML -> "decode %q: %w" wrapping the decoder error;
//     more than one document -> "decode %q: %w" wrapping ErrMultipleDocuments.
func decodeStrictYAML[T any](path string, dst *T) error {
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("load yaml: path must be non-empty")
	}

	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read %q: %w", path, err)
	}

	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)

	if err := dec.Decode(dst); err != nil {
		if errors.Is(err, io.EOF) {
			return fmt.Errorf("decode %q: %w", path, ErrEmptyDocument)
		}
		return fmt.Errorf("decode %q: %w", path, err)
	}

	var extra yaml.Node
	if err := dec.Decode(&extra); err == nil {
		return fmt.Errorf("decode %q: %w", path, ErrMultipleDocuments)
	} else if !errors.Is(err, io.EOF) {
		return fmt.Errorf("decode %q: %w", path, err)
	}

	return nil
}

// LoadModelProfile reads and validates a ModelProfile from a YAML file.
//
// Pre-conditions:
//   - path is a non-empty, non-whitespace-only path to a readable YAML file.
//   - The file contains exactly one YAML document whose keys are a subset of
//     ModelProfile's fields.
//
// Post-conditions:
//   - On success (nil error), the returned ModelProfile is the decoded document
//     and ModelProfile.Validate has returned nil.
//   - On failure, the zero ModelProfile and a wrapped error are returned; decode
//     errors propagate from decodeStrictYAML, and validation errors are wrapped
//     as "validate model profile %q: %w" preserving the sentinel from Validate.
func LoadModelProfile(path string) (ModelProfile, error) {
	var profile ModelProfile
	if err := decodeStrictYAML(path, &profile); err != nil {
		return ModelProfile{}, err
	}
	if err := profile.Validate(); err != nil {
		return ModelProfile{}, fmt.Errorf("validate model profile %q: %w", path, err)
	}
	return profile, nil
}

// LoadBenchmarkTask reads and validates a BenchmarkTask from a YAML file.
//
// Pre-conditions:
//   - path is a non-empty, non-whitespace-only path to a readable YAML file.
//   - The file contains exactly one YAML document whose keys are a subset of
//     BenchmarkTask's fields.
//
// Post-conditions:
//   - On success (nil error), the returned BenchmarkTask is the decoded document
//     and BenchmarkTask.Validate has returned nil.
//   - On failure, the zero BenchmarkTask and a wrapped error are returned; decode
//     errors propagate from decodeStrictYAML, and validation errors are wrapped
//     as "validate benchmark task %q: %w" preserving the sentinel from Validate.
func LoadBenchmarkTask(path string) (BenchmarkTask, error) {
	var task BenchmarkTask
	if err := decodeStrictYAML(path, &task); err != nil {
		return BenchmarkTask{}, err
	}
	if err := task.Validate(); err != nil {
		return BenchmarkTask{}, fmt.Errorf("validate benchmark task %q: %w", path, err)
	}
	return task, nil
}

// LoadExperimentManifest reads and validates an ExperimentManifest from a YAML file.
//
// Pre-conditions:
//   - path is a non-empty, non-whitespace-only path to a readable YAML file.
//   - The file contains exactly one YAML document whose keys are a subset of
//     ExperimentManifest's fields.
//
// Post-conditions:
//   - On success (nil error), the returned ExperimentManifest is the decoded
//     document and ExperimentManifest.Validate has returned nil.
//   - On failure, the zero ExperimentManifest and a wrapped error are returned;
//     decode errors propagate from decodeStrictYAML, and validation errors are
//     wrapped as "validate experiment manifest %q: %w" preserving the sentinel
//     from Validate.
func LoadExperimentManifest(path string) (ExperimentManifest, error) {
	var m ExperimentManifest
	if err := decodeStrictYAML(path, &m); err != nil {
		return ExperimentManifest{}, err
	}
	if err := m.Validate(); err != nil {
		return ExperimentManifest{}, fmt.Errorf("validate experiment manifest %q: %w", path, err)
	}
	return m, nil
}
