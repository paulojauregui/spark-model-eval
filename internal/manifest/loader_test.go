package manifest

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

// writeTemp writes content into a file inside dir and returns its path.
//
// Pre-conditions: dir is an existing directory; name is a base file name;
// content is the exact file body.
// Post-conditions: the file exists with the given content and the returned
// path is usable by the manifest loaders; test fails on any I/O error.
func writeTemp(t *testing.T, dir, name, content string) string {
	t.Helper()

	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}

	return path
}

func validModelProfile() ModelProfile {
	return ModelProfile{
		ID:                   "p",
		ModelID:              "org/model",
		ContainerName:        "c",
		GPUMemoryUtilization: 1.0,
		MaxModelLen:          1,
	}
}

func validBenchmarkTask(language string) BenchmarkTask {
	return BenchmarkTask{
		ID:                  "t",
		Title:               "title",
		Tier:                TierSynthesis,
		Language:            language,
		RepoPath:            "repo",
		TargetFiles:         []string{"a.go"},
		SpecMarkdown:        "spec",
		VerificationCommand: "go test ./...",
		TimeoutSec:          1,
	}
}

func validExperimentManifest() ExperimentManifest {
	return ExperimentManifest{
		ID:               "e",
		Name:             "name",
		MLflowExperiment: "exp",
		Seeds:            []int{0},
		ProfilePaths:     []string{"profiles/p.yaml"},
		TaskPaths:        []string{"tasks/t.yaml"},
	}
}

// sameValue compares two decoded scalar values, tolerating float representation.
//
// Pre-conditions: got and want are scalar values of the same underlying type.
// Post-conditions: reports equality; float64 pairs are equal when their
// absolute difference is below 1e-9.
func sameValue(got, want any) bool {
	gf, ok := got.(float64)
	if !ok {
		return got == want
	}

	wf, ok := want.(float64)
	if !ok {
		return false
	}

	diff := gf - wf
	if diff < 0 {
		diff = -diff
	}

	return diff < 1e-9
}

func TestTaskTierValid(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		tier TaskTier
		want bool
	}{
		{name: "synthesis", tier: TierSynthesis, want: true},
		{name: "refactor", tier: TierRefactor, want: true},
		{name: "debug", tier: TierDebug, want: true},
		{name: "empty", tier: "", want: false},
		{name: "unknown tier", tier: "tier4", want: false},
		{name: "uppercase", tier: "TIER1_SYNTHESIS", want: false},
		{name: "trailing space", tier: "tier1_synthesis ", want: false},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			if got := tc.tier.Valid(); got != tc.want {
				t.Fatalf("TaskTier(%q).Valid() = %v, want %v", string(tc.tier), got, tc.want)
			}
		})
	}
}

func TestLoadRealRepositoryProfiles(t *testing.T) {
	t.Parallel()

	type fieldCheck struct {
		field string
		got   any
		want  any
	}

	tests := []struct {
		path string
		want ModelProfile
	}{
		{
			path: filepath.Join("..", "..", "profiles", "qwen38-fp4.yaml"),
			want: ModelProfile{
				ID:                   "qwen38-fp4",
				ModelID:              "nvidia/Qwen3.8-Flash-Next-FP4-Local",
				ContainerName:        "qwen38-spark",
				SystemdService:       "vllm-qwen38.service",
				GPUMemoryUtilization: 0.80,
				MaxModelLen:          262144,
				SpecDecodeMethod:     "mtp",
				SpecDecodeTokens:     4,
				TopK:                 0,
				CoResidencyEligible:  false,
			},
		},
		{
			path: filepath.Join("..", "..", "profiles", "glimmer15-nvfp4.yaml"),
			want: ModelProfile{
				ID:                   "glimmer15-nvfp4",
				ModelID:              "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
				ContainerName:        "glimmer15-nvfp4",
				ComposeProfile:       "nvfp4",
				GPUMemoryUtilization: 0.32,
				MaxModelLen:          262144,
				SpecDecodeMethod:     "dflash",
				SpecDecodeDraftModel: "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
				SpecDecodeTokens:     15,
				TopK:                 64,
				ReasoningEffort:      "high",
				CoResidencyEligible:  true,
			},
		},
		{
			path: filepath.Join("..", "..", "profiles", "glimmer15-bf16.yaml"),
			want: ModelProfile{
				ID:                   "glimmer15-bf16",
				ModelID:              "meta-models/Muse-Glimmer-1.5-30B",
				ContainerName:        "glimmer15-bf16",
				ComposeProfile:       "bf16",
				GPUMemoryUtilization: 0.78,
				MaxModelLen:          131072,
				SpecDecodeMethod:     "dflash",
				SpecDecodeDraftModel: "meta-models/Muse-Glimmer-1.5-30B-assistant",
				SpecDecodeTokens:     15,
				TopK:                 64,
				ReasoningEffort:      "high",
				CoResidencyEligible:  false,
			},
		},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(filepath.Base(tc.path), func(t *testing.T) {
			t.Parallel()

			got, err := LoadModelProfile(tc.path)
			if err != nil {
				t.Fatalf("LoadModelProfile(%q) returned error: %v", tc.path, err)
			}
			if err := got.Validate(); err != nil {
				t.Fatalf("LoadModelProfile(%q) produced invalid profile: %v", tc.path, err)
			}

			checks := []fieldCheck{
				{"ID", got.ID, tc.want.ID},
				{"ModelID", got.ModelID, tc.want.ModelID},
				{"ContainerName", got.ContainerName, tc.want.ContainerName},
				{"SystemdService", got.SystemdService, tc.want.SystemdService},
				{"ComposeProfile", got.ComposeProfile, tc.want.ComposeProfile},
				{"GPUMemoryUtilization", got.GPUMemoryUtilization, tc.want.GPUMemoryUtilization},
				{"MaxModelLen", got.MaxModelLen, tc.want.MaxModelLen},
				{"SpecDecodeMethod", got.SpecDecodeMethod, tc.want.SpecDecodeMethod},
				{"SpecDecodeDraftModel", got.SpecDecodeDraftModel, tc.want.SpecDecodeDraftModel},
				{"SpecDecodeTokens", got.SpecDecodeTokens, tc.want.SpecDecodeTokens},
				{"TopK", got.TopK, tc.want.TopK},
				{"ReasoningEffort", got.ReasoningEffort, tc.want.ReasoningEffort},
				{"CoResidencyEligible", got.CoResidencyEligible, tc.want.CoResidencyEligible},
			}
			for _, c := range checks {
				if !sameValue(c.got, c.want) {
					t.Errorf("%s: got %#v, want %#v", c.field, c.got, c.want)
				}
			}
		})
	}
}

func TestModelProfileValidate(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		mutate  func(p *ModelProfile)
		wantErr bool
	}{
		{name: "valid minimal", mutate: func(*ModelProfile) {}},
		{name: "empty id", mutate: func(p *ModelProfile) { p.ID = "" }, wantErr: true},
		{name: "whitespace id", mutate: func(p *ModelProfile) { p.ID = "   \t" }, wantErr: true},
		{name: "empty model id", mutate: func(p *ModelProfile) { p.ModelID = "" }, wantErr: true},
		{name: "whitespace model id", mutate: func(p *ModelProfile) { p.ModelID = " " }, wantErr: true},
		{name: "empty container name", mutate: func(p *ModelProfile) { p.ContainerName = "" }, wantErr: true},
		{name: "whitespace container name", mutate: func(p *ModelProfile) { p.ContainerName = " \n" }, wantErr: true},
		{name: "gpu util zero", mutate: func(p *ModelProfile) { p.GPUMemoryUtilization = 0 }, wantErr: true},
		{name: "gpu util negative", mutate: func(p *ModelProfile) { p.GPUMemoryUtilization = -0.01 }, wantErr: true},
		{name: "gpu util above one", mutate: func(p *ModelProfile) { p.GPUMemoryUtilization = 1.0001 }, wantErr: true},
		{name: "gpu util nan", mutate: func(p *ModelProfile) { p.GPUMemoryUtilization = math.NaN() }, wantErr: true},
		{name: "gpu util inf", mutate: func(p *ModelProfile) { p.GPUMemoryUtilization = math.Inf(1) }, wantErr: true},
		{name: "max model len zero", mutate: func(p *ModelProfile) { p.MaxModelLen = 0 }, wantErr: true},
		{name: "max model len negative", mutate: func(p *ModelProfile) { p.MaxModelLen = -10 }, wantErr: true},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			profile := validModelProfile()
			tc.mutate(&profile)

			err := profile.Validate()
			if !tc.wantErr {
				if err != nil {
					t.Fatalf("Validate() returned unexpected error: %v", err)
				}

				return
			}
			if !errors.Is(err, ErrInvalidModelProfile) {
				t.Fatalf("Validate() error = %v, want errors.Is(err, ErrInvalidModelProfile)", err)
			}
		})
	}
}

func TestBenchmarkTaskValidate(t *testing.T) {
	t.Parallel()

	goTask := func() BenchmarkTask { return validBenchmarkTask("go") }
	pyTask := func() BenchmarkTask { return validBenchmarkTask("python") }

	tests := []struct {
		name    string
		base    func() BenchmarkTask
		mutate  func(task *BenchmarkTask)
		wantErr bool
	}{
		{name: "valid go", base: goTask, mutate: func(*BenchmarkTask) {}},
		{name: "valid python", base: pyTask, mutate: func(*BenchmarkTask) {}},
		{name: "empty id", base: goTask, mutate: func(x *BenchmarkTask) { x.ID = "" }, wantErr: true},
		{name: "empty title", base: goTask, mutate: func(x *BenchmarkTask) { x.Title = "" }, wantErr: true},
		{name: "invalid tier", base: goTask, mutate: func(x *BenchmarkTask) { x.Tier = "tier9" }, wantErr: true},
		{name: "unsupported language rust", base: func() BenchmarkTask { return validBenchmarkTask("rust") }, mutate: func(*BenchmarkTask) {}, wantErr: true},
		{name: "unsupported language empty", base: func() BenchmarkTask { return validBenchmarkTask("") }, mutate: func(*BenchmarkTask) {}, wantErr: true},
		{name: "empty repo path", base: goTask, mutate: func(x *BenchmarkTask) { x.RepoPath = "" }, wantErr: true},
		{name: "nil target files", base: goTask, mutate: func(x *BenchmarkTask) { x.TargetFiles = nil }, wantErr: true},
		{name: "empty target files", base: goTask, mutate: func(x *BenchmarkTask) { x.TargetFiles = []string{} }, wantErr: true},
		{name: "blank target file element", base: goTask, mutate: func(x *BenchmarkTask) { x.TargetFiles = []string{"a.go", "  "} }, wantErr: true},
		{name: "empty spec markdown", base: goTask, mutate: func(x *BenchmarkTask) { x.SpecMarkdown = "" }, wantErr: true},
		{name: "empty verification command", base: goTask, mutate: func(x *BenchmarkTask) { x.VerificationCommand = "" }, wantErr: true},
		{name: "timeout zero", base: goTask, mutate: func(x *BenchmarkTask) { x.TimeoutSec = 0 }, wantErr: true},
		{name: "timeout negative", base: goTask, mutate: func(x *BenchmarkTask) { x.TimeoutSec = -5 }, wantErr: true},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			task := tc.base()
			tc.mutate(&task)

			err := task.Validate()
			if !tc.wantErr {
				if err != nil {
					t.Fatalf("Validate() returned unexpected error: %v", err)
				}

				return
			}
			if !errors.Is(err, ErrInvalidBenchmarkTask) {
				t.Fatalf("Validate() error = %v, want errors.Is(err, ErrInvalidBenchmarkTask)", err)
			}
		})
	}
}

func TestExperimentManifestValidate(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		mutate  func(m *ExperimentManifest)
		wantErr bool
	}{
		{name: "valid", mutate: func(*ExperimentManifest) {}},
		{name: "empty id", mutate: func(m *ExperimentManifest) { m.ID = "" }, wantErr: true},
		{name: "whitespace id", mutate: func(m *ExperimentManifest) { m.ID = " " }, wantErr: true},
		{name: "empty name", mutate: func(m *ExperimentManifest) { m.Name = "" }, wantErr: true},
		{name: "empty mlflow experiment", mutate: func(m *ExperimentManifest) { m.MLflowExperiment = "" }, wantErr: true},
		{name: "nil seeds", mutate: func(m *ExperimentManifest) { m.Seeds = nil }, wantErr: true},
		{name: "empty seeds", mutate: func(m *ExperimentManifest) { m.Seeds = []int{} }, wantErr: true},
		{name: "nil profile paths", mutate: func(m *ExperimentManifest) { m.ProfilePaths = nil }, wantErr: true},
		{name: "empty profile paths", mutate: func(m *ExperimentManifest) { m.ProfilePaths = []string{} }, wantErr: true},
		{name: "blank profile path entry", mutate: func(m *ExperimentManifest) { m.ProfilePaths = []string{" "} }, wantErr: true},
		{name: "nil task paths", mutate: func(m *ExperimentManifest) { m.TaskPaths = nil }, wantErr: true},
		{name: "empty task paths", mutate: func(m *ExperimentManifest) { m.TaskPaths = []string{} }, wantErr: true},
		{name: "blank task path entry", mutate: func(m *ExperimentManifest) { m.TaskPaths = []string{"\t"} }, wantErr: true},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			manifest := validExperimentManifest()
			tc.mutate(&manifest)

			err := manifest.Validate()
			if !tc.wantErr {
				if err != nil {
					t.Fatalf("Validate() returned unexpected error: %v", err)
				}

				return
			}
			if !errors.Is(err, ErrInvalidExperimentManifest) {
				t.Fatalf("Validate() error = %v, want errors.Is(err, ErrInvalidExperimentManifest)", err)
			}
		})
	}
}

func assertProfile(t *testing.T, got ModelProfile) {
	t.Helper()

	want := ModelProfile{
		ID:                   "alpha",
		DisplayName:          "Alpha",
		ModelID:              "org/alpha",
		Quantization:         "fp4",
		ActiveParamsBillions: 3.5,
		TotalParamsBillions:  30,
		ContainerName:        "alpha-c",
		VLLMImage:            "vllm:latest",
		GPUMemoryUtilization: 0.5,
		MaxModelLen:          4096,
		Temperature:          0.2,
		TopP:                 0.9,
		TopK:                 40,
		CoResidencyEligible:  true,
	}
	if got != want {
		t.Fatalf("decoded profile mismatch:\n got %#v\nwant %#v", got, want)
	}
}

func assertTask(t *testing.T, got BenchmarkTask) {
	t.Helper()

	if got.ID != "task-1" || got.Title != "Refactor loader" || got.Tier != TierRefactor ||
		got.Language != "go" || got.RepoPath != "repos/demo" || got.BaseCommit != "abc123" ||
		got.SpecMarkdown != "# Spec" || got.VerificationCommand != "go test ./..." ||
		got.TimeoutSec != 90 || !got.Calibration {
		t.Fatalf("decoded task mismatch: %#v", got)
	}
	assertStringSlice(t, got.TargetFiles, []string{"internal/demo/loader.go"})
}

func assertManifest(t *testing.T, got ExperimentManifest) {
	t.Helper()

	if got.ID != "exp-1" || got.Name != "Baseline" || got.Description != "baseline run" ||
		got.MLflowExperiment != "spark-baseline" {
		t.Fatalf("decoded manifest mismatch: %#v", got)
	}
	assertIntSlice(t, got.Seeds, []int{1, 2, 3})
	assertStringSlice(t, got.ProfilePaths, []string{"profiles/alpha.yaml"})
	assertStringSlice(t, got.TaskPaths, []string{"tasks/task-1.yaml"})
}

func assertIntSlice(t *testing.T, got, want []int) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("len(%v) = %d, want %d", got, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d = %d, want %d", i, got[i], want[i])
		}
	}
}

func assertStringSlice(t *testing.T, got, want []string) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("len(%v) = %d, want %d", got, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d = %q, want %q", i, got[i], want[i])
		}
	}
}

func TestLoadersValidYAMLAndJSON(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()

	profileYAML := writeTemp(t, dir, "profile.yaml", `id: alpha
display_name: Alpha
model_id: org/alpha
quantization: fp4
active_params_billions: 3.5
total_params_billions: 30
container_name: alpha-c
vllm_image: vllm:latest
gpu_memory_utilization: 0.5
max_model_len: 4096
temperature: 0.2
top_p: 0.9
top_k: 40
co_residency_eligible: true
`)
	profileJSON := writeTemp(t, dir, "profile.json", `{"id":"alpha","display_name":"Alpha","model_id":"org/alpha","quantization":"fp4","active_params_billions":3.5,"total_params_billions":30,"container_name":"alpha-c","vllm_image":"vllm:latest","gpu_memory_utilization":0.5,"max_model_len":4096,"temperature":0.2,"top_p":0.9,"top_k":40,"co_residency_eligible":true}`)

	taskYAML := writeTemp(t, dir, "task.yaml", `id: task-1
title: Refactor loader
tier: tier2_refactor
language: go
repo_path: repos/demo
base_commit: abc123
target_files:
  - internal/demo/loader.go
spec_markdown: '# Spec'
verification_command: go test ./...
timeout_sec: 90
calibration: true
`)
	taskJSON := writeTemp(t, dir, "task.json", `{"id":"task-1","title":"Refactor loader","tier":"tier2_refactor","language":"go","repo_path":"repos/demo","base_commit":"abc123","target_files":["internal/demo/loader.go"],"spec_markdown":"# Spec","verification_command":"go test ./...","timeout_sec":90,"calibration":true}`)

	manifestYAML := writeTemp(t, dir, "experiment.yaml", `id: exp-1
name: Baseline
description: baseline run
mlflow_experiment: spark-baseline
seeds: [1, 2, 3]
profile_paths:
  - profiles/alpha.yaml
task_paths:
  - tasks/task-1.yaml
`)
	manifestJSON := writeTemp(t, dir, "experiment.json", `{"id":"exp-1","name":"Baseline","description":"baseline run","mlflow_experiment":"spark-baseline","seeds":[1,2,3],"profile_paths":["profiles/alpha.yaml"],"task_paths":["tasks/task-1.yaml"]}`)

	t.Run("model profile yaml", func(t *testing.T) {
		got, err := LoadModelProfile(profileYAML)
		if err != nil {
			t.Fatalf("LoadModelProfile yaml: %v", err)
		}
		assertProfile(t, got)
	})
	t.Run("model profile json", func(t *testing.T) {
		got, err := LoadModelProfile(profileJSON)
		if err != nil {
			t.Fatalf("LoadModelProfile json: %v", err)
		}
		assertProfile(t, got)
	})
	t.Run("benchmark task yaml", func(t *testing.T) {
		got, err := LoadBenchmarkTask(taskYAML)
		if err != nil {
			t.Fatalf("LoadBenchmarkTask yaml: %v", err)
		}
		assertTask(t, got)
	})
	t.Run("benchmark task json", func(t *testing.T) {
		got, err := LoadBenchmarkTask(taskJSON)
		if err != nil {
			t.Fatalf("LoadBenchmarkTask json: %v", err)
		}
		assertTask(t, got)
	})
	t.Run("experiment manifest yaml", func(t *testing.T) {
		got, err := LoadExperimentManifest(manifestYAML)
		if err != nil {
			t.Fatalf("LoadExperimentManifest yaml: %v", err)
		}
		assertManifest(t, got)
	})
	t.Run("experiment manifest json", func(t *testing.T) {
		got, err := LoadExperimentManifest(manifestJSON)
		if err != nil {
			t.Fatalf("LoadExperimentManifest json: %v", err)
		}
		assertManifest(t, got)
	})
}

func TestLoadersStrictAndErrorCases(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()

	loadProfile := func(p string) error { _, err := LoadModelProfile(p); return err }
	loadTask := func(p string) error { _, err := LoadBenchmarkTask(p); return err }
	loadManifest := func(p string) error { _, err := LoadExperimentManifest(p); return err }

	profileValid := "id: p\nmodel_id: org/m\ncontainer_name: c\ngpu_memory_utilization: 0.5\nmax_model_len: 1\n"
	taskValid := "id: t\ntitle: T\ntier: tier1_synthesis\nlanguage: go\nrepo_path: r\ntarget_files:\n  - a.go\nspec_markdown: s\nverification_command: c\ntimeout_sec: 1\n"
	manifestValid := "id: e\nname: N\nmlflow_experiment: x\nseeds:\n  - 1\nprofile_paths:\n  - p.yaml\ntask_paths:\n  - t.yaml\n"

	profileUnknown := writeTemp(t, dir, "profile_unknown.yaml", profileValid+"bogus_field: 1\n")
	profileEmpty := writeTemp(t, dir, "profile_empty.yaml", "")
	profileMulti := writeTemp(t, dir, "profile_multi.yaml", profileValid+"---\nid: q\n")
	profileMalformed := writeTemp(t, dir, "profile_malformed.yaml", "id: p\n\tmodel_id: [unclosed\n")
	profileInvalid := writeTemp(t, dir, "profile_invalid.yaml", "id: \"\"\nmodel_id: org/m\ncontainer_name: c\ngpu_memory_utilization: 0.5\nmax_model_len: 1\n")

	taskUnknown := writeTemp(t, dir, "task_unknown.yaml", taskValid+"mystery: 2\n")
	taskEmpty := writeTemp(t, dir, "task_empty.yaml", "")
	taskMulti := writeTemp(t, dir, "task_multi.yaml", taskValid+"---\nid: u\n")
	taskMalformed := writeTemp(t, dir, "task_malformed.yaml", "id: t\n\ttitle: [unclosed\n")
	taskInvalid := writeTemp(t, dir, "task_invalid.yaml", "id: t\ntitle: T\ntier: tier9\nlanguage: go\nrepo_path: r\ntarget_files:\n  - a.go\nspec_markdown: s\nverification_command: c\ntimeout_sec: 1\n")

	manifestUnknown := writeTemp(t, dir, "experiment_unknown.yaml", manifestValid+"nope: true\n")
	manifestEmpty := writeTemp(t, dir, "experiment_empty.yaml", "   \n")
	manifestMulti := writeTemp(t, dir, "experiment_multi.yaml", manifestValid+"---\nid: e2\n")
	manifestMalformed := writeTemp(t, dir, "experiment_malformed.yaml", "id: e\n\tname: [unclosed\n")
	manifestInvalid := writeTemp(t, dir, "experiment_invalid.yaml", "id: e\nname: \"\"\nmlflow_experiment: x\nseeds:\n  - 1\nprofile_paths:\n  - p.yaml\ntask_paths:\n  - t.yaml\n")

	missing := filepath.Join(dir, "does-not-exist.yaml")

	type loaderCase struct {
		name string
		path string
		load func(string) error
	}

	t.Run("strict unknown fields", func(t *testing.T) {
		t.Parallel()

		cases := []loaderCase{
			{"profile", profileUnknown, loadProfile},
			{"task", taskUnknown, loadTask},
			{"manifest", manifestUnknown, loadManifest},
		}
		for _, tc := range cases {
			err := tc.load(tc.path)
			if err == nil {
				t.Fatalf("%s: expected unknown-field rejection, got nil error", tc.name)
			}
			if errors.Is(err, ErrEmptyDocument) || errors.Is(err, ErrMultipleDocuments) {
				t.Fatalf("%s: unexpected sentinel in %v", tc.name, err)
			}
		}
	})

	t.Run("missing and empty paths", func(t *testing.T) {
		t.Parallel()

		loads := []func(string) error{loadProfile, loadTask, loadManifest}
		for i, load := range loads {
			if err := load(missing); err == nil {
				t.Fatalf("loader %d: expected error for missing file", i)
			}
			if err := load(""); err == nil {
				t.Fatalf("loader %d: expected error for empty path", i)
			}
		}
	})

	t.Run("empty documents", func(t *testing.T) {
		t.Parallel()

		cases := []loaderCase{
			{"profile", profileEmpty, loadProfile},
			{"task", taskEmpty, loadTask},
			{"manifest", manifestEmpty, loadManifest},
		}
		for _, tc := range cases {
			if err := tc.load(tc.path); !errors.Is(err, ErrEmptyDocument) {
				t.Fatalf("%s: error = %v, want errors.Is(err, ErrEmptyDocument)", tc.name, err)
			}
		}
	})

	t.Run("multiple documents", func(t *testing.T) {
		t.Parallel()

		cases := []loaderCase{
			{"profile", profileMulti, loadProfile},
			{"task", taskMulti, loadTask},
			{"manifest", manifestMulti, loadManifest},
		}
		for _, tc := range cases {
			if err := tc.load(tc.path); !errors.Is(err, ErrMultipleDocuments) {
				t.Fatalf("%s: error = %v, want errors.Is(err, ErrMultipleDocuments)", tc.name, err)
			}
		}
	})

	t.Run("malformed yaml", func(t *testing.T) {
		t.Parallel()

		cases := []loaderCase{
			{"profile", profileMalformed, loadProfile},
			{"task", taskMalformed, loadTask},
			{"manifest", manifestMalformed, loadManifest},
		}
		for _, tc := range cases {
			err := tc.load(tc.path)
			if err == nil {
				t.Fatalf("%s: expected malformed YAML error, got nil", tc.name)
			}
			if errors.Is(err, ErrEmptyDocument) || errors.Is(err, ErrMultipleDocuments) {
				t.Fatalf("%s: unexpected sentinel in %v", tc.name, err)
			}
		}
	})

	t.Run("valid syntax failing validation", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name     string
			path     string
			load     func(string) error
			sentinel error
		}{
			{"profile", profileInvalid, loadProfile, ErrInvalidModelProfile},
			{"task", taskInvalid, loadTask, ErrInvalidBenchmarkTask},
			{"manifest", manifestInvalid, loadManifest, ErrInvalidExperimentManifest},
		}
		for _, tc := range cases {
			if err := tc.load(tc.path); !errors.Is(err, tc.sentinel) {
				t.Fatalf("%s: error = %v, want errors.Is(err, %v)", tc.name, err, tc.sentinel)
			}
		}
	})
}

func TestLoadModelProfileConcurrent(t *testing.T) {
	t.Parallel()

	paths := []string{
		filepath.Join("..", "..", "profiles", "qwen38-fp4.yaml"),
		filepath.Join("..", "..", "profiles", "glimmer15-nvfp4.yaml"),
		filepath.Join("..", "..", "profiles", "glimmer15-bf16.yaml"),
	}
	wantIDs := []string{"qwen38-fp4", "glimmer15-nvfp4", "glimmer15-bf16"}

	const workers = 12
	loaded := make([][]ModelProfile, workers)

	var wg sync.WaitGroup
	for i := range loaded {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()

			profiles := make([]ModelProfile, 0, len(paths))
			for _, p := range paths {
				profile, err := LoadModelProfile(p)
				if err != nil {
					t.Errorf("goroutine %d: LoadModelProfile(%q): %v", idx, p, err)

					return
				}
				profiles = append(profiles, profile)
			}
			loaded[idx] = profiles
		}(i)
	}
	wg.Wait()

	for i, profiles := range loaded {
		if len(profiles) != len(wantIDs) {
			t.Fatalf("goroutine %d loaded %d profiles, want %d", i, len(profiles), len(wantIDs))
		}
		for j, profile := range profiles {
			if profile.ID != wantIDs[j] {
				t.Errorf("goroutine %d profile %d ID = %q, want %q", i, j, profile.ID, wantIDs[j])
			}
			if profile.MaxModelLen <= 0 {
				t.Errorf("goroutine %d profile %d MaxModelLen = %d, want > 0", i, j, profile.MaxModelLen)
			}
		}
	}
}
