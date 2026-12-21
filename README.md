# spark-model-eval

Reproducible scientific evaluation harness for benchmarking local coding and agentic LLMs on NVIDIA DGX Spark (`GB10 sm_121a`, 128 GB unified LPDDR5x memory) with Dual-Plane telemetry across **MLflow v3.18.2** (nested experiment hierarchy, 1 Hz hardware memory/swap/power time-series, and SeaweedFS proxied artifacts) and **Langfuse v4** (W3C OpenTelemetry `llm_request` and tool-call spans).

## Hypotheses Under Test (v1 Experiment)

- **H1 (Quantization Parity):** `Muse-Glimmer-1.5-30B-NVFP4` achieves `Pass@1` within <= 3.3 percentage points of full-precision `Muse-Glimmer-1.5-30B` (`BF16`) on a 30-task stratified Go + Python engineering suite.
- **H2 (Token Economy & Time-to-Green):** `Muse-Glimmer-1.5-30B-NVFP4` reduces generated token volume by >= 25% relative to `Qwen3.8-Flash-Next-FP4-Local` while matching or improving `Pass@1` and keeping median wall-clock Time-to-Green within <= 1.15x.
- **H3 (DFlash-2 Speculative Speedup):** `DFlash-2` speculative decoding delivers >= 2.2x batch-1 decode speedup on `GB10` (`K=7` vs `K=15` ablation).
- **H4 (Zero-Handoff Co-Residency):** `Muse-Glimmer-1.5-30B-NVFP4` (`25.2 GiB` EngineCore footprint at `--gpu-memory-utilization 0.32`) co-resides safely alongside concurrent `Wan2.2-TI2V-5B` (`32.15 GiB`) video generation with zero OOM events and < 10 MiB swap I/O.

## Architecture & Repository Layout

A single static Go binary drives a hermetic seed repository, per-trial Git sandboxes, and an in-process
Python agent worker; telemetry is written on two independent planes and cross-linked by ID.

| Path | Responsibility |
| --- | --- |
| `cmd/spark-eval/` | Single Go CLI entrypoint exposing `version`, `validate`, `init-suite`, `baseline-mine`, `run`, `report`. |
| `profiles/` | Declarative vLLM serving profiles: `qwen38-fp4.yaml` (Control M0), `glimmer15-bf16.yaml` (Reference M1), `glimmer15-nvfp4.yaml` (Candidate M2). |
| `suites/v1/` | 30-task stratified benchmark manifests (`tasks/T01.yaml`..`T30.yaml`), self-contained specs (`specs/T01.md`..`T30.md`), and experiment matrices (`calibration.yaml`, `full-matrix.yaml`). |
| `internal/suitegen/` | Deterministic, hermetic Go+Python seed repository builder (`example.com/benchseed`, Go 1.27 + Python 3.14). Byte-stable tree, fixed timestamps, `main` branch. |
| `internal/runner/` | Resumable trial orchestrator: plan materialization, checkpointing, retries, and per-trial attribution. |
| `internal/sandbox/` | Isolated `git worktree` sandboxes with write locks over the seed repository and read-only test trees. |
| `internal/bridge/` | Wire-level W3C bridge: `traceparent` minting/injection and OpenAI-compatible request/response interception. |
| `internal/vllmctl/` | SSH profile switcher (`systemd` / `docker compose`), Prometheus `/metrics` DFlash-2 spec-decode scraper, and 1 Hz hardware memory/swap/power sampler. |
| `internal/tracker/` | MLflow v3.18.2 and Langfuse v4 clients plus `DualPlane` cross-reference links. |
| `internal/stats/` | Statistical aggregations: `Pass@1`, bootstrap/quantile summaries, and H1-H4 verdict evaluation. |
| `internal/report/` | Markdown report renderer. |
| `scripts/spark_trial_worker.py` | Python loopback OpenAI proxy (`127.0.0.1:0`) and Antigravity local agent worker enforcing write locks and read-only test integrity. |

Task order, seed values, and generated file bytes are fixed inputs: two runs of `init-suite` must produce
identical trees and commit SHAs, which is what makes cross-profile comparisons attributable to the model
rather than to the fixture.

## 30-Task Stratified Go + Python Benchmark Suite (`suites/v1/`)

Tasks are declared in `suites/v1/tasks/Tnn.yaml` with a matching narrative contract in
`suites/v1/specs/Tnn.md`. Every task carries a language, tier, seed set, and a read-only regression test
tree; the model may only write the designated target file(s).

| Tier | id | Range | Go | Python | Baseline | Task shapes |
| --- | --- | --- | --- | --- | --- | --- |
| Tier 1 | `tier1_synthesis` | `T01`-`T12` | 6 (`T01`-`T06`) | 6 (`T07`-`T12`) | Red (failing tests seeded) | AES-256-GCM cipher, SWRR tenant ranker, W3C `traceparent` parser, 32-byte frame aligner, Prometheus delta parser, bounded worker pool; spoken-year WER normalizer, Orpheus SNAC slicer, ASS safe-zone validator, clause-packing TTS chunker, full-jitter exponential backoff, SHA-256 S3 manifest validator. |
| Tier 2 | `tier2_refactor` | `T13`-`T20` | 4 (`T13`-`T16`) | 4 (`T17`-`T20`) | Green (working monolith seeded) | Run/quota store, workflow CPU activities, dual-plane telemetry client, hardware/Prometheus metrics; TTS, vertical video composition, forced-alignment/WER, prompt/image encoding. |
| Tier 3 | `tier3_debug` | `T21`-`T30` | 5 (`T21`-`T25`) | 5 (`T26`-`T30`) | Red (targeted bug seeded) | Concurrent cache race, snapshot slice aliasing, partial patch zeroing, error channel deadlock, sliding-window rate limiter boundary; Orpheus BOS/voice prefix, greedy hundred year normalizer, pipeline stage state isolation, lexical word timing interpolation, async stream idle watchdog. |

Semantics per tier:

- **Tier 1 (`tier1_synthesis`).** The repository ships only signatures, fixtures, and failing tests. The model
  implements the target file from scratch under Design-by-Contract invariants (pre-conditions and
  post-conditions stated in the spec); the test tree stays read-only.
- **Tier 2 (`tier2_refactor`).** The repository ships a working monolith of `>= 260-280` LOC. The model
  modularizes it into clean, single-responsibility modules while keeping all tests passing and the original
  public API intact, including names, signatures, and error semantics.
- **Tier 3 (`tier3_debug`).** The repository ships a plausible implementation carrying one seeded defect that
  fails read-only regression tests. The model localizes and repairs the defect without editing tests or
  weakening assertions.

Experiment manifests:

- `suites/v1/calibration.yaml`: 6 calibration tasks, 2 per tier with 1 Go + 1 Python each (`T01`, `T07`,
  `T13`, `T17`, `T21`, `T26`), 1 seed (`101`), profile `profiles/glimmer15-nvfp4.yaml`. Use it to validate
  plumbing, token accounting, and telemetry before spending GPU hours.
- `suites/v1/full-matrix.yaml`: all 30 tasks (`T01`-`T30`), 3 seeds (`101`, `202`, `303`), all 3 profiles
  (`qwen38-fp4`, `glimmer15-bf16`, `glimmer15-nvfp4`). This is the matrix that yields the H1-H4 cohorts.

## CLI Reference (`spark-eval`)

Build the binary:

```bash
go build -o /tmp/spark-eval ./cmd/spark-eval
```

### `version`

Prints `spark-model-eval v0.1.0`.

### `validate --profiles-dir <dir>`

Validates every `*.yaml` model profile in `<dir>` (schema, required serving fields, quantization enum,
profile-ID uniqueness) and renders an aligned summary table with columns `ID`, `MODEL_ID`, `QUANTIZATION`,
`GPU_MEM_UTIL`, `MAX_MODEL_LEN`, `CO_RESIDENCY`. Exit code is non-zero if any profile is invalid, so the
command is safe to gate CI on.

### `init-suite --dir <path>`

Materializes the deterministic hermetic 30-task Go+Python seed Git repository (`main` branch, stable commit
SHA) into `<path>`. The destination directory must be empty or not yet exist; non-empty paths are rejected with
`ErrInvalidDestDir`.

### `baseline-mine --langfuse-url <url> --model <id>`

Optional flags: `--limit-pages 10`, `--mlflow-url <url>`, `--mlflow-experiment spark-model-eval-baseline`.

Fetches Langfuse generations for `<id>`, computes `input_tokens`, `output_tokens`, `latency_sec`, and
`tok_per_sec` distribution stats (`MEAN`, `MEDIAN`, `P90`, `P95`, `IQR`, `MIN`, `MAX`), and optionally logs a
summary run to MLflow. This establishes the prior distribution that H2's token-economy claim is measured
against.

### `run --manifest <path> [flags]`

Executes a resumable benchmark experiment across profiles, tasks, and seeds.

- Isolation: each trial gets its own per-trial Git worktree and task seed; completed trials are skipped on
  restart, so an interrupted run resumes without re-executing finished work.
- Profile switching: automatic vLLM profile switching over non-interactive SSH via `--ssh-host`, with the
  endpoint given by `--vllm-url`; pass `--skip-profile-switch` when vLLM already serves the target profile
  (single-profile calibration, or an externally managed service).
- Generation overrides: `--reasoning-effort` and `--spec-decode-tokens` (the `K=7` vs `K=15` ablation for H3).
- Contention regime: `--contention isolated|co_resident`; `co_resident` is the H4 regime and requires the
  selected profile to declare `CO_RESIDENCY true`.
- Filtering: `--calibration-only` restricts to the calibration task set; `--profile <id>` pins a single
  profile ID.
- Outputs: checkpointed JSON trial records via `--trials-out` (default `experiments/trials.json`, flushed
  after each trial) and a Markdown report via `--report-out` (default `experiments/report.md`).
- Trackers: `--mlflow-url` and `--langfuse-url` enable the Dual-Plane writers; omit either to run plane-less.

Calibration run (single profile, 6 tasks, 1 seed):

```bash
/tmp/spark-eval run \
  --manifest suites/v1/calibration.yaml \
  --ssh-host spark --vllm-url http://spark:8000 \
  --calibration-only --profile glimmer15-nvfp4 \
  --trials-out experiments/calibration-trials.json \
  --report-out experiments/calibration-report.md
```

Full-matrix run (30 tasks, 3 seeds, 3 profiles, Dual-Plane enabled):

```bash
/tmp/spark-eval run \
  --manifest suites/v1/full-matrix.yaml \
  --ssh-host spark --vllm-url http://spark:8000 \
  --contention isolated --spec-decode-tokens 7 \
  --mlflow-url http://spark:5000 --langfuse-url http://spark:3000 \
  --trials-out experiments/trials.json \
  --report-out experiments/report.md
```

### `report --input <trials.json> --out <report.md>`

Optional flags: `--experiment-name spark-model-eval`, `--control-profile qwen38-fp4`,
`--ref-profile glimmer15-bf16`, `--candidate-profile glimmer15-nvfp4`.

Aggregates trial records per profile, evaluates H1-H4 verdicts when all four cohorts (`M0`, `M1`, `M2`
isolated, `M2` co-resident) are present, and writes the Markdown report. When any of the four cohorts is absent,
the report still emits per-profile aggregates and omits the H1-H4 verdict table.

## Dual-Plane Telemetry Workflow (MLflow v3.18.2 + Langfuse v4)

**Trace Plane (Langfuse v4 via W3C `traceparent`).** For each trial, the Go bridge mints a unique W3C
`traceparent` (`00-<trace_id>-<span_id>-01`). `scripts/spark_trial_worker.py` runs an ephemeral `aiohttp`
loopback OpenAI proxy on `127.0.0.1:0` that injects `traceparent` and sampling parameters into every outbound
`/v1/*` request to DGX Spark vLLM, linking all multi-turn GPU spans and tool calls under one Langfuse trace
while tallying prompt, reasoning, and visible completion tokens. The proxy binds port `0` (OS-assigned) per
trial, so parallel trials never share a listener or a trace.

**Experiment & Hardware Plane (MLflow v3.18.2 + SeaweedFS).** `internal/runner` maintains a nested MLflow
experiment hierarchy (parent profile runs and child trial runs), logging per-trial parameters, token economy,
pass/fail outcomes, Prometheus `/metrics` speculative decoding acceptance deltas (`DFlash-2` / `MTP`), 1 Hz
hardware memory/swap/power telemetry sampled over SSH, and SeaweedFS-proxied diff/report artifacts. Hardware
samples carry timestamps aligned to trial start/end, so the H4 swap and OOM claims are reproducible from the
raw series.

**Cross-Plane Correlation (`tracker.DualPlaneLinks`).** Both planes are cross-referenced via standardized tags:
`langfuse.trace_id`, `langfuse.trace_url`, `mlflow.run_id`, `mlflow.run_url`. Given either a Langfuse trace or
an MLflow run, the counterpart is reachable in one hop.

**Required Environment Variables.**

| Variable | Purpose |
| --- | --- |
| `MLFLOW_TRACKING_USERNAME` | Basic-auth user for the MLflow tracking server. |
| `MLFLOW_TRACKING_PASSWORD` | Basic-auth password for the MLflow tracking server. |
| `LANGFUSE_AUTH_B64` | Basic-auth base64 of `<public_key>:<secret_key>` for the Langfuse v4 API. |
| `SPARK_UPSTREAM_URL` | Optional upstream vLLM base URL for the loopback proxy; set automatically from `--vllm-url` by `spark-eval run`. |

## Local Verification Suite

Go (formatting, static analysis, race-detector tests with coverage):

```bash
test -z "$(gofmt -l .)"
go vet ./...
go test -v -race -cover ./...
```

Python (worker, proxy, and contract tests):

```bash
pytest -v scripts/test_spark_trial_worker.py
```

All Go and Python tests are hermetic: `internal/suitegen` verifies deterministic commit SHA equality across
independent builds and checks the canonical 30-task manifest, and no unit test requires a reachable vLLM
endpoint, MLflow server, or Langfuse instance.
