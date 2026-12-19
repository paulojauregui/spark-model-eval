# spark-model-eval

Reproducible scientific evaluation harness for benchmarking local coding and agentic LLMs on NVIDIA DGX Spark (`GB10 sm_121a`, 128 GB unified LPDDR5x memory) with Dual-Plane telemetry across **MLflow v3.18.2** (nested experiment hierarchy, 1 Hz hardware memory/swap/power time-series, and SeaweedFS proxied artifacts) and **Langfuse v4** (W3C OpenTelemetry `llm_request` and tool-call spans).

## Hypotheses Under Test (v1 Experiment)

- **H1 (Quantization Parity):** `Muse-Glimmer-1.5-30B-NVFP4` achieves `Pass@1` within <= 3.3 percentage points of full-precision `Muse-Glimmer-1.5-30B` (`BF16`) on a 30-task stratified Go + Python engineering suite.
- **H2 (Token Economy & Time-to-Green):** `Muse-Glimmer-1.5-30B-NVFP4` reduces generated token volume by >= 25% relative to `Qwen3.8-Flash-Next-FP4-Local` while matching or improving `Pass@1` and keeping median wall-clock Time-to-Green within <= 1.15x.
- **H3 (DFlash-2 Speculative Speedup):** `DFlash-2` speculative decoding delivers >= 2.2x batch-1 decode speedup on `GB10` (`K=7` vs `K=15` ablation).
- **H4 (Zero-Handoff Co-Residency):** `Muse-Glimmer-1.5-30B-NVFP4` (`25.2 GiB` EngineCore footprint at `--gpu-memory-utilization 0.32`) co-resides safely alongside concurrent `Wan2.2-TI2V-5B` (`32.15 GiB`) video generation with zero OOM events and < 10 MiB swap I/O.
