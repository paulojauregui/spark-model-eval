# Experiment Record: `exp-v1-glimmer15-vs-qwen38`

## 1. Objective & Hardware Platform
Controlled, reproducible comparison of `nvidia/Qwen3.8-Flash-Next-FP4-Local` (`M0`, control) against Meta's `meta-models/Muse-Glimmer-1.5-30B` (`M1`, BF16 ceiling reference) and `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`M2`, NVFP4-QAD candidate) across the 30-task stratified Go + Python coding suite (`suites/v1/`).

- **Host:** NVIDIA DGX Spark (`happy`, Grace Blackwell `GB10 sm_121a`, `121.63 GiB` Linux-usable unified LPDDR5x memory).
- **Serving Stack:** `eugr/spark-vllm-b12x:latest` for `M0`; `eugr/spark-vllm:nightly-20261218` (`vllm 0.36.0rc1`) with Meta PR `#75696` `muse_glimmer.py` 4-bit packed embedding loader for `M1` and `M2`.
- **Dual-Plane Tracking:** MLflow `v3.18.2` (`spark-coding-eval-v1`, proxied SeaweedFS artifacts) and Langfuse v4 (W3C `traceparent` generation spans).
- **Harness Commit:** `7a561c4` (`paulojauregui/spark-model-eval`, `DEFAULT_MAX_OUTPUT_TOKENS=28000`, `timeout_sec=720` Tier-1/Tier-3, `900` Tier-2).

## 2. Step 5 Calibration Winner (`calibration/`)
6-task stratified calibration sweep (`T01`, `T07`, `T13`, `T17`, `T21`, `T26`, seed `101`):
- **Step 5A (`DFlash-2` ablation at `reasoning_effort=high`, `calibration/step5a-report.md`):**
  - `K=15`: `5/6` (`83.3%`), median TTG `161.31s`, `48.03 tok/s`, `5.47` tok/step, `18m 13s` wall-clock.
  - `K=7`: `5/6` (`83.3%`), median TTG `244.32s`, `37.08 tok/s`, `4.38` tok/step, `29m 22s` wall-clock.
  - `off`: `5/6` (`83.3%`), median TTG `689.66s`, `10.68 tok/s`, `1.00` tok/step, `54m 42s` wall-clock.
  - **Selected `K* = 15`.**
- **Step 5B (`reasoning_effort` sweep at `K*=15`, `28,000` token budget, `calibration/step5b-report.md`):**
  - `medium`: `6/6` (`100.0%`), median TTG `115.68s`, `6,481.7` mean output tokens, `52.75 tok/s`, `5.71` tok/step, `12m 34s` wall-clock.
  - `high`: `6/6` (`100.0%`), median TTG `162.37s`, `9,327.2` mean output tokens, `47.58 tok/s`, `5.18` tok/step, `21m 37s` wall-clock.
  - `xhigh`: `5/6` (`83.3%`), median TTG `165.96s`, `9,734.0` mean output tokens, `47.93 tok/s`, `5.34` tok/step, `24m 08s` wall-clock.
  - **Selected `(K* = 15, reasoning_effort* = medium)`.**

## 3. Step 6 Full Matrix Results (`report.md`, `trials.json`)
216 trials across 4 cohorts (`M0`: 90 trials, `M2 isolated`: 90 trials, `M2 co_resident`: 6 trials, `M1 BF16`: 30 trials on paired `seed=1`):

| Cohort | Trials | Pass@1 | Pass@3 | Median TTG (s) | Mean Output Tokens | Mean Decode (tok/s) | Mean Tok/Step | Peak Unified RAM (GiB) | Min Free RAM (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `glimmer15-nvfp4` (`isolated`) | 90 | 98.9% | 100.0% | 87.47 | 5611.7 | 57.88 | 6.45 | 36.20 | 85.43 |
| `glimmer15-bf16` (`isolated`, `s1`) | 30 | 100.0% | - | 248.11 | 4912.7 | 20.50 | 6.46 | 91.63 | 30.00 |
| `qwen38-fp4` (`isolated`) | 90 | 82.2% | 90.0% | 212.06 | 15121.6 | 40.29 | 3.41 | 104.23 | 17.39 |
| `glimmer15-nvfp4` (`co_resident`) | 6 | 100.0% | - | 362.50 | 7664.2 | - | - | 78.40 | 43.22 |

## 4. Hypothesis Verdicts (`H1`-`H4`)
All four pre-registered hypotheses are **SUPPORTED**:
- **H1 (Quantization Parity, `M1 BF16` vs `M2 NVFP4`):** `SUPPORTED` (Pass@1 drop `0.0111` overall, `0.0000` on 30 paired `seed=1` tasks, McNemar exact `p = 1.0000`).
- **H2 (Token Economy & TTG, `M0` vs `M2`):** `SUPPORTED` (`-62.89%` mean output tokens, paired bootstrap 95% CI `[-11278.71, -7606.72]`, Wilcoxon two-sided `p < 0.0001` on 90 pairs; median TTG ratio `0.4125`).
- **H3 (`DFlash-2` Speculative Speedup, `M2`):** `SUPPORTED` (`6.4525` mean accepted tokens/step vs `2.2` threshold; `57.88 tok/s` mean decode).
- **H4 (Zero-Handoff Co-Residency, `M2` + `Wan2.2-TI2V-5B`):** `SUPPORTED` (`6/6` passed during live 81-frame `704x1280` diffusion; `0` OOMs; `0.000 MiB` trial swap delta, `3.74 MiB` full cohort; `77.570 GiB` trial peak / `78.40 GiB` cohort peak vs `90.0 GiB` ceiling; `median_gamma = 2.96x`, `mean_gamma = 2.68x`).
