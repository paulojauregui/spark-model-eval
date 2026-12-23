# Experiment Report: Spark Coding Eval v1 Full Matrix (Glimmer 1.5 vs Qwen 3.8)

## Profile Aggregates

| Profile | Model | Tasks | Trials | Pass@1 | Pass@3 | Median TTG (s) | Mean Output Tokens | Mean Reasoning Ratio | Mean Decode (tok/s) | Mean Tok/Step | Peak Mem (GiB) | Min Avail Mem (GiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| glimmer15-bf16 | meta-models/Muse-Glimmer-1.5-30B | 30 | 30 | 100.0% | 0.0% | 248.11 | 4912.7 | 21.4% | 20.50 | 6.46 | 91.50 | 30.12 |
| glimmer15-nvfp4 | meta-models/Muse-Glimmer-1.5-30B-NVFP4 | 30 | 96 | 98.9% | 100.0% | 97.34 | 5739.9 | 21.8% | 55.70 | 6.40 | 77.57 | 44.05 |
| qwen38-fp4 | nvidia/Qwen3.8-Flash-Next-FP4-Local | 30 | 90 | 82.2% | 90.0% | 212.06 | 15121.6 | 36.1% | 40.29 | 3.41 | 104.12 | 17.50 |

## Hypothesis Verdicts

| ID | Hypothesis | Verdict | Effect Size | P-Value | Summary |
| :--- | :--- | :--- | ---: | ---: | :--- |
| H1 | Quantization Parity (M1 BF16 vs M2 NVFP4) | SUPPORTED | 0.0111 | 1.0000 | M1 BF16 Pass@1 1.0000 vs M2 NVFP4 Pass@1 0.9889: Pass@1 drop 0.0111 against the 0.034 ceiling. McNemar exact test on 30 shared seed-1 tasks (both pass 30, both fail 0, M1-only 0, M2-only 0) yields p-value 1.0000; verdict supported. |
| H2 | Token Economy and Time-to-Green (M0 vs M2) | SUPPORTED | 0.6289 | 0.0000 | M2 Pass@1 0.9889 vs M0 Pass@1 0.8222; mean output tokens 15121.6 to 5611.7, a 62.89% reduction (paired bootstrap 95% CI [-11278.71, -7606.72] over 2000 resamples); Wilcoxon signed-rank two-sided p-value 0.0000 on 90 pairs; median time-to-green 87.475s vs 212.065s (ratio 0.4125, ceiling 1.15); verdict supported. |
| H3 | DFlash-2 Speculative Speedup (M2) | SUPPORTED | 6.4525 | 0.0000 | M2 mean accepted tokens per verification step 6.4525 against the 2.2 threshold (mean decode rate 57.88 tok/s across 90 trials); verdict supported. |
| H4 | Zero-Handoff Co-Residency Stability (M2) | SUPPORTED | 77.5700 | 0.0000 | Co-resident M2 over 6 trials: 0 OOM events (ceiling 0), maximum swap delta 0.000 MiB (ceiling < 10.0), maximum peak memory 77.570 GiB (ceiling <= 90.0); verdict supported. |
