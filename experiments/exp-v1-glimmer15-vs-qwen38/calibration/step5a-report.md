# Experiment Report: Spark Coding Eval v1 Step 5A DFlash-2 Ablation

## Profile Aggregates

| Profile | Model | Tasks | Trials | Pass@1 | Pass@3 | Median TTG (s) | Mean Output Tokens | Mean Reasoning Ratio | Mean Decode (tok/s) | Mean Tok/Step | Peak Mem (GiB) | Min Avail Mem (GiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| glimmer15-nvfp4-dflash-k15 | meta-models/Muse-Glimmer-1.5-30B-NVFP4 | 6 | 6 | 83.3% | 0.0% | 161.31 | 8605.2 | 32.4% | 48.03 | 5.47 | 0.00 | 0.00 |
| glimmer15-nvfp4-dflash-k7 | meta-models/Muse-Glimmer-1.5-30B-NVFP4 | 6 | 6 | 83.3% | 0.0% | 244.32 | 8656.8 | 41.2% | 37.08 | 4.38 | 0.00 | 0.00 |
| glimmer15-nvfp4-dflash-off | meta-models/Muse-Glimmer-1.5-30B-NVFP4 | 6 | 6 | 83.3% | 0.0% | 689.66 | 5389.2 | 35.6% | 10.68 | 0.00 | 0.00 | 0.00 |

## Hypothesis Verdicts

_No hypothesis verdicts recorded._
