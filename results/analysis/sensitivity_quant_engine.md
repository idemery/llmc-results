# Quantization / Serving-Engine Sensitivity

Dataset: `cvefixes_120` | temperature: 0.0 | deltas are **right − left** | parse failures excluded from metrics (rate reported separately) | McNemar: exact binomial on per-sample correctness, samples parsed by both sides | Holm correction across the per-strategy tests within each pair.

## Pair A (precision (bf16 vs FP8, same engine)): Qwen/Qwen3.6-35B-A3B vs Qwen/Qwen3.6-35B-A3B-FP8

| Strategy | F2 L | F2 R | dF2 | dRecall | dPrec | dPFR | n both | Agree % | kappa | b/c | McNemar p | Holm sig |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cot | 0.370 | 0.483 | +0.113 | +0.115 | +0.065 | +0.017 | 110 | 86.4 | 0.685 | 5/10 | 0.3018 | False |
| dataflow | 0.484 | 0.470 | -0.014 | -0.017 | +0.003 | -0.008 | 119 | 82.3 | 0.632 | 10/11 | 1.0000 | False |
| dataflow_rci | 0.385 | 0.493 | +0.108 | +0.111 | +0.069 | -0.008 | 117 | 84.6 | 0.659 | 6/12 | 0.2379 | False |
| few_shot | 0.159 | 0.205 | +0.045 | +0.039 | +0.106 | +0.025 | 117 | 94.9 | 0.699 | 1/5 | 0.2188 | False |
| role | 0.183 | 0.177 | -0.006 | -0.003 | -0.257 | -0.008 | 119 | 90.8 | 0.471 | 8/3 | 0.2266 | False |
| zero_shot | 0.441 | 0.380 | -0.061 | -0.057 | -0.083 | -0.008 | 119 | 89.9 | 0.761 | 9/3 | 0.1460 | False |
| POOLED | 0.343 | 0.374 | +0.031 | +0.031 | +0.006 | +0.001 | 701 | 88.2 | 0.691 | 39/44 | 0.6609 |  |

## Pair B (engine+quant (ollama GGUF vs vLLM HF)): qwen3:4b-instruct vs Qwen/Qwen3-4B-Instruct-2507

| Strategy | F2 L | F2 R | dF2 | dRecall | dPrec | dPFR | n both | Agree % | kappa | b/c | McNemar p | Holm sig |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cot | 0.504 | 0.500 | -0.004 | -0.009 | +0.036 | +0.017 | 103 | 84.5 | 0.663 | 5/11 | 0.2101 | False |
| dataflow | 0.703 | 0.000 | -0.703 | -0.780 | -0.505 | -0.017 | 118 | 22.9 | 0.000 | 46/45 | 1.0000 | False |
| dataflow_rci | 0.559 | 0.525 | -0.034 | -0.043 | +0.004 | -0.017 | 118 | 76.3 | 0.525 | 14/14 | 1.0000 | False |
| few_shot | 0.102 | 0.082 | -0.020 | -0.017 | +0.000 | +0.000 | 120 | 97.5 | 0.654 | 2/1 | 1.0000 | False |
| role | 0.021 | 0.021 | +0.000 | +0.000 | +0.000 | +0.000 | 120 | 100.0 | 1.000 | 0/0 | 1.0000 | False |
| zero_shot | 0.234 | 0.198 | -0.035 | -0.033 | +0.127 | +0.000 | 120 | 95.8 | 0.805 | 2/3 | 1.0000 | False |
| POOLED | 0.380 | 0.235 | -0.145 | -0.147 | +0.071 | -0.003 | 699 | 79.5 | 0.435 | 69/74 | 0.7381 |  |

## Pair C (engine (ollama vs vLLM)): gpt-oss:latest vs openai/gpt-oss-120b

| Strategy | F2 L | F2 R | dF2 | dRecall | dPrec | dPFR | n both | Agree % | kappa | b/c | McNemar p | Holm sig |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cot | 0.343 | 0.527 | +0.184 | +0.200 | +0.061 | +0.017 | 118 | 72.9 | 0.439 | 13/19 | 0.3771 | False |
| dataflow | 0.609 | 0.625 | +0.016 | +0.017 | +0.014 | -0.008 | 119 | 73.1 | 0.437 | 15/17 | 0.8600 | False |
| dataflow_rci | 0.615 | 0.725 | +0.110 | +0.150 | +0.009 | -0.008 | 119 | 76.5 | 0.498 | 12/16 | 0.5716 | False |
| few_shot | 0.308 | 0.374 | +0.067 | +0.067 | -0.059 | +0.000 | 120 | 80.8 | 0.395 | 11/12 | 1.0000 | False |
| role | 0.268 | 0.215 | -0.053 | -0.050 | +0.021 | +0.000 | 120 | 87.5 | 0.522 | 8/7 | 1.0000 | False |
| zero_shot | 0.588 | 0.592 | +0.004 | +0.000 | +0.017 | +0.000 | 120 | 83.3 | 0.664 | 9/11 | 0.8238 | False |
| POOLED | 0.467 | 0.524 | +0.057 | +0.064 | +0.015 | +0.000 | 716 | 79.0 | 0.571 | 68/82 | 0.2885 |  |
