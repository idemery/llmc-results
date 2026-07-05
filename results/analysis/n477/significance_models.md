# Model pairs within each strategy (cvefixes_477, T=0.0, policy=exclude)

Exact McNemar test (two-sided binomial on discordant pairs), computed on the intersection of samples parsed by both sides; Holm-Bonferroni within each strategy.

**0 / 60 pairs significant after Holm correction (alpha=0.05).**

## All pairs

| strategy | model_a | model_b | n_common | acc_a | acc_b | n_discordant | a_only_correct | b_only_correct | p_raw | p_holm | significant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cot | Qwen/Qwen3-Coder-30B-A3B-Instruct | codegemma:7b-instruct-v1.1-q8_0 | 476 | 0.538 | 0.496 | 178 | 99 | 79 | 0.154 | 1.000 | no |
| cot | codegemma:7b-instruct-v1.1-q8_0 | microsoft/phi-4 | 477 | 0.497 | 0.528 | 163 | 74 | 89 | 0.273 | 1.000 | no |
| cot | codegemma:7b-instruct-v1.1-q8_0 | openai/gpt-oss-120b | 465 | 0.492 | 0.525 | 179 | 82 | 97 | 0.295 | 1.000 | no |
| cot | Qwen/Qwen3-Coder-30B-A3B-Instruct | granite4.1:3b | 466 | 0.536 | 0.511 | 188 | 100 | 88 | 0.422 | 1.000 | no |
| cot | granite4.1:3b | microsoft/phi-4 | 467 | 0.512 | 0.525 | 146 | 70 | 76 | 0.679 | 1.000 | no |
| cot | Qwen/Qwen3-Coder-30B-A3B-Instruct | openai/gpt-oss-120b | 464 | 0.534 | 0.524 | 141 | 73 | 68 | 0.736 | 1.000 | no |
| cot | Qwen/Qwen3-Coder-30B-A3B-Instruct | microsoft/phi-4 | 476 | 0.538 | 0.527 | 149 | 77 | 72 | 0.743 | 1.000 | no |
| cot | granite4.1:3b | openai/gpt-oss-120b | 455 | 0.512 | 0.523 | 185 | 90 | 95 | 0.769 | 1.000 | no |
| cot | codegemma:7b-instruct-v1.1-q8_0 | granite4.1:3b | 467 | 0.503 | 0.512 | 140 | 68 | 72 | 0.800 | 1.000 | no |
| cot | microsoft/phi-4 | openai/gpt-oss-120b | 465 | 0.529 | 0.525 | 148 | 75 | 73 | 0.935 | 1.000 | no |
| dataflow | microsoft/phi-4 | openai/gpt-oss-120b | 477 | 0.511 | 0.532 | 160 | 75 | 85 | 0.477 | 1.000 | no |
| dataflow | codegemma:7b-instruct-v1.1-q8_0 | openai/gpt-oss-120b | 446 | 0.513 | 0.534 | 157 | 74 | 83 | 0.523 | 1.000 | no |
| dataflow | granite4.1:3b | openai/gpt-oss-120b | 477 | 0.518 | 0.532 | 173 | 83 | 90 | 0.648 | 1.000 | no |
| dataflow | Qwen/Qwen3-Coder-30B-A3B-Instruct | openai/gpt-oss-120b | 477 | 0.518 | 0.532 | 289 | 141 | 148 | 0.724 | 1.000 | no |
| dataflow | Qwen/Qwen3-Coder-30B-A3B-Instruct | codegemma:7b-instruct-v1.1-q8_0 | 446 | 0.525 | 0.513 | 389 | 197 | 192 | 0.839 | 1.000 | no |
| dataflow | granite4.1:3b | microsoft/phi-4 | 477 | 0.518 | 0.511 | 179 | 91 | 88 | 0.881 | 1.000 | no |
| dataflow | Qwen/Qwen3-Coder-30B-A3B-Instruct | microsoft/phi-4 | 477 | 0.518 | 0.511 | 231 | 117 | 114 | 0.895 | 1.000 | no |
| dataflow | Qwen/Qwen3-Coder-30B-A3B-Instruct | granite4.1:3b | 477 | 0.518 | 0.518 | 322 | 161 | 161 | 1.000 | 1.000 | no |
| dataflow | codegemma:7b-instruct-v1.1-q8_0 | granite4.1:3b | 446 | 0.513 | 0.516 | 145 | 72 | 73 | 1.000 | 1.000 | no |
| dataflow | codegemma:7b-instruct-v1.1-q8_0 | microsoft/phi-4 | 446 | 0.513 | 0.511 | 203 | 102 | 101 | 1.000 | 1.000 | no |
| dataflow_rci | Qwen/Qwen3-Coder-30B-A3B-Instruct | codegemma:7b-instruct-v1.1-q8_0 | 205 | 0.551 | 0.478 | 69 | 42 | 27 | 0.091 | 0.912 | no |
| dataflow_rci | codegemma:7b-instruct-v1.1-q8_0 | microsoft/phi-4 | 209 | 0.478 | 0.531 | 59 | 24 | 35 | 0.193 | 1.000 | no |
| dataflow_rci | codegemma:7b-instruct-v1.1-q8_0 | openai/gpt-oss-120b | 208 | 0.481 | 0.534 | 83 | 36 | 47 | 0.272 | 1.000 | no |
| dataflow_rci | codegemma:7b-instruct-v1.1-q8_0 | granite4.1:3b | 205 | 0.473 | 0.522 | 70 | 30 | 40 | 0.282 | 1.000 | no |
| dataflow_rci | Qwen/Qwen3-Coder-30B-A3B-Instruct | microsoft/phi-4 | 470 | 0.498 | 0.523 | 130 | 59 | 71 | 0.335 | 1.000 | no |
| dataflow_rci | Qwen/Qwen3-Coder-30B-A3B-Instruct | granite4.1:3b | 466 | 0.498 | 0.521 | 137 | 63 | 74 | 0.393 | 1.000 | no |
| dataflow_rci | granite4.1:3b | openai/gpt-oss-120b | 470 | 0.525 | 0.504 | 138 | 74 | 64 | 0.444 | 1.000 | no |
| dataflow_rci | microsoft/phi-4 | openai/gpt-oss-120b | 474 | 0.525 | 0.506 | 141 | 75 | 66 | 0.501 | 1.000 | no |
| dataflow_rci | Qwen/Qwen3-Coder-30B-A3B-Instruct | openai/gpt-oss-120b | 471 | 0.501 | 0.503 | 113 | 56 | 57 | 1.000 | 1.000 | no |
| dataflow_rci | granite4.1:3b | microsoft/phi-4 | 469 | 0.522 | 0.524 | 125 | 62 | 63 | 1.000 | 1.000 | no |
| few_shot | granite4.1:3b | openai/gpt-oss-120b | 477 | 0.484 | 0.553 | 203 | 85 | 118 | 0.024 | 0.245 | no |
| few_shot | codegemma:7b-instruct-v1.1-q8_0 | openai/gpt-oss-120b | 475 | 0.505 | 0.554 | 133 | 55 | 78 | 0.056 | 0.504 | no |
| few_shot | granite4.1:3b | microsoft/phi-4 | 474 | 0.485 | 0.529 | 191 | 85 | 106 | 0.148 | 1.000 | no |
| few_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | granite4.1:3b | 476 | 0.529 | 0.485 | 227 | 124 | 103 | 0.184 | 1.000 | no |
| few_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | openai/gpt-oss-120b | 476 | 0.529 | 0.552 | 75 | 32 | 43 | 0.248 | 1.000 | no |
| few_shot | microsoft/phi-4 | openai/gpt-oss-120b | 474 | 0.529 | 0.555 | 102 | 45 | 57 | 0.276 | 1.000 | no |
| few_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | codegemma:7b-instruct-v1.1-q8_0 | 474 | 0.529 | 0.506 | 107 | 59 | 48 | 0.334 | 1.000 | no |
| few_shot | codegemma:7b-instruct-v1.1-q8_0 | microsoft/phi-4 | 472 | 0.506 | 0.530 | 153 | 71 | 82 | 0.419 | 1.000 | no |
| few_shot | codegemma:7b-instruct-v1.1-q8_0 | granite4.1:3b | 475 | 0.505 | 0.484 | 186 | 98 | 88 | 0.509 | 1.000 | no |
| few_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | microsoft/phi-4 | 473 | 0.531 | 0.531 | 100 | 50 | 50 | 1.000 | 1.000 | no |
| role | Qwen/Qwen3-Coder-30B-A3B-Instruct | codegemma:7b-instruct-v1.1-q8_0 | 477 | 0.532 | 0.503 | 56 | 35 | 21 | 0.081 | 0.814 | no |
| role | codegemma:7b-instruct-v1.1-q8_0 | microsoft/phi-4 | 477 | 0.503 | 0.528 | 68 | 28 | 40 | 0.182 | 1.000 | no |
| role | codegemma:7b-instruct-v1.1-q8_0 | granite4.1:3b | 477 | 0.503 | 0.520 | 38 | 15 | 23 | 0.256 | 1.000 | no |
| role | codegemma:7b-instruct-v1.1-q8_0 | openai/gpt-oss-120b | 477 | 0.503 | 0.526 | 95 | 42 | 53 | 0.305 | 1.000 | no |
| role | Qwen/Qwen3-Coder-30B-A3B-Instruct | granite4.1:3b | 477 | 0.532 | 0.520 | 24 | 15 | 9 | 0.307 | 1.000 | no |
| role | granite4.1:3b | microsoft/phi-4 | 477 | 0.520 | 0.528 | 44 | 20 | 24 | 0.652 | 1.000 | no |
| role | granite4.1:3b | openai/gpt-oss-120b | 477 | 0.520 | 0.526 | 71 | 34 | 37 | 0.813 | 1.000 | no |
| role | Qwen/Qwen3-Coder-30B-A3B-Instruct | openai/gpt-oss-120b | 477 | 0.532 | 0.526 | 75 | 39 | 36 | 0.818 | 1.000 | no |
| role | Qwen/Qwen3-Coder-30B-A3B-Instruct | microsoft/phi-4 | 477 | 0.532 | 0.528 | 34 | 18 | 16 | 0.864 | 1.000 | no |
| role | microsoft/phi-4 | openai/gpt-oss-120b | 477 | 0.528 | 0.526 | 81 | 41 | 40 | 1.000 | 1.000 | no |
| zero_shot | granite4.1:3b | microsoft/phi-4 | 477 | 0.488 | 0.530 | 120 | 50 | 70 | 0.082 | 0.824 | no |
| zero_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | granite4.1:3b | 477 | 0.530 | 0.488 | 136 | 78 | 58 | 0.103 | 0.926 | no |
| zero_shot | granite4.1:3b | openai/gpt-oss-120b | 477 | 0.488 | 0.530 | 172 | 76 | 96 | 0.147 | 1.000 | no |
| zero_shot | codegemma:7b-instruct-v1.1-q8_0 | granite4.1:3b | 477 | 0.520 | 0.488 | 155 | 85 | 70 | 0.261 | 1.000 | no |
| zero_shot | codegemma:7b-instruct-v1.1-q8_0 | microsoft/phi-4 | 477 | 0.520 | 0.530 | 129 | 62 | 67 | 0.725 | 1.000 | no |
| zero_shot | codegemma:7b-instruct-v1.1-q8_0 | openai/gpt-oss-120b | 477 | 0.520 | 0.530 | 167 | 81 | 86 | 0.757 | 1.000 | no |
| zero_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | codegemma:7b-instruct-v1.1-q8_0 | 477 | 0.530 | 0.520 | 237 | 121 | 116 | 0.795 | 1.000 | no |
| zero_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | microsoft/phi-4 | 477 | 0.530 | 0.530 | 168 | 84 | 84 | 1.000 | 1.000 | no |
| zero_shot | Qwen/Qwen3-Coder-30B-A3B-Instruct | openai/gpt-oss-120b | 477 | 0.530 | 0.530 | 210 | 105 | 105 | 1.000 | 1.000 | no |
| zero_shot | microsoft/phi-4 | openai/gpt-oss-120b | 477 | 0.530 | 0.530 | 136 | 68 | 68 | 1.000 | 1.000 | no |
