# Strategy pairs within each model (cvefixes_477, T=0.0, policy=exclude)

Exact McNemar test (two-sided binomial on discordant pairs), computed on the intersection of samples parsed by both sides; Holm-Bonferroni within each model.

**0 / 75 pairs significant after Holm correction (alpha=0.05).**

## All pairs

| model | strategy_a | strategy_b | n_common | acc_a | acc_b | n_discordant | a_only_correct | b_only_correct | p_raw | p_holm | significant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-Coder-30B-A3B-Instruct | cot | dataflow_rci | 471 | 0.533 | 0.499 | 168 | 92 | 76 | 0.247 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow | role | 477 | 0.518 | 0.532 | 27 | 10 | 17 | 0.248 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow | few_shot | 476 | 0.517 | 0.529 | 34 | 14 | 20 | 0.392 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow_rci | role | 472 | 0.500 | 0.534 | 332 | 158 | 174 | 0.410 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow_rci | zero_shot | 472 | 0.500 | 0.532 | 315 | 150 | 165 | 0.430 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow_rci | few_shot | 471 | 0.501 | 0.531 | 326 | 156 | 170 | 0.472 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow | zero_shot | 477 | 0.518 | 0.530 | 50 | 22 | 28 | 0.480 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | cot | dataflow | 476 | 0.538 | 0.519 | 241 | 125 | 116 | 0.606 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow | dataflow_rci | 472 | 0.519 | 0.500 | 355 | 182 | 173 | 0.671 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | cot | few_shot | 475 | 0.539 | 0.530 | 212 | 108 | 104 | 0.837 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | cot | zero_shot | 476 | 0.538 | 0.531 | 215 | 109 | 106 | 0.892 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | cot | role | 476 | 0.538 | 0.534 | 216 | 109 | 107 | 0.946 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | few_shot | role | 476 | 0.529 | 0.531 | 17 | 8 | 9 | 1.000 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | few_shot | zero_shot | 476 | 0.529 | 0.529 | 30 | 15 | 15 | 1.000 | 1.000 | no |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | role | zero_shot | 477 | 0.532 | 0.530 | 29 | 15 | 14 | 1.000 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | cot | zero_shot | 477 | 0.497 | 0.520 | 133 | 61 | 72 | 0.386 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow_rci | role | 209 | 0.478 | 0.521 | 169 | 80 | 89 | 0.538 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow | dataflow_rci | 191 | 0.497 | 0.471 | 45 | 25 | 20 | 0.551 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | cot | dataflow | 446 | 0.500 | 0.513 | 124 | 59 | 65 | 0.654 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | role | zero_shot | 477 | 0.503 | 0.520 | 244 | 118 | 126 | 0.654 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | few_shot | zero_shot | 475 | 0.505 | 0.520 | 183 | 88 | 95 | 0.657 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | cot | dataflow_rci | 209 | 0.502 | 0.478 | 89 | 47 | 42 | 0.672 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow_rci | few_shot | 208 | 0.481 | 0.505 | 153 | 74 | 79 | 0.747 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow | zero_shot | 446 | 0.513 | 0.525 | 165 | 80 | 85 | 0.756 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow_rci | zero_shot | 209 | 0.478 | 0.498 | 100 | 48 | 52 | 0.764 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow | few_shot | 444 | 0.513 | 0.502 | 311 | 158 | 153 | 0.821 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | cot | few_shot | 475 | 0.497 | 0.505 | 228 | 112 | 116 | 0.843 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | cot | role | 477 | 0.497 | 0.503 | 289 | 143 | 146 | 0.906 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow | role | 446 | 0.513 | 0.509 | 360 | 181 | 179 | 0.958 | 1.000 | no |
| codegemma:7b-instruct-v1.1-q8_0 | few_shot | role | 475 | 0.505 | 0.503 | 93 | 47 | 46 | 1.000 | 1.000 | no |
| granite4.1:3b | dataflow_rci | few_shot | 471 | 0.524 | 0.482 | 188 | 104 | 84 | 0.166 | 1.000 | no |
| granite4.1:3b | dataflow | few_shot | 477 | 0.518 | 0.484 | 174 | 95 | 79 | 0.255 | 1.000 | no |
| granite4.1:3b | dataflow_rci | zero_shot | 471 | 0.524 | 0.486 | 230 | 124 | 106 | 0.262 | 1.000 | no |
| granite4.1:3b | role | zero_shot | 477 | 0.520 | 0.488 | 159 | 87 | 72 | 0.267 | 1.000 | no |
| granite4.1:3b | few_shot | role | 477 | 0.484 | 0.520 | 253 | 118 | 135 | 0.314 | 1.000 | no |
| granite4.1:3b | dataflow | zero_shot | 477 | 0.518 | 0.488 | 198 | 106 | 92 | 0.356 | 1.000 | no |
| granite4.1:3b | cot | few_shot | 467 | 0.512 | 0.486 | 210 | 111 | 99 | 0.448 | 1.000 | no |
| granite4.1:3b | cot | dataflow_rci | 461 | 0.510 | 0.527 | 134 | 63 | 71 | 0.546 | 1.000 | no |
| granite4.1:3b | cot | zero_shot | 467 | 0.512 | 0.490 | 242 | 126 | 116 | 0.563 | 1.000 | no |
| granite4.1:3b | cot | dataflow | 467 | 0.512 | 0.522 | 137 | 66 | 71 | 0.733 | 1.000 | no |
| granite4.1:3b | dataflow | dataflow_rci | 471 | 0.516 | 0.524 | 110 | 53 | 57 | 0.775 | 1.000 | no |
| granite4.1:3b | cot | role | 467 | 0.512 | 0.518 | 361 | 179 | 182 | 0.916 | 1.000 | no |
| granite4.1:3b | few_shot | zero_shot | 477 | 0.484 | 0.488 | 150 | 74 | 76 | 0.935 | 1.000 | no |
| granite4.1:3b | dataflow | role | 477 | 0.518 | 0.520 | 317 | 158 | 159 | 1.000 | 1.000 | no |
| granite4.1:3b | dataflow_rci | role | 471 | 0.524 | 0.522 | 335 | 168 | 167 | 1.000 | 1.000 | no |
| microsoft/phi-4 | dataflow | zero_shot | 477 | 0.511 | 0.530 | 133 | 62 | 71 | 0.488 | 1.000 | no |
| microsoft/phi-4 | cot | dataflow | 477 | 0.528 | 0.511 | 148 | 78 | 70 | 0.565 | 1.000 | no |
| microsoft/phi-4 | dataflow | few_shot | 474 | 0.513 | 0.529 | 180 | 86 | 94 | 0.602 | 1.000 | no |
| microsoft/phi-4 | dataflow | role | 477 | 0.511 | 0.528 | 188 | 90 | 98 | 0.610 | 1.000 | no |
| microsoft/phi-4 | dataflow | dataflow_rci | 475 | 0.509 | 0.524 | 169 | 81 | 88 | 0.645 | 1.000 | no |
| microsoft/phi-4 | dataflow_rci | few_shot | 472 | 0.523 | 0.532 | 262 | 129 | 133 | 0.853 | 1.000 | no |
| microsoft/phi-4 | dataflow_rci | zero_shot | 475 | 0.524 | 0.530 | 213 | 105 | 108 | 0.891 | 1.000 | no |
| microsoft/phi-4 | dataflow_rci | role | 475 | 0.524 | 0.530 | 319 | 158 | 161 | 0.911 | 1.000 | no |
| microsoft/phi-4 | cot | few_shot | 474 | 0.525 | 0.529 | 196 | 97 | 99 | 0.943 | 1.000 | no |
| microsoft/phi-4 | cot | dataflow_rci | 475 | 0.526 | 0.524 | 177 | 89 | 88 | 1.000 | 1.000 | no |
| microsoft/phi-4 | cot | role | 477 | 0.528 | 0.528 | 234 | 117 | 117 | 1.000 | 1.000 | no |
| microsoft/phi-4 | cot | zero_shot | 477 | 0.528 | 0.530 | 153 | 76 | 77 | 1.000 | 1.000 | no |
| microsoft/phi-4 | few_shot | role | 474 | 0.529 | 0.529 | 90 | 45 | 45 | 1.000 | 1.000 | no |
| microsoft/phi-4 | few_shot | zero_shot | 474 | 0.529 | 0.532 | 129 | 64 | 65 | 1.000 | 1.000 | no |
| microsoft/phi-4 | role | zero_shot | 477 | 0.528 | 0.530 | 165 | 82 | 83 | 1.000 | 1.000 | no |
| openai/gpt-oss-120b | few_shot | role | 477 | 0.553 | 0.526 | 49 | 31 | 18 | 0.085 | 1.000 | no |
| openai/gpt-oss-120b | dataflow_rci | few_shot | 476 | 0.506 | 0.552 | 258 | 118 | 140 | 0.191 | 1.000 | no |
| openai/gpt-oss-120b | cot | few_shot | 465 | 0.525 | 0.557 | 157 | 71 | 86 | 0.264 | 1.000 | no |
| openai/gpt-oss-120b | dataflow | dataflow_rci | 476 | 0.531 | 0.506 | 98 | 55 | 43 | 0.266 | 1.000 | no |
| openai/gpt-oss-120b | dataflow_rci | zero_shot | 476 | 0.506 | 0.531 | 164 | 76 | 88 | 0.390 | 1.000 | no |
| openai/gpt-oss-120b | few_shot | zero_shot | 477 | 0.553 | 0.530 | 173 | 92 | 81 | 0.447 | 1.000 | no |
| openai/gpt-oss-120b | dataflow | few_shot | 477 | 0.532 | 0.553 | 230 | 110 | 120 | 0.553 | 1.000 | no |
| openai/gpt-oss-120b | cot | dataflow_rci | 464 | 0.524 | 0.506 | 150 | 79 | 71 | 0.568 | 1.000 | no |
| openai/gpt-oss-120b | cot | dataflow | 465 | 0.525 | 0.540 | 151 | 72 | 79 | 0.626 | 1.000 | no |
| openai/gpt-oss-120b | dataflow_rci | role | 476 | 0.506 | 0.525 | 269 | 130 | 139 | 0.626 | 1.000 | no |
| openai/gpt-oss-120b | dataflow | role | 477 | 0.532 | 0.526 | 239 | 121 | 118 | 0.897 | 1.000 | no |
| openai/gpt-oss-120b | cot | role | 465 | 0.525 | 0.529 | 160 | 79 | 81 | 0.937 | 1.000 | no |
| openai/gpt-oss-120b | role | zero_shot | 477 | 0.526 | 0.530 | 190 | 94 | 96 | 0.942 | 1.000 | no |
| openai/gpt-oss-120b | cot | zero_shot | 465 | 0.525 | 0.527 | 137 | 68 | 69 | 1.000 | 1.000 | no |
| openai/gpt-oss-120b | dataflow | zero_shot | 477 | 0.532 | 0.530 | 187 | 94 | 93 | 1.000 | 1.000 | no |
