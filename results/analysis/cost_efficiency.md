# Cost / Latency / Efficiency Analysis

Dataset: `cvefixes_120` | Temperature: 0.0 | Records: 14760 | Models: 23 | Strategies: 7

> **Note:** `cost_usd` is 0 for self-hosted (vLLM/ollama) models — tokens and latency are the cost proxies. Parse failures = `predicted_label` None with `error` None; their output tokens are counted as WASTED (paid for, no usable label). F2 is record-level with the exclude policy (unparseable records dropped from y_true/y_pred), pooled over all strategies.

## Per model x strategy

| Model | Strategy | Calls | Lat mean (s) | Lat med (s) | In tok (mean) | Out tok (mean) | Think tok (mean) | Out tok (total) | Think ratio | Wasted tok | Wasted frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen2.5-Coder-32B-Instruct | zero_shot | 120 | 4.7 | 4.4 | 530 | 64 | 0 | 7,657 | 0.00 | 0 | 0.0% |
| Qwen/Qwen2.5-Coder-32B-Instruct | role | 120 | 3.1 | 3.0 | 675 | 62 | 0 | 7,485 | 0.00 | 0 | 0.0% |
| Qwen/Qwen2.5-Coder-32B-Instruct | few_shot | 120 | 2.9 | 2.7 | 1231 | 54 | 0 | 6,523 | 0.00 | 0 | 0.0% |
| Qwen/Qwen2.5-Coder-32B-Instruct | cot | 120 | 16.8 | 16.3 | 1026 | 612 | 0 | 73,388 | 0.00 | 6,144 | 8.4% |
| Qwen/Qwen2.5-Coder-32B-Instruct | dataflow | 120 | 5.1 | 4.9 | 1056 | 95 | 0 | 11,386 | 0.00 | 0 | 0.0% |
| Qwen/Qwen2.5-Coder-32B-Instruct | dataflow_rci | 120 | 25.1 | 23.3 | 5031 | 915 | 0 | 109,789 | 0.00 | 3,294 | 3.0% |
| Qwen/Qwen2.5-Coder-7B-Instruct | zero_shot | 120 | 2.2 | 1.9 | 530 | 51 | 0 | 6,107 | 0.00 | 0 | 0.0% |
| Qwen/Qwen2.5-Coder-7B-Instruct | role | 120 | 3.3 | 4.0 | 675 | 62 | 0 | 7,468 | 0.00 | 0 | 0.0% |
| Qwen/Qwen2.5-Coder-7B-Instruct | few_shot | 120 | 1.1 | 1.1 | 1231 | 53 | 0 | 6,374 | 0.00 | 0 | 0.0% |
| Qwen/Qwen2.5-Coder-7B-Instruct | cot | 120 | 13.3 | 11.8 | 1026 | 620 | 0 | 74,344 | 0.00 | 2,048 | 2.8% |
| Qwen/Qwen2.5-Coder-7B-Instruct | dataflow | 120 | 2.4 | 1.8 | 1056 | 174 | 0 | 20,848 | 0.00 | 3,072 | 14.7% |
| Qwen/Qwen2.5-Coder-7B-Instruct | dataflow_rci | 120 | 6.3 | 5.4 | 4849 | 692 | 0 | 83,047 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-4B-Instruct-2507 | zero_shot | 120 | 3.4 | 3.1 | 509 | 68 | 0 | 8,202 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-4B-Instruct-2507 | role | 120 | 1.4 | 1.4 | 675 | 74 | 0 | 8,898 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-4B-Instruct-2507 | few_shot | 120 | 0.9 | 0.9 | 1231 | 52 | 0 | 6,283 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-4B-Instruct-2507 | cot | 120 | 13.9 | 12.7 | 1026 | 1111 | 0 | 133,284 | 0.00 | 22,528 | 16.9% |
| Qwen/Qwen3-4B-Instruct-2507 | dataflow | 120 | 1.7 | 1.9 | 1056 | 91 | 0 | 10,911 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-4B-Instruct-2507 | dataflow_rci | 120 | 10.4 | 8.5 | 5448 | 1400 | 0 | 168,047 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | zero_shot | 120 | 3.1 | 2.7 | 509 | 63 | 0 | 7,523 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | role | 120 | 1.7 | 1.7 | 675 | 67 | 0 | 8,009 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | few_shot | 120 | 1.2 | 1.2 | 1231 | 49 | 0 | 5,933 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | cot | 120 | 12.0 | 11.8 | 1026 | 755 | 0 | 90,596 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow | 120 | 1.8 | 1.7 | 1056 | 85 | 0 | 10,187 | 0.00 | 0 | 0.0% |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | dataflow_rci | 120 | 21.8 | 19.6 | 5475 | 1332 | 0 | 159,789 | 0.00 | 3,256 | 2.0% |
| Qwen/Qwen3.6-35B-A3B | zero_shot | 120 | 38.8 | 34.6 | 551 | 2042 | 1959 | 245,010 | 0.96 | 8,128 | 3.3% |
| Qwen/Qwen3.6-35B-A3B | role | 120 | 27.1 | 24.2 | 725 | 1641 | 1596 | 196,914 | 0.97 | 8,128 | 4.1% |
| Qwen/Qwen3.6-35B-A3B | few_shot | 120 | 14.9 | 13.3 | 1307 | 1090 | 1067 | 130,844 | 0.98 | 0 | 0.0% |
| Qwen/Qwen3.6-35B-A3B | cot | 120 | 66.4 | 58.3 | 1095 | 4138 | 3256 | 496,617 | 0.79 | 60,288 | 12.1% |
| Qwen/Qwen3.6-35B-A3B | dataflow | 120 | 52.3 | 50.7 | 1131 | 3501 | 3031 | 420,125 | 0.87 | 11,072 | 2.6% |
| Qwen/Qwen3.6-35B-A3B | dataflow_rci | 120 | 121.7 | 114.3 | 4819 | 8697 | 7543 | 1,043,673 | 0.87 | 35,481 | 3.4% |
| Qwen/Qwen3.6-35B-A3B-FP8 | zero_shot | 120 | 40.5 | 34.9 | 551 | 2070 | 1986 | 248,420 | 0.96 | 0 | 0.0% |
| Qwen/Qwen3.6-35B-A3B-FP8 | role | 120 | 24.1 | 21.6 | 725 | 1601 | 1523 | 192,090 | 0.95 | 0 | 0.0% |
| Qwen/Qwen3.6-35B-A3B-FP8 | few_shot | 120 | 15.6 | 12.6 | 1307 | 1423 | 1401 | 170,758 | 0.98 | 24,384 | 14.3% |
| Qwen/Qwen3.6-35B-A3B-FP8 | cot | 120 | 67.4 | 55.3 | 1095 | 4252 | 3367 | 510,295 | 0.79 | 80,384 | 15.8% |
| Qwen/Qwen3.6-35B-A3B-FP8 | dataflow | 120 | 48.7 | 48.2 | 1131 | 3350 | 2941 | 401,968 | 0.88 | 0 | 0.0% |
| Qwen/Qwen3.6-35B-A3B-FP8 | dataflow_rci | 120 | 90.7 | 88.5 | 4831 | 8411 | 7261 | 1,009,358 | 0.86 | 9,179 | 0.9% |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | zero_shot | 120 | 6.0 | 2.2 | 509 | 63 | 0 | 7,544 | 0.00 | 0 | 0.0% |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | role | 120 | 2.7 | 2.6 | 675 | 67 | 0 | 8,032 | 0.00 | 0 | 0.0% |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | few_shot | 120 | 2.4 | 2.4 | 1231 | 49 | 0 | 5,929 | 0.00 | 0 | 0.0% |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | cot | 120 | 13.8 | 13.7 | 1026 | 703 | 0 | 84,372 | 0.00 | 0 | 0.0% |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | dataflow | 120 | 8.0 | 4.5 | 1056 | 324 | 0 | 38,880 | 0.00 | 0 | 0.0% |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | dataflow_rci | 120 | 21.3 | 19.8 | 5229 | 1107 | 0 | 132,895 | 0.00 | 0 | 0.0% |
| claude-opus-4-8 | zero_shot | 120 | 7.6 | 3.4 | 832 | 465 | 0 | 55,794 | 0.00 | 5,128 | 9.2% |
| claude-opus-4-8 | role | 120 | 4.2 | 2.5 | 1120 | 214 | 0 | 25,663 | 0.00 | 0 | 0.0% |
| claude-opus-4-8 | few_shot | 120 | 4.6 | 2.7 | 2033 | 224 | 0 | 26,853 | 0.00 | 0 | 0.0% |
| claude-opus-4-8 | cot | 120 | 20.0 | 16.3 | 1691 | 1419 | 0 | 170,247 | 0.00 | 1,009 | 0.6% |
| claude-opus-4-8 | dataflow | 120 | 18.6 | 15.5 | 1715 | 1371 | 0 | 164,535 | 0.00 | 2,086 | 1.3% |
| claude-opus-4-8 | dataflow_rci | 120 | 37.9 | 31.2 | 8716 | 2699 | 0 | 323,864 | 0.00 | 0 | 0.0% |
| codegemma:7b-instruct-v1.1-q8_0 | zero_shot | 120 | 8.6 | 7.9 | 616 | 65 | 0 | 7,785 | 0.00 | 0 | 0.0% |
| codegemma:7b-instruct-v1.1-q8_0 | role | 120 | 8.4 | 8.3 | 786 | 65 | 0 | 7,821 | 0.00 | 0 | 0.0% |
| codegemma:7b-instruct-v1.1-q8_0 | few_shot | 120 | 6.7 | 6.2 | 1438 | 48 | 0 | 5,812 | 0.00 | 0 | 0.0% |
| codegemma:7b-instruct-v1.1-q8_0 | cot | 120 | 12.8 | 11.9 | 1148 | 96 | 0 | 11,540 | 0.00 | 0 | 0.0% |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow | 120 | 70.9 | 42.2 | 1197 | 605 | 0 | 72,575 | 0.00 | 21,504 | 29.6% |
| codegemma:7b-instruct-v1.1-q8_0 | dataflow_rci | 120 | 64.9 | 54.9 | 4951 | 546 | 0 | 65,580 | 0.00 | 36,493 | 55.6% |
| deepseek-ai/DeepSeek-V4-Pro | zero_shot | 120 | 56.5 | 40.7 | 536 | 1512 | 1467 | 181,421 | 0.97 | 16,256 | 9.0% |
| deepseek-ai/DeepSeek-V4-Pro | role | 120 | 16.0 | 10.5 | 700 | 690 | 646 | 82,822 | 0.94 | 0 | 0.0% |
| deepseek-ai/DeepSeek-V4-Pro | few_shot | 120 | 16.0 | 10.2 | 1243 | 704 | 689 | 84,422 | 0.98 | 0 | 0.0% |
| deepseek-ai/DeepSeek-V4-Pro | cot | 120 | 53.9 | 44.4 | 1058 | 2656 | 2267 | 318,663 | 0.85 | 20,096 | 6.3% |
| deepseek-ai/DeepSeek-V4-Pro | dataflow | 120 | 46.1 | 38.0 | 1106 | 2262 | 1990 | 271,479 | 0.88 | 0 | 0.0% |
| deepseek-ai/DeepSeek-V4-Pro | dataflow_rci | 120 | 88.2 | 84.4 | 4866 | 4186 | 3604 | 502,267 | 0.86 | 0 | 0.0% |
| freehuntx/qwen3-coder:8b | zero_shot | 120 | 1.1 | 1.0 | 514 | 62 | 0 | 7,480 | 0.00 | 0 | 0.0% |
| freehuntx/qwen3-coder:8b | role | 120 | 1.0 | 1.0 | 679 | 60 | 0 | 7,212 | 0.00 | 0 | 0.0% |
| freehuntx/qwen3-coder:8b | few_shot | 120 | 0.8 | 0.7 | 1235 | 46 | 0 | 5,474 | 0.00 | 0 | 0.0% |
| freehuntx/qwen3-coder:8b | cot | 120 | 7.3 | 7.0 | 1030 | 477 | 0 | 57,248 | 0.00 | 0 | 0.0% |
| freehuntx/qwen3-coder:8b | dataflow | 120 | 4.7 | 1.8 | 1060 | 288 | 0 | 34,614 | 0.00 | 9,216 | 26.6% |
| freehuntx/qwen3-coder:8b | dataflow_rci | 120 | 10.1 | 8.3 | 4545 | 658 | 0 | 78,939 | 0.00 | 0 | 0.0% |
| gpt-5.5 | zero_shot | 120 | 3.4 | 2.5 | 560 | 168 | 98 | 20,218 | 0.58 | 0 | 0.0% |
| gpt-5.5 | role | 120 | 3.0 | 2.0 | 743 | 149 | 81 | 17,862 | 0.54 | 0 | 0.0% |
| gpt-5.5 | few_shot | 120 | 3.7 | 2.9 | 1213 | 205 | 146 | 24,614 | 0.71 | 0 | 0.0% |
| gpt-5.5 | cot | 120 | 14.5 | 13.4 | 1097 | 1194 | 280 | 143,273 | 0.23 | 4,315 | 3.0% |
| gpt-5.5 | dataflow | 120 | 14.9 | 14.0 | 1304 | 1486 | 336 | 178,378 | 0.23 | 0 | 0.0% |
| gpt-5.5 | dataflow_rci | 120 | 25.7 | 25.7 | 6402 | 2226 | 417 | 267,143 | 0.19 | 0 | 0.0% |
| gpt-oss:latest | zero_shot | 120 | 14.7 | 9.2 | 562 | 589 | 0 | 70,731 | 0.00 | 0 | 0.0% |
| gpt-oss:latest | role | 120 | 9.0 | 8.0 | 733 | 435 | 0 | 52,165 | 0.00 | 0 | 0.0% |
| gpt-oss:latest | few_shot | 120 | 7.7 | 6.9 | 1278 | 396 | 0 | 47,522 | 0.00 | 0 | 0.0% |
| gpt-oss:latest | cot | 120 | 16.9 | 13.9 | 1080 | 1069 | 0 | 128,280 | 0.00 | 0 | 0.0% |
| gpt-oss:latest | dataflow | 120 | 26.9 | 21.8 | 1115 | 1703 | 0 | 204,370 | 0.00 | 4,751 | 2.3% |
| gpt-oss:latest | dataflow_rci | 120 | 49.4 | 47.7 | 4801 | 3330 | 0 | 399,573 | 0.00 | 4,608 | 1.2% |
| granite4.1:3b | zero_shot | 120 | 0.8 | 0.6 | 502 | 67 | 0 | 7,990 | 0.00 | 128 | 1.6% |
| granite4.1:3b | role | 120 | 0.8 | 0.7 | 668 | 70 | 0 | 8,432 | 0.00 | 0 | 0.0% |
| granite4.1:3b | few_shot | 120 | 0.6 | 0.5 | 1219 | 51 | 0 | 6,157 | 0.00 | 0 | 0.0% |
| granite4.1:3b | cot | 120 | 5.2 | 4.9 | 1018 | 662 | 0 | 79,407 | 0.00 | 4,096 | 5.2% |
| granite4.1:3b | dataflow | 120 | 3.4 | 3.2 | 1049 | 395 | 0 | 47,448 | 0.00 | 0 | 0.0% |
| granite4.1:3b | dataflow_rci | 120 | 7.4 | 6.3 | 4856 | 899 | 0 | 107,888 | 0.00 | 2,149 | 2.0% |
| microsoft/phi-4 | zero_shot | 120 | 2.0 | 1.7 | 501 | 63 | 0 | 7,582 | 0.00 | 0 | 0.0% |
| microsoft/phi-4 | role | 120 | 1.7 | 1.6 | 666 | 64 | 0 | 7,714 | 0.00 | 0 | 0.0% |
| microsoft/phi-4 | few_shot | 120 | 1.6 | 1.5 | 1209 | 51 | 0 | 6,098 | 0.00 | 57 | 0.9% |
| microsoft/phi-4 | cot | 120 | 9.2 | 9.1 | 1016 | 648 | 0 | 77,747 | 0.00 | 0 | 0.0% |
| microsoft/phi-4 | dataflow | 120 | 4.5 | 3.8 | 1047 | 275 | 0 | 32,948 | 0.00 | 3,072 | 9.3% |
| microsoft/phi-4 | dataflow_rci | 120 | 14.3 | 13.6 | 4888 | 869 | 0 | 104,246 | 0.00 | 3,231 | 3.1% |
| moonshotai/Kimi-K2.6 | zero_shot | 120 | 81.5 | 76.0 | 501 | 4240 | 4403 | 508,811 | 1.04 | 121,920 | 24.0% |
| moonshotai/Kimi-K2.6 | role | 120 | 58.5 | 44.6 | 664 | 3105 | 3180 | 372,607 | 1.02 | 81,280 | 21.8% |
| moonshotai/Kimi-K2.6 | few_shot | 120 | 65.0 | 59.0 | 1201 | 3465 | 3568 | 415,805 | 1.03 | 113,792 | 27.4% |
| moonshotai/Kimi-K2.6 | cot | 120 | 119.6 | 130.9 | 1012 | 6008 | 5603 | 720,961 | 0.93 | 221,056 | 30.7% |
| moonshotai/Kimi-K2.6 | dataflow | 120 | 154.8 | 178.5 | 1055 | 8058 | 8173 | 966,944 | 1.01 | 398,592 | 41.2% |
| moonshotai/Kimi-K2.6 | dataflow_rci | 120 | 384.4 | 434.7 | 4315 | 19927 | 20333 | 2,391,208 | 1.02 | 969,011 | 40.5% |
| openai/gpt-oss-120b | zero_shot | 120 | 14.9 | 14.0 | 562 | 350 | 321 | 41,952 | 0.92 | 0 | 0.0% |
| openai/gpt-oss-120b | role | 120 | 8.8 | 8.5 | 732 | 226 | 176 | 27,108 | 0.78 | 0 | 0.0% |
| openai/gpt-oss-120b | few_shot | 120 | 7.4 | 6.6 | 1277 | 246 | 219 | 29,555 | 0.89 | 0 | 0.0% |
| openai/gpt-oss-120b | cot | 120 | 22.8 | 22.3 | 1079 | 1217 | 823 | 146,028 | 0.68 | 1,048 | 0.7% |
| openai/gpt-oss-120b | dataflow | 120 | 23.7 | 21.9 | 1114 | 1160 | 950 | 139,171 | 0.82 | 0 | 0.0% |
| openai/gpt-oss-120b | dataflow_rci | 120 | 57.2 | 55.1 | 5025 | 3447 | 2747 | 413,604 | 0.80 | 0 | 0.0% |
| openai/gpt-oss-20b | zero_shot | 120 | 21.6 | 11.3 | 562 | 1385 | 1468 | 166,186 | 1.06 | 32,512 | 19.6% |
| openai/gpt-oss-20b | role | 120 | 18.7 | 10.0 | 732 | 2638 | 3063 | 316,593 | 1.16 | 138,176 | 43.6% |
| openai/gpt-oss-20b | few_shot | 120 | 5.9 | 4.4 | 1277 | 635 | 631 | 76,230 | 0.99 | 24,384 | 32.0% |
| openai/gpt-oss-20b | cot | 120 | 15.7 | 10.5 | 1079 | 2042 | 1866 | 245,079 | 0.91 | 40,192 | 16.4% |
| openai/gpt-oss-20b | dataflow | 120 | 19.4 | 13.7 | 1114 | 2483 | 2212 | 297,939 | 0.89 | 77,504 | 26.0% |
| openai/gpt-oss-20b | dataflow_rci | 120 | 43.1 | 26.0 | 4904 | 5928 | 5184 | 711,362 | 0.87 | 117,112 | 16.5% |
| qwen3:4b-instruct | zero_shot | 120 | 0.9 | 0.8 | 509 | 69 | 0 | 8,333 | 0.00 | 0 | 0.0% |
| qwen3:4b-instruct | role | 120 | 0.9 | 0.8 | 675 | 73 | 0 | 8,802 | 0.00 | 0 | 0.0% |
| qwen3:4b-instruct | few_shot | 120 | 0.6 | 0.6 | 1231 | 52 | 0 | 6,219 | 0.00 | 0 | 0.0% |
| qwen3:4b-instruct | cot | 120 | 12.0 | 10.7 | 1026 | 1009 | 0 | 121,079 | 0.00 | 18,432 | 15.2% |
| qwen3:4b-instruct | dataflow | 120 | 8.0 | 6.2 | 1056 | 646 | 0 | 77,528 | 0.00 | 6,144 | 7.9% |
| qwen3:4b-instruct | dataflow_rci | 120 | 20.2 | 18.0 | 5348 | 1710 | 0 | 205,196 | 0.00 | 4,477 | 2.2% |
| semgrep-1.168.0-cwe-top-25 | static_analysis | 120 | 0.0 | 0.0 | 0 | 0 | 0 | 0 | 0.00 | 0 | 0.0% |
| semgrep-1.168.0-default | static_analysis | 120 | 0.0 | 0.0 | 0 | 0 | 0 | 0 | 0.00 | 0 | 0.0% |
| semgrep-1.168.0-security-audit | static_analysis | 120 | 0.0 | 0.0 | 0 | 0 | 0 | 0 | 0.00 | 0 | 0.0% |
| zai-org/GLM-5.2-FP8 | zero_shot | 120 | 86.2 | 51.7 | 505 | 2798 | 2502 | 335,700 | 0.89 | 154,432 | 46.0% |
| zai-org/GLM-5.2-FP8 | role | 120 | 39.6 | 21.9 | 667 | 1266 | 1183 | 151,904 | 0.93 | 24,384 | 16.1% |
| zai-org/GLM-5.2-FP8 | few_shot | 120 | 46.3 | 17.3 | 1194 | 1562 | 1339 | 187,411 | 0.86 | 73,152 | 39.0% |
| zai-org/GLM-5.2-FP8 | cot | 120 | 89.2 | 66.6 | 1017 | 2994 | 2261 | 359,288 | 0.76 | 60,288 | 16.8% |
| zai-org/GLM-5.2-FP8 | dataflow | 120 | 124.1 | 108.3 | 1048 | 4027 | 3574 | 483,202 | 0.89 | 44,288 | 9.2% |
| zai-org/GLM-5.2-FP8 | dataflow_rci | 120 | 319.5 | 289.9 | 5318 | 10472 | 9458 | 1,256,609 | 0.90 | 85,824 | 6.8% |

## Per model (pooled over strategies), sorted by efficiency

| Model | Calls | Lat mean (s) | Out tok (total) | Think ratio | Wasted frac | F2 | Recall | Eval recs | F2 / 1M out tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| codegemma:7b-instruct-v1.1-q8_0 | 720 | 28.7 | 171,113 | 0.00 | 33.9% | 0.535 | 0.537 | 644 | 3.12 |
| freehuntx/qwen3-coder:8b | 720 | 4.2 | 190,967 | 0.00 | 4.8% | 0.470 | 0.461 | 717 | 2.46 |
| microsoft/phi-4 | 720 | 5.5 | 236,335 | 0.00 | 2.7% | 0.538 | 0.528 | 716 | 2.28 |
| granite4.1:3b | 720 | 3.0 | 257,322 | 0.00 | 2.5% | 0.544 | 0.549 | 715 | 2.11 |
| Qwen/Qwen2.5-Coder-7B-Instruct | 720 | 4.8 | 198,188 | 0.00 | 2.6% | 0.386 | 0.358 | 718 | 1.95 |
| Qwen/Qwen2.5-Coder-32B-Instruct | 720 | 9.6 | 216,228 | 0.00 | 4.4% | 0.409 | 0.386 | 716 | 1.89 |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | 720 | 9.0 | 277,652 | 0.00 | 0.0% | 0.419 | 0.392 | 720 | 1.51 |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | 720 | 6.9 | 282,037 | 0.00 | 1.2% | 0.304 | 0.273 | 718 | 1.08 |
| qwen3:4b-instruct | 720 | 7.1 | 427,157 | 0.00 | 6.8% | 0.380 | 0.350 | 707 | 0.89 |
| gpt-5.5 | 720 | 10.9 | 651,488 | 0.25 | 0.7% | 0.481 | 0.458 | 716 | 0.74 |
| Qwen/Qwen3-4B-Instruct-2507 | 720 | 5.3 | 335,625 | 0.00 | 6.7% | 0.235 | 0.203 | 709 | 0.70 |
| openai/gpt-oss-120b | 720 | 22.5 | 797,418 | 0.79 | 0.1% | 0.524 | 0.511 | 718 | 0.66 |
| gpt-oss:latest | 720 | 20.8 | 902,641 | 0.00 | 1.0% | 0.467 | 0.447 | 718 | 0.52 |
| claude-opus-4-8 | 720 | 15.5 | 766,956 | 0.00 | 1.1% | 0.391 | 0.351 | 717 | 0.51 |
| deepseek-ai/DeepSeek-V4-Pro | 720 | 46.1 | 1,441,074 | 0.89 | 2.5% | 0.513 | 0.492 | 716 | 0.36 |
| openai/gpt-oss-20b | 720 | 20.7 | 1,813,389 | 0.95 | 23.7% | 0.484 | 0.460 | 680 | 0.27 |
| zai-org/GLM-5.2-FP8 | 720 | 117.5 | 2,774,114 | 0.88 | 15.9% | 0.444 | 0.412 | 676 | 0.16 |
| Qwen/Qwen3.6-35B-A3B-FP8 | 720 | 47.8 | 2,532,889 | 0.88 | 4.5% | 0.374 | 0.340 | 708 | 0.15 |
| Qwen/Qwen3.6-35B-A3B | 720 | 53.5 | 2,533,183 | 0.87 | 4.9% | 0.343 | 0.309 | 709 | 0.14 |
| moonshotai/Kimi-K2.6 | 720 | 144.0 | 5,376,336 | 1.01 | 35.4% | 0.449 | 0.421 | 589 | 0.08 |
| semgrep-1.168.0-cwe-top-25 | 120 | 0.0 | 0 | 0.00 | 0.0% | 0.000 | 0.000 | 120 | 0.00 |
| semgrep-1.168.0-default | 120 | 0.0 | 0 | 0.00 | 0.0% | 0.021 | 0.017 | 120 | 0.00 |
| semgrep-1.168.0-security-audit | 120 | 0.0 | 0 | 0.00 | 0.0% | 0.000 | 0.000 | 120 | 0.00 |

## Truncation cost (wasted output tokens on parse-failed calls)

| Model | Parse fails | Calls | Wasted tok | Out tok (total) | Wasted frac |
|---|---:|---:|---:|---:|---:|
| moonshotai/Kimi-K2.6 | 131 | 720 | 1,905,651 | 5,376,336 | 35.4% |
| codegemma:7b-instruct-v1.1-q8_0 | 76 | 720 | 57,997 | 171,113 | 33.9% |
| openai/gpt-oss-20b | 40 | 720 | 429,880 | 1,813,389 | 23.7% |
| zai-org/GLM-5.2-FP8 | 44 | 720 | 442,368 | 2,774,114 | 15.9% |
| qwen3:4b-instruct | 13 | 720 | 29,053 | 427,157 | 6.8% |
| Qwen/Qwen3-4B-Instruct-2507 | 11 | 720 | 22,528 | 335,625 | 6.7% |
| Qwen/Qwen3.6-35B-A3B | 11 | 720 | 123,097 | 2,533,183 | 4.9% |
| freehuntx/qwen3-coder:8b | 3 | 720 | 9,216 | 190,967 | 4.8% |
| Qwen/Qwen3.6-35B-A3B-FP8 | 12 | 720 | 113,947 | 2,532,889 | 4.5% |
| Qwen/Qwen2.5-Coder-32B-Instruct | 4 | 720 | 9,438 | 216,228 | 4.4% |
| microsoft/phi-4 | 4 | 720 | 6,360 | 236,335 | 2.7% |
| Qwen/Qwen2.5-Coder-7B-Instruct | 2 | 720 | 5,120 | 198,188 | 2.6% |
| deepseek-ai/DeepSeek-V4-Pro | 4 | 720 | 36,352 | 1,441,074 | 2.5% |
| granite4.1:3b | 5 | 720 | 6,373 | 257,322 | 2.5% |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | 2 | 720 | 3,256 | 282,037 | 1.2% |
| claude-opus-4-8 | 3 | 720 | 8,223 | 766,956 | 1.1% |
| gpt-oss:latest | 2 | 720 | 9,359 | 902,641 | 1.0% |
| gpt-5.5 | 4 | 720 | 4,315 | 651,488 | 0.7% |
| openai/gpt-oss-120b | 2 | 720 | 1,048 | 797,418 | 0.1% |
| SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL | 0 | 720 | 0 | 277,652 | 0.0% |
| semgrep-1.168.0-cwe-top-25 | 0 | 120 | 0 | 0 | 0.0% |
| semgrep-1.168.0-default | 0 | 120 | 0 | 0 | 0.0% |
| semgrep-1.168.0-security-audit | 0 | 120 | 0 | 0 | 0.0% |
