# Full-pool spoken results

Config: `configs/result_tokens/full_pool_readback_results.json`

Adherence = matching generated answers / examples with an emitted program result. Direct accuracy scores generated text against the reference on all n examples, including no-token examples.

| Cell | Spoken accuracy [95% CI] | Program accuracy [95% CI] | Adherence [95% CI] | No token | n |
|---|---|---:|---|---:|---:|
| superclevr gemma | 0.6474 [0.6366, 0.6583] | 0.6456 [0.6346, 0.6563] | 0.9899 [0.9878, 0.9919] | 565 | 10355 |
| cub qwen | 0.8652 [0.8561, 0.8737] | 0.8654 [0.8564, 0.8738] | 0.9971 [0.9955, 0.9983] | 0 | 5794 |
| superclevr qwen | 0.6668 [0.6555, 0.6778] | 0.6658 [0.6542, 0.6771] | 0.9930 [0.9913, 0.9947] | 468 | 10355 |
| cub gemma | 0.8174 [0.8076, 0.8276] | 0.8172 [0.8074, 0.8271] | 0.9905 [0.9879, 0.9929] | 0 | 5794 |
| clutrr qwen | 0.7809 [0.7518, 0.8087] | 0.7797 [0.7506, 0.8087] | 0.9952 [0.9903, 1.0000] | 0 | 826 |
| clutrr gemma | 0.7361 [0.7046, 0.7664] | 0.7361 [0.7046, 0.7664] | 0.9939 [0.9879, 0.9988] | 0 | 826 |
| gsm8k qwen | 0.0250 [0.0167, 0.0341] | 0.0250 [0.0167, 0.0341] | 0.9955 [0.9917, 0.9985] | 0 | 1319 |
| gsm8k gemma | 0.0250 [0.0174, 0.0341] | 0.0250 [0.0174, 0.0341] | 0.9985 [0.9962, 1.0000] | 0 | 1319 |
| sat qwen | 0.4981 [0.4767, 0.5186] | 0.4981 [0.4767, 0.5186] | 1.0000 [1.0000, 1.0000] | 8 | 2100 |
| sat gemma | 0.4981 [0.4767, 0.5190] | 0.4981 [0.4767, 0.5190] | 1.0000 [1.0000, 1.0000] | 8 | 2100 |
