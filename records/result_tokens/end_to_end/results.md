# End-to-end results (complete)

Config: `configs/result_tokens/readback_results.json`

Adherence = matching generated answers / examples with an emitted program result. Direct accuracy scores generated text against the reference on all n examples, including no-token examples.

95% percentile bootstrap over public groups, paired across metrics; adherence uses the emitted-result denominator in each resample.

Speakers selected on validation only; frozen weights and generation receipts are preserved.

| Cell | Adherence [95% CI] | No token | Direct accuracy [95% CI] | n |
|---|---|---:|---|---:|
| superclevr gemma | 0.9900 [0.9853, 0.9942] | 100 | 0.6680 [0.6459, 0.6892] | 2000 |
| cub qwen | 0.9935 [0.9900, 0.9970] | 0 | 0.8565 [0.8405, 0.8715] | 2000 |
| superclevr qwen | 0.9937 [0.9901, 0.9969] | 87 | 0.6905 [0.6691, 0.7122] | 2000 |
| cub gemma | 0.9905 [0.9855, 0.9945] | 0 | 0.7560 [0.7365, 0.7750] | 2000 |
| clutrr qwen | 0.9952 [0.9903, 1.0000] | 0 | 0.7809 [0.7518, 0.8087] | 826 |
| clutrr gemma | 0.9939 [0.9879, 0.9988] | 0 | 0.7361 [0.7046, 0.7664] | 826 |
| gsm8k qwen | 0.9955 [0.9917, 0.9985] | 0 | 0.0250 [0.0167, 0.0341] | 1319 |
| gsm8k gemma | 0.9985 [0.9962, 1.0000] | 0 | 0.0250 [0.0174, 0.0341] | 1319 |
| sat qwen | 1.0000 [1.0000, 1.0000] | 8 | 0.4981 [0.4767, 0.5186] | 2100 |
| sat gemma | 1.0000 [1.0000, 1.0000] | 8 | 0.4981 [0.4767, 0.5190] | 2100 |

## Validation and checkpoint audit

Validation adherence below is recomputed from the pinned validation records using the current denominator. Program replay agreement compares the same-forward result with the saved published prediction; matching failure states establish replay agreement only. Reader and base checkpoint hashes are verified. Some cells still differ from saved predictions on individual examples; the cause is not established, and no test-driven correction has been applied.

| Cell | Validation adherence | Validation no token / n | Published program agreement |
|---|---:|---:|---:|
| superclevr gemma | 0.995968 | 16 / 512 | 1.000000 |
| cub qwen | 0.994992 | 0 / 599 | 0.999000 |
| superclevr qwen | 0.991886 | 19 / 512 | 1.000000 |
| cub gemma | 0.991653 | 0 / 599 | 0.989500 |
| clutrr qwen | 1.000000 | 0 / 512 | 0.998789 |
| clutrr gemma | 0.998047 | 0 / 512 | 0.997579 |
| gsm8k qwen | 0.997758 | 0 / 446 | 0.986353 |
| gsm8k gemma | 0.997758 | 0 / 446 | 0.954511 |
| sat qwen | 1.000000 | 1 / 128 | 1.000000 |
| sat gemma | 1.000000 | 1 / 128 | 1.000000 |

### superclevr gemma

Reader SHA256: `43f8b891c1608ec9e1b4c356f59b6229abc38bcf2bf14b9483794960f5746c14`. Speaker SHA256: `fdbdff71626eee993de8155d6b1423bb93369a8c3ce007feaa05d3b2dbccbbfd`.
Frozen result: `records/superclevr/gemma/result_tokens/readback_test/summary.json` (SHA256 `5e23fc68b9add5866ec7e93dde8e3e05b24c415ee40247439ef950bf7926a7bf`).

### cub qwen

Reader SHA256: `14905cbee2b628e920b76db61aa53fb3d62e77cd9f3d1aef21ebfb83a3f45b46`. Speaker SHA256: `bf0f29001c28f90d774402b4f399c638cbc87acec8eae2b7c83417b164d26f73`.
Frozen result: `records/cub/qwen/result_tokens/readback_test/summary.json` (SHA256 `39d20b3383f09d4eb7748d993a47075db0d6e207ae7d71d3e31a44e6dbff404e`).

### superclevr qwen

Reader SHA256: `b9beee424e93285cea6db1aaf993525c9a07d432049881f8b8cd65176ee78112`. Speaker SHA256: `70d98163d87ba2b74c67383b614cb4cc3a9d1d1f1a116226992b743f9b63d10a`.
Frozen result: `records/superclevr/qwen/result_tokens/readback_test/summary.json` (SHA256 `d92ca7283bc17e2958f49b2f837cf7ae4b99ce8e4e48d3763f3c127d9f7c08fb`).

### cub gemma

Reader SHA256: `aa3de2f92c87d7e7071c855d0d2683af637694dd82cc4217557753ef955870e5`. Speaker SHA256: `91d42811816421f45b9bb71cb2dada244072b87ac1a7667744366e18ac890059`.
Frozen result: `records/cub/gemma/result_tokens/readback_test/summary.json` (SHA256 `2df3e62f1e20a4c1c09ad253e82dc53b3881f5427102b049a123007f4c84c706`).

### clutrr qwen

Reader SHA256: `b0889fe75684552ed8f85f0fd9d8c11c128f5014ea8499dc457d8642218985f5`. Speaker SHA256: `50cdecaff0d1fa876765497303033aa8af0e4dcce670330c018f5ea6f71711ab`.
Frozen result: `records/clutrr/qwen/result_tokens/readback_test/summary.json` (SHA256 `cbcbf7a2d6128c763a2c2da7b31eea6a447a68ce9b0bfcce2a4de3ca14b23ddd`).

### clutrr gemma

Reader SHA256: `dc8c17185ffb8ab4d237cbf2c551ac0fa9009ada83df5eb3fd268c12799c54b3`. Speaker SHA256: `94dd3ff9798ea2dd4636e16b8fe0352420eef88aac05f5af9569a13565543bed`.
Frozen result: `records/clutrr/gemma/result_tokens/readback_test/summary.json` (SHA256 `05c160b5e15621dfe985af3d26f546df0788db1efb402f4c42b5cb7526ed95c6`).

### gsm8k qwen

Reader SHA256: `a7b1f7ebd3357e3e5f0e9a88c0357a430074bd4fa1c4c1792feb7dc8ba6c2fba`. Speaker SHA256: `0aa398ff5fbf6ac0ece9380e8d0e81c2bf086c92180a178856003c0d451d8837`.
Frozen result: `records/gsm8k/qwen/result_tokens/readback_test/summary.json` (SHA256 `2b1e77aa7e2d24bde32df966da2c7b9fe7909aa3bcf69aca43473e5374147372`).

### gsm8k gemma

Reader SHA256: `523f94869fae477570283a49e8a880688eb986ed18d1890428641b0f0782fdc5`. Speaker SHA256: `351deb8eb16a13d45bdabba2f6e3d08b92238b1c0a30be55b76d02e16fadfca9`.
Frozen result: `records/gsm8k/gemma/result_tokens/readback_test/summary.json` (SHA256 `bdb9e4fe9e7316bbd44cc33eaca1cb674a9df0f5fdff0d6eeea00d532398678b`).

### sat qwen

Reader SHA256: `023fba2f40446a4ab315ab58731795ce0bd8409769f6c540806925017f262ae4`. Speaker SHA256: `59567efc0f0a5ac57069d46c2854cf890b9625c93e0af3f108a8e75b261d327b`.
Frozen result: `records/sat/qwen/result_tokens/readback_test/summary.json` (SHA256 `6b88aef50064d72d4b3a119e4f4d64eccbbb34f3b1677b59c429daccca84f280`).

### sat gemma

Reader SHA256: `493a5294a9ebbf7708cf308560529a49ebb0de3d406328124b8345c814cbe123`. Speaker SHA256: `093cab71a694012221e1e9b0febb5c9dd626580681a5ad1554562a3d6b011f7b`.
Frozen result: `records/sat/gemma/result_tokens/readback_test/summary.json` (SHA256 `69708e8920f4ad55200949e16f82abf63986c7c5ef028042f2d677ee8cb7a1da`).
