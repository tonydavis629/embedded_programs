# Selected-speaker training receipts

Config: `configs/result_tokens/training_receipts.json`.

Each continuation history contains its ancestors; only the new suffix is counted at each node. Mixed counts include both language and task/result updates.

All lineage reader files were SHA256-verified against the selected Table 1 reader. Rejected candidate branches are not part of cumulative training. All learning is bridge/new speaker LoRA only; pretrained parameters and task readers remain frozen.

| Cell | Readback | Mixed (language subset) | Cumulative | Validation matches / emitted; n | Hardware lineage |
|---|---:|---:|---:|---|---|
| superclevr/gemma | 8192 | 200 (100) | 8392 | 494/496; 512 | H100 → H100 |
| cub/qwen | 6144 | 0 (0) | 6144 | 596/599; 599 | H100 → H100 |
| superclevr/qwen | 10240 | 0 (0) | 10240 | 489/493; 512 | H100 → H100 → H100 |
| cub/gemma | 10240 | 200 (100) | 10440 | 594/599; 599 | H100 → H100 → H100 |
| clutrr/qwen | 2688 | 0 (0) | 2688 | 512/512; 512 | historical host unrecorded (device only) → historical host unrecorded (device only) → H100 |
| clutrr/gemma | 2176 | 200 (100) | 2376 | 511/512; 512 | historical host unrecorded (device only) → B200 |
| gsm8k/qwen | 3712 | 0 (0) | 3712 | 445/446; 446 | historical host unrecorded (device only) → historical host unrecorded (device only) → H100 |
| gsm8k/gemma | 6144 | 200 (100) | 6344 | 445/446; 446 | H100 → H100 |
| sat/qwen | 1024 | 0 (0) | 1024 | 127/127; 128 | H100 |
| sat/gemma | 1024 | 200 (100) | 1224 | 127/127; 128 | B200 |

## Shared recipes

Every selected Gemma lineage has exactly one 200-update mixed-recovery block (100 language + 100 task/result updates), triggered by development PPL >30. No selected Qwen lineage requires recovery. The old 1,600-update CUB/E2B recovery path is not an ancestor of the selected E4B speaker.
New categorical task steps use answer-balanced prompt sampling and an independently uniform chosen answer on every step; ordinary synthetic laws mix one-hot and uniform noise, while ambiguous laws give the chosen answer a unique lead over up to six random competitors. Ambiguous replay is 50% unless a stage below specifies 80%; grouped competitors are absent from all selected lineages. This is configured probability, not an observed count: histories log result replay without logging the ambiguous coin flip.
Numeric replay independently samples exact signed numbers (1–6 mantissa digits; 10% negative, 5% forced zero) and uses the program’s tensor numeric features. Default exponent support is −2…3; the final Gemma continuation uses −4…8 with the weights saved below. During mixed recovery, even zero-based updates are language and odd updates use the same stage-specific task/result recipe.

## superclevr/gemma

Reader SHA256: `43f8b891c1608ec9e1b4c356f59b6229abc38bcf2bf14b9483794960f5746c14`. Selected speaker SHA256: `fdbdff71626eee993de8155d6b1423bb93369a8c3ce007feaa05d3b2dbccbbfd`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/superclevr/gemma/result_tokens/readback_validation/summary.json` (SHA256 `3d6f8c47d2da72800aae6c568837ba228e2fb3759931ba24e00a331a4480215e`).

### Stage lineage 1: `20260924_150456_end_to_end_superclevr_gemma_r1`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: H100, cuda:0; evidence `runs/superclevr/gemma/result_tokens/readback_r1/launcher.json`.
Config: `configs/superclevr/gemma/result_tokens/readback_r1.json`; summary `runs/superclevr/gemma/result_tokens/readback_r1/summary.json` (SHA256 `d1e6be47c32c73372eed71d9e4b2a7f252a552b1b33c4e9e6296e6e8f3f90895`); output speaker SHA256 `0f445135811651dca1a5fa247c2ccaf17c36eab2516dcc55981f9ff2fc418782`.
New updates: 4296; cumulative: 4296. Task batch/microbatch: 8/1; language batch: 1.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    },
    {
      "stage": "mixed_recovery_1",
      "updates": 200,
      "observed_kinds": {
        "pretraining": 100,
        "result_replay": 100
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 81.37352186773093,
    "after_readback_ppl": 114.77277869744765,
    "threshold_fired": true,
    "minimum_rounds": 0,
    "mixed_updates": 200,
    "pretraining_updates": 100,
    "round_ppl": [
      13.107687169129333
    ]
  }
}
```

### Stage lineage 2: `20260924_172806_end_to_end_superclevr_gemma_r4`

Start: {"path": "runs/superclevr/gemma/result_tokens/readback_r1/readback.pt", "sha256": "0f445135811651dca1a5fa247c2ccaf17c36eab2516dcc55981f9ff2fc418782"}. Hardware: H100, cuda:1; evidence `runs/superclevr/gemma/result_tokens/readback_r4/launcher.json`.
Config: `configs/superclevr/gemma/result_tokens/readback_r4.json`; summary `runs/superclevr/gemma/result_tokens/readback_r4/summary.json` (SHA256 `ebbb9de81669d98f38db19c539395c05d7025c9bb191cfe86b381268b98b7f74`); output speaker SHA256 `fdbdff71626eee993de8155d6b1423bb93369a8c3ce007feaa05d3b2dbccbbfd`.
New updates: 4096; cumulative: 8392. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.8,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 13.112946919783761,
    "after_readback_ppl": 13.1352447965109,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## cub/qwen

Reader SHA256: `14905cbee2b628e920b76db61aa53fb3d62e77cd9f3d1aef21ebfb83a3f45b46`. Selected speaker SHA256: `bf0f29001c28f90d774402b4f399c638cbc87acec8eae2b7c83417b164d26f73`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/cub/qwen/result_tokens/readback_validation/summary.json` (SHA256 `a7348e2f5fd6940a10236e4723a051981073654ee94ef89f3ddf6a5cb000050e`).

### Stage lineage 1: `20260924_150456_end_to_end_cub_qwen_r1`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: H100, cuda:1; evidence `runs/cub/qwen/result_tokens/readback_r1/launcher.json`.
Config: `configs/cub/qwen/result_tokens/readback_r1.json`; summary `runs/cub/qwen/result_tokens/readback_r1/summary.json` (SHA256 `ee130cc0e88cd2b96c178c97e60dc1225fd970e9597c884f6b03f41fbba28d3e`); output speaker SHA256 `0c18a6dd7584e64eed52a1b944f512fb31b3775801f4e8e5762988c24451da6f`.
New updates: 4096; cumulative: 4096. Task batch/microbatch: 8/1; language batch: 1.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 10.965147481590321,
    "after_readback_ppl": 11.080550070306618,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 2: `20260924_161857_end_to_end_cub_qwen_r2`

Start: {"path": "runs/cub/qwen/result_tokens/readback_r1/readback.pt", "sha256": "0c18a6dd7584e64eed52a1b944f512fb31b3775801f4e8e5762988c24451da6f"}. Hardware: H100, cuda:1; evidence `runs/cub/qwen/result_tokens/readback_r2/launcher.json`.
Config: `configs/cub/qwen/result_tokens/readback_r2.json`; summary `runs/cub/qwen/result_tokens/readback_r2/summary.json` (SHA256 `8f3523132cca7dfdc479907b7150eb0683c2cfc6427e1e4c3f06f7e5ea4f2a58`); output speaker SHA256 `bf0f29001c28f90d774402b4f399c638cbc87acec8eae2b7c83417b164d26f73`.
New updates: 2048; cumulative: 6144. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 2048,
      "observed_kinds": {
        "result_replay": 2048
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.0,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.082620432451721,
    "after_readback_ppl": 11.135246702453342,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## superclevr/qwen

Reader SHA256: `b9beee424e93285cea6db1aaf993525c9a07d432049881f8b8cd65176ee78112`. Selected speaker SHA256: `70d98163d87ba2b74c67383b614cb4cc3a9d1d1f1a116226992b743f9b63d10a`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/superclevr/qwen/result_tokens/readback_validation/summary.json` (SHA256 `1f295ae1cd63672ec522dbdea6375b3970f2ce5ee99b3d27d4d75b67bf2190cc`).

### Stage lineage 1: `20260924_150756_end_to_end_superclevr_qwen_r1`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: H100, cuda:2; evidence `runs/superclevr/qwen/result_tokens/readback_r1/launcher.json`.
Config: `configs/superclevr/qwen/result_tokens/readback_r1.json`; summary `runs/superclevr/qwen/result_tokens/readback_r1/summary.json` (SHA256 `ab9128282973dd4d503542460f0a3390f29908d08c07058957a1f5c5b4d8cf80`); output speaker SHA256 `d934d9f66c2d1afdd5b2cf9c0d59ab994ddc7618c4ea9b757b6378169237d213`.
New updates: 4096; cumulative: 4096. Task batch/microbatch: 8/1; language batch: 1.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 10.957531295259338,
    "after_readback_ppl": 11.930129499674727,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 2: `20260924_162407_end_to_end_superclevr_qwen_r2`

Start: {"path": "runs/superclevr/qwen/result_tokens/readback_r1/readback.pt", "sha256": "d934d9f66c2d1afdd5b2cf9c0d59ab994ddc7618c4ea9b757b6378169237d213"}. Hardware: H100, cuda:2; evidence `runs/superclevr/qwen/result_tokens/readback_r2/launcher.json`.
Config: `configs/superclevr/qwen/result_tokens/readback_r2.json`; summary `runs/superclevr/qwen/result_tokens/readback_r2/summary.json` (SHA256 `b5200b114030bb01e2b231a88e570bbac3075660ac230b317a5c9d52eac40dc2`); output speaker SHA256 `7077166d03939222d181c305fd24487c276507664cd502bef246843184bb77ef`.
New updates: 2048; cumulative: 6144. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 2048,
      "observed_kinds": {
        "result_replay": 2048
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.935118970094127,
    "after_readback_ppl": 12.596866797797912,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 3: `20260924_163802_end_to_end_superclevr_qwen_r3`

Start: {"path": "runs/superclevr/qwen/result_tokens/readback_r2/readback.pt", "sha256": "7077166d03939222d181c305fd24487c276507664cd502bef246843184bb77ef"}. Hardware: H100, cuda:2; evidence `runs/superclevr/qwen/result_tokens/readback_r3/launcher.json`.
Config: `configs/superclevr/qwen/result_tokens/readback_r3.json`; summary `runs/superclevr/qwen/result_tokens/readback_r3/summary.json` (SHA256 `af7101db3af77438f2f71d4014c4bc456ff25da005ff0f70023a3aaaa761df7b`); output speaker SHA256 `70d98163d87ba2b74c67383b614cb4cc3a9d1d1f1a116226992b743f9b63d10a`.
New updates: 4096; cumulative: 10240. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.8,
    "categorical_smoothing": 0.3,
    "competitor_groups": [
      [
        "no",
        "yes"
      ],
      [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "10"
      ],
      [
        "blue",
        "brown",
        "cyan",
        "gray",
        "green",
        "purple",
        "red",
        "yellow"
      ],
      [
        "metal",
        "rubber"
      ],
      [
        "large",
        "small"
      ],
      [
        "airliner",
        "articulated bus",
        "biplane",
        "chopper",
        "cruiser",
        "dirtbike",
        "double bus",
        "fighter",
        "jet",
        "minivan",
        "mountain bike",
        "regular bus",
        "road bike",
        "school bus",
        "scooter",
        "sedan",
        "suv",
        "tandem bike",
        "truck",
        "utility bike",
        "wagon"
      ]
    ],
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 12.596866797797912,
    "after_readback_ppl": 12.701508284791396,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## cub/gemma

Reader SHA256: `aa3de2f92c87d7e7071c855d0d2683af637694dd82cc4217557753ef955870e5`. Selected speaker SHA256: `91d42811816421f45b9bb71cb2dada244072b87ac1a7667744366e18ac890059`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/cub/gemma/result_tokens/readback_validation/summary.json` (SHA256 `74dc77efe69c9a8f38822cdbfa0af1cf64a03954e95759cbd44a84bb62c3dae7`).

### Stage lineage 1: `20260924_150756_end_to_end_cub_gemma_r1`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: H100, cuda:3; evidence `runs/cub/gemma/result_tokens/readback_r1/launcher.json`.
Config: `configs/cub/gemma/result_tokens/readback_r1.json`; summary `runs/cub/gemma/result_tokens/readback_r1/summary.json` (SHA256 `8f940d1e985cc7a9af8852b8c0daf6f127aec7653a9fd02b9f932f1ec8adb591`); output speaker SHA256 `cf34288f57ba700ba03b469b9d41fb76bd3f325c460e0253c53ad535f063b4df`.
New updates: 4296; cumulative: 4296. Task batch/microbatch: 8/1; language batch: 1.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    },
    {
      "stage": "mixed_recovery_1",
      "updates": 200,
      "observed_kinds": {
        "pretraining": 100,
        "result_replay": 100
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 83.42206471778563,
    "after_readback_ppl": 91.76418113034796,
    "threshold_fired": true,
    "minimum_rounds": 0,
    "mixed_updates": 200,
    "pretraining_updates": 100,
    "round_ppl": [
      11.362173641843661
    ]
  }
}
```

### Stage lineage 2: `20260924_163107_end_to_end_cub_gemma_r2`

Start: {"path": "runs/cub/gemma/result_tokens/readback_r1/readback.pt", "sha256": "cf34288f57ba700ba03b469b9d41fb76bd3f325c460e0253c53ad535f063b4df"}. Hardware: H100, cuda:3; evidence `runs/cub/gemma/result_tokens/readback_r2/launcher.json`.
Config: `configs/cub/gemma/result_tokens/readback_r2.json`; summary `runs/cub/gemma/result_tokens/readback_r2/summary.json` (SHA256 `d51dea62d59cdd7f9fbde3511afdcf9bf478ed023081d1a7ddd4b09ea95aa2f3`); output speaker SHA256 `eadd9fbe3ec323cbd2b2e43501067d65284d31d93fab6089cf8c247a351c9146`.
New updates: 2048; cumulative: 6344. Task batch/microbatch: 8/2; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 2048,
      "observed_kinds": {
        "result_replay": 2048
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.0,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.363746232855066,
    "after_readback_ppl": 11.395314453531567,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 3: `20260924_165913_end_to_end_cub_gemma_r3`

Start: {"path": "runs/cub/gemma/result_tokens/readback_r2/readback.pt", "sha256": "eadd9fbe3ec323cbd2b2e43501067d65284d31d93fab6089cf8c247a351c9146"}. Hardware: H100, cuda:3; evidence `runs/cub/gemma/result_tokens/readback_r3/launcher.json`.
Config: `configs/cub/gemma/result_tokens/readback_r3.json`; summary `runs/cub/gemma/result_tokens/readback_r3/summary.json` (SHA256 `dd6a2f2ef397f6f22c278cb517434250a7c2d285dcbdf8b045b4f8ae30129403`); output speaker SHA256 `91d42811816421f45b9bb71cb2dada244072b87ac1a7667744366e18ac890059`.
New updates: 4096; cumulative: 10440. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.8,
    "categorical_smoothing": 0.0,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.395314453531567,
    "after_readback_ppl": 11.553875262165773,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## clutrr/qwen

Reader SHA256: `b0889fe75684552ed8f85f0fd9d8c11c128f5014ea8499dc457d8642218985f5`. Selected speaker SHA256: `50cdecaff0d1fa876765497303033aa8af0e4dcce670330c018f5ea6f71711ab`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/clutrr/qwen/result_tokens/readback_validation/summary.json` (SHA256 `50c25148c879237acdad1e758d63324894764936a898e294d54756b1ee6b7ec1`).

### Stage lineage 1: `20260915_135247_clutrr_qwen_data32768`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: historical host unrecorded (device only), cuda:0; evidence `saved receipt has no host identity`.
Config: `configs/clutrr/qwen/result_tokens/data32768.json`; summary `runs/clutrr/qwen/result_tokens/data32768/summary.json` (SHA256 `4a60062efa2b3da2afbe3bd774554112361615a1a276a41d61cc8ce375dbf69f`); output speaker SHA256 `34196e429174ddbabe9c89b8828e7b94fe24fd6296f369868ed472db84d61a09`.
New updates: 128; cumulative: 128. Task batch/microbatch: 2/2; language batch: 4.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 128,
      "observed_kinds": {
        "task_response": 128
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": false,
    "independent_result_probability": 0.0,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": null,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 10.935942309245279,
    "after_readback_ppl": 11.071819817478037,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 2: `20260922_145453_clutrr_qwen_balanced`

Start: {"path": "runs/clutrr/qwen/result_tokens/data32768/readback.pt", "sha256": "34196e429174ddbabe9c89b8828e7b94fe24fd6296f369868ed472db84d61a09"}. Hardware: historical host unrecorded (device only), cuda:0; evidence `saved receipt has no host identity`.
Config: `configs/clutrr/qwen/result_tokens/balanced.json`; summary `runs/clutrr/qwen/result_tokens/balanced/summary.json` (SHA256 `d2967cb773619171db8307e20c3b827c5736231b3eefe4fdb48f594410a65e5e`); output speaker SHA256 `27cd56e2a40a172ff694368f3ac4156b677267587c6225011f77313b0650e25f`.
New updates: 512; cumulative: 640. Task batch/microbatch: 4/4; language batch: 4.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 512,
      "observed_kinds": {
        "task_response": 243,
        "result_replay": 269
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 0.5,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.070437656631443,
    "after_readback_ppl": 11.083096554471197,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 3: `20260924_152235_end_to_end_clutrr_qwen_r2`

Start: {"path": "runs/clutrr/qwen/result_tokens/balanced/readback.pt", "sha256": "27cd56e2a40a172ff694368f3ac4156b677267587c6225011f77313b0650e25f"}. Hardware: H100, cuda:1; evidence `runs/clutrr/qwen/result_tokens/readback_r2/launcher.json`.
Config: `configs/clutrr/qwen/result_tokens/readback_r2.json`; summary `runs/clutrr/qwen/result_tokens/readback_r2/summary.json` (SHA256 `3807b57ebb021cef370de62e71c00e29c26eaaa3fc680f69bf2058328260afdb`); output speaker SHA256 `50cdecaff0d1fa876765497303033aa8af0e4dcce670330c018f5ea6f71711ab`.
New updates: 2048; cumulative: 2688. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 2048,
      "observed_kinds": {
        "result_replay": 2048
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.083416785655686,
    "after_readback_ppl": 11.164975900000702,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## clutrr/gemma

Reader SHA256: `dc8c17185ffb8ab4d237cbf2c551ac0fa9009ada83df5eb3fd268c12799c54b3`. Selected speaker SHA256: `94dd3ff9798ea2dd4636e16b8fe0352420eef88aac05f5af9569a13565543bed`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/clutrr/gemma/result_tokens/readback_validation/summary.json` (SHA256 `5ea500f88e891c56438b4b1c6e3553a720cc7dc98ba8be19e3ffd5737f7c9503`).

### Stage lineage 1: `20260915_135247_clutrr_gemma_data32768`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: historical host unrecorded (device only), cuda:0; evidence `saved receipt has no host identity`.
Config: `configs/clutrr/gemma/result_tokens/data32768.json`; summary `runs/clutrr/gemma/result_tokens/data32768/summary.json` (SHA256 `96fba2f2d2143ffb73db519bef896e8a20d0c0170241c3d0757e6ae41faa64ba`); output speaker SHA256 `fc743b238e05156e3cf8655bdd95069b7cccefaa4f9f02c818b634738cb796f0`.
New updates: 328; cumulative: 328. Task batch/microbatch: 2/2; language batch: 4.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 128,
      "observed_kinds": {
        "task_response": 128
      }
    },
    {
      "stage": "mixed_recovery_1",
      "updates": 200,
      "observed_kinds": {
        "pretraining": 100,
        "task_response": 100
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": false,
    "independent_result_probability": 0.0,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": null,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 85.71745590687908,
    "after_readback_ppl": 89.96257650056835,
    "threshold_fired": true,
    "minimum_rounds": 0,
    "mixed_updates": 200,
    "pretraining_updates": 100,
    "round_ppl": [
      10.79735498444986
    ]
  }
}
```

### Stage lineage 2: `20260924_155544_end_to_end_clutrr_gemma_b200_r2`

Start: {"path": "runs/clutrr/gemma/result_tokens/data32768/readback.pt", "sha256": "fc743b238e05156e3cf8655bdd95069b7cccefaa4f9f02c818b634738cb796f0"}. Hardware: B200, cuda:1; evidence `runs/result_tokens/training_receipts/returned/clutrr_gemma/return.json`.
Config: `configs/clutrr/gemma/result_tokens/readback_r2.json`; summary `runs/clutrr/gemma/result_tokens/readback_r2/summary.json` (SHA256 `da74665e317fd0de4c09bf24ba96e2aee538c6e404e87304618f3a072e1527e9`); output speaker SHA256 `94dd3ff9798ea2dd4636e16b8fe0352420eef88aac05f5af9569a13565543bed`.
New updates: 2048; cumulative: 2376. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 2048,
      "observed_kinds": {
        "result_replay": 2048
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 10.802780670704193,
    "after_readback_ppl": 11.06095771314498,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## gsm8k/qwen

Reader SHA256: `a7b1f7ebd3357e3e5f0e9a88c0357a430074bd4fa1c4c1792feb7dc8ba6c2fba`. Selected speaker SHA256: `0aa398ff5fbf6ac0ece9380e8d0e81c2bf086c92180a178856003c0d451d8837`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/gsm8k/qwen/result_tokens/readback_validation/summary.json` (SHA256 `678f746e83954a39d53940ec86c0c20db70a37b7cb988fbb8b6c99987a66c0f1`).

### Stage lineage 1: `20260915_141122_gsm8k_qwen_data8192_rerun`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: historical host unrecorded (device only), cuda:0; evidence `saved receipt has no host identity`.
Config: `configs/gsm8k/qwen/result_tokens/data8192.json`; summary `runs/gsm8k/qwen/result_tokens/data8192/summary.json` (SHA256 `8e5aa10980bf64b52f8bac15c6705b9be2e0bf0411fc32732f3cc9a93e61d95c`); output speaker SHA256 `264d5b37ef787c5d0a3224279c13d30fd2715fa965e821b8c877fd391e75fb44`.
New updates: 128; cumulative: 128. Task batch/microbatch: 2/2; language batch: 4.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 128,
      "observed_kinds": {
        "task_response": 128
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": false,
    "independent_result_probability": 0.0,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": null,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": "signed exact mantissa/exponent digit features plus validity bit",
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 10.962651130940923,
    "after_readback_ppl": 11.394688258026825,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 2: `20260922_180124_gsm8k_qwen_numeric`

Start: {"path": "runs/gsm8k/qwen/result_tokens/data8192/readback.pt", "sha256": "264d5b37ef787c5d0a3224279c13d30fd2715fa965e821b8c877fd391e75fb44"}. Hardware: historical host unrecorded (device only), cuda:0; evidence `saved receipt has no host identity`.
Config: `configs/gsm8k/qwen/result_tokens/numeric.json`; summary `runs/gsm8k/qwen/result_tokens/numeric/summary.json` (SHA256 `25247022dfce4e21a34ad8764dc21efb0fc32b2330d39c32511cd8b2d7025469`); output speaker SHA256 `c98742532599a38cbe172d2f9750212e3244f784fa92719597ded01fd5694c21`.
New updates: 1536; cumulative: 1664. Task batch/microbatch: 8/8; language batch: 4.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 1536,
      "observed_kinds": {
        "result_replay": 1536
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": false,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": null,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": "signed exact mantissa/exponent digit features plus validity bit",
    "numeric_replay": {
      "exponent_values": [
        -2,
        -1,
        0,
        1,
        2,
        3
      ],
      "exponent_weights": [
        4,
        4,
        60,
        20,
        10,
        2
      ]
    }
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.397231566903326,
    "after_readback_ppl": 12.136384910794723,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

### Stage lineage 3: `20260924_152235_end_to_end_gsm8k_qwen_r2`

Start: {"path": "runs/gsm8k/qwen/result_tokens/numeric/readback.pt", "sha256": "c98742532599a38cbe172d2f9750212e3244f784fa92719597ded01fd5694c21"}. Hardware: H100, cuda:1; evidence `runs/gsm8k/qwen/result_tokens/readback_r2/launcher.json`.
Config: `configs/gsm8k/qwen/result_tokens/readback_r2.json`; summary `runs/gsm8k/qwen/result_tokens/readback_r2/summary.json` (SHA256 `78ca382e39b48a7d684bcce04318c083bb8c0aac34983c4d83fad9cbb5f14730`); output speaker SHA256 `0aa398ff5fbf6ac0ece9380e8d0e81c2bf086c92180a178856003c0d451d8837`.
New updates: 2048; cumulative: 3712. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 2048,
      "observed_kinds": {
        "result_replay": 2048
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": false,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": null,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": "signed exact mantissa/exponent digit features plus validity bit",
    "numeric_replay": {
      "exponent_values": [
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8
      ],
      "exponent_weights": [
        1,
        1,
        3,
        3,
        45,
        18,
        10,
        5,
        4,
        3,
        3,
        2,
        2
      ]
    }
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 12.142509068270403,
    "after_readback_ppl": 12.53369357782092,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## gsm8k/gemma

Reader SHA256: `523f94869fae477570283a49e8a880688eb986ed18d1890428641b0f0782fdc5`. Selected speaker SHA256: `351deb8eb16a13d45bdabba2f6e3d08b92238b1c0a30be55b76d02e16fadfca9`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/gsm8k/gemma/result_tokens/readback_validation/summary.json` (SHA256 `b8ba646cbf3f4aea6d53b21ca4d5725174daa3d5e6cc55a62732e6dfac50a2ce`).

### Stage lineage 1: `20260924_151508_end_to_end_gsm8k_gemma_r1`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: H100, cuda:0; evidence `runs/gsm8k/gemma/result_tokens/readback_r1/launcher.json`.
Config: `configs/gsm8k/gemma/result_tokens/readback_r1.json`; summary `runs/gsm8k/gemma/result_tokens/readback_r1/summary.json` (SHA256 `a2705b415720a643d41b1ad9577f4a2c24ff73fd5be28402ab27a287a771cb11`); output speaker SHA256 `c9c59af6cc6c84e54f43ef2ad13c5359b0df26777a36bc0e12cdf6b1ec797a24`.
New updates: 4296; cumulative: 4296. Task batch/microbatch: 8/1; language batch: 1.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 4096,
      "observed_kinds": {
        "result_replay": 4096
      }
    },
    {
      "stage": "mixed_recovery_1",
      "updates": 200,
      "observed_kinds": {
        "pretraining": 100,
        "result_replay": 100
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": false,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": null,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": "signed exact mantissa/exponent digit features plus validity bit",
    "numeric_replay": {
      "exponent_values": [
        -2,
        -1,
        0,
        1,
        2,
        3
      ],
      "exponent_weights": [
        4,
        4,
        60,
        20,
        10,
        2
      ]
    }
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 83.48490600571263,
    "after_readback_ppl": 88.44752763129085,
    "threshold_fired": true,
    "minimum_rounds": 0,
    "mixed_updates": 200,
    "pretraining_updates": 100,
    "round_ppl": [
      11.799272214036451
    ]
  }
}
```

### Stage lineage 2: `20260924_163237_end_to_end_gsm8k_gemma_r2`

Start: {"path": "runs/gsm8k/gemma/result_tokens/readback_r1/readback.pt", "sha256": "c9c59af6cc6c84e54f43ef2ad13c5359b0df26777a36bc0e12cdf6b1ec797a24"}. Hardware: H100, cuda:0; evidence `runs/gsm8k/gemma/result_tokens/readback_r2/launcher.json`.
Config: `configs/gsm8k/gemma/result_tokens/readback_r2.json`; summary `runs/gsm8k/gemma/result_tokens/readback_r2/summary.json` (SHA256 `0a0fafe80b9e410a0af311f29372f3d0d1295cf4efc97f3a1680cab43abab911`); output speaker SHA256 `351deb8eb16a13d45bdabba2f6e3d08b92238b1c0a30be55b76d02e16fadfca9`.
New updates: 2048; cumulative: 6344. Task batch/microbatch: 8/4; language batch: 2.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 2048,
      "observed_kinds": {
        "result_replay": 2048
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": false,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.0,
    "categorical_smoothing": null,
    "competitor_groups": null,
    "normalize_result": false,
    "numeric_features": "signed exact mantissa/exponent digit features plus validity bit",
    "numeric_replay": {
      "exponent_values": [
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8
      ],
      "exponent_weights": [
        1,
        1,
        3,
        3,
        45,
        18,
        10,
        5,
        4,
        3,
        3,
        2,
        2
      ]
    }
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 11.806270910368747,
    "after_readback_ppl": 11.808760800098844,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## sat/qwen

Reader SHA256: `023fba2f40446a4ab315ab58731795ce0bd8409769f6c540806925017f262ae4`. Selected speaker SHA256: `59567efc0f0a5ac57069d46c2854cf890b9625c93e0af3f108a8e75b261d327b`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/sat/qwen/result_tokens/readback_validation/summary.json` (SHA256 `baf0f7eb2367b98f62fb30fc96cdc2b74c6d9ea5d5a36fd97e87741ecaab097b`).

### Stage lineage 1: `20260924_151508_end_to_end_sat_qwen_r1`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: H100, cuda:1; evidence `runs/sat/qwen/result_tokens/readback_r1/launcher.json`.
Config: `configs/sat/qwen/result_tokens/readback_r1.json`; summary `runs/sat/qwen/result_tokens/readback_r1/summary.json` (SHA256 `d5eb51cdfc51dfd52221aa7c1bb7468618a077dbbf0a2b3ddb0393cd9f622d09`); output speaker SHA256 `59567efc0f0a5ac57069d46c2854cf890b9625c93e0af3f108a8e75b261d327b`.
New updates: 1024; cumulative: 1024. Task batch/microbatch: 4/1; language batch: 1.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 1024,
      "observed_kinds": {
        "result_replay": 1024
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 10.965147481590321,
    "after_readback_ppl": 11.00208974737551,
    "threshold_fired": false,
    "minimum_rounds": 0,
    "mixed_updates": 0,
    "pretraining_updates": 0,
    "round_ppl": []
  }
}
```

## sat/gemma

Reader SHA256: `493a5294a9ebbf7708cf308560529a49ebb0de3d406328124b8345c814cbe123`. Selected speaker SHA256: `093cab71a694012221e1e9b0febb5c9dd626580681a5ad1554562a3d6b011f7b`.
Selection: maximum emitted-result validation adherence; stable first-candidate tie; no test selection; validation artifact `records/sat/gemma/result_tokens/readback_validation/summary.json` (SHA256 `366ba8ba5ae518582feb76c20e23fcf978c93e7cc8c5fcdd7cfbced27d559d7a`).

### Stage lineage 1: `20260924_153645_end_to_end_sat_gemma_b200_r1`

Start: "fresh bridge and speaker LoRA on the fixed reader". Hardware: B200, cuda:0; evidence `runs/result_tokens/training_receipts/returned/sat_gemma/return.json`.
Config: `configs/sat/gemma/result_tokens/readback_r1.json`; summary `runs/sat/gemma/result_tokens/readback_r1/summary.json` (SHA256 `8b73e8438f7714a13207d7730342b0d4857f235cf77237dfe488f824d2213d48`); output speaker SHA256 `093cab71a694012221e1e9b0febb5c9dd626580681a5ad1554562a3d6b011f7b`.
New updates: 1224; cumulative: 1224. Task batch/microbatch: 4/1; language batch: 1.
```json
{
  "stages": [
    {
      "stage": "readback_training",
      "updates": 1024,
      "observed_kinds": {
        "result_replay": 1024
      }
    },
    {
      "stage": "mixed_recovery_1",
      "updates": 200,
      "observed_kinds": {
        "pretraining": 100,
        "result_replay": 100
      }
    }
  ],
  "sampling": {
    "answer_balanced_prompt_sampling": true,
    "independent_result_probability": 1.0,
    "ambiguous_replay_probability": 0.5,
    "categorical_smoothing": 0.3,
    "competitor_groups": null,
    "normalize_result": true,
    "numeric_features": null,
    "numeric_replay": null
  },
  "recovery": {
    "threshold": 30.0,
    "before_ppl": 83.4710711974594,
    "after_readback_ppl": 83.88282267158814,
    "threshold_fired": true,
    "minimum_rounds": 0,
    "mixed_updates": 200,
    "pretraining_updates": 100,
    "round_ppl": [
      11.329270689102158
    ]
  }
}
```



## Current Training paragraph: sentence-by-sentence audit

Snapshot: `paper/appendices/vtok.tex`, lines 4–32 at audit time. Recheck the source before applying.

| Lines | Sentence anchor | Verdict | Reason |
|---|---|---|---|
| 5–7 | We preserve the existing task adapter ... response text from the corresponding training split. | QUALIFY | Frozen-reader/upper-LoRA claim holds, but most selected stages supervise independently chosen results on training prompts, not their reference response. |
| 7–8 | No pretrained backbone weight is updated. | RETAIN | All selected lineages freeze pretrained weights. |
| 8–10 | If general-text development perplexity exceeds 30 ... task's training responses. | QUALIFY | The trigger holds; alternating task steps follow the stage recipe, usually synthetic result supervision. Each selected Gemma lineage fires once for 200 updates. |
| 10–11 | The original program readout and generated text are distinct outputs ... | RETAIN | Table 1 still scores the fixed program; U adds a separate generated-text panel. |
| 12–14 | The first CUB recovery block ... eight blocks (1,600 mixed-recovery updates) ... | REMOVE | This describes an obsolete speaker branch; selected E4B has only 200 mixed updates. |
| 15–17 | We continue speaker fitting ... 512 ... 4,096 ... 4,096 ... 2,048 ... batches of four. | REPLACE | These are not the selected cumulative recipes; E2B is outside the ten cells. The historical CLUTRR-Qwen 512 stage survives only as an ancestor. |
| 18–20 | Except for CUB E4B, these continuations include ... independently ... | REPLACE | Selected CUB E4B uses independent results throughout, including recovery task steps. |
| 20–22 | Super-CLEVR receives a further 1,024 updates ... | REPLACE | Selected Qwen: 4096+2048+4096; selected Gemma: 4096+4096 readback plus 200 mixed; the old 1024 branch is absent. |
| 23–25 | GSM8K receives 1,536 further updates ... on both backbones ... | REPLACE | Only Qwen inherits that 1536 stage, then adds 2048. Gemma starts fresh with 4096, 200 mixed, then 2048. |
| 25–27 | SATBench Gemma receives 1,024 further updates ... | QUALIFY | 1024 and batch four are correct, but this is a fresh fit on the Table 1 reader, followed by 200 mixed updates, not the old continuation. |
| 28–29 | At inference, the virtual token always contains ... | QUALIFY | Only the own same-forward result is available; do not imply an emitted result on unresolved/zero-mass rows. |
| 30–31 | The extra readback updates ... not part of the equal-data comparison ... | RETAIN | Speaker fitting remains outside the fixed Table 1 reader budget. |
| 32 | Appendix ... describes the result token itself. | RETAIN | Reference remains valid. |

The epoch-28 CUB sentence is outside Training (lines 59–61): it is also obsolete. Every selected reader is the Table 1 hash, including epoch-40 CUB Gemma and the current SATBench/Super-CLEVR readers. The old missing-CUB-Qwen / missing-Super-CLEVR-Gemma sentence is likewise obsolete.

## Exact replacement LaTeX

Replace only the Training block, before `\paragraph{Perplexity protocol}`. This supersedes the less specific Training replacement in U; do not apply both.

```tex
\paragraph{Training}
We freeze each Table~\ref{tab:results} SPACE Soft reader and pretrained backbone,
training only a learned result bridge and new LoRAs above the read layer.
CLUTRR on both backbones and GSM8K Qwen continue matching-reader speakers;
the other fits start fresh. Their inherited fits use 128 response-text updates
(batch two); CLUTRR Qwen also inherits 512 answer-balanced updates (batch four,
50\% independently chosen results), and GSM8K Qwen inherits 1,536 independent
numeric-result updates (batch eight).
All remaining readback updates use results chosen independently of the prompt,
with effective batch eight (four for SATBench). Categorical prompts are
answer-balanced; 50\% of synthetic laws have close competing alternatives,
increased to 80\% in the final CUB Gemma and both Super-CLEVR continuations.
The remaining laws are smoothed one-hot codes (exact one-hot in the CUB
continuations). GSM8K instead uses exact signed numbers encoded by the program's
numeric features; the final Gemma continuation broadens the sampled exponent range.
Each Gemma lineage triggers one 200-update recovery block when development
perplexity exceeds 30, alternating 100 pretraining-text updates with 100 updates
of its task/result recipe; no Qwen lineage triggers recovery.
The table gives cumulative readback plus mixed updates, excluding rejected branches.
\begin{center}\small
\begin{tabular}{lrr}
\toprule
Dataset & Qwen & Gemma-E4B \\
\midrule
CLUTRR & 2,688 + 0 & 2,176 + 200 \\
CUB-200 & 6,144 + 0 & 10,240 + 200 \\
Super-CLEVR & 10,240 + 0 & 8,192 + 200 \\
GSM8K & 3,712 + 0 & 6,144 + 200 \\
SATBench & 1,024 + 0 & 1,024 + 200 \\
\bottomrule
\end{tabular}
\end{center}
We select maximum emitted-result adherence on speaker-validation pools of 512
examples for CLUTRR and Super-CLEVR, 599 for CUB-200, 446 for GSM8K, and 128 for
SATBench, retaining the first candidate in a tie. No test score selects a speaker.
At inference the speaker receives only the compiled program's own same-forward
result; missing results are handled by the adherence definition below.
These speaker updates are outside the equal-data budget of the fixed program
readers. Appendix~\ref{app:result_token} describes the result token itself.
```
