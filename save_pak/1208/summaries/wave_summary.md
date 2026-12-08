# BC-LLM paper wave summary

Wave root: `/home/src/Reliable/runs/bc-llm/cub_paper_qwen`

## Progress

- Wave B tasks (planned): **10**
- All repo tasks (scheme A total): **34**
- Tasks with any status row below: **34**
- Wave B SUCCEEDED: **10** / 10

## Aggregated metrics (completed Wave B tasks only)

- Mean test accuracy (unweighted over tasks): **0.7333**
- Mean test AUC: **0.9366**
- Compare to paper BC-LLM CUB: 0.680 (0.614, 0.747) acc — **only valid as a 10-task subset**, not full Table 1.

## API usage (estimate)

- Total `llm_cache` rows (all tasks under wave root): **167020**
- Rough spend (@ ~¥0.015/call heuristic): **¥2505.30**
- Treat as lower-bound order of magnitude; verify against provider billing.

## Per task

| Task | Wave B | Status | Acc | AUC | Cache calls |
|---|:---:|---|---:|---:|---:|
| class_107_108 | no | SUCCEEDED | 0.9153 | 0.9231 | 2732 |
| class_111_112 | no | SUCCEEDED | 0.6000 | 0.5909 | 2735 |
| class_113_114_115_116_117_118_119_120_121_122_123_124_125_126_127_128_129_130_131_132_133 | yes | SUCCEEDED | 0.4051 | 0.8892 | 14915 |
| class_135_136_137_138 | no | SUCCEEDED | 0.7395 | 0.9451 | 5431 |
| class_139_140 | no | SUCCEEDED | 0.9667 | 0.9944 | 2437 |
| class_141_142_143_144_145_146_147 | yes | SUCCEEDED | 0.4737 | 0.8462 | 5469 |
| class_149_150 | no | SUCCEEDED | 0.9831 | 1.0000 | 2553 |
| class_14_15_16 | no | SUCCEEDED | 0.9545 | 0.9989 | 3730 |
| class_151_152_153_154_155_156_157 | no | SUCCEEDED | 0.7010 | 0.9411 | 5363 |
| class_158_159_160_161_162_163_164_165_166_167_168_169_170_171_172_173_174_175_176_177_178_179_180_181_182 | no | SUCCEEDED | 0.6121 | 0.9566 | 26723 |
| class_183_184 | no | SUCCEEDED | 0.5667 | 0.6465 | 2857 |
| class_185_186 | no | SUCCEEDED | 0.9167 | 0.9798 | 2496 |
| class_187_188_189_190_191_192 | yes | SUCCEEDED | 0.6954 | 0.9451 | 5089 |
| class_18_19 | yes | SUCCEEDED | 1.0000 | 1.0000 | 2324 |
| class_193_194_195_196_197_198_199 | no | SUCCEEDED | 0.6077 | 0.9015 | 5493 |
| class_1_2_3 | yes | SUCCEEDED | 0.7865 | 0.9550 | 3508 |
| class_23_24_25 | no | SUCCEEDED | 0.6941 | 0.8578 | 3817 |
| class_26_27 | no | SUCCEEDED | 0.9833 | 0.9843 | 2496 |
| class_29_30 | no | SUCCEEDED | 0.6167 | 0.7200 | 2497 |
| class_31_32_33 | no | SUCCEEDED | 0.8023 | 0.9452 | 3304 |
| class_34_35 | yes | SUCCEEDED | 0.9831 | 1.0000 | 2553 |
| class_37_38_39_40_41_42_43 | yes | SUCCEEDED | 0.6587 | 0.9267 | 5236 |
| class_47_48 | yes | SUCCEEDED | 1.0000 | 1.0000 | 2677 |
| class_50_51_52_53 | no | SUCCEEDED | 0.7167 | 0.9145 | 5316 |
| class_54_55_56_57 | no | SUCCEEDED | 0.9750 | 0.9998 | 5076 |
| class_59_60_61_62_63_64_65_66 | yes | SUCCEEDED | 0.4701 | 0.8413 | 6852 |
| class_5_6_7_8 | no | SUCCEEDED | 0.7957 | 0.9569 | 3940 |
| class_67_68_69 | no | SUCCEEDED | 0.7222 | 0.8393 | 4086 |
| class_71_72 | no | SUCCEEDED | 0.7000 | 0.8058 | 2495 |
| class_73_74_75 | no | SUCCEEDED | 0.9773 | 0.9935 | 3947 |
| class_77_78 | no | SUCCEEDED | 1.0000 | 1.0000 | 2492 |
| class_79_80_81_82_83 | yes | SUCCEEDED | 0.8600 | 0.9626 | 6195 |
| class_95_96_97_98 | no | SUCCEEDED | 0.6639 | 0.8755 | 5432 |
| class_9_10_11_12 | no | SUCCEEDED | 0.7863 | 0.9553 | 4754 |
