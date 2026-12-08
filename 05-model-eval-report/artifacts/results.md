# GSM8K local-model evaluation

**Decision: llama3.2:3b wins under the pre-registered rule**

## Accuracy

| Model | Quant / size | Exact numeric answers | 95% bootstrap interval | Model digest |
|---|---|---:|---:|---|
| `llama3.2:3b` | Q4_K_M / 1.88 GiB | 132/200 (66.0%) | [59.5%, 72.5%] | `a80c4f17acd5` |
| `qwen2.5:3b` | Q4_K_M / 1.80 GiB | 98/200 (49.0%) | [42.0%, 56.0%] | `357c53fb659c` |

Paired two-sided sign test: **p = 0.0003** on 84 discordant questions (59 vs 25).

## Reviewed failures

| Primary failure category | `llama3.2:3b` | `qwen2.5:3b` |
|---|---:|---:|
| answer format | 13 | 15 |
| arithmetic slip | 1 | 2 |
| invalid strategy or logic | 5 | 3 |
| misread or omitted information | 9 | 6 |
| other | 1 | 3 |
| unsupported or incomplete reasoning | 1 | 1 |

## Reasoning grader

`qwen2.5:7b` reviewed 30 responses; Cohen's κ = **1.000** (100.0% raw agreement). The manual labels were assigned in a single-author review and are not an independent multi-annotator study.

## Protocol and limitations

GSM8K `main/test`, pinned revision `740312add88f781978c0658806c59bc2815b9866`; 200 seeded questions (seed 417). Both 3B models used the same prompt and temperature 0. Invalid or ambiguous final-answer formats count as wrong. The winner rule was pre-registered: higher accuracy and paired sign-test p < 0.05; otherwise no clear winner.

Failure counts use a deterministic sample of up to 30 incorrect responses per model. The evaluation is one fixed 200-question sample; it does not establish broad model superiority.

The reviewed sample also exposed source ambiguities: one question asks for ticket cost while its answer key includes supplies, another says both ten and twenty stalls, and a groups question's wording conflicts with the answer-key interpretation. These items remain scored against the pinned source answers and are classified as `other` where sampled.
