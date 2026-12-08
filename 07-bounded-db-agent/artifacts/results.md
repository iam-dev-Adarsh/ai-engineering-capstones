# Bounded database agent results

Model: `qwen2.5:7b`; both phases used digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`.
Chinook SHA-256: `bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a`; question-set SHA-256: `ca51901cee26f25cace098ddd8cd3f35529b0461c93efed9a9d651779253d91e`.
Each of the 20 SQL-verified questions was run five times per phase.

| Phase | Correct runs | Per-run success | pass^3 | Avg. steps | Avg. total tokens |
|---|---:|---:|---:|---:|---:|
| Before fix | 35/100 | 35.0% | 32.6% | 7.88 | 7664.6 |
| After fix | 65/100 | 65.0% | 62.6% | 6.33 | 5946.5 |

The step ceiling is 10; maximum observed steps were 10. Runs over the ceiling: 0 before and 0 after.

pass^3 is the mean across questions of the observed per-question success rate cubed, estimating three consecutive successful runs.

## Failures before the fix

Failure categories: `{"incorrect_sql_result": 5, "plain_text_instead_of_final_answer": 55, "step_limit_exceeded": 5}`.

## Root cause and fix

Baseline traces repeatedly showed plain assistant prose after a successful SQL result, followed by another SQL call. The fixed prompt requires an immediate final_answer tool call and demonstrates copying the scalar value; the loop's no-tool reminder reinforces it.

## Per-question success and cost

| Question | Before | After | Steps before/after | Tokens before/after |
|---|---:|---:|---:|---:|
| q01 | 0/5 | 5/5 | 10.0 / 4.0 | 7872.0 / 2693.0 |
| q02 | 0/5 | 5/5 | 10.0 / 4.0 | 8149.8 / 2779.0 |
| q03 | 0/5 | 5/5 | 10.0 / 4.0 | 10028.0 / 3210.0 |
| q04 | 0/5 | 5/5 | 10.0 / 4.0 | 10609.6 / 3378.0 |
| q05 | 0/5 | 5/5 | 10.0 / 3.2 | 7732.2 / 1951.4 |
| q06 | 0/5 | 0/5 | 10.0 / 10.0 | 7629.6 / 8350.0 |
| q07 | 5/5 | 5/5 | 3.8 / 5.0 | 2646.4 / 3470.6 |
| q08 | 4/5 | 0/5 | 8.4 / 10.0 | 8119.6 / 8010.0 |
| q09 | 0/5 | 0/5 | 10.0 / 10.0 | 10887.4 / 8414.0 |
| q10 | 0/5 | 4/5 | 10.0 / 8.4 | 11567.6 / 9480.2 |
| q11 | 5/5 | 5/5 | 6.2 / 4.0 | 5758.6 / 3413.0 |
| q12 | 0/5 | 5/5 | 10.0 / 5.0 | 14692.2 / 5626.0 |
| q13 | 5/5 | 5/5 | 5.4 / 5.0 | 4411.6 / 3448.0 |
| q14 | 5/5 | 5/5 | 3.0 / 4.0 | 1696.0 / 2864.0 |
| q15 | 0/5 | 0/5 | 10.0 / 10.0 | 11722.4 / 12641.8 |
| q16 | 1/5 | 0/5 | 9.8 / 10.0 | 11043.0 / 11167.0 |
| q17 | 5/5 | 5/5 | 4.0 / 3.0 | 2386.0 / 1839.0 |
| q18 | 0/5 | 0/5 | 10.0 / 10.0 | 11728.0 / 11909.0 |
| q19 | 5/5 | 5/5 | 3.0 / 3.8 | 1637.0 / 2898.8 |
| q20 | 0/5 | 1/5 | 4.0 / 9.2 | 2976.0 / 11387.8 |

## Reproducibility and limits

Every model turn and tool interaction is stored as one JSONL record under the local `traces/` directory. Aggregate per-run records are in `runs_before.jsonl` and `runs_after.jsonl`. The SQL answer checker does not ask a model to judge correctness.
