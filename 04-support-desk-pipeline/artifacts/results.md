# Support desk pipeline results

Model: `qwen2.5:3b` (1,929,912,432 bytes)  
Model digest: `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`  
Dataset revision: `430d1a89bd93bd1fa23c16f29dd53e73f0087443`  
Test set: 50 fixed held-out messages

## Prompting and schema results

| Setup | Parse rate | Exact intent accuracy | Order-field accuracy | Mean prompt tokens |
|---|---:|---:|---:|---:|
| json_words | 92.0% | 74.0% | 92.0% | 253.8 |
| json_mode | 92.0% | 74.0% | 92.0% | 253.8 |
| schema | 100.0% | 74.0% | 100.0% | 253.8 |
| three_shot_order_a | 100.0% | 72.0% | 98.0% | 430.8 |
| three_shot_order_b | 100.0% | 68.0% | 98.0% | 430.8 |
| schema_without_tone | 100.0% | 70.0% | 100.0% | 230.8 |

## Read-only order tool

Tool pipeline final response: 100.0% parse rate, 72.0% exact intent accuracy, and 685.7 mean prompt tokens across its tool-decision and final-response calls.
Correct `get_order(order_id)` calls on eligible held-out order questions: 6/6 (100.0%).
Unexpected tool calls on other questions: 0.

## Prompt token breakdown

| Prompt part | Standalone tokens |
|---|---:|
| rules | 62 |
| allowed_intents | 95 |
| output_instructions | 50 |
| tone | 23 |
| tool_rule | 75 |
| json_schema_format | 241 |
| three_examples | 192 |
| representative_user_message | 14 |
| read_only_tool_definition | 82 |

Prompt trim: **remove three_few_shot_examples**. This changes exact intent accuracy by +4.0%, parse rate by +0.0%, and saves 177.0 tokens per request. A component is removed only when neither measured metric declines.

The report contains aggregate metrics only. Per-message outputs and the dataset split are local and excluded from Git.

Mean prompt tokens are Ollama `prompt_eval_count` for the submitted chat messages, including chat-template overhead. The JSON schema and tool definition are passed as Ollama generation metadata, so their standalone token counts are listed separately and are not added to that mean.
