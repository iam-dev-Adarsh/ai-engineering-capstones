---
type: source
created: 2026-12-08
updated: 2026-12-08
---

# Function calling

## Concepts discussed

- [Tool calling](../concepts/tool-calling.md)

## Bibliographic record

- **Authors/organization:** OpenAI
- **Source type:** API documentation
- **Documentation snapshot (no publication date listed):** 2026-12-08
- **Accessed:** 2026-12-08
- **Original source:** [Function calling](https://developers.openai.com/api/docs/guides/function-calling)
- **Reuse note:** Documentation is linked, not reproduced; consult OpenAI's documentation terms.
- **Raw capture:** [immutable record](../../raw/openai-function-calling.json), SHA-256 `d51f587f6aee24400bb200d059dc07210d3f49727894545f566347abb4dc4c00`.

## Paraphrased summary

The guide explains tool definitions, model tool-call requests, application-side execution, and returning tool output to the model as a multi-step API interaction.

## Claims added

- **application-executes** (2026-12-08): A tool call is a model response requesting a function; the application executes the function and returns its output to the model. — [Tool calling](../concepts/tool-calling.md).
- **multi-step-flow** (2026-12-08): A tool interaction can require another model request after application-side execution before the model returns a final response. — [Tool calling](../concepts/tool-calling.md).

[Knowledge-base overview](../overview.md).
