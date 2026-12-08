---
type: concept
created: 2026-12-08
updated: 2026-12-08
---

# Tool calling

## Evidence ledger

### retrieval-for-api-changes

- **Claim:** The paper reports that a document retriever helps Gorilla adapt to test-time API documentation changes and mitigates API-usage hallucinations.
- **Source date:** 2023-05-24
- **Source:** [Gorilla: Large Language Model Connected with Massive APIs](../sources/gorilla-paper.md).
- **Scope:** The authors' evaluated model and APIBench setting; not a guarantee for other systems.

### application-executes

- **Claim:** A tool call is a model response requesting a function; the application executes the function and returns its output to the model.
- **Source date:** 2026-12-08
- **Source:** [Function calling](../sources/openai-function-calling.md).
- **Scope:** The guide's documented function-calling flow.

### multi-step-flow

- **Claim:** A tool interaction can require another model request after application-side execution before the model returns a final response.
- **Source date:** 2026-12-08
- **Source:** [Function calling](../sources/openai-function-calling.md).
- **Scope:** The guide's five-step tool-calling sequence.

### toolllm-retriever

- **Claim:** ToolLLM pairs a tool-use model with an API retriever to recommend tools for instructions.
- **Source date:** 2023-10-03
- **Source:** [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](../sources/toolbench-paper.md).
- **Scope:** The framework described in the paper.

### self-supervised-api-use

- **Claim:** Toolformer trains a model to select which API to call, when to call it, what arguments to pass, and how to use the result.
- **Source date:** 2023-02-09
- **Source:** [Toolformer: Language Models Can Teach Themselves to Use Tools](../sources/toolformer-paper.md).
- **Scope:** The paper's self-supervised tool-use method.
