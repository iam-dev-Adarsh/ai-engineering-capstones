---
type: source
created: 2026-12-08
updated: 2026-12-08
---

# LLM Prompt Injection Prevention Cheat Sheet

## Concepts discussed

- [Least privilege](../concepts/least-privilege.md)
- [Prompt injection](../concepts/prompt-injection.md)

## Bibliographic record

- **Authors/organization:** OWASP
- **Source type:** security guidance
- **Guidance snapshot (no publication date listed):** 2026-12-08
- **Accessed:** 2026-12-08
- **Original source:** [LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- **Reuse note:** The guidance is linked, not reproduced; consult the OWASP project's reuse terms.
- **Raw capture:** [immutable record](../../raw/owasp-prompt-injection-guidance.json), SHA-256 `9eb6facf5e7e432db2502ff218375a6b4425727ae7af5b2b6ce03d51e13e0e24`.

## Paraphrased summary

The OWASP guidance treats prompt injection as an application risk and emphasizes that screening and prompt wording alone are not enforcement boundaries.

## Claims added

- **external-data-is-untrusted** (2026-12-08): The guide identifies external documents, web pages, email, and other retrieved content as possible sources of instructions that should be treated as untrusted data. — [Prompt injection](../concepts/prompt-injection.md).
- **tool-boundary-controls** (2026-12-08): The guide says input screening is not a security boundary and recommends enforcing permissions and parameter validation at the tool boundary, applying least privilege, and requiring approval for consequential actions. — [Least privilege](../concepts/least-privilege.md).

[Knowledge-base overview](../overview.md).
