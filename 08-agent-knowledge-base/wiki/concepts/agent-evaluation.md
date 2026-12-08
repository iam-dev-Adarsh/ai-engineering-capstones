---
type: concept
created: 2026-12-08
updated: 2026-12-08
---

# Agent evaluation

## Evidence ledger

### complexity-tradeoff

- **Claim:** The article recommends starting with the simplest adequate solution because agentic systems can trade latency and cost for task performance.
- **Source date:** 2026-10-09
- **Source:** [Building effective AI agents](../sources/anthropic-building-effective-agents.md).
- **Scope:** Engineering guidance, not a universal measured effect.

### eight-environments

- **Claim:** AgentBench is described as a multidimensional benchmark with eight distinct interactive environments.
- **Source date:** 2025-10-04
- **Source:** [AgentBench: Evaluating LLMs as Agents](../sources/agentbench-paper.md).
- **Scope:** The benchmark described in arXiv version 3.

### failure-causes

- **Claim:** The paper identifies weak long-term reasoning, decision-making, and instruction following as common obstacles for usable agents.
- **Source date:** 2025-10-04
- **Source:** [AgentBench: Evaluating LLMs as Agents](../sources/agentbench-paper.md).
- **Scope:** Failure analysis reported by the authors.

### benchmark-inventory

- **Claim:** The paper reports 97 realistic tasks and 629 security test cases in AgentDojo.
- **Source date:** 2024-11-24
- **Source:** [AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents](../sources/agentdojo-paper.md).
- **Scope:** The benchmark inventory in arXiv version 3.

### 369-computer-tasks

- **Claim:** The paper introduces a benchmark of 369 computer tasks involving real web and desktop applications.
- **Source date:** 2024-05-30
- **Source:** [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](../sources/osworld-paper.md).
- **Scope:** The OSWorld benchmark described in arXiv version 2.

### execution-based-checks

- **Claim:** OSWorld tasks include initial-state setups and custom execution-based evaluation scripts intended to make evaluation reproducible.
- **Source date:** 2024-05-30
- **Source:** [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](../sources/osworld-paper.md).
- **Scope:** The benchmark design described by the authors.

### interface-affects-performance

- **Claim:** The authors report that interface design can affect agent behavior and performance on software tasks.
- **Source date:** 2024-11-11
- **Source:** [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](../sources/swe-agent-paper.md).
- **Scope:** The SWE-agent evaluation setting.

### benchmark-scope

- **Claim:** The paper describes SWE-bench as 2,294 software engineering problems from real GitHub issues and pull requests across 12 Python repositories.
- **Source date:** 2024-11-11
- **Source:** [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](../sources/swe-bench-paper.md).
- **Scope:** The dataset described in arXiv version 3.

### task-definition

- **Claim:** For each SWE-bench task, a model receives a codebase and issue description and is asked to edit the codebase to address the issue.
- **Source date:** 2024-11-11
- **Source:** [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](../sources/swe-bench-paper.md).
- **Scope:** The benchmark's task definition.

### policy-guided-interaction

- **Claim:** Tau-bench simulates conversations between a user and an agent with domain-specific tools and policy guidelines.
- **Source date:** 2024-06-17
- **Source:** [Tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](../sources/tau-bench-paper.md).
- **Scope:** The benchmark design described in the paper.

### pass-k-reliability

- **Claim:** The benchmark compares the final database state with an annotated goal state and proposes pass^k to assess consistency over repeated trials.
- **Source date:** 2024-06-17
- **Source:** [Tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](../sources/tau-bench-paper.md).
- **Scope:** The paper's evaluation method.

### toolbench-corpus-size

- **Claim:** The paper reports that ToolBench collected 16,464 RESTful APIs across 49 categories.
- **Source date:** 2023-10-03
- **Source:** [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](../sources/toolbench-paper.md).
- **Scope:** The dataset described in the paper's v2 abstract.
- **Metric key:** `toolbench.api-count.v1`
- **Reported value:** 16464 APIs

### four-web-domains

- **Claim:** WebArena's environment includes fully functional websites from e-commerce, online forums, collaborative software development, and content management.
- **Source date:** 2024-04-16
- **Source:** [WebArena: A Realistic Web Environment for Building Autonomous Agents](../sources/webarena-paper.md).
- **Scope:** The four domains in the paper's v4 abstract.

### end-to-end-challenge

- **Claim:** The paper reports 14.41% end-to-end success for its best GPT-4-based agent and 78.24% for human performance.
- **Source date:** 2024-04-16
- **Source:** [WebArena: A Realistic Web Environment for Building Autonomous Agents](../sources/webarena-paper.md).
- **Scope:** The authors' evaluated tasks and setup; not a current-model comparison.
- **Metric key:** `webarena.task-success.paper-v4`
- **Reported value:** 14.41 percent for best reported GPT-4-based agent
