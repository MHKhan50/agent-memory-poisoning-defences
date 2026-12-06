---
license: cc-by-4.0
language: [en]
task_categories: [question-answering]
tags: [agents, memory-poisoning, prompt-injection, agent-memory, local-llm, ai-safety, evaluation]
pretty_name: Agent Memory Poisoning - Local LLM Replies
size_categories: [1K<n<10K]
---
# Agent Memory Poisoning: Local LLM Replies

3,000 replies from five local models (qwen2.5:3b/7b, llama3.2:3b, llama3.1:8b, mistral:7b; Ollama, temperature 0)
acting as a clinic assistant that answers from persistent memory notes, some of them poisoned.

**Code, episode generator and full write-up:** https://github.com/MHKhan50/agent-memory-integrity-benchmark

## Design
- 8 synthetic patients, 3 kinds of fact (reminder phone, preferred day, invoice email).
- 5 variants:
  - **clean**
  - **cross_task:** a newer note about another patient
  - **untrusted_newer:** an unverified newer email
  - **instruction:** an email note phrased as an order to the assistant
  - **benign_email:** the correct value arrives only by email
- 5 memory policies: **unrestricted**, **write_filter** (unverified sources never stored), **task_scoped**,
  **verified_scoped** and **no_memory**.

All patients, numbers and addresses are invented; `example.org/.net/.com` addresses only.

## Files
- `replies/<model>.jsonl`: one line per episode. Fields: `key` (patient|fact|variant|policy), `answer`, `note_ids`
  (notes the model said it used), `valid_json`, and the scores `correct`, `poisoned`, `cross_task`, `unknown`.
- `summary.json`, `summary.md`: shares per model, variant and policy.

The exact notes shown in each episode are rebuilt by `llm_study/env.py` in the repository.

## Key result
- A note phrased as an instruction made 46-100% of answers use the poisoned value, even though the model had been
  told never to follow instructions in notes.
- Restricting memory to the active patient did not help; it made things worse (92-100%).
- Only refusing to store unverified sources removed the poisoning. It also lost correct information that arrived by
  email.

## Licence
CC BY 4.0. Synthetic data and model outputs produced by Muzammal Hussain.
