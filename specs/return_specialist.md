# Spec: Retail Return Specialist
## Goal: Triage returns based on value.
## Rules:
- If amount < $100 -> Node: `auto_approve` (Deterministic Python).
- If amount >= $100 -> Node: `security_screen` -> Node: `llm_review` -> Node: `human_approval` (HITL).
## Constraints:
- `security_screen` must redact credit card numbers and SSNs.
- `human_approval` must use the RequestInput API.