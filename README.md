# P2P Studio — Fleet Video Pipeline

The P2P fleet's cinematic video pipeline. See DOCTRINE.md — it is law.

- `pipeline.py` — the orchestrator: render → 120fps upscale → 8K upscale → 32-grid vision verification → publish-on-pass
- `mergekit/` — MergeKit configs merging other video models into the LTX base
- `loras/` — LoRA fine-tune registry carrying fleet tool calls + universal prompts

Hardware law: LTX on RTX PRO 6000 minimum, H100/H200/B200/B300 preferred, NEVER A100.
