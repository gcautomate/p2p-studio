# P2P Studio — Video Doctrine (permanent, locked by Alpha 2026-12-30)

## Hardware law
LTX runs on **RTX PRO 6000 at bare minimum**. Preferred tier: H100, H200, B200, B300.
**Never A100.** Never treat LTX as a commodity video model — it is the fleet's cinematic spine
with upscale and ingress infrastructure around it.

## The automatic chain — every render, no human steps
1. **Render** — LTX on pro6000+ lanes, universal prompt library headers, never hand-rolled prompts
2. **FPS upscale** — 25fps → 120fps interpolation
3. **Resolution upscale** — 1080p → up to 8K
4. **Vision-grid verification** — one frame extracted every 0.5s of the clip;
   a 32-cell grid image is rendered scaled to the video duration; the vision model
   verifies frame-to-grid coherence against the canon prompt. PASS ≥ 7/10 or HOLD.
5. **Publish** — only on PASS

## Model enhancement law
- **MergeKit** — other video models get merged into the LTX base (mergekit.yaml configs)
- **LoRA** — fine-tunes carry the fleet's tool calls + universal prompts (loras/ registry)
- **Vision-connected workflows** — ZImage renders reference grids; vision models close
  the loop automatically. No human babysitting.

## Media cascade reminder
Own-GPU first, always. Paid APIs are client-final-pass only and never bulk.
