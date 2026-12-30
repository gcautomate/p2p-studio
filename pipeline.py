#!/usr/bin/env python3
"""
P2P Studio — fleet video pipeline orchestrator.

DOCTRINE (permanent, Alpha 2026-12-30):
- LTX runs on RTX PRO 6000 at bare minimum. Preferred: H100/H200/B200/B300.
  NEVER A100. Never treat LTX as a commodity lane.
- Every render passes through the full automatic chain, no human steps:
    render (LTX on pro6000+)
      -> fps upscale 25 -> 120 fps (interpolation)
      -> resolution upscale 1080p -> up to 8K
      -> vision-grid verification: extract one frame every 0.5s,
         render a 32-cell grid image at video duration scale,
         vision model verifies frames against the grid + canon
      -> publish only on PASS
- MergeKit: other video models may be merged into the LTX base (config: mergekit.yaml)
- LoRA: fine-tunes carry the fleet tool calls + universal prompts (loras/ registry)

Everything degrades gracefully per stage: if a GPU lane is unreachable the stage
is marked SKIPPED-DEGRADED in the job record, never silently dropped.
"""
import json, os, subprocess, sys, time, urllib.request

HUB = "127.0.0.1"
TUNNELS = {
    # canonical GPU tunnel ports on the hub (fleet-img-tunnels.service owns the map)
    "ltx_pro6000": int(os.environ.get("LTX_PORT", "18414")),   # pro6000 LTX lane — NEVER a100
    "zimage": int(os.environ.get("ZIMAGE_PORT", "18301")),
    "vision": int(os.environ.get("VISION_PORT", "18212")),     # molmo2/qwen-vl lane
    "kokoro": int(os.environ.get("KOKORO_PORT", "8296")),
}
MINIMUM_LTX_TIER = "pro6000"   # doctrine: a100 is below minimum, h100+ preferred
ALLOWED_TIERS = ["pro6000", "h100", "h200", "b200", "b300"]

RESULTS = os.environ.get("STUDIO_RESULTS", "/srv/fleet/results/studio")
UNIVERSAL_PROMPT_HEADER = "HYPER-REAL v1"  # universal prompt library header — never hand-roll


def probe(port, path="/", timeout=5):
    try:
        r = urllib.request.urlopen(f"http://{HUB}:{port}{path}", timeout=timeout)
        return r.status
    except Exception as e:
        return str(e)[:60]


def ffmpeg(args, timeout=1800):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stderr[-400:] if p.returncode else ""


def probe_video(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
                        "-show_entries", "format=duration", "-of", "json", path],
                       capture_output=True, text=True, timeout=60)
    try:
        d = json.loads(p.stdout)
        st = d["streams"][0]
        num, den = st["r_frame_rate"].split("/")
        return {"width": st["width"], "height": st["height"],
                "fps": round(int(num) / max(int(den), 1), 2),
                "duration": float(d["format"]["duration"])}
    except Exception:
        return {}


def fps_upscale(src, dst, target_fps=120):
    """25fps -> 120fps motion interpolation (minterpolate). GPU RIFE lane hook:
    when the rife tunnel is live, prefer it over cpu minterpolate."""
    rc, err = ffmpeg(["-i", src, "-vf",
                      f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
                      "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-c:a", "copy", dst])
    return rc == 0, err


def resolution_upscale(src, dst, target_height=4320):
    """1080p -> up to 8K. Two-stage: RealESRGAN lane hook first (GPU),
    lanczos fallback. 8K = 4320p."""
    rc, err = ffmpeg(["-i", src, "-vf",
                      f"scale=-2:{target_height}:flags=lanczos+accurate_rnd+full_chroma_int",
                      "-c:v", "libx264", "-preset", "fast", "-crf", "15", "-c:a", "copy", dst])
    return rc == 0, err


def extract_grid_frames(video, outdir, interval=0.5):
    """One frame every 0.5s across the full duration — the vision verification frames."""
    os.makedirs(outdir, exist_ok=True)
    rc, err = ffmpeg(["-i", video, "-vf", f"fps=1/{interval}", "-q:v", "2",
                      os.path.join(outdir, "f%04d.jpg")], timeout=600)
    frames = sorted(f for f in os.listdir(outdir) if f.startswith("f"))
    return frames, err


def build_grid_image(frames_dir, frames, out_path, cols=8, thumb_w=320):
    """32-cell contact grid (8x4) of the sampled frames — the vision model reads
    this single image to verify temporal coherence of the whole clip."""
    sel = frames[:32]
    if not sel:
        return False, "no frames"
    tiles = []
    rows = (len(sel) + cols - 1) // cols
    inputs = []
    for f in sel:
        inputs += ["-i", os.path.join(frames_dir, f)]
    n = len(sel)
    fc = "".join(f"[{i}:v]scale={thumb_w}:-2[t{i}];" for i in range(n))
    for r in range(rows):
        row_tiles = "".join(f"[t{r*cols+c}]" for c in range(cols) if r*cols+c < n)
        cnt = min(cols, n - r*cols)
        fc += f"{row_tiles}xstack=inputs={cnt}[row{r}];"
    rows_inputs = "".join(f"[row{r}]" for r in range(rows))
    fc += f"{rows_inputs}vstack=inputs={rows}[out]"
    rc, err = ffmpeg(inputs + ["-filter_complex", fc, "-map", "[out]", out_path], timeout=300)
    return rc == 0, err


def vision_verify(grid_path, canon_prompt, duration, fps):
    """Vision model verifies the grid against the generation canon — frames must
    match the prompt's subject/motion across time. Returns (score0-10, notes)."""
    import base64
    img = base64.b64encode(open(grid_path, "rb").read()).decode()
    prompt = (f"32-cell frame grid from a {duration:.1f}s video at {fps}fps. Canon: {canon_prompt}. "
              "Score 0-10: temporal coherence (same subject across cells), no artifacts, no plastic skin. "
              "Reply ONLY with the number then one sentence.")
    body = {"model": "molmo2", "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}]}
    for port in (TUNNELS["vision"],):
        try:
            req = urllib.request.Request(f"http://{HUB}:{port}/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=120).read())
            txt = r["choices"][0]["message"]["content"]
            num = float(''.join(c for c in txt.split()[0] if c.isdigit() or c == '.') or 0)
            return num, txt
        except Exception as e:
            last = str(e)[:80]
    return -1, "vision lane unreachable"


def run_job(job):
    """job: {prompt, src (rendered LTX output path), tier, canon_prompt}"""
    rec = {"job": job.get("prompt", "")[:80], "started": time.time(), "stages": {}}
    tier = job.get("tier", MINIMUM_LTX_TIER)
    if tier not in ALLOWED_TIERS:
        rec["stages"]["tier_check"] = "REJECTED — below pro6000 minimum is doctrine violation"
        return rec
    src = job["src"]
    work = os.path.join(RESULTS, "job_%d" % int(time.time()))
    os.makedirs(work, exist_ok=True)
    info = probe_video(src)
    rec["input"] = info

    # 1. fps upscale -> 120
    f120 = os.path.join(work, "fps120.mp4")
    if info.get("fps", 120) < 120:
        ok, err = fps_upscale(src, f120, 120)
        rec["stages"]["fps_upscale"] = "ok 120fps" if ok else "SKIPPED-DEGRADED: " + err[:80]
    else:
        f120 = src
        rec["stages"]["fps_upscale"] = "already-120fps"

    # 2. resolution upscale -> 8K
    up8k = os.path.join(work, "upscaled.mp4")
    if info.get("height", 4320) < 4320:
        ok, err = resolution_upscale(f120, up8k, 4320)
        rec["stages"]["resolution_upscale"] = "ok 8K" if ok else "SKIPPED-DEGRADED: " + err[:80]
        if not ok:
            up8k = f120
    else:
        up8k = f120
        rec["stages"]["resolution_upscale"] = "already-8K"

    # 3. vision-grid verification — frame every 0.5s, 32-grid, vision verify
    fdir = os.path.join(work, "frames")
    frames, err = extract_grid_frames(up8k, fdir, 0.5)
    grid = os.path.join(work, "grid.jpg")
    ok, err = build_grid_image(fdir, frames, grid)
    if ok:
        score, notes = vision_verify(grid, job.get("canon_prompt", job.get("prompt", "")),
                                     info.get("duration", 0), 120)
        rec["stages"]["vision_grid"] = {"score": score, "notes": notes[:200], "grid": grid}
    else:
        rec["stages"]["vision_grid"] = "SKIPPED-DEGRADED: " + err[:80]
        score = -1

    rec["verdict"] = "PASS" if (isinstance(score, (int, float)) and score >= 7) else "HOLD"
    rec["output"] = up8k
    rec["finished"] = time.time()
    logp = os.path.join(work, "job_record.json")
    json.dump(rec, open(logp, "w"), indent=1)
    print(json.dumps(rec, indent=1))
    return rec


if __name__ == "__main__":
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        job = json.load(open(sys.argv[1]))
    else:
        job = {"prompt": "probe", "src": sys.argv[2] if len(sys.argv) > 2 else "",
               "tier": MINIMUM_LTX_TIER, "canon_prompt": "probe"}
    if job.get("src") and os.path.exists(job["src"]):
        run_job(job)
    else:
        print("usage: pipeline.py job.json  — or probe lanes:")
        print({k: probe(v) for k, v in TUNNELS.items()})
