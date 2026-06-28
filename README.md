# scail2-seamless

A drift-free, seamless long-video node for the **SCAIL-2** (Wan-2.1 14B) character-animation
model in ComfyUI. It replaces the stock `WanSCAILInfinity` node, which degrades quickly on
long videos, with `WanSCAILChunked` — same seamless frame-continuation, but with the drift
removed.

> TL;DR: SCAIL-2 generates 81-frame chunks and continues each chunk from the previous one.
> The stock node does this with **no drift control**, so colour/exposure and detail walk away
> over the length of the video. This node keeps the model's native (seamless) continuation and
> adds per-window re-grounding so the output **does not degrade**.

---

## The problem

SCAIL-2 was trained on 81-frame chunks with a 5-frame overlap. To make longer video, each chunk
is **continued** from the previous one: the previous chunk's last frames are VAE-encoded, written
into the start of the new latent, and frozen with a `noise_mask` while the rest is generated fresh
(`comfy_extras/nodes_scail.py`, `WanSCAILToVideo`). This continuation is *seamless by construction*
— the boundary frames are a hard latent anchor, so there is no blend and no ghosting.

The stock `WanSCAILInfinity` node loops exactly this, but with **zero drift mitigation**, so two
errors accumulate chunk after chunk:

1. **Colour / exposure walk** — each chunk's tone drifts a little; over many chunks it compounds.
2. **VAE decode→encode roundtrip loss** on the fed-back frames — a slight softening that compounds.

Its `previous_frame_count` has `min=1`, so the feedback can't even be turned off. The result is the
familiar "looks great for the first few seconds, then degrades fast."

### Approaches that *don't* work (and why)

| Approach | Result |
|---|---|
| Fully independent windows (no feedback) | No drift, but a hard **POP** at every 81-frame boundary (fine-detail / pose micro-state mismatch). |
| Pixel cross-fade of independent windows | **Ghosting** — two slightly different generations blended = double exposure. Worse with more overlap. |
| Stock `WanSCAILInfinity` (feedback, no mitigation) | Seamless, but **degrades fast** (colour + detail drift). |

The only thing that is seamless *and* ghost-free is the model's native frame-continuation. So the
real job is to keep that continuation and **stop the drift**.

## The solution — `WanSCAILChunked`

A drop-in replacement node with a `seam_mode`:

- **`seam_mode = "continue"`** (default) — the model's native latent-inpaint frame-continuation
  (seamless, no ghosting), **plus**:
  - **`reground_color`** (default on) — window 0 establishes the colour/exposure target, and every
    later window *and every fed-back anchor* is re-matched to it. Colour/contrast can no longer walk
    over length. This is the key anti-drift piece. (A single whole-video colour-match — like the one
    in most SCAIL workflows — can't fix a *per-window gradient*; per-window re-grounding can.)
  - **`anchor_frames`** — how many previous frames the next window continues from. `5` = the trained
    overlap (smoothest seam); `1` = "retain just the last frame" (smallest feedback surface).
- **`seam_mode = "independent"`** — fully separate windows, no feedback at all (drift-free but with a
  hard cut at each seam). Kept as a baseline/fallback.

Peak VRAM equals a single 81-frame run — each decoded window is moved to CPU immediately and the
cache is cleared between windows.

## Verified result

Tested on a 154-frame (≈6.4 s @ 24 fps) clip = 2 windows, boundary at frame 81, vs the same clip
rendered with independent windows:

| Metric | Independent (overlap=0) | **continue + reground** |
|---|---|---|
| Boundary at frame 81 | visible pop | **seamless** (continuous pose / dress / lighting) |
| Ghosting | none | **none** |
| Window-0 vs window-1 mean luma | — | **161.90 vs 161.91 (diff 0.01)** |
| Whole-clip brightness std | — | **1.26** |

Only residual: a ≈1.7 % luma micro-step exactly at the seam (frame 81: `163.5 → 160.8 → 161.7`) —
barely perceptible and within noise.

> Note: `reground_color` pins every window to window-0's colour/exposure, which is ideal for steady
> lighting. If a clip has *intentional* lighting changes (e.g. walking into shade), turn it off.

## Install

This repository **is** the ComfyUI custom-node pack. Clone it into your `custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/piemoul/scail2-seamless.git
# restart ComfyUI
```

It reuses ComfyUI core verbatim (same imports as `WanSCAILInfinity`), so if the stock SCAIL-2 graph
runs on your install, this node runs too. No extra dependencies.

> If you already have this node under a different folder name (e.g. `comfyui-scail2-chunked`), don't
> also clone this — two copies register the same `WanSCAILChunked` node id and will conflict.

## Usage

1. Load `workflows/Scail-2-chunked-seamless.json` (it's the standard SCAIL-2 pose-control graph with
   the generation node swapped to **SCAIL-2 Chunked (seamless)**).
2. Defaults are good: `seam_mode = continue`, `anchor_frames = 5`, `reground_color = true`,
   `window_length = 81`.
3. Feed the full control/pose video — the node chunks, continues, re-grounds, and concatenates
   internally, then the normal post chain (colour-match → upscale → RIFE → combine) runs once.

### Knobs

| widget | default | meaning |
|---|---|---|
| `seam_mode` | `continue` | `continue` = seamless native continuation; `independent` = separate windows (hard cut) |
| `anchor_frames` | `5` | continue mode: frames the next window continues from (5 trained, 1 = last frame only) |
| `reground_color` | `true` | anti-drift: pin every window to window-0 colour/exposure |
| `window_length` | `81` | SCAIL-2 native chunk size — keep at 81 |
| `max_frames` | `0` | cap total frames; 0 = whole control video |
| `vary_seed_per_window` | `false` | off = same seed every window (most consistent) |

## How it's wired

`WanSCAILChunked` calls ComfyUI core directly, once per window:

- `comfy_extras.nodes_scail.WanSCAILToVideo.execute()` — per-window conditioning + (in continue mode)
  the frozen latent anchor from the previous window's tail
- `nodes.common_ksampler()` — samples the window
- `VAE.decode` — pixels, then per-window re-grounding to the window-0 colour/exposure target

`tools/build_chunked_workflow.py` is the script that produced the example workflow by surgically
swapping the `WanSCAILInfinity` node in a stock SCAIL-2 graph (kept for reference/reproducibility).

## License

MIT — see [LICENSE](LICENSE).
