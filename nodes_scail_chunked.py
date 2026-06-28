"""SCAIL-2 Chunked: seamless, drift-controlled long video for SCAIL-2.

Background
----------
The stock `WanSCAILInfinity` makes long video by looping 81-frame chunks with a
5-frame overlap, re-anchoring every chunk on the **last decoded frames of the
previous chunk**. That continuation is seamless (it is the model's trained mode),
but because each chunk is conditioned on the previous chunk's *output*, colour /
exposure / detail drift compounds -> it "degrades fast", and `previous_frame_count`
(min=1) means the feedback cannot be turned off.

Two failure modes we already ruled out
--------------------------------------
- Fully independent windows (no feedback): no drift, but a visible POP at every
  window boundary (fine detail / pose micro-state mismatch).
- Pixel cross-fade of independent windows: GHOSTING (two slightly different images
  blended = double exposure), worse with more overlap.

What this node does
-------------------
`seam_mode = "continue"` (default): proper trained continuation - window N is
generated with `previous_frames` = the last `anchor_frames` frames of window N-1,
so the boundary is seamless with NO ghosting. To stop the drift that normally comes
with feedback, `reground_color` re-grounds every window (and every fed-back anchor)
to the colour/exposure target established by window 0, so colour/contrast cannot
walk away over the length of the video.

`seam_mode = "independent"`: the older fully-independent path (no feedback at all) -
drift-free but with a hard cut at each boundary. Kept as a baseline / fallback.

Memory: peak VRAM == a single `window_length` run. Each decoded window is moved to
CPU immediately and `soft_empty_cache()` is called every window.

Reuses ComfyUI core verbatim (same imports as WanSCAILInfinity):
  - comfy_extras.nodes_scail.WanSCAILToVideo.execute()  -> per-window conditioning + empty latent
  - nodes.common_ksampler()                             -> samples each window
  - VAE.decode / VAE.decode_tiled                        -> pixels per window
"""

from typing_extensions import override

import torch

import nodes
import comfy.samplers
import comfy.model_management as mm
from comfy_api.latest import ComfyExtension, io
from nodes import common_ksampler

try:
    from comfy_extras.nodes_scail import WanSCAILToVideo
except Exception:  # pragma: no cover - depends on core layout
    from comfy_extras.nodes_wan import WanSCAILToVideo


def _decode(vae, latent_samples, tiled: bool):
    """Decode a video latent to (T, H, W, C), mirroring VAEDecode's 5D reshape."""
    images = vae.decode_tiled(latent_samples) if tiled else vae.decode(latent_samples)
    if len(images.shape) == 5:  # (B, T, H, W, C) -> combine batch+time
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


def _stats(imgs: torch.Tensor):
    """Per-channel mean/std over all frames & pixels of an (T,H,W,C) tensor."""
    f = imgs.float()
    mean = f.mean(dim=(0, 1, 2), keepdim=True)
    std = f.std(dim=(0, 1, 2), keepdim=True) + 1e-5
    return mean, std


def _apply_stats(imgs: torch.Tensor, target_mean, target_std) -> torch.Tensor:
    """Reinhard-style: renormalise `imgs` to the given per-channel mean/std."""
    m, s = _stats(imgs)
    out = (imgs.float() - m) / s * target_std + target_mean
    return out.clamp(0.0, 1.0).to(imgs.dtype)


class WanSCAILChunked(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="WanSCAILChunked",
            display_name="SCAIL-2 Chunked (seamless)",
            category="video/scail2",
            description=(
                "Long SCAIL-2 video without the WanSCAILInfinity drift. 'continue' mode does the "
                "model's native frame-continuation (seamless, no ghosting) while re-grounding every "
                "window to window-0 colour/exposure so it does NOT degrade over length. 'independent' "
                "mode generates fully separate windows (drift-free but with a hard cut at each seam)."
            ),
            inputs=[
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Int.Input("width", default=512, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=896, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("steps", default=6, min=1, max=10000),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS),
                io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Int.Input("window_length", default=81, min=5, max=nodes.MAX_RESOLUTION, step=4,
                             tooltip="Frames per window. SCAIL-2 was trained at 81; keep it there."),
                io.Combo.Input("seam_mode", options=["continue", "independent"],
                               tooltip="continue = native frame-continuation across windows (seamless, no "
                                       "ghosting). independent = fully separate windows (drift-free but hard cut "
                                       "at each seam)."),
                io.Int.Input("anchor_frames", default=5, min=1, max=64, step=1,
                             tooltip="continue mode only: how many frames of the previous window the next window "
                                     "continues from. 5 = the trained overlap (smoothest seam). 1 = 'retain only "
                                     "the last frame' (smallest feedback surface, least drift, may be slightly less "
                                     "smooth)."),
                io.Boolean.Input("reground_color", default=True,
                                 tooltip="Anti-drift: window 0 sets the colour/exposure target and every later "
                                         "window (and every fed-back anchor) is matched to it, so colour/contrast "
                                         "can't drift over length. Turn off to see raw continuation."),
                io.Int.Input("max_frames", default=0, min=0, max=nodes.MAX_RESOLUTION, step=1,
                             tooltip="Hard cap on total output frames. 0 = run until the driving pose video is exhausted."),
                io.Boolean.Input("decode_tiled", default=False,
                                 tooltip="Use tiled VAE decode to bound decode VRAM at high resolution."),
                io.Boolean.Input("vary_seed_per_window", default=False,
                                 tooltip="Add the window index to the seed each window. Off = same seed every window."),
                io.Float.Input("pose_strength", default=1.0, min=0.0, max=10.0, step=0.01),
                io.Float.Input("pose_start", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("pose_end", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Image.Input("pose_video", optional=True,
                               tooltip="Driving pose video. Its length determines how many frames are generated."),
                io.Image.Input("pose_video_mask", optional=True,
                               tooltip="SCAIL-2 colored per-identity SAM3 mask video, same length/resolution as pose_video."),
                io.Boolean.Input("replacement_mode", default=False, optional=True,
                                 tooltip="False = Animation Mode (black-bg mask). True = Replacement Mode (white-bg mask)."),
                io.Image.Input("reference_image", optional=True,
                               tooltip="Reference character image - the appearance anchor every window re-grounds on."),
                io.Image.Input("reference_image_mask", optional=True,
                               tooltip="SCAIL-2 colored reference mask, same resolution as reference_image."),
                io.ClipVisionOutput.Input("clip_vision_output", optional=True,
                                          tooltip="CLIP vision features for conditioning."),
            ],
            outputs=[
                io.Image.Output(display_name="images", tooltip="Full stitched video."),
                io.Int.Output(display_name="total_frames"),
            ],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, positive, negative, model, vae, width, height, seed, steps, cfg,
                sampler_name, scheduler, denoise, window_length, seam_mode, anchor_frames,
                reground_color, max_frames, decode_tiled, vary_seed_per_window,
                pose_strength=1.0, pose_start=0.0, pose_end=1.0, replacement_mode=False,
                pose_video=None, pose_video_mask=None, reference_image=None,
                reference_image_mask=None, clip_vision_output=None) -> io.NodeOutput:

        pose_len = pose_video.shape[0] if pose_video is not None else None
        if pose_len is not None:
            target = pose_len if max_frames <= 0 else min(pose_len, max_frames)
        else:
            target = window_length if max_frames <= 0 else max_frames

        anchor_frames = max(1, min(anchor_frames, window_length - 1))

        if seam_mode == "continue":
            return cls._run_continue(
                positive, negative, model, vae, width, height, seed, steps, cfg,
                sampler_name, scheduler, denoise, window_length, anchor_frames,
                reground_color, decode_tiled, vary_seed_per_window,
                pose_strength, pose_start, pose_end, replacement_mode,
                pose_video, pose_video_mask, reference_image, reference_image_mask,
                clip_vision_output, target, pose_len)

        return cls._run_independent(
            positive, negative, model, vae, width, height, seed, steps, cfg,
            sampler_name, scheduler, denoise, window_length, reground_color,
            decode_tiled, vary_seed_per_window, pose_strength, pose_start, pose_end,
            replacement_mode, pose_video, pose_video_mask, reference_image,
            reference_image_mask, clip_vision_output, target, pose_len)

    # ------------------------------------------------------------------ #
    # continue: native frame-continuation + per-window re-grounding       #
    # ------------------------------------------------------------------ #
    @classmethod
    def _run_continue(cls, positive, negative, model, vae, width, height, seed, steps, cfg,
                      sampler_name, scheduler, denoise, window_length, anchor_frames,
                      reground_color, decode_tiled, vary_seed_per_window,
                      pose_strength, pose_start, pose_end, replacement_mode,
                      pose_video, pose_video_mask, reference_image, reference_image_mask,
                      clip_vision_output, target, pose_len):
        step = max(1, window_length - anchor_frames)
        extra = max(0, target - window_length)
        total_windows = 1 if pose_len is None else 1 + (extra + step - 1) // step
        print(f"[SCAIL2-Chunked/continue] target={target} window={window_length} "
              f"anchor={anchor_frames} step={step} -> {total_windows} window(s) | "
              f"reground_color={reground_color}", flush=True)

        stitched = []
        prev_anchor = None       # last `anchor_frames` decoded frames of previous window (CPU, re-grounded)
        offset = 0
        window_index = 0
        ref_mean = ref_std = None  # colour/exposure target established by window 0

        while offset < target:
            first = window_index == 0
            anchor = 0 if first else anchor_frames

            pos, neg, latent, offset = WanSCAILToVideo.execute(
                positive=positive, negative=negative, vae=vae,
                width=width, height=height, length=window_length, batch_size=1,
                pose_strength=pose_strength, pose_start=pose_start, pose_end=pose_end,
                video_frame_offset=offset, previous_frame_count=anchor_frames,
                replacement_mode=replacement_mode, reference_image=reference_image,
                clip_vision_output=clip_vision_output, pose_video=pose_video,
                pose_video_mask=pose_video_mask, reference_image_mask=reference_image_mask,
                previous_frames=prev_anchor,
            ).args

            chunk_seed = seed + (window_index if vary_seed_per_window else 0)
            print(f"[SCAIL2-Chunked/continue] window {window_index + 1}/{total_windows} "
                  f"(seed={chunk_seed}) -> end offset {offset}", flush=True)
            sampled = common_ksampler(model, chunk_seed, steps, cfg, sampler_name, scheduler,
                                      pos, neg, latent, denoise=denoise)[0]
            imgs = _decode(vae, sampled["samples"], decode_tiled).cpu()

            # --- anti-drift re-grounding to window-0 colour/exposure ---
            if reground_color:
                if ref_mean is None:
                    ref_mean, ref_std = _stats(imgs)        # window 0 defines the target
                else:
                    imgs = _apply_stats(imgs, ref_mean, ref_std)

            new_imgs = imgs[anchor:]                          # drop regenerated overlap
            stitched.append(new_imgs)
            prev_anchor = imgs[-anchor_frames:]               # continue next window from re-grounded tail

            total_so_far = sum(t.shape[0] for t in stitched)
            print(f"[SCAIL2-Chunked/continue]   decoded {imgs.shape[0]}, kept {new_imgs.shape[0]} new "
                  f"(stitched total: {total_so_far})", flush=True)

            del sampled, latent, imgs, new_imgs, pos, neg
            mm.soft_empty_cache()
            window_index += 1
            if pose_len is None:
                break

        result = torch.cat(stitched, dim=0)
        if result.shape[0] > target:
            result = result[:target]
        print(f"[SCAIL2-Chunked/continue] done: {result.shape[0]} frames over {window_index} window(s).", flush=True)
        return io.NodeOutput(result, result.shape[0])

    # ------------------------------------------------------------------ #
    # independent: fully separate windows, no feedback (drift-free)        #
    # ------------------------------------------------------------------ #
    @classmethod
    def _run_independent(cls, positive, negative, model, vae, width, height, seed, steps, cfg,
                         sampler_name, scheduler, denoise, window_length, reground_color,
                         decode_tiled, vary_seed_per_window, pose_strength, pose_start, pose_end,
                         replacement_mode, pose_video, pose_video_mask, reference_image,
                         reference_image_mask, clip_vision_output, target, pose_len):
        n = 1 if pose_len is None else (target + window_length - 1) // window_length
        print(f"[SCAIL2-Chunked/independent] target={target} window={window_length} -> {n} window(s)", flush=True)

        result = None
        ref_mean = ref_std = None
        for i in range(n):
            start = i * window_length
            pv = pose_video[start:start + window_length] if pose_video is not None else None
            pvm = pose_video_mask[start:start + window_length] if pose_video_mask is not None else None

            pos, neg, latent, _ = WanSCAILToVideo.execute(
                positive=positive, negative=negative, vae=vae,
                width=width, height=height, length=window_length, batch_size=1,
                pose_strength=pose_strength, pose_start=pose_start, pose_end=pose_end,
                video_frame_offset=0, previous_frame_count=0,
                replacement_mode=replacement_mode, reference_image=reference_image,
                clip_vision_output=clip_vision_output, pose_video=pv,
                pose_video_mask=pvm, reference_image_mask=reference_image_mask,
                previous_frames=None,
            ).args

            chunk_seed = seed + (i if vary_seed_per_window else 0)
            sampled = common_ksampler(model, chunk_seed, steps, cfg, sampler_name, scheduler,
                                      pos, neg, latent, denoise=denoise)[0]
            imgs = _decode(vae, sampled["samples"], decode_tiled).cpu()
            imgs = imgs[:max(0, target - start)]

            if reground_color:
                if ref_mean is None:
                    ref_mean, ref_std = _stats(imgs)
                else:
                    imgs = _apply_stats(imgs, ref_mean, ref_std)

            result = imgs if result is None else torch.cat([result, imgs], dim=0)
            del sampled, latent, imgs, pos, neg, pv, pvm
            mm.soft_empty_cache()
            if pose_len is None:
                break

        if result.shape[0] > target:
            result = result[:target]
        print(f"[SCAIL2-Chunked/independent] done: {result.shape[0]} frames.", flush=True)
        return io.NodeOutput(result, result.shape[0])


class SCAILChunkedExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [WanSCAILChunked]


async def comfy_entrypoint() -> SCAILChunkedExtension:
    return SCAILChunkedExtension()
