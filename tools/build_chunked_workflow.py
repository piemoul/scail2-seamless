"""Transform the stock SCAIL-2 Infinity workflow into the drift-free Chunked workflow.

Surgical edits only:
  - node 132: WanSCAILInfinity -> WanSCAILChunked
  - rebuild its input slot order to match the new node's schema, remap links by NAME
  - rewrite widgets_values (previous_frame_count -> overlap, + color_match_to_reference)
  - drop the now-removed `latent` output slot (it had no links)
  - retitle node + the long-video group note
Everything else (loaders, SAM3 tracking, masks, prompts, post chain) is untouched.
"""
import json, copy, sys

SRC = r"C:\Users\CHIAT\OneDrive\demo\WF\LTX23\scail2UnlimitedLength_v10\Scail2-infinity\workflow\Scail-2-infinite-length.json"
OUT_USER = r"C:\ai\Comfy_internal\user\default\workflows\Scail-2-chunked-seamless.json"
OUT_SIDE = r"C:\Users\CHIAT\OneDrive\demo\WF\LTX23\scail2UnlimitedLength_v10\Scail2-infinity\workflow\Scail-2-chunked-seamless.json"

with open(SRC, "r", encoding="utf-8") as f:
    wf = json.load(f)

nodes = {n["id"]: n for n in wf["nodes"]}
n132 = nodes[132]
assert n132["type"] == "WanSCAILInfinity", f"expected WanSCAILInfinity, got {n132['type']}"

# --- map current input name -> link id (and keep widget markers) ---
old_inputs = {inp["name"]: inp for inp in n132["inputs"]}

# New node's serialized input order = schema order, keeping only inputs that exist here.
# Connection-type inputs are always present; width/height/replacement_mode are present
# because they are connected (converted to inputs) in this graph.
new_order = [
    "positive", "negative", "model", "vae",
    "width", "height",
    "pose_video", "pose_video_mask", "replacement_mode",
    "reference_image", "reference_image_mask", "clip_vision_output",
]

new_inputs = []
slot_of = {}
for i, name in enumerate(new_order):
    src = old_inputs[name]
    item = copy.deepcopy(src)            # preserves type, link, widget marker, shape, label
    new_inputs.append(item)
    slot_of[name] = i
n132["inputs"] = new_inputs

# --- remap every link that targets node 132 to its new to_slot ---
# link = [id, from_node, from_slot, to_node, to_slot, type]
name_by_link = {old_inputs[name].get("link"): name for name in old_inputs if old_inputs[name].get("link") is not None}
remapped = 0
for link in wf["links"]:
    if link[3] == 132:
        nm = name_by_link.get(link[0])
        if nm is None:
            sys.exit(f"FATAL: link {link[0]} targets node 132 but no input name found")
        link[4] = slot_of[nm]
        remapped += 1

# --- outputs: WanSCAILChunked has (images, total_frames); drop the old `latent` slot ---
# old outputs: 0 images (links 317,322), 1 latent (null), 2 total_frames (null)
old_out = {o["name"]: o for o in n132["outputs"]}
images_out = copy.deepcopy(old_out["images"])      # keeps links [317, 322] from slot 0
images_out["name"] = "images"; images_out["slot_index"] = 0
total_out = {"name": "total_frames", "type": "INT", "links": None}
n132["outputs"] = [images_out, total_out]

# --- widgets_values in the NEW schema's widget order ---
# width, height, seed, [control], steps, cfg, sampler, scheduler, denoise,
# window_length, seam_mode, anchor_frames, reground_color, max_frames,
# decode_tiled, vary_seed, pose_strength, pose_start, pose_end, replacement_mode
n132["widgets_values"] = [
    512, 896, 123, "fixed", 6, 1, "euler", "simple", 1,
    81, "continue", 5, True, 0, False, False,
    1, 0, 1, False,
]

# --- identity / cosmetics ---
n132["type"] = "WanSCAILChunked"
n132["title"] = "SCAIL-2 Chunked (seamless)"
n132["properties"] = {"Node name for S&R": "WanSCAILChunked"}

# --- update the README/markdown note if present, else add one ---
note = {
    "id": 200, "type": "MarkdownNote", "pos": [1300, 180], "size": [320, 300],
    "flags": {}, "order": 9, "mode": 0, "inputs": [], "outputs": [], "properties": {},
    "widgets_values": [
        "## SCAIL-2 Chunked (seamless)\n\n"
        "Replaces **WanSCAILInfinity**. Default `seam_mode=continue`: native frame-"
        "continuation across 81-frame windows (seamless, no ghosting), with every window "
        "re-grounded to window-0 colour/exposure so it does NOT drift over length.\n\n"
        "Set `anchor_frames` 5 (trained, smoothest) down to 1 ('retain last frame'). "
        "`seam_mode=independent` = fully separate windows (drift-free, hard cut).\n\n"
        "--- legacy note below ---\n\n"
        "- The stock Infinity node re-anchored every chunk on the *last decoded frames of "
        "the previous chunk* -> error compounds -> fast degradation.\n"
        "- Here every window is generated from scratch from the reference, so quality does "
        "**not** drift over length.\n\n"
        "**Knobs:**\n"
        "- `window_length` = 81 (SCAIL-2 native, keep it)\n"
        "- `overlap` = 0 (hard-cut). Set 8-16 to cross-fade seams if you see a jump every 81 frames.\n"
        "- `color_match_to_reference` = off. Turn on if brightness pumps between windows.\n"
        "- `vary_seed_per_window` = off keeps windows maximally consistent.\n"
        "- `max_frames` = 0 = use the whole control video."
    ],
    "color": "#432", "bgcolor": "#653",
}
wf["nodes"].append(note)
if wf.get("last_node_id", 0) < 200:
    wf["last_node_id"] = 200

with open(OUT_USER, "w", encoding="utf-8") as f:
    json.dump(wf, f, indent=2, ensure_ascii=False)
with open(OUT_SIDE, "w", encoding="utf-8") as f:
    json.dump(wf, f, indent=2, ensure_ascii=False)

print(f"remapped {remapped} input links on node 132")
print("wrote:", OUT_USER)
print("wrote:", OUT_SIDE)
