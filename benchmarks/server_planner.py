"""Render starts from the reference scene and fit a frozen-SmolVLM program decoder."""
import argparse
import copy
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from reference_rig import ReferenceRig, verify_model
from server_data import OPS, pairs_for, scenes, write

WORDS = {
    "lift": ("Lift the block", "Raise the block", "Move the block up"),
    "lower": ("Lower the block", "Move the block down", "Bring the block down"),
    "shift": ("Shift the block away from you", "Move the block forward", "Slide the block forward"),
    "park": ("stop above the", "hold it above the", "pause over the"),
    "cross": ("cross over the", "carry it across the", "pass over the"),
}


def examples(scene, pairs, rng):
    for a, b in pairs:
        verb = rng.choice(WORDS[a])
        action = rng.choice(WORDS[b])
        for slot, side in enumerate(("left", "right")):
            color = "red" if side == scene["red_side"] else "blue"
            yield {"scene":scene["scene"], "text":f"{verb}, then {action} {color} marker.",
                   "label":[OPS.index(a), OPS.index(b)-3, slot]}


def render_checked_image(renderer, rig, split, index):
    renderer.update_scene(rig.d, camera="study")
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(rig.d, camera="study")
        object_id, object_type = renderer.render().transpose(2, 0, 1)
    finally:
        renderer.disable_segmentation_rendering()
    for color, channel in (("red", 0), ("blue", 2)):
        marker = (object_id == rig.m.site(color).id) & (object_type == int(mj.mjtObj.mjOBJ_SITE))
        pixels = rgb[marker].astype(float)
        other = pixels[:, [i for i in range(3) if i != channel]].max(axis=1)
        if ((pixels[:, channel] > 75) & (pixels[:, channel] > 2 * other)).sum() < 20:
            raise RuntimeError(f"Missing {color} marker in {split} scene {index}")
    return rgb


def render(folder, smoke, splits):
    verify_model(json.loads((folder/"physics.json").read_text()))
    rig = ReferenceRig()
    counts = (4, 2, 2) if smoke else (1000, 120, 250)
    with mj.Renderer(rig.m, height=336, width=448) as renderer:
        for k,(split,n) in enumerate(zip(("train","val","test"),counts)):
            if split not in splits:
                continue
            sub = folder/"rgb"/split
            sub.mkdir(parents=True,exist_ok=True)
            rng = np.random.default_rng(900+k)
            records = []
            layouts = scenes(split,n,smoke)
            write(sub/"scenes.json",layouts)
            for scene in layouts:
                rig.scene(scene)
                rgb = render_checked_image(renderer, rig, split, scene["scene"])
                Image.fromarray(rgb).save(sub/f"{scene['scene']}.png")
                if split != "train":
                    other_side = "right" if scene["red_side"] == "left" else "left"
                    rig.scene(dict(scene, red_side=other_side))
                    swap = render_checked_image(renderer, rig, split, scene["scene"])
                    Image.fromarray(swap).save(sub/f"{scene['scene']}_swapped.png")
                records.extend(examples(scene,pairs_for(split,smoke),rng))
            write(sub/"labels.json",records)
            print("RGB",split,n,"programs",len(records),flush=True)


def encode(folder, device, batch_size, splits):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    name = os.getenv("VLM_PATH", "HuggingFaceTB/SmolVLM-500M-Instruct")
    manifest = folder/"vlm.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    revision = saved["revision"] if saved else os.getenv("VLM_REVISION", "main")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    vlm = AutoModelForImageTextToText.from_pretrained(
        name, revision=revision, torch_dtype=dtype, trust_remote_code=False).to(device).eval()
    commit = getattr(vlm.config, "_commit_hash", None) or revision
    metadata = dict(model=name, revision=commit, dtype=str(dtype))
    if saved is not None and metadata != saved:
        raise RuntimeError("SmolVLM identity changed after checkpoint selection")
    processor = AutoProcessor.from_pretrained(name, revision=commit, trust_remote_code=False)
    processor.image_processor.size = {"longest_edge": 512}
    write(manifest, metadata)
    for split in splits:
        sub = folder/"rgb"/split
        records = json.loads((sub/"labels.json").read_text())
        count = len(json.loads((sub/"scenes.json").read_text()))
        modes = ("rgb", "text") if split == "train" else ("rgb", "text", "shuffled", "swapped")
        for mode in modes:
            embeddings = []
            for start in range(0, len(records), batch_size):
                rows = records[start:start+batch_size]
                texts, images = [], []
                for row in rows:
                    content = [{"type": "text", "text": row["text"]}]
                    if mode != "text":
                        index = (row["scene"] + 1) % count if mode == "shuffled" else row["scene"]
                        suffix = "_swapped" if mode == "swapped" else ""
                        with Image.open(sub/f"{index}{suffix}.png") as im:
                            images.append([im.convert("RGB")])
                        content.insert(0, {"type": "image"})
                    texts.append(processor.apply_chat_template(
                        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
                kwargs = {"images": images} if images else {}
                inputs = processor(text=texts, padding=True, return_tensors="pt", **kwargs).to(device)
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
                with torch.inference_mode():
                    h = vlm.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
                    mask = inputs["attention_mask"]
                    end = (mask * torch.arange(mask.shape[1], device=device)).max(1).values
                    embeddings.append(h[torch.arange(len(rows), device=device), end].float().cpu().numpy())
            targets = np.array([r["label"] for r in records])
            if mode == "swapped":
                targets[:, 2] = 1 - targets[:, 2]
            np.savez(sub/f"cache_{mode}.npz", x=np.concatenate(embeddings), y=targets)
            print("Encoded", split, mode, flush=True)


def head(width, device):
    from torch import nn
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256),
                         nn.GELU(), nn.Dropout(.1), nn.Linear(256, 7)).to(device)


def dataset(folder, split, mode, device):
    import torch
    with np.load(folder/"rgb"/split/f"cache_{mode}.npz") as f:
        return torch.tensor(f["x"], device=device), torch.tensor(f["y"], device=device, dtype=torch.long)


def predict(model, features):
    import torch
    return torch.stack([v.argmax(1) for v in model(features).split((3, 2, 2), dim=-1)], 1)


def fit(folder, device, smoke, mode):
    import torch
    from torch.nn import functional as F
    from server_train import SEEDS, step
    (x, y), (vx, vy) = [dataset(folder, split, mode, device) for split in ("train", "val")]
    for seed in (SEEDS[:1] if smoke else SEEDS):
        torch.manual_seed(seed)
        p = head(x.shape[1], device)
        opt = torch.optim.AdamW(p.parameters(), lr=.0003, weight_decay=.0001)
        best = -1
        for epoch in range(2 if smoke else 30):
            p.train()
            for idx in torch.randperm(len(x), device=device).split(128):
                logits = p(x[idx]).split((3, 2, 2), dim=1)
                step(opt, p, sum(F.cross_entropy(v, y[idx, i]) for i, v in enumerate(logits)))
            p.eval()
            with torch.no_grad():
                accuracy = float((predict(p, vx) == vy).all(1).float().mean())
            if accuracy > best:
                best, last, state = accuracy, epoch, copy.deepcopy(p.state_dict())
            elif epoch-last >= 5:
                break
        torch.save(state, folder/f"P_{mode}_{seed}.pt")
        write(folder/f"P_fit_{mode}_{seed}.json", dict(val_exact=best, epoch=last + 1))


def evaluate(folder, device, smoke, split):
    import torch
    from server_train import SEEDS
    for seed in (SEEDS[:1] if smoke else SEEDS):
        report = {}
        for mode in ("rgb", "text", "shuffled", "swapped"):
            x, y = dataset(folder, split, mode, device)
            p = head(x.shape[1], device).eval()
            ckpt = "text" if mode == "text" else "rgb"
            p.load_state_dict(torch.load(folder/f"P_{ckpt}_{seed}.pt", map_location=device, weights_only=True))
            with torch.inference_mode():
                pred = predict(p, x)
                ok = (pred == y).cpu().numpy()
            if mode == "rgb" and split == "test":
                np.save(folder/f"P_test_{seed}.npy", ok.all(1).reshape(-1, 2, 2))
                np.save(folder/f"P_program_{seed}.npy", pred.cpu().numpy().reshape(-1, 2, 2, 3))
            report[mode] = dict(exact=float(ok.all(1).mean()), by_field=ok.mean(0).tolist())
        write(folder/f"P_{split}_{seed}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--stage", choices=("fit", "test"), default="fit")
    args = parser.parse_args()
    splits = ("train", "val") if args.stage == "fit" else ("test",)
    render(args.out, args.smoke, splits)
    if not args.render_only:
        encode(args.out, args.device, args.batch, splits)
        if args.stage == "fit":
            for mode in ("rgb", "text"):
                fit(args.out, args.device, args.smoke, mode)
        evaluate(args.out, args.device, args.smoke, splits[-1])
