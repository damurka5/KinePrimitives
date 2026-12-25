"""Render starts from the reference scene and fit a frozen-SmolVLM program decoder."""
import argparse
import copy
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from reference_rig import ReferenceRig, verify_model
from server_data import OPS, pairs_for, scenes, write
from server_model import model_source, pin_revision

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


def cache_modes(split):
    return ("rgb", "text") if split == "train" else ("rgb", "text", "shuffled", "swapped")


class FrozenEncoder:
    def __init__(self, source, device):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.device = torch, device
        name, revision, token = source
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, revision=revision, torch_dtype=self.dtype, trust_remote_code=False, token=token).to(device).eval()
        self.model.requires_grad_(False)
        commit = getattr(self.model.config, "_commit_hash", None) or revision
        self.processor = AutoProcessor.from_pretrained(name, revision=commit, trust_remote_code=False, token=token)
        self.processor.image_processor.size = {"longest_edge": 512}
        # Local snapshots without processor_config.json otherwise fall back
        # to 169 image tokens per tile, the default for a 364-pixel backbone.
        vision = self.model.config.vision_config
        tile = self.processor.image_processor.max_image_size["longest_edge"]
        self.processor.image_seq_len = (tile // vision.patch_size // self.model.config.scale_factor) ** 2
        self.identity = dict(model=name, revision=commit, dtype=str(self.dtype))

    def __call__(self, rows):
        torch, processor = self.torch, self.processor
        texts, images = [], []
        for text, path in rows:
            content = [{"type": "text", "text": text}]
            if path is not None:
                with Image.open(path) as im:
                    images.append([im.convert("RGB")])
                content.insert(0, {"type": "image"})
            texts.append(processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        kwargs = {"images": images} if images else {}
        inputs = processor(text=texts, padding=True, return_tensors="pt", **kwargs).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            h = self.model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
            mask = inputs["attention_mask"]
            end = (mask * torch.arange(mask.shape[1], device=self.device)).max(1).values
            return h[torch.arange(len(rows), device=self.device), end].float().cpu().numpy()


def encode_shard(folder, shard_dir, source, device, batch_size, splits, shard, workers):
    print(f"Loading SmolVLM feature worker {shard} on {device}", flush=True)
    encoder = FrozenEncoder(source, device)
    write(shard_dir / f"vlm_{shard}.json", encoder.identity)
    for split in splits:
        sub = folder/"rgb"/split
        all_records = json.loads((sub/"labels.json").read_text())
        count = len(json.loads((sub/"scenes.json").read_text()))
        first = len(all_records) * shard // workers
        last = len(all_records) * (shard + 1) // workers
        records = all_records[first:last]
        for mode in cache_modes(split):
            embeddings = []
            for start in range(0, len(records), batch_size):
                rows = records[start:start+batch_size]
                requests = []
                for row in rows:
                    path = None
                    if mode != "text":
                        index = (row["scene"] + 1) % count if mode == "shuffled" else row["scene"]
                        suffix = "_swapped" if mode == "swapped" else ""
                        path = sub/f"{index}{suffix}.png"
                    requests.append((row["text"], path))
                embeddings.append(encoder(requests))
            targets = np.array([r["label"] for r in records])
            if mode == "swapped":
                targets[:, 2] = 1 - targets[:, 2]
            np.savez(shard_dir / f"{split}_{mode}_{shard}.npz",
                     x=np.concatenate(embeddings), y=targets, row=np.arange(first, last))
            print("Encoded", split, mode, f"rows {first}:{last}", device, flush=True)


def merge_cache(out, parts, count):
    indices, features, labels = [], [], []
    for file in parts:
        with np.load(file) as data:
            rows, x, y = data["row"], data["x"], data["y"]
            if len(rows) != len(x) or len(rows) != len(y):
                raise RuntimeError(f"Misaligned feature shard: {file}")
            indices.append(rows)
            features.append(x)
            labels.append(y)
    if not np.array_equal(np.concatenate(indices), np.arange(count)):
        raise RuntimeError("Planner feature shards do not cover the original instruction order")
    np.savez(out, x=np.concatenate(features), y=np.concatenate(labels))


def run_encoders(folder, shard_dir, source, devices, batch_size, splits, worker=encode_shard):
    if len(devices) == 1:
        worker(folder, shard_dir, source, devices[0], batch_size, splits, 0, 1)
        return
    ctx = mp.get_context("spawn")
    live = {}

    def stop_workers(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop_workers)
    try:
        for shard, device in enumerate(devices):
            process = ctx.Process(target=worker,
                                  args=(folder, shard_dir, source, device, batch_size, splits, shard, len(devices)))
            process.start()
            live[process.sentinel] = device, process
        while live:
            for sentinel in wait(list(live)):
                device, process = live.pop(sentinel)
                process.join()
                if process.exitcode:
                    raise RuntimeError(f"SmolVLM feature worker on {device} exited with {process.exitcode}")
    finally:
        for _, process in live.values():
            if process.is_alive():
                process.terminate()
            process.join()
        signal.signal(signal.SIGTERM, previous)


def encode(folder, devices, batch_size, splits):
    if len(set(devices)) != len(devices) or any(d.startswith("cuda") != devices[0].startswith("cuda") for d in devices):
        raise ValueError("Choose distinct feature devices with the same floating-point precision")
    manifest = folder/"vlm.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    name, revision, token = model_source()
    if saved is not None:
        if name != saved["model"]:
            raise RuntimeError("SmolVLM source changed after checkpoint selection")
        revision = saved["revision"]
    source = pin_revision((name, revision, token))
    counts = {split: len(json.loads((folder/"rgb"/split/"labels.json").read_text())) for split in splits}
    if min(counts.values()) < len(devices):
        raise ValueError("More feature devices than examples in a planner split")
    print("SmolVLM feature devices:", ", ".join(devices), flush=True)
    with TemporaryDirectory(prefix="vlm-shards-", dir=folder) as temp:
        shard_dir = Path(temp)
        run_encoders(folder, shard_dir, source, devices, batch_size, splits)
        identities = [json.loads((shard_dir/f"vlm_{i}.json").read_text()) for i in range(len(devices))]
        metadata = identities[0]
        if any(row != metadata for row in identities) or (saved is not None and metadata != saved):
            raise RuntimeError("SmolVLM workers used different model identities")
        for split in splits:
            sub = folder/"rgb"/split
            for mode in cache_modes(split):
                parts = [shard_dir/f"{split}_{mode}_{i}.npz" for i in range(len(devices))]
                merge_cache(sub/f"cache_{mode}.npz", parts, counts[split])
        write(manifest, metadata)


def head(width, device, outputs=7):
    from torch import nn
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256),
                         nn.GELU(), nn.Dropout(.1), nn.Linear(256, outputs)).to(device)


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
    parser.add_argument("--encode-devices", nargs="+", help="Devices for sharded frozen-model inference")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--stage", choices=("fit", "test"), default="fit")
    args = parser.parse_args()
    splits = ("train", "val") if args.stage == "fit" else ("test",)
    render(args.out, args.smoke, splits)
    if not args.render_only:
        encode(args.out, args.encode_devices or [args.device], args.batch, splits)
        if args.stage == "fit":
            for mode in ("rgb", "text"):
                fit(args.out, args.device, args.smoke, mode)
        evaluate(args.out, args.device, args.smoke, splits[-1])
