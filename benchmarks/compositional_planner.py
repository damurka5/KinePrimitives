"""Train isolated program heads and a matched v3 full-instruction baseline."""
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from compositional_data import VLM_REVISION, color_of, known_rule, parse
from server_data import write
from server_model import DEFAULT_VLM, model_source, pin_revision
from server_planner import FrozenEncoder, head, predict, run_encoders
from server_train import step

FIT_HEADS = {"a": 3, "b": 2, "target_rgb": 2, "target_text": 2, "baseline_rgb": 7}
MODES = ("rgb", "text", "shuffled", "swapped")


def inputs(text, photo):
    parts = parse(text)
    result = {"baseline": (text, photo)}
    if not parts.error:
        result.update(a=(parts.first, None), b=(parts.masked, None), target=(parts.goal, photo))
    return result


def requests_for(text, scene, count, split):
    features = inputs(text, f"{scene}.png")
    requests = {"baseline_rgb": features["baseline"]}
    if split == "test":
        for mode, photo in (("shuffled", f"{(scene + 1) % count}.png"), ("swapped", f"{scene}_swapped.png")):
            requests[f"baseline_{mode}"] = (text, photo)
            if "target" in features:
                requests[f"target_{mode}"] = (features["target"][0], photo)
    if "target" in features:
        requests.update(a=features["a"], b=features["b"], target_rgb=features["target"],
                        target_text=(features["target"][0], None))
    return requests


def read(path):
    return json.loads(path.read_text())


def join_rows(out, split):
    sub = out / "splits" / split
    return read(sub / "instructions.json"), len(read(sub / "scenes.json"))


def unique_requests(out, split):
    rows, count = join_rows(out, split)
    modes = {mode: {} for mode in FIT_HEADS}
    if split == "test":
        modes.update({f"{head}_{mode}": {} for head in ("baseline", "target") for mode in ("shuffled", "swapped")})
    indices = {mode: np.full(len(rows), -1, dtype=int) for mode in modes}
    for i, row in enumerate(rows):
        for mode, key in requests_for(row["text"], row["scene"], count, split).items():
            indices[mode][i] = modes[mode].setdefault(key, len(modes[mode]))
    return modes, indices


def encode_worker(out, scratch, source, device, batch, splits, shard, workers):
    encoder = FrozenEncoder(source, device)
    write(scratch / f"vlm_{shard}.json", encoder.identity)
    for split in splits:
        sub = out / "splits" / split / "rgb"
        modes, _ = unique_requests(out, split)
        for mode, keys in modes.items():
            keys = list(keys)
            first, end = len(keys) * shard // workers, len(keys) * (shard + 1) // workers
            features = []
            for i in range(first, end, batch):
                rows = [(text, sub / path if path is not None else None) for text, path in keys[i:min(i + batch, end)]]
                features.append(encoder(rows))
            if features:
                np.savez(scratch / f"{split}_{mode}_{shard}.npz", x=np.concatenate(features),
                         row=np.arange(first, end))
            print("Encoded", split, mode, f"{first}:{end}/{len(keys)}", device, flush=True)


def source_for_study():
    name, _, token = model_source()
    if Path(name).is_dir():
        path = Path(name).resolve()
        if path.name != VLM_REVISION:
            raise ValueError(f"VLM_PATH must point to the pinned snapshot directory {VLM_REVISION}")
        return str(path), VLM_REVISION, token
    if name != DEFAULT_VLM or os.environ.get("VLM_REVISION", VLM_REVISION) != VLM_REVISION:
        raise ValueError(f"This study uses {DEFAULT_VLM}@{VLM_REVISION}")
    source = pin_revision((name, VLM_REVISION, token))
    if source[1] != VLM_REVISION:
        raise ValueError("Resolved SmolVLM revision differs from the protocol")
    return source


def encode(out, splits, devices, batch, expected=None):
    source = source_for_study()
    print("SmolVLM feature devices:", ", ".join(devices), flush=True)
    with TemporaryDirectory(prefix="vlm-shards-", dir=out) as tmp:
        scratch = Path(tmp)
        run_encoders(out, scratch, source, devices, batch, splits, worker=encode_worker)
        identities = [read(scratch / f"vlm_{i}.json") for i in range(len(devices))]
        identity = identities[0]
        if any(row != identity for row in identities) or (expected is not None and expected != identity):
            raise RuntimeError("SmolVLM identity differs across shards or from the validation freeze")
        if identity["revision"] != VLM_REVISION:
            raise RuntimeError("Unexpected SmolVLM model revision")
        for split in splits:
            modes, indices = unique_requests(out, split)
            for mode, keys in modes.items():
                shard_files = sorted(scratch.glob(f"{split}_{mode}_*.npz"))
                features, rows = [], []
                for path in shard_files:
                    with np.load(path) as shard:
                        features.append(shard["x"])
                        rows.append(shard["row"])
                positions = np.concatenate(rows) if rows else np.array([], dtype=int)
                if not np.array_equal(positions, np.arange(len(keys))):
                    raise RuntimeError(f"Shards out of order for {split}/{mode}")
                x = np.concatenate(features) if features else np.empty((0, 0), dtype=np.float32)
                np.savez(out / "splits" / split / f"cache_{mode}.npz", x=x, index=indices[mode])
    return identity


def load_cache(out, split, mode):
    with np.load(out / "splits" / split / f"cache_{mode}.npz") as saved:
        return saved["x"], saved["index"]


def decoder(model, x, classes):
    return predict(model, x) if classes == 7 else model(x).argmax(-1)


def fit_heads(out, datasets, seeds, device, smoke):
    import torch
    from torch.nn.functional import cross_entropy

    for key, classes in FIT_HEADS.items():
        field = {"a": 0, "b": 1, "target_rgb": 2, "target_text": 2}
        samples = {}
        for split in ("train", "val"):
            features, labels = [], []
            count = 0
            for folder in datasets:
                rows, _ = join_rows(folder, split)
                x, index = load_cache(folder, split, key)
                valid = index >= 0
                if not valid.any():
                    raise RuntimeError(f"No valid {key} examples in {folder}/{split}")
                y = np.array([r["label"] for r in rows])[valid]
                features.append(x[index[valid]])
                labels.append(y if classes == 7 else y[:, field[key]])
                count += len(index)
            samples[split] = (torch.as_tensor(np.concatenate(features), device=device),
                              torch.as_tensor(np.concatenate(labels), device=device), count)
        x, y, _ = samples["train"]
        vx, vy, count = samples["val"]
        for seed in seeds:
            torch.manual_seed(seed)
            model = head(x.shape[1], device, classes)
            opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
            best = -1.
            for epoch in range(2 if smoke else 30):
                model.train()
                for idx in torch.randperm(len(x), device=device).split(128):
                    logits = model(x[idx])
                    loss = (sum(cross_entropy(v, y[idx, i]) for i, v in enumerate(logits.split((3, 2, 2), 1)))
                            if classes == 7 else cross_entropy(logits, y[idx]))
                    step(opt, model, loss)
                model.eval()
                with torch.inference_mode():
                    ok = decoder(model, vx, classes) == vy
                    accuracy = float((ok.all(1) if classes == 7 else ok).sum()) / count
                if accuracy > best:
                    best, last, state = accuracy, epoch, copy.deepcopy(model.state_dict())
                elif epoch - last >= 5:
                    break
            torch.save(dict(state=state, width=x.shape[1]), out / f"P_{key}_{seed}.pt")
            write(out / f"P_fit_{key}_{seed}.json", dict(val_accuracy=best, epoch=last + 1, validation_rows=count))


def rgb_slots(path):
    with Image.open(path) as im:
        rgb = np.asarray(im, dtype=np.int16)
    centers = []
    for channel in (0, 2):
        dominant = (rgb[..., channel] > 75) & (rgb[..., channel] > 2 * rgb[..., [i for i in range(3) if i != channel]].max(-1))
        # Marker centers are estimated from saturated pixels. No simulator IDs,
        # goal coordinates or correct color/slot assignments enter this rule.
        x = np.where(dominant)[1]
        centers.append(np.median(x) if len(x) >= 20 else np.nan)
    if not np.isfinite(centers).all() or centers[0] == centers[1]:
        return {}
    red = int(centers[0] > centers[1])
    return {"red": red, "blue": 1 - red}


def infer(out, checkpoints, split, seed, device):
    import torch

    rows, count = join_rows(out, split)
    prediction = {}
    keys = list(FIT_HEADS)
    if split == "test":
        keys.extend(f"{head}_{mode}" for head in ("baseline", "target") for mode in ("shuffled", "swapped"))
    with torch.inference_mode():
        for key in keys:
            x, index = load_cache(out, split, key)
            base = key if key in FIT_HEADS else key.split("_")[0] + "_rgb"
            classes = FIT_HEADS[base]
            saved = torch.load(checkpoints / f"P_{base}_{seed}.pt", map_location=device, weights_only=True)
            model = head(saved["width"], device, classes).eval()
            model.load_state_dict(saved["state"])
            pred = np.full((len(rows), 3) if classes == 7 else len(rows), -1, dtype=int)
            valid = index >= 0
            if valid.any():
                # Predict once per distinct input, so equal isolated inputs get
                # exactly the same prediction even when repeated across rows.
                lookup = decoder(model, torch.as_tensor(x, device=device), classes).cpu().numpy()
                pred[valid] = lookup[index[valid]]
            prediction[key] = pred
    modes = MODES if split == "test" else ("rgb", "text")
    prediction.update({f"composed_{mode}": np.column_stack(
        [prediction["a"], prediction["b"], prediction[f"target_{mode}"]]) for mode in modes})
    old = np.asarray([known_rule(r["text"]) for r in rows])
    colors = [color_of(r["text"]) for r in rows]
    sub = out / "splits" / split / "rgb"
    for mode in modes:
        if mode == "text":
            slots = [{"red": 0, "blue": 1}] * count
        else:
            slots = [rgb_slots(sub / (f"{i}_swapped.png" if mode == "swapped" else
                                      f"{(i + 1) % count if mode == 'shuffled' else i}.png"))
                     for i in range(count)]
        color_pred = np.asarray([slots[row["scene"]].get(color, -1) for row, color in zip(rows, colors)])
        prediction[f"known_color_{mode}"] = np.column_stack([old, color_pred])
        prediction[f"color_control_{mode}"] = np.column_stack([prediction["a"], prediction["b"], color_pred])
    return {method: programs for method, programs in prediction.items() if programs.ndim == 2}
