"""Train the compact heads. MuJoCo rollouts remain CPU-only."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rank_baselines import analytic_choices, choose, outcomes
from server_data import write

SEEDS = (11, 23, 37, 53, 71)


def mlp(n, h, k, out):
    return nn.Sequential(nn.Linear(n, h), nn.SiLU(), nn.Linear(h, k), nn.SiLU(), nn.Linear(k, out))


def standardize(x):
    flat = x.reshape(-1, x.shape[-1])
    mean, scale = flat.mean(0), flat.std(0)
    scale[scale < 1e-6] = 1.
    return mean, scale


def normalized_action(pred):
    w = pred.tanh()
    return w / w.norm(dim=-1, keepdim=True).clamp(min=1)


def tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def executor(folder, device, smoke):
    torch.manual_seed(101)
    data = np.load(folder/"atoms.npz")["samples"].astype("float32")
    x, y = data[:, :14], data[:, 14:]
    mu, std = standardize(x)
    mu[:8], std[:8] = 0, 1
    X, Y = tensor((x-mu)/std, device), tensor(y, device)
    model = mlp(14,128,128,3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    counts = x[:, :5].sum(0)
    weights = tensor(1/counts[x[:, :5].argmax(1)], device)
    for epoch in range(30):
        for ix in torch.multinomial(weights, len(X), replacement=True).split(512):
            err = F.smooth_l1_loss(normalized_action(model(X[ix])), Y[ix], beta=.1)
            step(opt, model, err)
    model.cpu()
    state = {"mean":mu, "scale":std}
    for i in range(3):
        layer = model[2*i]
        state[f"W{i}"] = layer.weight.detach().numpy()
        state[f"b{i}"] = layer.bias.detach().numpy()
    np.savez(folder/"executor.npz", **state)
    print("E", len(X), "steps, final minibatch loss", err.item(), flush=True)


def step(opt, model, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()


def features(raw, method):
    x = np.zeros((*raw.shape[:-1], 46), dtype="float32")
    x[..., :34] = raw[..., :34]
    if method == "matrix":
        x[..., 34:] = raw[..., 34:46]
    elif method == "axes":
        x[..., 34:37] = raw[..., 46:49]
    elif method in ("next","swap"):
        x[..., 34] = raw[..., -1] if method=="next" else raw[:, :, ::-1, :, -1]
        x[..., 35] = 1.
    elif method == "goal_independent":
        x[..., 18:24] = 0.
        x[..., 25] = 0.
    elif method != "base":
        raise ValueError(method)
    return x


def fit_rank(folder, method, seed, device, smoke):
    train, val = [np.load(folder/(s+".npz")) for s in ("train", "val")]
    if not smoke and (np.ptp(train["y"]) == 0 or not np.any(np.ptp(train["y"], axis=-1))):
        raise RuntimeError("No mixed training groups. Stop R.")
    torch.manual_seed(seed)
    x = features(train["x"], method)
    mean, scale = standardize(x)
    mean[:5], scale[:5] = 0, 1
    if method == "next":
        mean[34:], scale[34:] = 0, 1
    X = tensor((x-mean)/scale, device).reshape(-1,5,46)
    Y = tensor(train["y"], device).reshape(-1,5)
    vx, vy = val["x"], val["y"]
    V = tensor((features(vx,method)-mean)/scale, device)
    model = mlp(46,128,64,1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    best = None
    for epoch in range(2 if smoke else 50):
        for ix in torch.randperm(len(X), device=device).split(64):
            step(opt, model, F.binary_cross_entropy_with_logits(model(X[ix]).squeeze(-1), Y[ix]))
        with torch.no_grad():
            pred = model(V).squeeze(-1)
            selection = choose(pred.cpu().numpy(), vx, goal_independent=method == "goal_independent")
            score = float(outcomes(vy, selection).mean())
            key = (score, -float(F.binary_cross_entropy_with_logits(pred,tensor(vy,device))))
        if best is None or key > best:
            best, checkpoint, last = key, copy.deepcopy(model.state_dict()), epoch
        elif epoch - last >= 8:
            break
    torch.save(dict(state=checkpoint, mean=torch.tensor(mean), scale=torch.tensor(scale),
                    val=best[0], epoch=last+1), folder/f"R_{method}_{seed}.pt")
    print("R",method,seed,"validation",best[0],flush=True)


def evaluate(folder, seeds, with_p, split="test"):
    bank = np.load(folder/f"{split}.npz")
    raw, y = bank["x"], bank["y"]
    outcomes_by_method = {}
    by_seed = {}
    for seed in seeds:
        choices = analytic_choices(raw, seed)
        choices["oracle"] = choose(y, raw)
        for method in ("base", "axes", "matrix", "next", "swap", "goal_independent"):
            name = "next" if method=="swap" else method
            saved = torch.load(folder/f"R_{name}_{seed}.pt",map_location="cpu",weights_only=True)
            model = mlp(46,128,64,1)
            model.load_state_dict(saved["state"])
            x = torch.tensor(features(raw, method))
            with torch.no_grad():
                scores = model((x-saved["mean"])/saved["scale"]).squeeze(-1).numpy()
            choices[method] = choose(scores, raw, goal_independent=method == "goal_independent")
        rows = by_seed[str(seed)] = {}
        prefix = np.broadcast_to(bank["prefix"][:, :, None, :], y.shape)
        for method, ix in choices.items():
            success = outcomes(y,ix)
            outcomes_by_method.setdefault(method, []).append(success)
            ticks = outcomes(bank["ticks"], ix)
            prefix_ticks = outcomes(np.broadcast_to(bank["prefix_ticks"][:, :, None, :], y.shape), ix)
            stat = outcomes(bank["status"], ix)
            rows[method] = dict(success=float(success.mean()),
                                both_commands=float(success.all(axis=-1).mean()),
                                a_success=float((outcomes(prefix, ix) == "ok").mean()),
                                b_completed_at_2_5s=float((ticks > 0).mean()),
                                grasp_loss_b=float((stat == "grasp").mean()),
                                time_ab_ms_success=float((ticks[success == 1] + prefix_ticks[success == 1]).mean() * 2)
                                if success.any() else None)
        base = "choices" if split == "test" else f"choices_{split}"
        np.savez_compressed(folder/f"{base}_{seed}.npz", **choices)
    scores = {k: np.stack(v) for k,v in outcomes_by_method.items()}
    summary = {"seeds":seeds, "split":split, "by_seed":by_seed,
               "oracle_plan":{k:float(v.mean()) for k,v in scores.items()},
               "oracle_plan_sd":{k:float(v.mean(axis=(1, 2, 3)).std(ddof=1)) if len(seeds) > 1 else None
                                 for k,v in scores.items()}}
    if with_p:
        programs = np.stack([np.load(folder/f"P_test_{seed}.npy") for seed in seeds])
        if programs.shape != scores["next"].shape:
            raise ValueError("Test program dimensions mismatch")
        summary["exact_plan"] = float(programs.mean())
        summary["exact_plan_and_success"] = {k:float((programs*v).mean()) for k,v in scores.items()}
    rng = np.random.default_rng(42)
    draw_seeds = rng.integers(len(seeds), size=(10000, len(seeds), 1))
    draw_scenes = rng.integers(len(raw), size=(10000, 1, len(raw)))
    comparisons = {}
    for method, values in scores.items():
        if method == "next":
            continue
        diff = (scores["next"] - values).mean(axis=(2, 3)) * 100
        replicates = diff[draw_seeds, draw_scenes].mean(axis=(1, 2))
        comparisons[method] = dict(delta_pp=float(diff.mean()), per_seed_pp=diff.mean(1).tolist(),
                                   bootstrap95_pp=np.quantile(replicates, [.025, .975]).tolist())
    summary["next_minus"] = comparisons
    summary.update(comparisons["base"])
    summary["smoke"] = len(seeds)==1
    write(folder/("report.json" if split == "test" else f"report_{split}.json"),summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("executor","rank","evaluate"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard", type=int, choices=(0,1), default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--with-p", action="store_true")
    p.add_argument("--split", choices=("val", "test"), default="test")
    args = p.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    if args.task == "executor":
        executor(args.out,args.device,args.smoke)
    elif args.task == "rank":
        for method in (("base", "next", "goal_independent"), ("matrix", "axes"))[args.shard]:
            for seed in seeds:
                fit_rank(args.out,method,seed,args.device,args.smoke)
    else:
        evaluate(args.out,seeds,args.with_p,args.split)
