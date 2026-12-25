"""Prepare, fit, seal and evaluate the compositional multi-robot experiment."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys

from compositional_data import (PARTITIONS, SPLITS, VLM_REVISION, examples, scene_seed,
                                study_scenes, verify_families, verify_split)
from compositional_planner import encode, fit_heads, read
from server_data import write
from server_train import SEEDS, fit_rank
from study_physics import CONFIGS, bank, cdpr_executor, preflight, render, verify_assets
from study_report import evaluate

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as f:
        checksum = hashlib.sha256()
        for data in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(data)
        return checksum.hexdigest()


def files(root, paths):
    return {str(path.relative_to(root)): digest(path) for path in sorted(paths) if path.is_file()}


def code_identity():
    sources = list((ROOT / "benchmarks").glob("*.py"))
    sources.extend(ROOT / name for name in ("EXPERIMENT_PROTOCOL.md", "scripts/run_compositional.sh",
                                            "scripts/requirements-a40.txt"))
    return files(ROOT, sources)


def seed_set(smoke):
    return SEEDS[:1] if smoke else SEEDS


def settings(args):
    return dict(robot=args.robot, partition=args.partition, smoke=args.smoke,
                seeds={s: scene_seed(args.robot, args.partition, s, args.smoke) for s in SPLITS},
                fit_seeds=list(seed_set(args.smoke)), held_pairs=[list(p) for p in PARTITIONS[args.partition]],
                encoder_revision=VLM_REVISION, physics=CONFIGS[args.robot])


def stage_config(args):
    if read(args.out / "study.json") != settings(args):
        raise RuntimeError("Stage settings differ from the frozen robot, split or smoke configuration")
    if read(args.out / "code.json") != code_identity():
        raise RuntimeError("Source code or protocol changed; use a fresh experiment directory")


def environment(args):
    import torch

    devices = args.encode_devices
    expected = ["cpu"] if args.device == "cpu" else ["cuda:0", "cuda:1"]
    if devices != expected:
        raise ValueError(f"Choose the study encoder devices {expected}")
    if args.device == "cpu":
        if not args.smoke:
            raise ValueError("Use two CUDA devices for the full planner study")
        torch.set_num_threads(args.torch_threads)
    elif (args.device != "cuda:0" or torch.cuda.device_count() < 2
          or any(torch.cuda.get_device_capability(i)[0] < 8 for i in range(2))):
        raise ValueError("Expose two BF16-capable CUDA devices to this job")


def make_split(args, split):
    layouts = study_scenes(args.robot, args.partition, split, args.smoke)
    if split != "train":
        starts = {tuple(r["start"]) for other in SPLITS[:SPLITS.index(split)]
                  for r in read(args.out / "splits" / other / "scenes.json")}
        if starts & {tuple(r["start"]) for r in layouts}:
            raise ValueError("Scene layout overlap between splits")
    rows = examples(layouts, args.partition, split, scene_seed(args.robot, args.partition, split, args.smoke))
    verify_split(rows, layouts, args.partition, split)
    folder = args.out / "splits" / split
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "scenes.json", layouts)
    write(folder / "instructions.json", rows)
    render(args.out, args.robot, args.menagerie, split, layouts)
    bank(args.out, args.robot, args.menagerie, args.partition, split, layouts, args.workers, args.smoke)


def prepare(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "study.json").exists():
        raise RuntimeError("Choose a fresh OUT for preparation")
    verify_families()
    write(out / "study.json", settings(args))
    write(out / "code.json", code_identity())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write(out / "runtime.json", dict(platform=platform.platform(), git=commit, python=sys.version))
    with (out / "environment.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    preflight(out, args.robot, args.menagerie, args.smoke)
    (out / "bank").mkdir()
    (out / "checkpoints").mkdir()
    if args.robot == "cdpr":
        cdpr_executor(out / "bank", args.smoke, args.workers, "cpu")
    for split in ("train", "val"):
        make_split(args, split)
    write(out / "prepared.json", dict(splits=["train", "val"]))


def local_snapshot(encoder):
    folder = Path(encoder["model"])
    return files(folder, folder.iterdir()) if folder.is_dir() else {}


def freeze_files(out):
    paths = [out / name for name in ("study.json", "code.json", "runtime.json", "physics.json", "encoder.json",
                                      "environment.txt", "prepared.json")]
    paths.extend((out / "checkpoints").glob("*"))
    paths.extend(p for p in (out / "bank").iterdir() if not p.name.startswith("test"))
    paths.extend((out / "cdpr_audit").glob("*"))
    for split in ("train", "val"):
        paths.extend((out / "splits" / split).rglob("*"))
    return files(out, paths)


def verify_freeze(out):
    frozen = read(out / "freeze.json")
    encoder = read(out / "encoder.json")
    if (frozen["files"] != freeze_files(out) or frozen["local_encoder_files"] != local_snapshot(encoder)
            or read(out / "code.json") != code_identity()):
        raise RuntimeError(f"Files changed after checkpoint freeze in {out}")
    return encoder


def fit(args):
    out = args.out
    stage_config(args)
    environment(args)
    if (out / "freeze.json").exists() or (out / "splits" / "test").exists():
        raise RuntimeError("This run has been sealed or its test has been opened")
    if not (out / "prepared.json").exists():
        raise RuntimeError("Preparation is incomplete")
    verify_assets(out, args.robot, args.menagerie)
    encoder = encode(out, ("train", "val"), args.encode_devices, args.batch)
    write(out / "encoder.json", encoder)
    seeds = seed_set(args.smoke)
    fit_heads(out / "checkpoints", [out], seeds, args.device, args.smoke)
    for method in ("base", "axes", "next"):
        for seed in seeds:
            fit_rank(out / "bank", method, seed, args.device, args.smoke)
    evaluate(out, "val", seeds, args.device, args.partition, score_physics=False)
    write(out / "freeze.json", dict(files=freeze_files(out), local_encoder_files=local_snapshot(encoder),
                                    model=encoder, fit_seeds=list(seeds)))
    print(f"Frozen checkpoints in {out / 'freeze.json'}", flush=True)


def test(args):
    out = args.out
    stage_config(args)
    environment(args)
    encoder = verify_freeze(out)
    if (out / "complete.json").exists():
        raise RuntimeError("This test already completed")
    verify_assets(out, args.robot, args.menagerie)
    make_split(args, "test")
    encode(out, ("test",), args.encode_devices, args.batch, expected=encoder)
    evaluate(out, "test", seed_set(args.smoke), args.device, args.partition)
    write(out / "complete.json", dict(test=files(out, (out / "splits" / "test").glob("*")),
                                      physical=files(out, (out / "bank").glob("test*"))))
    print(f"Finished {args.robot}/{args.partition}: {out / 'splits/test/report.json'}", flush=True)


def transfer_fit(args):
    environment(args)
    if args.robot != "ur5e" or args.partition != "primary" or len(args.sources) != 2:
        raise ValueError("Transfer holds out UR5e and fits on CDPR/Panda in the primary split")
    sources = [path.resolve() for path in args.sources]
    configs = [read(path / "study.json") for path in sources]
    if ({c["robot"] for c in configs} != {"cdpr", "panda"}
            or any(c["partition"] != "primary" or c["smoke"] != args.smoke for c in configs)):
        raise ValueError("Transfer requires matching CDPR and Panda source runs")
    encoders = [verify_freeze(path) for path in sources]
    if encoders[0] != encoders[1]:
        raise ValueError("Source robot encoders must match")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "transfer_freeze.json").exists():
        raise RuntimeError("The transfer heads are already frozen")
    if any((path / "splits/test").exists() for path in sources):
        raise RuntimeError("Fit the transfer heads before opening the source robot tests")
    fit_heads(args.out, sources, seed_set(args.smoke), args.device, args.smoke)
    write(args.out / "transfer_freeze.json", dict(settings=settings(args), encoder=encoders[0],
          source_freezes={str(path): digest(path / "freeze.json") for path in sources},
          checkpoints=files(args.out, args.out.glob("P_*")), code=code_identity()))


def transfer_test(args):
    environment(args)
    saved = read(args.out / "transfer_freeze.json")
    target = args.target
    if (saved["settings"] != settings(args) or read(target / "study.json") != settings(args)
            or saved["encoder"] != verify_freeze(target) or saved["code"] != code_identity()
            or saved["checkpoints"] != files(args.out, args.out.glob("P_*"))):
        raise RuntimeError("Target or source-head freeze does not match the transfer protocol")
    complete = read(target / "complete.json")
    if any(digest(target / p) != sha for p, sha in complete["test"].items()):
        raise RuntimeError("Target RGB test results or caches changed")
    if (args.out / "report.json").exists():
        raise RuntimeError("The transfer test already completed")
    evaluate(target, "test", seed_set(args.smoke), args.device, args.partition,
             checkpoints=args.out, score_physics=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "test", "transfer-fit", "transfer-test"))
    parser.add_argument("--robot", choices=CONFIGS, required=True)
    parser.add_argument("--partition", choices=PARTITIONS, default="primary")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--menagerie", type=Path, default=os.getenv("MENAGERIE_ROOT"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encode-devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sources", type=Path, nargs=2, default=[])
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.workers, args.torch_threads) < 1:
        parser.error("Batch, workers and Torch threads must be positive")
    if args.stage == "transfer-test" and args.target is None:
        parser.error("Provide the held robot run via --target")
    args.out = args.out.resolve()
    stages = {"prepare": prepare, "fit": fit, "test": test, "transfer-fit": transfer_fit, "transfer-test": transfer_test}
    stages[args.stage](args)


if __name__ == "__main__":
    main()
