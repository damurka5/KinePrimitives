"""Assemble an allowlisted, private transfer bundle without secrets or run caches."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

PROJECT = Path(__file__).resolve().parents[1]
ASSETS = ("cdpr.xml", "meshes/base2.stl", "stable_objects/stable_block.xml")


def source_revision():
    bundled = PROJECT/"SOURCE.json"
    if not (PROJECT/".git").exists() or not shutil.which("git"):
        return bundled.read_bytes() if bundled.exists() else b'{"commit": null, "working_tree_dirty": null}\n'

    def git(*args):
        return subprocess.run(["git", "-C", str(PROJECT), *args], text=True, capture_output=True)

    head = git("rev-parse", "HEAD")
    head.check_returncode()
    status = git("status", "--porcelain")
    data = dict(commit=head.stdout.strip(), working_tree_dirty=bool(status.stdout) if status.returncode == 0 else None)
    return (json.dumps(data, indent=2) + "\n").encode()


def make_bundle(output, root):
    files = {str(p.relative_to(PROJECT)): p for pattern in (
        "*.md", "references.bib", "benchmarks/*.py", "benchmarks/requirements.txt",
        "scripts/*.sh", "scripts/*.py", "scripts/*.txt", "results/reference64/*", "results/design64/*",
        "results/audit24/*.json", "results/audit24/*.csv", "results/audit24/*.tex",
        "results/audit24/*.pdf", "results/audit24/*.png", "results/audit24/*.npz", "results/audit24/physics/*",
        "results/contact64/*")
        for p in PROJECT.glob(pattern) if p.is_file() and not p.is_symlink()}
    if root:
        base = Path(root).expanduser().resolve()
        if not (base/"robots").is_dir():
            base = base/"RL_VLA_Bootstrapping"
        rel = Path("robots/cdpr/cdpr_mujoco")
        for name in ASSETS:
            source = (base/rel/name).resolve(strict=True)
            source.relative_to(base)
            files[str(Path("reference")/rel/name)] = source
    output.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    with tarfile.open(output, mode="w:gz") as dest:
        def append(name, payload):
            info = tarfile.TarInfo("KinePrimitives/" + name)
            info.mode = 0o755 if name.endswith(".sh") else 0o644
            info.size = len(payload)
            dest.addfile(info,io.BytesIO(payload))
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            append(name, data)
            entries.append(hashlib.sha256(data).hexdigest() + "  " + name)
        revision = source_revision()
        append("SOURCE.json", revision)
        entries.append(hashlib.sha256(revision).hexdigest() + "  SOURCE.json")
        append("SHA256SUMS", ("\n".join(entries)+"\n").encode())
    print(output, len(entries), "files", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", help="Include only three required CDPR assets from RL_VLA_Bootstrapping")
    parser.add_argument("--output",type=Path,default=PROJECT/"dist/KinePrimitives-A40.tar.gz")
    args = parser.parse_args()
    make_bundle(args.output, args.reference)
