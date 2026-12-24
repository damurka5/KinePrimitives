"""Model source and authentication shared by the planner and its preflight."""

import os
from pathlib import Path

DEFAULT_VLM = "HuggingFaceTB/SmolVLM-500M-Instruct"


def model_source():
    name = os.path.expanduser(os.getenv("VLM_PATH", DEFAULT_VLM))
    revision = os.getenv("VLM_REVISION", "main")
    # transformers otherwise picks up ambient HF_TOKEN or the login cache.
    return name, revision, os.getenv("VLM_HF_AUTH") == "1"


def check_config(source=None):
    name, revision, token = model_source() if source is None else source
    local = Path(name)
    if local.is_dir():
        config = local / "config.json"
        if not config.is_file():
            raise RuntimeError(f"VLM_PATH directory is missing config.json: {local}")
        return config

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    try:
        return Path(hf_hub_download(name, "config.json", revision=revision, token=token))
    except HfHubHTTPError as exc:
        code = getattr(exc.response, "status_code", None)
        mode = "with explicit HF authentication" if token else "without HF authentication"
        raise RuntimeError(f"Cannot read {name}@{revision} ({mode}, HTTP {code}). "
                           "Check network access or set VLM_PATH to a local model snapshot.") from exc


def pin_revision(source):
    name, revision, token = source
    config = check_config(source)
    if not Path(name).is_dir() and config.parent.parent.name == "snapshots":
        revision = config.parent.name
    return name, revision, token


if __name__ == "__main__":
    print("VLM config:", check_config(), flush=True)
