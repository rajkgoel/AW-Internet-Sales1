"""Download the models PharmaLens uses into the local Hugging Face cache.

    python -m pharmalens.models            # all models
    python -m pharmalens.models --check    # only report what is cached
    python -m pharmalens.models vlm clip   # some of them

Models are files, not pip packages: requirements.txt installs the code that runs
them (transformers, torch, torchvision); this fetches the weights once. Afterwards
everything runs with HF_HUB_OFFLINE=1. A model set to a local folder (through
PHARMALENS_VLM or PHARMALENS_CLIP) is not downloaded.
"""
import os
import sys
from pathlib import Path

from . import config

MODELS = {
    # name: (repo id, files to fetch, what it is for)
    # sentence-transformers files only; the repo also holds ONNX / OpenVINO copies.
    "embed": (config.EMBED_MODEL, ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"],
              "text embeddings for search"),
    "vlm": (config.VLM_MODEL, None, "answers, figure descriptions"),
    # This repo also holds TensorFlow and Flax copies; fetch only the PyTorch weights.
    "clip": (config.CLIP_MODEL, ["*.json", "*.txt", "pytorch_model.bin", "model.safetensors"],
             "picture search"),
}


def _cached(repo: str) -> str | None:
    """Folder of a fully cached snapshot (weights included), or None."""
    from huggingface_hub import scan_cache_dir
    try:
        cache = scan_cache_dir()
    except Exception:                       # no cache folder yet
        return None
    for r in cache.repos:
        if r.repo_id == repo and r.repo_type == "model":
            for rev in r.revisions:
                names = {f.file_name for f in rev.files}
                if names & {"model.safetensors", "pytorch_model.bin"} or any(
                        n.startswith("model-") and n.endswith(".safetensors") for n in names):
                    return str(rev.snapshot_path)
    return None


def status(name: str) -> str:
    repo = MODELS[name][0]
    if Path(repo).is_dir():
        return f"local folder {repo}"
    return _cached(repo) or ""


def download(name: str) -> str:
    repo, patterns, _why = MODELS[name]
    if Path(repo).is_dir():
        return repo
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=patterns)


def main(argv: list[str]) -> None:
    check = "--check" in argv
    names = [a for a in argv if not a.startswith("--")] or list(MODELS)
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        sys.exit(f"unknown model(s) {unknown}; choose from {list(MODELS)}")
    if not check and os.environ.get("HF_HUB_OFFLINE") == "1":
        sys.exit("HF_HUB_OFFLINE=1 is set; unset it to download")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    for name in names:
        repo, _p, why = MODELS[name]
        found = status(name)
        if check or found:
            print(f"{name:<6} {repo:<34} {'cached: ' + found if found else 'NOT CACHED'}  ({why})")
            continue
        print(f"{name:<6} {repo:<34} downloading ...", flush=True)
        print(f"{'':<6} {'':<34} done: {download(name)}")


if __name__ == "__main__":
    main(sys.argv[1:])
