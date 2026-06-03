import gc
import importlib.metadata
import logging
import os
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from .model_paths import MODEL_REPO_ID, get_default_model_path, register_model_folder


logger = logging.getLogger("FL_BerniniR")
_PIPELINE_CACHE = {}


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def vendor_root() -> Path:
    return package_root() / "vendor" / "Bernini"


def ensure_vendor_on_path():
    root = str(vendor_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def environment_report():
    packages = {}
    for pkg in [
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "safetensors",
        "decord",
        "imageio",
        "imageio-ffmpeg",
        "ftfy",
    ]:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except Exception:
            packages[pkg] = None

    ensure_vendor_on_path()
    imports = {}
    for module in ["bernini.pipeline", "bernini.cli", "bernini.data_utils"]:
        try:
            __import__(module)
            imports[module] = True
        except Exception as e:
            imports[module] = str(e)

    return {
        "python": sys.version,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": packages,
        "vendor_root": str(vendor_root()),
        "vendor_exists": vendor_root().exists(),
        "imports": imports,
    }


def validate_model_path(model_path: str):
    path = Path(model_path)
    required = [
        "config.json",
        "scheduler/scheduler_config.json",
        "text_encoder",
        "tokenizer",
        "transformer",
        "transformer_2",
        "vae",
    ]
    missing = [item for item in required if not (path / item).exists()]
    return {"path": str(path), "exists": path.exists(), "missing": missing, "valid": path.exists() and not missing}


def resolve_model_path(model_path_override="", download_if_missing=False):
    register_model_folder()
    model_path = Path(model_path_override).expanduser() if model_path_override.strip() else get_default_model_path()
    status = validate_model_path(str(model_path))
    if not status["valid"] and download_if_missing:
        logger.info("Downloading Bernini-R model to %s", model_path)
        snapshot_download(repo_id=MODEL_REPO_ID, local_dir=str(model_path), local_dir_use_symlinks=False)
        status = validate_model_path(str(model_path))
    if not status["valid"]:
        raise FileNotFoundError(
            f"Bernini-R model is incomplete at {model_path}. Missing: {status['missing']}. "
            f"Enable download_if_missing or download {MODEL_REPO_ID} into this folder."
        )
    return model_path


def unload_pipelines():
    _PIPELINE_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_pipeline(
    model_path_override="",
    dtype="bfloat16",
    device="cuda",
    download_if_missing=False,
    force_reload=False,
    use_unipc=True,
    use_src_tgt_id=True,
):
    ensure_vendor_on_path()
    model_path = resolve_model_path(model_path_override, download_if_missing)
    cache_key = (str(model_path), dtype, device, use_unipc, use_src_tgt_id)
    if force_reload:
        _PIPELINE_CACHE.pop(cache_key, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if cache_key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[cache_key]

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but torch.cuda.is_available() is false.")
        torch_device = torch.device("cuda:0")
        torch.cuda.set_device(torch_device)
    else:
        torch_device = torch.device("cpu")

    from bernini.pipeline import BerniniRendererPipeline

    pipeline = BerniniRendererPipeline.from_pretrained(
        str(model_path),
        device=torch_device,
        load_ckpt_weights=False,
        use_unipc=use_unipc,
        use_src_id_rotary_emb=use_src_tgt_id,
    )
    bundle = {
        "pipeline": pipeline,
        "model_path": str(model_path),
        "dtype": dtype,
        "device": str(torch_device),
        "repo_id": MODEL_REPO_ID,
    }
    _PIPELINE_CACHE[cache_key] = bundle
    return bundle
