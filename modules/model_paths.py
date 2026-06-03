from pathlib import Path

import folder_paths


MODEL_REPO_ID = "ByteDance/Bernini-R-Diffusers"
MODEL_NAME = "Bernini-R-Diffusers"


def get_models_root() -> Path:
    root = Path(folder_paths.models_dir) / "BerniniR"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_default_model_path() -> Path:
    return get_models_root() / MODEL_NAME


def register_model_folder():
    root = str(get_models_root())
    supported = {".safetensors", ".json", ".txt", ".model"}
    if "BerniniR" not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths["BerniniR"] = ([root], supported)
        return

    paths, extensions = folder_paths.folder_names_and_paths["BerniniR"]
    if root not in paths:
        paths.append(root)
    extensions.update(supported)
