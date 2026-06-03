import json
import uuid
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

import folder_paths


def comfy_image_to_pil_list(image):
    if image is None:
        return []
    images = []
    for idx in range(int(image.shape[0])):
        array = image[idx].detach().cpu().numpy()
        array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        images.append(Image.fromarray(array).convert("RGB"))
    return images


def pil_list_to_comfy_image(images):
    if not images:
        return empty_image()
    tensors = []
    for img in images:
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
        tensors.append(torch.from_numpy(arr))
    return torch.stack(tensors, dim=0)


def empty_image(width=64, height=64):
    return torch.zeros((1, height, width, 3), dtype=torch.float32)


def output_dir() -> Path:
    path = Path(folder_paths.output_directory) / "BerniniR"
    path.mkdir(parents=True, exist_ok=True)
    return path


def temp_dir() -> Path:
    path = Path(folder_paths.temp_directory) / "BerniniR"
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_output_path(task_type, output_format):
    ext = ".png" if output_format == "image" or task_type in ("t2i", "i2i") else ".mp4"
    return output_dir() / f"bernini_{task_type}_{uuid.uuid4().hex[:12]}{ext}"


def load_output_preview(path):
    path = Path(path)
    if not path.exists():
        return empty_image()
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        return pil_list_to_comfy_image([Image.open(path).convert("RGB")])
    try:
        frame = iio.imread(path, index=0)
        return pil_list_to_comfy_image([Image.fromarray(frame).convert("RGB")])
    except Exception:
        return empty_image()


def compact_json(data):
    return json.dumps(data, ensure_ascii=False, indent=2)
