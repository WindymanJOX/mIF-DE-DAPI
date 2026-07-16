import random
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".tif", ".tiff"}


def list_images(folder, max_images=None, seed=7):
    folder = Path(folder)
    paths = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No PNG/TIF/TIFF images found in {folder}")
    if max_images and len(paths) > int(max_images):
        paths = random.Random(int(seed)).sample(paths, int(max_images))
        paths.sort()
    return paths


def read_native_gray(path):
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        array = np.asarray(tifffile.imread(path))
    else:
        with Image.open(path) as image:
            array = np.asarray(image)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    elif array.ndim == 3 and np.all(array == array[..., :1]):
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Expected one grayscale plane, got {array.shape}: {path}")
    if array.dtype not in (np.uint8, np.uint16):
        if (
            np.issubdtype(array.dtype, np.integer)
            and array.min() >= 0
            and array.max() <= 65535
        ):
            array = array.astype(np.uint16 if array.max() > 255 else np.uint8)
        else:
            raise TypeError(f"Only uint8/uint16 DAPI is supported, got {array.dtype}: {path}")
    return np.ascontiguousarray(array)


def normalize_with_scaling(array, scaling):
    low = float(scaling["low"])
    high = float(scaling["high"])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError(f"Invalid robust scaling: low={low}, high={high}")
    normalized = (array.astype(np.float32) - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0)


def read_gray(path, scaling):
    array = read_native_gray(path)
    return torch.from_numpy(normalize_with_scaling(array, scaling))[None]


def read_binary_mask(path):
    array = read_native_gray(path)
    maximum = float(np.iinfo(array.dtype).max)
    return torch.from_numpy((array.astype(np.float32) / maximum).clip(0, 1))[None]


def compute_robust_scaling(
    paths,
    seed=7,
    max_images=512,
    pixels_per_image=65536,
    low_percentile=1.0,
    high_percentile=99.9,
):
    paths = list(map(Path, paths))
    if not paths:
        raise ValueError("Cannot compute scaling from zero images")
    rng = np.random.default_rng(int(seed))
    if max_images and len(paths) > int(max_images):
        indices = rng.choice(len(paths), size=int(max_images), replace=False)
        paths = [paths[index] for index in sorted(indices.tolist())]

    sampled = []
    dtypes = set()
    for path in paths:
        array = read_native_gray(path)
        dtypes.add(str(array.dtype))
        flat = array.reshape(-1)
        if pixels_per_image and flat.size > int(pixels_per_image):
            indices = rng.choice(
                flat.size, size=int(pixels_per_image), replace=False
            )
            flat = flat[indices]
        sampled.append(flat.astype(np.float64))
    if len(dtypes) != 1:
        raise ValueError(
            "Mixed uint8/uint16 training data require explicit calibration; "
            f"found {sorted(dtypes)}. Do not mix raw ranges for percentiles."
        )
    values = np.concatenate(sampled)
    low = float(np.percentile(values, low_percentile))
    high = float(np.percentile(values, high_percentile))
    if high <= low:
        high = low + 1.0
    return {
        "low": low,
        "high": high,
        "method": "dataset_robust_percentile",
        "low_percentile": float(low_percentile),
        "high_percentile": float(high_percentile),
        "dtype": next(iter(dtypes)),
        "sampled_images": len(paths),
        "seed": int(seed),
    }


def inverse_clean_scaling(clean, scaling):
    return np.asarray(clean, dtype=np.float64) * (
        float(scaling["high"]) - float(scaling["low"])
    ) + float(scaling["low"])


def inverse_background_scaling(background, scaling):
    return np.asarray(background, dtype=np.float64) * (
        float(scaling["high"]) - float(scaling["low"])
    )


def _tensor_array(tensor):
    if torch.is_tensor(tensor):
        return tensor.squeeze().detach().float().cpu().numpy()
    return np.asarray(tensor, dtype=np.float32).squeeze()


def save_float32_tiff(tensor, path):
    path = Path(path).with_suffix(".tiff")
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, _tensor_array(tensor).astype(np.float32))
    return path


def save_original_dtype_tiff(tensor, path, scaling, dtype, background=False):
    path = Path(path).with_suffix(".tiff")
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise TypeError(f"Original output dtype must be uint8/uint16, got {dtype}")
    normalized = _tensor_array(tensor)
    raw = (
        inverse_background_scaling(normalized, scaling)
        if background
        else inverse_clean_scaling(normalized, scaling)
    )
    limits = np.iinfo(dtype)
    raw = np.rint(raw).clip(limits.min, limits.max).astype(dtype)
    tifffile.imwrite(path, raw)
    return path


def save_preview_png(tensor, path):
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    preview = (_tensor_array(tensor) * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(preview).save(path)
    return path
