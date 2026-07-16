import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from utils.image_io import (
    compute_robust_scaling,
    list_images,
    read_binary_mask,
    read_gray,
)


def _reflect_pad(image, size):
    if min(image.shape[-2:]) <= 1 and min(image.shape[-2:]) < size:
        raise ValueError("Reflect padding requires height and width greater than one")
    while image.shape[-2] < size or image.shape[-1] < size:
        height, width = image.shape[-2:]
        add_h = min(max(size - height, 0), height - 1)
        add_w = min(max(size - width, 0), width - 1)
        top, left = add_h // 2, add_w // 2
        image = F.pad(
            image[None],
            (left, add_w - left, top, add_h - top),
            mode="reflect",
        )[0]
    return image


def _shared_random_crop(image, size, mask=None):
    if mask is not None and mask.shape != image.shape:
        raise ValueError("Foreground mask must match polluted image shape")
    channels = image.shape[0]
    combined = image if mask is None else torch.cat([image, mask], dim=0)
    combined = _reflect_pad(combined, size)
    height, width = combined.shape[-2:]
    top = 0 if height == size else random.randint(0, height - size)
    left = 0 if width == size else random.randint(0, width - size)
    combined = combined[:, top : top + size, left : left + size]
    return combined[:channels], None if mask is None else combined[channels:]


class UnpairedDapiDataset(Dataset):
    def __init__(
        self,
        polluted_dir,
        clean_dir,
        crop_size=192,
        max_images=None,
        seed=7,
        nucleus_mask_dir=None,
        scaling=None,
    ):
        self.polluted_root = Path(polluted_dir)
        self.clean_root = Path(clean_dir)
        self.polluted_paths = list_images(
            self.polluted_root, max_images=max_images, seed=seed
        )
        self.clean_paths = list_images(
            self.clean_root, max_images=max_images, seed=seed + 1
        )
        self.crop_size = int(crop_size)
        self.length = max(len(self.polluted_paths), len(self.clean_paths))
        self.nucleus_mask_dir = (
            Path(nucleus_mask_dir) if nucleus_mask_dir else None
        )
        if self.nucleus_mask_dir is not None:
            missing = [
                path.relative_to(self.polluted_root)
                for path in self.polluted_paths
                if not (
                    self.nucleus_mask_dir
                    / path.relative_to(self.polluted_root)
                ).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing nucleus mask for {missing[0]}"
                )
        self.scaling = scaling or compute_robust_scaling(
            self.polluted_paths + self.clean_paths,
            seed=seed,
        )

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        polluted_path = self.polluted_paths[index % len(self.polluted_paths)]
        clean_path = random.choice(self.clean_paths)
        polluted = read_gray(polluted_path, self.scaling)
        foreground_mask = None
        if self.nucleus_mask_dir is not None:
            foreground_mask = read_binary_mask(
                self.nucleus_mask_dir
                / polluted_path.relative_to(self.polluted_root)
            )
        polluted, foreground_mask = _shared_random_crop(
            polluted, self.crop_size, foreground_mask
        )
        clean, _ = _shared_random_crop(
            read_gray(clean_path, self.scaling), self.crop_size
        )
        return {
            "polluted": polluted,
            "clean": clean,
            "foreground_mask": foreground_mask,
            "polluted_path": str(polluted_path),
            "clean_path": str(clean_path),
        }
