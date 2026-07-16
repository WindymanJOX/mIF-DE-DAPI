from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .image_io import read_gray


def make_training_preview(
    paths, generator, device, save_path, count, scaling
):
    was_training = generator.training
    generator.eval()
    rows = []
    with torch.no_grad():
        for path in paths[:count]:
            polluted = read_gray(path, scaling).unsqueeze(0).to(device)
            clean, background, _ = generator(polluted, return_features=True)
            rows.append(
                torch.cat([polluted, clean, background], dim=3)
                .squeeze()
                .cpu()
                .numpy()
            )
    generator.train(was_training)
    if not rows:
        return
    maximum_width = max(row.shape[1] for row in rows)
    rows = [
        np.pad(row, ((0, 0), (0, maximum_width - row.shape[1])))
        for row in rows
    ]
    preview = (np.concatenate(rows, axis=0) * 255).clip(0, 255).astype(np.uint8)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview).save(save_path)
