import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model.networks import DapiGenerator
from utils.image_io import (
    list_images,
    read_binary_mask,
    read_gray,
    read_native_gray,
    save_original_dtype_tiff,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run simple unpaired DAPI diagnostics.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--polluted-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nucleus-mask-dir", default=None)
    parser.add_argument("--max-images", type=int, default=512)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--save-images", action="store_true")
    return parser.parse_args()


def _load_generator(checkpoint, device):
    arguments = checkpoint["args"]
    generator = DapiGenerator(
        base_ch=arguments["base_ch"],
        max_background=arguments["max_background"],
    ).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    return generator


def _summary(rows):
    keys = [key for key in rows[0] if key not in {"path"}]
    return {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "std": float(np.std([row[key] for row in rows])),
        }
        for key in keys
    }


def main():
    args = parse_args()
    checkpoint = torch.load(
        args.checkpoint, map_location=args.device, weights_only=False
    )
    scaling = checkpoint["scaling"]
    generator = _load_generator(checkpoint, args.device)
    root = Path(args.polluted_dir)
    mask_root = Path(args.nucleus_mask_dir) if args.nucleus_mask_dir else None
    output_dir = Path(args.output_dir)
    paths = list_images(root, max_images=args.max_images, seed=7)
    rows = []
    with torch.no_grad():
        for path in paths:
            relative = path.relative_to(root)
            native = read_native_gray(path)
            polluted = read_gray(path, scaling).unsqueeze(0).to(args.device)
            clean, background, _ = generator(polluted, return_features=True)
            input_array = polluted[0, 0].cpu().numpy()
            clean_array = clean[0, 0].float().cpu().numpy()
            background_array = background[0, 0].float().cpu().numpy()
            row = {
                "path": str(path),
                "input_mean": float(input_array.mean()),
                "clean_mean": float(clean_array.mean()),
                "background_mean": float(background_array.mean()),
                "removed_fraction": float(
                    background_array.sum() / max(float(input_array.sum()), 1e-6)
                ),
                "decomposition_error": float(
                    np.mean(np.abs(clean_array + background_array - input_array))
                ),
                "monotonic_violation_fraction": float(
                    np.mean(clean_array > input_array + 1e-7)
                ),
            }
            if mask_root is not None:
                mask_path = mask_root / relative
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Missing nucleus mask: {mask_path}")
                nucleus = read_binary_mask(mask_path).squeeze(0).numpy() > 0.5
                tissue_background = ~nucleus
                row.update(
                    {
                        "nucleus_input_mean": float(input_array[nucleus].mean()),
                        "nucleus_output_mean": float(clean_array[nucleus].mean()),
                        "nucleus_intensity_change": float(
                            clean_array[nucleus].mean() - input_array[nucleus].mean()
                        ),
                        "background_input_mean": float(
                            input_array[tissue_background].mean()
                        ),
                        "background_output_mean": float(
                            clean_array[tissue_background].mean()
                        ),
                        "background_intensity_reduction": float(
                            input_array[tissue_background].mean()
                            - clean_array[tissue_background].mean()
                        ),
                    }
                )
            rows.append(row)
            if args.save_images:
                save_original_dtype_tiff(
                    clean,
                    output_dir / "clean" / relative,
                    scaling,
                    native.dtype,
                )
                save_original_dtype_tiff(
                    background,
                    output_dir / "background" / relative,
                    scaling,
                    native.dtype,
                    background=True,
                )
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "num_images": len(rows),
        "summary": _summary(rows),
        "per_image": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({"num_images": len(rows), "output": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
