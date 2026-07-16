import argparse
from pathlib import Path

import torch

from model.networks import DapiGenerator
from utils.image_io import (
    list_images,
    read_gray,
    read_native_gray,
    save_float32_tiff,
    save_original_dtype_tiff,
    save_preview_png,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run DAPI decontamination inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--max-images", type=int, default=512)
    parser.add_argument("--save-background", action="store_true")
    parser.add_argument("--save-preview", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = torch.load(
        args.checkpoint, map_location=args.device, weights_only=False
    )
    saved_args = checkpoint["args"]
    scaling = checkpoint["scaling"]
    generator = DapiGenerator(
        base_ch=saved_args["base_ch"],
        max_background=saved_args["max_background"],
    ).to(args.device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    paths = list_images(input_root, max_images=args.max_images, seed=7)
    with torch.no_grad():
        for path in paths:
            relative = path.relative_to(input_root)
            native = read_native_gray(path)
            polluted = read_gray(path, scaling).unsqueeze(0).to(args.device)
            clean, background, _ = generator(polluted, return_features=True)

            # Original-scale TIFF is the default output and preserves uint8/uint16.
            save_original_dtype_tiff(
                clean,
                output_root / "clean" / relative,
                scaling,
                native.dtype,
            )
            normalized_name = relative.with_name(
                relative.stem + ".normalized.tiff"
            )
            save_float32_tiff(
                clean, output_root / "clean" / normalized_name
            )
            if args.save_background:
                save_original_dtype_tiff(
                    background,
                    output_root / "background" / relative,
                    scaling,
                    native.dtype,
                    background=True,
                )
                save_float32_tiff(
                    background,
                    output_root / "background" / normalized_name,
                )
            if args.save_preview:
                preview = torch.cat([polluted, clean, background], dim=3)
                save_preview_png(
                    preview, output_root / "preview" / relative
                )
    print(f"Processed {len(paths)} images into {output_root.resolve()}")


if __name__ == "__main__":
    main()
