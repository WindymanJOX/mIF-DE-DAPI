import argparse

import torch

from trainer import DapiTrainer
from utils.reproducibility import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the fixed ODCR/CUT DAPI decontamination model."
    )
    parser.add_argument("--polluted-dir", required=True)
    parser.add_argument("--clean-dir", required=True)
    parser.add_argument("--nucleus-mask-dir", default=None)
    parser.add_argument("--output-dir", default="output/train")
    parser.add_argument("--ckpt-dir", default="checkpoints/main")
    parser.add_argument("--max-images", type=int, default=5000)
    parser.add_argument("--crop-size", type=int, default=192)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--orth-lr", type=float, default=1e-3)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--nce-dim", type=int, default=256)
    parser.add_argument("--nce-layers", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--nce-num-patches", type=int, default=256)
    parser.add_argument("--nce-temperature", type=float, default=0.07)
    parser.add_argument("--max-background", type=float, default=0.8)

    parser.add_argument("--lambda-gan", type=float, default=1.0)
    parser.add_argument("--lambda-wpnce", type=float, default=1.0)
    parser.add_argument("--lambda-id-nce", type=float, default=1.0)
    parser.add_argument("--lambda-id-l1", type=float, default=5.0)
    parser.add_argument("--lambda-dwfc", type=float, default=1.0)
    parser.add_argument("--lambda-fg-grad", type=float, default=2.0)
    parser.add_argument("--lambda-bg-tv", type=float, default=0.1)
    parser.add_argument("--lambda-bg-sparse", type=float, default=0.02)

    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--preview-count", type=int, default=12)
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.epochs, args.batch_size, args.crop_size, args.save_every) < 1:
        raise ValueError("epochs, batch-size, crop-size, and save-every must be positive")
    if args.num_workers < 0:
        raise ValueError("num-workers must be nonnegative")
    if not 0 < args.max_background <= 1:
        raise ValueError("max-background must be in (0,1]")
    seed_everything(args.seed)
    DapiTrainer(args).fit()


if __name__ == "__main__":
    main()
