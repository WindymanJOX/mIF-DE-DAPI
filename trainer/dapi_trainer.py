import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

from dataset import UnpairedDapiDataset
from model.losses import (
    PatchNCELoss,
    WeightedPatchNCELoss,
    dapi_foreground_confidence,
    foreground_gradient_loss,
    gan_loss,
    gather_patch_tokens,
    select_patch_ids,
    tv_loss,
)
from model.networks import (
    DapiGenerator,
    DepthwiseFeatureClassifier,
    OrthogonalMLP,
    PatchDiscriminator,
    PatchProjectionMLP,
)
from model.riemannian import RiemannianSGD, orthogonality_error
from utils.visualization import make_training_preview


POLLUTED_CLASS = 0
CLEAN_CLASS = 1
RESUME_KEYS = ("base_ch", "nce_dim", "nce_layers", "max_background")


def _collate(batch):
    masks = [sample["foreground_mask"] for sample in batch]
    values = [
        {key: value for key, value in sample.items() if key != "foreground_mask"}
        for sample in batch
    ]
    collated = default_collate(values)
    collated["foreground_mask"] = (
        None if all(mask is None for mask in masks) else default_collate(masks)
    )
    return collated


def _set_requires_grad(module, enabled):
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def _finite(name, value):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} produced NaN or Inf")


def _domain_loss(polluted_logits, clean_logits):
    polluted_labels = torch.full(
        (polluted_logits.shape[0],),
        POLLUTED_CLASS,
        dtype=torch.long,
        device=polluted_logits.device,
    )
    clean_labels = torch.full(
        (clean_logits.shape[0],),
        CLEAN_CLASS,
        dtype=torch.long,
        device=clean_logits.device,
    )
    loss = 0.5 * (
        F.cross_entropy(polluted_logits, polluted_labels)
        + F.cross_entropy(clean_logits, clean_labels)
    )
    correct = (polluted_logits.argmax(1) == polluted_labels).sum()
    correct += (clean_logits.argmax(1) == clean_labels).sum()
    accuracy = correct.float() / (
        polluted_logits.shape[0] + clean_logits.shape[0]
    )
    return loss, accuracy


class DapiTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.output_dir = Path(args.output_dir)
        self.ckpt_dir = Path(args.ckpt_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        resume = None
        if args.resume:
            resume = torch.load(
                args.resume, map_location=self.device, weights_only=False
            )
            saved_args = resume.get("args", {})
            mismatches = [
                key
                for key in RESUME_KEYS
                if saved_args.get(key) != getattr(args, key)
            ]
            if mismatches:
                details = ", ".join(
                    f"{key}: checkpoint={saved_args.get(key)!r}, current={getattr(args, key)!r}"
                    for key in mismatches
                )
                raise ValueError(f"Resume structure mismatch: {details}")
            if "scaling" not in resume:
                raise ValueError("Resume checkpoint has no dataset scaling")

        self.dataset = UnpairedDapiDataset(
            polluted_dir=args.polluted_dir,
            clean_dir=args.clean_dir,
            crop_size=args.crop_size,
            max_images=args.max_images,
            seed=args.seed,
            nucleus_mask_dir=args.nucleus_mask_dir,
            scaling=resume["scaling"] if resume else None,
        )
        if len(self.dataset) < args.batch_size:
            raise ValueError(
                f"Dataset size {len(self.dataset)} is smaller than batch size {args.batch_size}"
            )
        self.loader = DataLoader(
            self.dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=True,
            collate_fn=_collate,
        )
        self.scaling = self.dataset.scaling

        self.generator = DapiGenerator(
            base_ch=args.base_ch,
            max_background=args.max_background,
        ).to(self.device)
        self.discriminator = PatchDiscriminator(args.base_ch).to(self.device)
        channels = self.generator.feature_channels
        invalid = set(args.nce_layers) - set(range(len(channels)))
        if invalid:
            raise ValueError(f"Invalid NCE layers: {sorted(invalid)}")
        self.nce_layers = tuple(args.nce_layers)
        self.nce_heads = nn.ModuleList(
            [PatchProjectionMLP(channels[layer], args.nce_dim) for layer in self.nce_layers]
        ).to(self.device)
        self.orthogonal_mlps = nn.ModuleList(
            [OrthogonalMLP(channels[layer]) for layer in self.nce_layers]
        ).to(self.device)
        self.dwfcs = nn.ModuleList(
            [DepthwiseFeatureClassifier(channels[layer]) for layer in self.nce_layers]
        ).to(self.device)
        self.patchnce = PatchNCELoss(args.nce_temperature)
        self.wpnce = WeightedPatchNCELoss(args.nce_temperature)

        self.optimizer_g = torch.optim.Adam(
            list(self.generator.parameters()) + list(self.nce_heads.parameters()),
            lr=args.lr,
            betas=(0.5, 0.999),
        )
        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999)
        )
        self.optimizer_dwfc = torch.optim.Adam(
            self.dwfcs.parameters(), lr=args.lr, betas=(0.5, 0.999)
        )
        orthogonal_parameters = [
            parameter
            for mlp in self.orthogonal_mlps
            for parameter in mlp.orthogonal_parameters()
        ]
        self.optimizer_orth = RiemannianSGD(
            orthogonal_parameters, lr=args.orth_lr
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=bool(args.amp and self.device.type == "cuda")
        )
        self.start_epoch = 1
        self.history = []
        if resume:
            self._restore(resume)

    def _autocast(self):
        return torch.amp.autocast(
            device_type=self.device.type,
            enabled=self.scaler.is_enabled(),
        )

    def _train_discriminator(self, polluted, clean):
        _set_requires_grad(self.discriminator, True)
        self.optimizer_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            generated = self.generator(polluted)
        with self._autocast():
            loss = 0.5 * (
                gan_loss(self.discriminator(clean), True)
                + gan_loss(self.discriminator(generated), False)
            )
        _finite("discriminator loss", loss)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer_d)
        self.scaler.update()
        return loss.detach()

    def _train_dwfc(self, polluted, clean):
        self.optimizer_dwfc.zero_grad(set_to_none=True)
        self.optimizer_orth.zero_grad(set_to_none=True)
        with torch.no_grad():
            polluted_features = self.generator.encode(polluted)
            clean_features = self.generator.encode(clean)
            projected_polluted = [
                mlp(polluted_features[layer]).detach()
                for layer, mlp in zip(self.nce_layers, self.orthogonal_mlps)
            ]
            projected_clean = [
                mlp(clean_features[layer]).detach()
                for layer, mlp in zip(self.nce_layers, self.orthogonal_mlps)
            ]
        with self._autocast():
            losses, accuracies = [], []
            for dwfc, polluted_map, clean_map in zip(
                self.dwfcs, projected_polluted, projected_clean
            ):
                loss, accuracy = _domain_loss(
                    dwfc(polluted_map), dwfc(clean_map)
                )
                losses.append(loss)
                accuracies.append(accuracy)
            loss = torch.stack(losses).mean()
            weighted = self.args.lambda_dwfc * loss
        _finite("DWFC loss", weighted)
        self.scaler.scale(weighted).backward()
        self.scaler.step(self.optimizer_dwfc)
        self.scaler.update()
        return loss.detach(), torch.stack(accuracies).mean().detach()

    def _identity_nce(self, clean, clean_features, identity_features):
        losses = []
        for layer, head in zip(self.nce_layers, self.nce_heads):
            patch_ids = select_patch_ids(
                clean,
                clean_features[layer].shape[-2:],
                self.args.nce_num_patches,
            )
            key = head(gather_patch_tokens(clean_features[layer], patch_ids))
            query = head(gather_patch_tokens(identity_features[layer], patch_ids))
            losses.append(self.patchnce(query, key))
        return torch.stack(losses).mean()

    def _weighted_patchnce(
        self, polluted, clean, polluted_features, generated_features, clean_features
    ):
        losses = []
        for layer, mlp, dwfc in zip(
            self.nce_layers, self.orthogonal_mlps, self.dwfcs
        ):
            matched_map = mlp(polluted_features[layer])
            query_map = mlp(generated_features[layer])
            clean_map = mlp(clean_features[layer])
            source_ids = select_patch_ids(
                polluted, matched_map.shape[-2:], self.args.nce_num_patches
            )
            clean_ids = select_patch_ids(
                clean, clean_map.shape[-2:], self.args.nce_num_patches
            )
            query = gather_patch_tokens(query_map, source_ids)
            matched = gather_patch_tokens(matched_map, source_ids)
            clean_candidates = gather_patch_tokens(clean_map, clean_ids)
            with torch.no_grad():
                _, polluted_heat, _ = dwfc.forward_with_heat(
                    matched_map.detach(), detach_heat=True
                )
                _, _, clean_heat = dwfc.forward_with_heat(
                    clean_map.detach(), detach_heat=True
                )
            losses.append(
                self.wpnce(
                    query,
                    matched,
                    clean_candidates,
                    polluted_heat,
                    clean_heat,
                )
            )
        return torch.stack(losses).mean()

    def _train_generator(self, polluted, clean, foreground_mask):
        _set_requires_grad(self.discriminator, False)
        _set_requires_grad(self.dwfcs, False)
        self.optimizer_g.zero_grad(set_to_none=True)
        self.optimizer_orth.zero_grad(set_to_none=True)
        with self._autocast():
            generated, background, polluted_features = self.generator(
                polluted, return_features=True
            )
            generated_features = self.generator.encode(generated)
            identity, _, clean_features = self.generator(
                clean, return_features=True
            )
            identity_features = self.generator.encode(identity)
            losses = {
                "adv": gan_loss(self.discriminator(generated), True),
                "wpnce": self._weighted_patchnce(
                    polluted,
                    clean,
                    polluted_features,
                    generated_features,
                    clean_features,
                ),
                "id_nce": self._identity_nce(
                    clean, clean_features, identity_features
                ),
                "id_l1": F.l1_loss(identity, clean),
                "fg_grad": foreground_gradient_loss(
                    generated,
                    polluted,
                    dapi_foreground_confidence(polluted)
                    if foreground_mask is None
                    else foreground_mask.detach().to(self.device),
                ),
                "bg_tv": tv_loss(background),
                "bg_sparse": background.mean(),
            }
            loss_g = (
                self.args.lambda_gan * losses["adv"]
                + self.args.lambda_wpnce * losses["wpnce"]
                + self.args.lambda_id_nce * losses["id_nce"]
                + self.args.lambda_id_l1 * losses["id_l1"]
                + self.args.lambda_fg_grad * losses["fg_grad"]
                + self.args.lambda_bg_tv * losses["bg_tv"]
                + self.args.lambda_bg_sparse * losses["bg_sparse"]
            )
        _finite("generator loss", loss_g)
        self.scaler.scale(loss_g).backward()
        self.scaler.step(self.optimizer_g)
        self.scaler.step(self.optimizer_orth)
        self.scaler.update()
        _set_requires_grad(self.dwfcs, True)

        losses["loss_g"] = loss_g.detach()
        losses["removed_fraction"] = (
            background.detach().sum() / polluted.detach().sum().clamp_min(1e-6)
        )
        losses["decomposition_error"] = (
            generated.detach() + background.detach() - polluted.detach()
        ).abs().mean()
        losses["monotonic_violation_fraction"] = (
            generated.detach() > polluted.detach() + 1e-7
        ).float().mean()
        losses["orth_error"] = torch.stack(
            [
                orthogonality_error(parameter)
                for mlp in self.orthogonal_mlps
                for parameter in mlp.orthogonal_parameters()
            ]
        ).mean()
        return losses

    def train_iteration(self, batch):
        polluted = batch["polluted"].to(self.device)
        clean = batch["clean"].to(self.device)
        foreground_mask = batch["foreground_mask"]
        if foreground_mask is not None:
            foreground_mask = foreground_mask.to(self.device)
        loss_d = self._train_discriminator(polluted, clean)
        dwfc_ce, dwfc_accuracy = self._train_dwfc(polluted, clean)
        losses = self._train_generator(polluted, clean, foreground_mask)
        return {
            "loss_d": loss_d,
            "dwfc_ce": dwfc_ce,
            "dwfc_accuracy": dwfc_accuracy,
            **losses,
        }

    def train_epoch(self, epoch):
        self.generator.train()
        self.discriminator.train()
        values = {}
        for batch in self.loader:
            losses = self.train_iteration(batch)
            for name, value in losses.items():
                _finite(name, value)
                values.setdefault(name, []).append(float(value.detach().cpu()))
        log = {name: float(np.mean(items)) for name, items in values.items()}
        log["epoch"] = int(epoch)
        return log

    def _checkpoint(self, epoch):
        return {
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "nce_heads": self.nce_heads.state_dict(),
            "orthogonal_mlps": self.orthogonal_mlps.state_dict(),
            "dwfcs": self.dwfcs.state_dict(),
            "optimizer_g": self.optimizer_g.state_dict(),
            "optimizer_d": self.optimizer_d.state_dict(),
            "optimizer_dwfc": self.optimizer_dwfc.state_dict(),
            "optimizer_orth": self.optimizer_orth.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scaling": self.scaling,
            "epoch": int(epoch),
            "args": vars(self.args),
        }

    def save_checkpoint(self, path, epoch):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self._checkpoint(epoch), temporary)
        temporary.replace(path)

    def _restore(self, checkpoint):
        self.generator.load_state_dict(checkpoint["generator"])
        self.discriminator.load_state_dict(checkpoint["discriminator"])
        self.nce_heads.load_state_dict(checkpoint["nce_heads"])
        self.orthogonal_mlps.load_state_dict(checkpoint["orthogonal_mlps"])
        self.dwfcs.load_state_dict(checkpoint["dwfcs"])
        self.optimizer_g.load_state_dict(checkpoint["optimizer_g"])
        self.optimizer_d.load_state_dict(checkpoint["optimizer_d"])
        self.optimizer_dwfc.load_state_dict(checkpoint["optimizer_dwfc"])
        self.optimizer_orth.load_state_dict(checkpoint["optimizer_orth"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.start_epoch = int(checkpoint["epoch"]) + 1

    def fit(self):
        completed = self.start_epoch - 1
        for epoch in range(self.start_epoch, self.args.epochs + 1):
            log = self.train_epoch(epoch)
            self.history.append(log)
            print(json.dumps(log, ensure_ascii=False), flush=True)
            self.save_checkpoint(self.ckpt_dir / "latest.pt", epoch)
            if epoch % self.args.save_every == 0:
                self.save_checkpoint(
                    self.ckpt_dir / f"epoch_{epoch:04d}.pt", epoch
                )
            if epoch == 1 or epoch == self.args.epochs or epoch % 2 == 0:
                make_training_preview(
                    self.dataset.polluted_paths,
                    self.generator,
                    self.device,
                    self.output_dir / f"preview_epoch_{epoch:03d}.png",
                    self.args.preview_count,
                    self.scaling,
                )
            completed = epoch
        if completed < self.start_epoch:
            raise ValueError("No epoch remains after resume")
        self.save_checkpoint(self.ckpt_dir / "final.pt", completed)
        (self.output_dir / "training_history.json").write_text(
            json.dumps(self.history, indent=2), encoding="utf-8"
        )
