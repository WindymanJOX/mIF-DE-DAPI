import math

import torch
from torch import nn
from torch.nn import functional as F


def gan_loss(prediction, target_is_real):
    target = (
        torch.ones_like(prediction)
        if target_is_real
        else torch.zeros_like(prediction)
    )
    return F.mse_loss(prediction, target)


def _normalize_score(score):
    flat = score.flatten(1)
    minimum = flat.amin(dim=1, keepdim=True)
    maximum = flat.amax(dim=1, keepdim=True)
    return ((flat - minimum) / (maximum - minimum).clamp_min(1e-6)).view_as(
        score
    )


@torch.no_grad()
def dapi_foreground_confidence(image):
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("DAPI image must have shape [B,1,H,W]")
    image = image.detach().float().clamp_min(0)
    flat = image.flatten(1)
    q50 = torch.quantile(flat, 0.50, dim=1).view(-1, 1, 1, 1)
    q70 = torch.quantile(flat, 0.70, dim=1).view(-1, 1, 1, 1)
    peak = flat.amax(dim=1).view(-1, 1, 1, 1)
    dynamic_range = peak - q50
    valid = (dynamic_range > 1e-4) & (peak > 1e-4)
    scale = dynamic_range.clamp_min(1e-4)
    threshold = q70 + 0.10 * dynamic_range
    intensity = ((image - threshold).clamp_min(0) / (0.90 * scale)).clamp(0, 1)
    local_mean = F.avg_pool2d(
        F.pad(image, (4, 4, 4, 4), mode="reflect"), 9, stride=1
    )
    local_excess = (image - local_mean).clamp_min(0)
    grad_x = F.pad(
        torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]),
        (0, 1, 0, 0),
    )
    grad_y = F.pad(
        torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :]),
        (0, 0, 0, 1),
    )
    detail = (local_excess + 0.5 * (grad_x + grad_y)) / scale
    support = F.max_pool2d(detail, 13, stride=1, padding=6)
    confidence = (intensity * (4.0 * support).clamp(0, 1)).clamp(0, 1)
    confidence = torch.where(valid, confidence, torch.zeros_like(confidence))
    return torch.where(
        confidence >= 0.02, confidence, torch.zeros_like(confidence)
    ).detach()


def foreground_gradient_loss(clean, polluted, confidence):
    confidence = confidence.detach().to(clean).clamp(0, 1)
    clean_dx = clean[:, :, :, 1:] - clean[:, :, :, :-1]
    clean_dy = clean[:, :, 1:, :] - clean[:, :, :-1, :]
    input_dx = polluted[:, :, :, 1:] - polluted[:, :, :, :-1]
    input_dy = polluted[:, :, 1:, :] - polluted[:, :, :-1, :]
    weight_x = confidence[:, :, :, 1:] * confidence[:, :, :, :-1]
    weight_y = confidence[:, :, 1:, :] * confidence[:, :, :-1, :]
    loss_x = (torch.abs(clean_dx - input_dx) * weight_x).sum() / weight_x.sum().clamp_min(1)
    loss_y = (torch.abs(clean_dy - input_dy) * weight_y).sum() / weight_y.sum().clamp_min(1)
    return loss_x + loss_y


@torch.no_grad()
def dapi_information_score(reference_image, spatial_size):
    if reference_image.ndim != 4 or reference_image.shape[1] != 1:
        raise ValueError("reference_image must have shape [B,1,H,W]")
    image = F.interpolate(
        reference_image.detach().float(),
        size=tuple(spatial_size),
        mode="bilinear",
        align_corners=False,
    )
    local_mean = F.avg_pool2d(image, 3, stride=1, padding=1)
    local_square = F.avg_pool2d(image.square(), 3, stride=1, padding=1)
    local_std = (local_square - local_mean.square()).clamp_min(0).sqrt()
    grad_x = F.pad(
        torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]),
        (0, 1, 0, 0),
    )
    grad_y = F.pad(
        torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :]),
        (0, 0, 0, 1),
    )
    gradient = grad_x + grad_y
    score = (
        _normalize_score(local_mean)
        + _normalize_score(local_std)
        + _normalize_score(gradient)
    ) / 3.0
    background = (local_mean < 0.02) & (local_std < 0.01) & (gradient < 0.01)
    return score.flatten(1), background.flatten(1)


@torch.no_grad()
def select_patch_ids(
    reference_image,
    spatial_size,
    num_patches=256,
    max_background_fraction=0.25,
):
    height, width = map(int, spatial_size)
    total = height * width
    count = min(int(num_patches), total)
    if count <= 0:
        raise ValueError("num_patches must be positive")
    scores, background = dapi_information_score(
        reference_image, (height, width)
    )
    selected = []
    minimum_informative = math.ceil(count * (1 - max_background_fraction))
    for batch_index in range(reference_image.shape[0]):
        informative_ids = torch.nonzero(
            ~background[batch_index], as_tuple=False
        ).flatten()
        informative_count = min(informative_ids.numel(), minimum_informative)
        if informative_count:
            probabilities = scores[batch_index, informative_ids].clamp_min(1e-6)
            offsets = torch.multinomial(
                probabilities, informative_count, replacement=False
            )
            chosen = informative_ids[offsets]
        else:
            chosen = torch.empty(
                0, dtype=torch.long, device=reference_image.device
            )
        available = torch.ones(
            total, dtype=torch.bool, device=reference_image.device
        )
        available[chosen] = False
        remaining_ids = torch.nonzero(available, as_tuple=False).flatten()
        remaining_count = count - chosen.numel()
        if remaining_count:
            probabilities = (
                scores[batch_index, remaining_ids] + 0.05
            ).clamp_min(1e-6)
            offsets = torch.multinomial(
                probabilities, remaining_count, replacement=False
            )
            chosen = torch.cat([chosen, remaining_ids[offsets]])
        selected.append(chosen)
    return torch.stack(selected)


def gather_patch_tokens(features, patch_ids):
    if features.ndim != 4:
        raise ValueError("features must have shape [B,C,H,W]")
    tokens = features.flatten(2).transpose(1, 2)
    gather_ids = patch_ids.to(features.device).unsqueeze(-1).expand(
        -1, -1, tokens.shape[-1]
    )
    return torch.gather(tokens, 1, gather_ids)


class PatchNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, query, key):
        if query.shape != key.shape or query.ndim != 3:
            raise ValueError("query and key must share [B,K,C] shape")
        query = F.normalize(query, dim=-1)
        key = F.normalize(key.detach(), dim=-1)
        logits = torch.bmm(query, key.transpose(1, 2)) / self.temperature
        labels = torch.arange(query.shape[1], device=query.device)[None].expand(
            query.shape[0], -1
        )
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten())


class WeightedPatchNCELoss(nn.Module):
    """ODCR sample repartition with an unordered clean candidate pool."""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = float(temperature)

    @staticmethod
    def _weight(weight, reference, name):
        if weight.shape != (reference.shape[0], reference.shape[2]):
            raise ValueError(f"{name} must have shape [B,C]")
        if (weight < 0).any() or not torch.isfinite(weight).all():
            raise ValueError(f"{name} must be finite and nonnegative")
        if not torch.allclose(
            weight.sum(-1), torch.ones(reference.shape[0], device=weight.device), atol=1e-4
        ):
            raise ValueError(f"{name} must sum to one")
        return weight.detach().to(reference)

    def forward(self, query, matched_h, clean_candidates, weight_h, weight_c):
        if query.ndim != 3 or matched_h.shape != query.shape:
            raise ValueError("query and matched_h must share [B,K,C] shape")
        if (
            clean_candidates.ndim != 3
            or clean_candidates.shape[0] != query.shape[0]
            or clean_candidates.shape[2] != query.shape[2]
        ):
            raise ValueError("clean_candidates must have shape [B,Kc,C]")
        weight_h = self._weight(weight_h, query, "weight_h")
        weight_c = self._weight(weight_c, query, "weight_c")
        query = F.normalize(query, dim=-1)
        matched_h = F.normalize(matched_h.detach(), dim=-1)
        clean_candidates = F.normalize(clean_candidates.detach(), dim=-1)

        positive_h = torch.einsum(
            "bkc,bkc->bk", query, matched_h * weight_h[:, None]
        ) / self.temperature
        positive_c = torch.einsum(
            "bqc,bpc->bqp", query, clean_candidates * weight_c[:, None]
        ) / self.temperature
        log_positive = torch.logsumexp(
            torch.cat([positive_h.unsqueeze(-1), positive_c], -1), -1
        )

        negative_matched = torch.einsum(
            "bkc,bkc->bk", query, matched_h * (1 - weight_h)[:, None]
        ) / self.temperature
        negative_h = torch.bmm(query, matched_h.transpose(1, 2)) / self.temperature
        diagonal = torch.eye(
            query.shape[1], dtype=torch.bool, device=query.device
        )[None]
        negative_h = negative_h.masked_fill(diagonal, -torch.inf)
        negative_c = torch.einsum(
            "bqc,bpc->bqp", query, clean_candidates * (1 - weight_c)[:, None]
        ) / self.temperature
        log_negative = torch.logsumexp(
            torch.cat(
                [negative_matched.unsqueeze(-1), negative_h, negative_c], -1
            ),
            -1,
        )
        loss = torch.logaddexp(log_positive, log_negative) - log_positive
        if not torch.isfinite(loss).all():
            raise FloatingPointError("WPNCE produced NaN or Inf")
        return loss.mean()


def tv_loss(image):
    return (
        torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :]).mean()
        + torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]).mean()
    )
