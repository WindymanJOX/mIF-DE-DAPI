import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm


def _make_norm(channels, norm=True, norm_type="group"):
    if not norm or norm_type == "none":
        return nn.Identity()
    if norm_type == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if norm_type == "group":
        num_groups = min(8, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        down=False,
        norm=True,
        norm_type="group",
    ):
        super().__init__()
        stride = 2 if down else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            _make_norm(out_channels, norm=norm, norm_type=norm_type),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            _make_norm(out_channels, norm=norm, norm_type=norm_type),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, image):
        return self.net(image)


class _ResidualBlock(nn.Module):
    def __init__(self, channels, norm=True, norm_type="group"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            _make_norm(channels, norm=norm, norm_type=norm_type),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            _make_norm(channels, norm=norm, norm_type=norm_type),
        )

    def forward(self, features):
        return F.leaky_relu(features + self.net(features), 0.2, inplace=True)


class DapiGenerator(nn.Module):
    """U-Net that decomposes raw DAPI into clean signal plus additive background."""

    def __init__(
        self,
        base_ch=32,
        max_background=0.8,
        norm_type="group",
    ):
        super().__init__()
        self.base_ch = base_ch
        self.max_background = max_background
        self.enc1 = _ConvBlock(1, base_ch, norm=False)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2, down=True, norm_type=norm_type)
        self.enc3 = _ConvBlock(
            base_ch * 2, base_ch * 4, down=True, norm_type=norm_type
        )
        self.body = nn.Sequential(
            _ResidualBlock(base_ch * 4, norm_type=norm_type),
            _ResidualBlock(base_ch * 4, norm_type=norm_type),
        )
        self.up2 = nn.ConvTranspose2d(
            base_ch * 4, base_ch * 2, 4, stride=2, padding=1
        )
        self.dec2 = _ConvBlock(base_ch * 4, base_ch * 2, norm_type=norm_type)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 4, stride=2, padding=1)
        self.dec1 = _ConvBlock(base_ch * 2, base_ch, norm_type=norm_type)
        self.bg_head = nn.Conv2d(base_ch, 1, 3, padding=1)
        nn.init.zeros_(self.bg_head.weight)
        nn.init.constant_(self.bg_head.bias, -5.0)

    @property
    def feature_channels(self):
        return [self.base_ch, self.base_ch * 2, self.base_ch * 4]

    def encode(self, image):
        features1 = self.enc1(image)
        features2 = self.enc2(features1)
        features3 = self.body(self.enc3(features2))
        return [features1, features2, features3]

    def forward(self, image, return_features=False):
        features1, features2, features3 = self.encode(image)
        decoded = F.leaky_relu(self.up2(features3), 0.2, inplace=True)
        if decoded.shape[-2:] != features2.shape[-2:]:
            decoded = F.interpolate(
                decoded,
                size=features2.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        decoded = self.dec2(torch.cat([decoded, features2], dim=1))
        decoded = F.leaky_relu(self.up1(decoded), 0.2, inplace=True)
        if decoded.shape[-2:] != features1.shape[-2:]:
            decoded = F.interpolate(
                decoded,
                size=features1.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        decoded = self.dec1(torch.cat([decoded, features1], dim=1))
        raw_background = self.max_background * torch.sigmoid(self.bg_head(decoded))
        background = torch.minimum(raw_background, image.clamp_min(0.0))
        clean = image - background
        if return_features:
            return clean, background, [features1, features2, features3]
        return clean


class PatchDiscriminator(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(1, base_ch, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(
                nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)
            ),
            nn.InstanceNorm2d(base_ch * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(
                nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)
            ),
            nn.InstanceNorm2d(base_ch * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 4, 1, 3, padding=1)),
        )

    def forward(self, image):
        return self.net(image)


class PatchProjectionMLP(nn.Module):
    """Layer-specific two-layer CUT projection head for sampled patch tokens."""

    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(out_channels, out_channels),
        )

    def forward(self, tokens):
        return self.net(tokens)


class DepthwiseFeatureClassifier(nn.Module):
    """ODCR DWFC with channel-preserving encoding and a two-domain head."""

    def __init__(self, channels):
        super().__init__()
        blocks = []
        for _ in range(3):
            blocks.extend(
                [
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        padding=1,
                        groups=channels,
                        bias=False,
                    ),
                    nn.GroupNorm(channels, channels),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
        self.depthwise_encoder = nn.Sequential(*blocks)
        self.classifier = nn.Linear(channels, 2)

    def encode(self, features):
        encoded = self.depthwise_encoder(features)
        return F.adaptive_avg_pool2d(encoded, output_size=1).flatten(1)

    def forward(self, features, return_activation=False):
        activation = self.encode(features)
        logits = self.classifier(activation)
        if return_activation:
            return logits, activation
        return logits

    def heat_vectors(self, activation, detach=True):
        """Return per-sample polluted/clean channel relevance distributions."""
        if activation.ndim != 2 or activation.shape[1] != self.classifier.in_features:
            raise ValueError("activation must have shape [B, channels]")
        # theta * x is evaluated per sample as required by Eqs. 9--10.
        contribution = torch.abs(
            activation[:, None, :] * self.classifier.weight[None, :, :]
        )
        heat = torch.softmax(contribution, dim=-1)
        if not torch.isfinite(heat).all():
            raise FloatingPointError("DWFC heat vector produced NaN or Inf")
        return heat.detach() if detach else heat

    def forward_with_heat(self, features, detach_heat=True):
        logits, activation = self(features, return_activation=True)
        heat = self.heat_vectors(activation, detach=detach_heat)
        return logits, heat[:, 0], heat[:, 1]


class OrthogonalMLP(nn.Module):
    """Two-layer channel MLP whose two square weights lie on Stiefel manifolds."""

    def __init__(self, channels):
        super().__init__()
        self.first = nn.Linear(channels, channels, bias=False)
        self.second = nn.Linear(channels, channels, bias=False)
        nn.init.orthogonal_(self.first.weight)
        nn.init.orthogonal_(self.second.weight)

    def forward(self, features):
        if features.ndim != 4 or features.shape[1] != self.first.in_features:
            raise ValueError("features must have shape [B, channels, H, W]")
        tokens = features.permute(0, 2, 3, 1)
        tokens = F.leaky_relu(self.first(tokens), 0.2, inplace=False)
        tokens = self.second(tokens)
        return tokens.permute(0, 3, 1, 2).contiguous()

    def orthogonal_parameters(self):
        # Both layers are constrained, rather than only the first or last one.
        return (self.first.weight, self.second.weight)
