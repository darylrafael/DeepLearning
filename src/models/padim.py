import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from src.utils.smoothing import gaussian_smooth_anomaly_map, compute_image_score


class PaDiM(nn.Module):
    """
    Patch Distribution Modeling (PaDiM, ICPR 2021) using frozen ResNet-18 Layer 1-3 features.

    Concatenates multi-scale features (D=448), selects d_reduced channels deterministically via seed,
    models each spatial location (i, j) as a regularized multivariate Gaussian N(mu, Sigma + eps*I),
    and scores test patches via Mahalanobis distance.
    """

    TOTAL_CHANNELS = 448  # Layer 1 (64) + Layer 2 (128) + Layer 3 (256)

    def __init__(
        self,
        d_reduced: int = 100,
        epsilon: float = 1e-2,
        pretrained: bool = True,
        seed: int = 42,
        device: str = "cpu",
    ):
        super().__init__()
        if not 1 <= d_reduced <= self.TOTAL_CHANNELS:
            raise ValueError(f"d_reduced must be in [1, {self.TOTAL_CHANNELS}], got {d_reduced}")

        self.d_reduced = d_reduced
        self.epsilon = epsilon
        self.pretrained = pretrained
        self.seed = seed
        self.device = torch.device(device)

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        if not pretrained:
            torch.manual_seed(seed)
        backbone = resnet18(weights=weights)
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad = False

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        gen = torch.Generator(device="cpu").manual_seed(seed)
        selected = torch.randperm(self.TOTAL_CHANNELS, generator=gen)[:d_reduced]
        self.register_buffer("selected_indices", selected)
        self.register_buffer("mean", None)
        self.register_buffer("inv_cov", None)
        self.feat_hw = None

        self.to(self.device)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract aligned Layer 1-3 embeddings (B, d_reduced, H_feat, W_feat)."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        f1 = self.layer1(x)   # (B, 64, 56, 56)
        f2 = self.layer2(f1)  # (B, 128, 28, 28)
        f3 = self.layer3(f2)  # (B, 256, 14, 14)

        target_hw = f1.shape[-2:]
        f2_up = F.interpolate(f2, size=target_hw, mode="bilinear", align_corners=False)
        f3_up = F.interpolate(f3, size=target_hw, mode="bilinear", align_corners=False)

        concat = torch.cat([f1, f2_up, f3_up], dim=1)
        idx = self.selected_indices.to(concat.device)
        return torch.index_select(concat, dim=1, index=idx)

    def fit(self, dataloader) -> None:
        """Estimate per-spatial-position Gaussian parameters in an online pass over training images."""
        self.eval()
        n_samples = 0
        sum_x = None
        sum_xxt = None
        hw = None

        with torch.no_grad():
            for batch in dataloader:
                images = batch["image"].to(self.device)
                feats = self.extract_features(images)  # (B, D, H, W)
                b, d, h, w = feats.shape
                hw = (h, w)
                p = h * w

                # Reshape to (P, B, D) in float64 for numerically stable covariance accumulation
                vecs = feats.reshape(b, d, p).permute(2, 0, 1).to(torch.float64)
                batch_sum = vecs.sum(dim=1)  # (P, D)
                batch_xxt = torch.bmm(vecs.transpose(1, 2), vecs)  # (P, D, D)

                if sum_x is None:
                    sum_x = batch_sum
                    sum_xxt = batch_xxt
                else:
                    sum_x = sum_x + batch_sum
                    sum_xxt = sum_xxt + batch_xxt
                n_samples += b

        if n_samples < 2:
            raise RuntimeError(f"PaDiM requires at least 2 nominal training samples, got {n_samples}")

        mean_f64 = sum_x / float(n_samples)  # (P, D)
        mean_outer = torch.bmm(mean_f64.unsqueeze(2), mean_f64.unsqueeze(1))  # (P, D, D)
        cov_f64 = (sum_xxt - float(n_samples) * mean_outer) / float(n_samples - 1)

        eye = torch.eye(self.d_reduced, device=cov_f64.device, dtype=torch.float64).unsqueeze(0)
        reg_cov = cov_f64 + self.epsilon * eye

        try:
            inv_cov_f64 = torch.linalg.inv(reg_cov)
        except RuntimeError:
            # Fallback to pseudoinverse if any spatial location remains numerically ill-conditioned
            inv_cov_f64 = torch.linalg.pinv(reg_cov)

        self.feat_hw = hw
        self.mean = mean_f64.to(dtype=torch.float32, device=self.device)
        self.inv_cov = inv_cov_f64.to(dtype=torch.float32, device=self.device)

    def compute_anomaly_map(self, x: torch.Tensor, img_size: int = 224):
        """Compute Mahalanobis distance heatmap smoothed with Gaussian (sigma=4, k=33x33)."""
        if self.mean is None or self.inv_cov is None or self.feat_hw is None:
            raise RuntimeError("PaDiM is not fitted yet. Call fit() or load_checkpoint() first.")

        self.eval()
        with torch.no_grad():
            feats = self.extract_features(x)  # (B, D, H, W)
            b, d, h, w = feats.shape
            p = h * w

            # (P, B, D)
            vecs = feats.reshape(b, d, p).permute(2, 0, 1)
            delta = vecs - self.mean.unsqueeze(1)  # (P, B, D)
            proj = torch.bmm(delta, self.inv_cov)  # (P, B, D)
            dist_sq = torch.sum(proj * delta, dim=2)  # (P, B)
            dist = torch.sqrt(torch.clamp(dist_sq, min=0.0)).t().reshape(b, 1, h, w)

            upsampled = F.interpolate(dist, size=(img_size, img_size), mode="bilinear", align_corners=False)
            smoothed_map = gaussian_smooth_anomaly_map(upsampled, sigma=4.0, kernel_size=33)
            score = compute_image_score(smoothed_map)
        return smoothed_map, score

    def save_checkpoint(self, path: str) -> None:
        if self.mean is None or self.inv_cov is None:
            raise RuntimeError("Cannot save unfitted PaDiM checkpoint.")
        payload = {
            "d_reduced": self.d_reduced,
            "epsilon": self.epsilon,
            "pretrained": self.pretrained,
            "seed": self.seed,
            "feat_hw": self.feat_hw,
            "selected_indices": self.selected_indices.cpu(),
            "mean": self.mean.cpu(),
            "inv_cov": self.inv_cov.cpu(),
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=True)
        self.d_reduced = int(payload["d_reduced"])
        self.epsilon = float(payload["epsilon"])
        self.feat_hw = tuple(payload["feat_hw"])
        self.selected_indices = payload["selected_indices"].to(self.device)
        self.mean = payload["mean"].to(self.device)
        self.inv_cov = payload["inv_cov"].to(self.device)
