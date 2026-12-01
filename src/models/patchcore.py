import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from src.utils.smoothing import gaussian_smooth_anomaly_map, compute_image_score


class PatchCore(nn.Module):
    """
    PatchCore (CVPR 2022) adapted for ResNet-18 Layer 2 + Layer 3 embeddings.

    Builds a nominal patch memory bank via k-Center greedy coreset subsampling
    on random-projected features, scores test patches by nearest-neighbor
    Euclidean distance, and smooths anomaly maps with Gaussian (sigma=4, k=33x33).
    """

    def __init__(
        self,
        coreset_ratio: float = 0.10,
        pool_size: int = 3,
        pretrained: bool = True,
        seed: int = 42,
        device: str = "cpu",
    ):
        super().__init__()
        if not 0.0 < coreset_ratio <= 1.0:
            raise ValueError(f"coreset_ratio must be in (0, 1], got {coreset_ratio}")
        if pool_size not in (1, 3) and pool_size % 2 == 0:
            raise ValueError(f"pool_size must be odd, got {pool_size}")

        self.coreset_ratio = coreset_ratio
        self.pool_size = pool_size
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
        self.layer2 = backbone.layer2  # (B, 128, 28, 28)
        self.layer3 = backbone.layer3  # (B, 256, 14, 14)

        self.register_buffer("memory_bank", None)
        self.to(self.device)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract aligned Layer 2 + Layer 3 patch features (B, 384, H_feat, W_feat)."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)

        feat_l2 = self.layer2(x)
        feat_l3 = self.layer3(feat_l2)
        feat_l3_up = F.interpolate(feat_l3, size=feat_l2.shape[-2:], mode="bilinear", align_corners=False)

        features = torch.cat([feat_l2, feat_l3_up], dim=1)
        if self.pool_size > 1:
            features = F.avg_pool2d(features, kernel_size=self.pool_size, stride=1, padding=self.pool_size // 2)
        return features

    def _greedy_coreset_subsampling(self, all_patches: torch.Tensor, sample_size: int) -> torch.Tensor:
        """Select representative patch embeddings via k-Center greedy farthest-point sampling."""
        total_patches, feat_dim = all_patches.shape
        if sample_size >= total_patches:
            return all_patches

        # Johnson-Lindenstrauss random projection to 128 dims keeps greedy iterations fast
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        proj_dim = min(128, feat_dim)
        proj_mat = torch.randn((feat_dim, proj_dim), generator=gen, dtype=torch.float32) / math.sqrt(proj_dim)

        work_device = self.device
        patches_work = all_patches.to(work_device)
        proj = patches_work @ proj_mat.to(work_device)  # (N, proj_dim)
        p_norm = (proj ** 2).sum(dim=1)  # (N,)

        selected_indices = torch.empty(sample_size, dtype=torch.long, device=work_device)
        last_idx = int(torch.randint(0, total_patches, (1,), generator=gen).item())
        selected_indices[0] = last_idx

        min_dist_sq = torch.full((total_patches,), float("inf"), dtype=torch.float32, device=work_device)
        for i in range(1, sample_size):
            center = proj[last_idx]
            dist_sq = p_norm + p_norm[last_idx] - 2.0 * (proj @ center)
            min_dist_sq = torch.minimum(min_dist_sq, torch.clamp(dist_sq, min=0.0))
            last_idx = int(torch.argmax(min_dist_sq).item())
            selected_indices[i] = last_idx

        return patches_work[selected_indices].detach().clone()

    def build_memory_bank(self, dataloader, subsample_ratio: float = None) -> None:
        """Extract nominal training patches and construct the coreset memory bank."""
        ratio = self.coreset_ratio if subsample_ratio is None else subsample_ratio
        self.eval()
        patch_list = []

        with torch.no_grad():
            for batch in dataloader:
                images = batch["image"].to(self.device)
                feats = self.extract_features(images)
                b, c, h, w = feats.shape
                patch_list.append(feats.permute(0, 2, 3, 1).reshape(-1, c).cpu())

        all_patches = torch.cat(patch_list, dim=0)
        total_patches = all_patches.shape[0]
        sample_size = max(1, min(total_patches, int(round(total_patches * ratio))))

        self.memory_bank = self._greedy_coreset_subsampling(all_patches, sample_size).to(self.device)

    def compute_anomaly_map(self, x: torch.Tensor, img_size: int = 224, chunk_size: int = 2048):
        """Compute nearest-neighbor Euclidean distance heatmap smoothed with Gaussian (sigma=4, k=33x33)."""
        if self.memory_bank is None:
            raise RuntimeError("Memory bank is empty. Call build_memory_bank() or load_checkpoint() first.")

        self.eval()
        mem = self.memory_bank.to(x.device)
        m_norm = (mem ** 2).sum(dim=1, keepdim=True).t()  # (1, M)

        with torch.no_grad():
            feats = self.extract_features(x)
            b, c, h, w = feats.shape
            patches = feats.permute(0, 2, 3, 1).reshape(-1, c)  # (B*H*W, C)

            min_dists = []
            for start in range(0, patches.shape[0], chunk_size):
                chunk = patches[start : start + chunk_size]
                p_norm = (chunk ** 2).sum(dim=1, keepdim=True)
                dist_sq = p_norm - 2.0 * torch.mm(chunk, mem.t()) + m_norm
                dist_sq = torch.clamp(dist_sq, min=0.0)
                chunk_min, _ = torch.min(dist_sq, dim=1)
                min_dists.append(torch.sqrt(chunk_min))

            dist_map = torch.cat(min_dists, dim=0).view(b, 1, h, w)
            upsampled = F.interpolate(dist_map, size=(img_size, img_size), mode="bilinear", align_corners=False)
            smoothed_map = gaussian_smooth_anomaly_map(upsampled, sigma=4.0, kernel_size=33)
            score = compute_image_score(smoothed_map)

        return smoothed_map, score

    def save_checkpoint(self, path: str) -> None:
        if self.memory_bank is None:
            raise RuntimeError("Cannot save empty PatchCore checkpoint.")
        payload = {
            "memory_bank": self.memory_bank.cpu(),
            "coreset_ratio": self.coreset_ratio,
            "pool_size": self.pool_size,
            "pretrained": self.pretrained,
            "seed": self.seed,
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: str) -> None:
        loaded = torch.load(path, map_location=self.device, weights_only=True)
        if isinstance(loaded, torch.Tensor):
            self.memory_bank = loaded.to(self.device)
        else:
            self.memory_bank = loaded["memory_bank"].to(self.device)
            self.coreset_ratio = float(loaded.get("coreset_ratio", self.coreset_ratio))
            self.pool_size = int(loaded.get("pool_size", self.pool_size))
