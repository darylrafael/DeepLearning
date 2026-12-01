import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.smoothing import gaussian_smooth_anomaly_map, compute_image_score


class SSIMLoss(nn.Module):
    """Differentiable pure-PyTorch Structural Similarity (1 - SSIM) loss for [0, 1] images."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0, channels: int = 3):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range
        self.channels = channels
        self.register_buffer("window", self._create_window(window_size, sigma, channels))

    @staticmethod
    def _create_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
        coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
        g = g / g.sum()
        window_2d = torch.outer(g, g).unsqueeze(0).unsqueeze(0)
        return window_2d.expand(channels, 1, window_size, window_size).contiguous()

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pad = self.window_size // 2
        window = self.window.to(device=recon.device, dtype=recon.dtype)

        mu1 = F.conv2d(recon, window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(target, window, padding=pad, groups=self.channels)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(recon * recon, window, padding=pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=self.channels) - mu2_sq
        sigma12 = F.conv2d(recon * target, window, padding=pad, groups=self.channels) - mu1_mu2

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2

        numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = numerator / torch.clamp(denominator, min=1e-12)
        return 1.0 - ssim_map.mean()


class CombinedMSESSIMLoss(nn.Module):
    """Combined MSE + SSIM objective: alpha * MSE + (1 - alpha) * (1 - SSIM)."""

    def __init__(self, alpha: float = 0.5, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.ssim = SSIMLoss(window_size=window_size, sigma=sigma, data_range=data_range)

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.mse(recon, target) + (1.0 - self.alpha) * self.ssim(recon, target)


class PureMSELoss(nn.Module):
    """Standard pixel-wise Mean Squared Error reconstruction objective."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.mse(recon, target)


class ConvAutoencoder(nn.Module):
    """
    Baseline Reconstruction Model: 5-stage symmetric Convolutional Autoencoder (CAE).
    Trained strictly on nominal [0, 1] images with a 7 x 7 x latent_dim bottleneck.
    """

    def __init__(self, in_channels: int = 3, latent_dim: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),   # (B, 32, 112, 112)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),            # (B, 64, 56, 56)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),           # (B, 128, 28, 28)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),          # (B, 256, 14, 14)
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, latent_dim, kernel_size=4, stride=2, padding=1),   # (B, latent_dim, 7, 7)
            nn.BatchNorm2d(latent_dim),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def compute_anomaly_map(self, x: torch.Tensor):
        """
        Compute RGB-averaged squared reconstruction error smoothed with Gaussian (sigma=4, k=33x33).

        Returns:
            smoothed_map: (B, 1, H, W)
            score: (B,) max spatial score
            x_recon: (B, 3, H, W)
        """
        self.eval()
        with torch.no_grad():
            x_recon = self.forward(x)
            residual = torch.mean((x - x_recon) ** 2, dim=1, keepdim=True)
            smoothed_map = gaussian_smooth_anomaly_map(residual, sigma=4.0, kernel_size=33)
            score = compute_image_score(smoothed_map)
        return smoothed_map, score, x_recon
