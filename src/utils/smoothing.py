import torch
import torch.nn.functional as F


def _gaussian_kernel_1d(kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create a normalized 1D Gaussian kernel."""
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    kernel = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
    return kernel / kernel.sum()


def gaussian_smooth_anomaly_map(
    amap: torch.Tensor, sigma: float = 4.0, kernel_size: int = 33
) -> torch.Tensor:
    """
    Apply separable 2D Gaussian smoothing (sigma=4.0, kernel=33x33) with replicate padding.

    Uses separable 1D convolutions instead of a dense 2D kernel so smoothing stays fast on both CPU and GPU.
    """
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")

    squeeze_channel = False
    if amap.dim() == 3:
        amap = amap.unsqueeze(1)
        squeeze_channel = True

    k1d = _gaussian_kernel_1d(kernel_size, sigma, amap.device, amap.dtype)
    k_horiz = k1d.view(1, 1, 1, kernel_size)
    k_vert = k1d.view(1, 1, kernel_size, 1)

    pad = kernel_size // 2
    padded = F.pad(amap, (pad, pad, pad, pad), mode="replicate")
    smoothed = F.conv2d(padded, k_horiz)
    smoothed = F.conv2d(smoothed, k_vert)

    return smoothed.squeeze(1) if squeeze_channel else smoothed


def compute_image_score(smoothed_map: torch.Tensor) -> torch.Tensor:
    """Return the maximum spatial anomaly score S = max_{(u,v)} M_smoothed(u,v) per image."""
    if smoothed_map.dim() == 3:
        return torch.amax(smoothed_map, dim=(1, 2))
    return torch.amax(smoothed_map, dim=(1, 2, 3))
