import ctypes
import sys
import time
import numpy as np
import torch
from scipy.ndimage import label as connected_components
from sklearn.metrics import roc_auc_score, roc_curve


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trap_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trap_fn(y, x))


def compute_image_auroc(scores: np.ndarray, labels: np.ndarray):
    """Compute global image-level AUROC and ROC curve arrays."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(scores) != len(labels):
        raise ValueError(f"Length mismatch: scores ({len(scores)}) vs labels ({len(labels)})")
    auroc = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)
    return auroc, fpr, tpr, thresholds


def compute_pixel_auroc(maps: np.ndarray, masks: np.ndarray) -> float:
    """Compute pixel-level AUROC across flattened anomaly maps and binary masks."""
    flat_maps = np.asarray(maps, dtype=np.float64).ravel()
    flat_masks = (np.asarray(masks) > 0.5).astype(np.int64).ravel()

    pos_count = int(np.sum(flat_masks))
    if pos_count == 0 or pos_count == len(flat_masks):
        return 0.5
    return float(roc_auc_score(flat_masks, flat_maps))


def compute_pro_auc(
    maps: np.ndarray,
    masks: np.ndarray,
    max_fpr: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """
    Compute normalized Per-Region Overlap (PRO) AUC up to max_fpr (Bergmann et al., 2021).
    """
    maps = np.asarray(maps, dtype=np.float64)
    binary_masks = np.asarray(masks) > 0.5

    regions = []
    for idx in range(binary_masks.shape[0]):
        if not np.any(binary_masks[idx]):
            continue
        labeled, n_comp = connected_components(binary_masks[idx])
        for comp_id in range(1, n_comp + 1):
            comp_scores = maps[idx][labeled == comp_id]
            if comp_scores.size > 0:
                regions.append(comp_scores)

    if not regions:
        return 0.0

    bg_scores = np.sort(maps[~binary_masks])
    n_bg = bg_scores.size
    if n_bg == 0:
        return 0.0

    # Sample thresholds densely over the score range covering FPR in [0, max_fpr]
    cutoff_idx = max(0, int(np.floor(n_bg * (1.0 - min(max_fpr * 1.15, 0.99)))))
    th_low = float(bg_scores[cutoff_idx])
    th_high = float(maps.max())
    if th_high <= th_low:
        th_low = float(maps.min())

    thresholds = np.linspace(th_high, th_low, num_thresholds)
    fprs = []
    pros = []

    for th in thresholds:
        fp_count = n_bg - int(np.searchsorted(bg_scores, th, side="left"))
        fpr = fp_count / float(n_bg)
        overlaps = [np.mean(reg >= th) for reg in regions]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    fpr_arr = np.asarray(fprs, dtype=np.float64)
    pro_arr = np.asarray(pros, dtype=np.float64)

    order = np.argsort(fpr_arr)
    fpr_sorted = fpr_arr[order]
    pro_sorted = pro_arr[order]

    # Ensure integral begins cleanly at FPR = 0.0 and terminates at max_fpr
    keep = fpr_sorted <= max_fpr
    fpr_clip = fpr_sorted[keep]
    pro_clip = pro_sorted[keep]

    if fpr_clip.size == 0 or fpr_clip[0] > 0.0:
        fpr_clip = np.insert(fpr_clip, 0, 0.0)
        pro_clip = np.insert(pro_clip, 0, 0.0 if pro_clip.size == 0 else pro_clip[0])

    if fpr_clip[-1] < max_fpr:
        end_pro = float(np.interp(max_fpr, fpr_sorted, pro_sorted))
        fpr_clip = np.append(fpr_clip, max_fpr)
        pro_clip = np.append(pro_clip, end_pro)

    area = _trapezoid(pro_clip, fpr_clip)
    return float(np.clip(area / max_fpr, 0.0, 1.0))


def calibrate_threshold(val_scores: np.ndarray, percentile: float = 95.0) -> float:
    """Calibrate operational threshold tau* from nominal validation scores."""
    val_scores = np.asarray(val_scores, dtype=np.float64)
    return float(np.percentile(val_scores, percentile))


def compute_operational_metrics(
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    threshold: float,
    factory_prior: float = 1e-4,
) -> dict:
    """
    Compute test-set TPR, FPR, F1, test precision, and prior-adjusted factory precision at tau*.
    """
    scores = np.asarray(test_scores, dtype=np.float64)
    labels = np.asarray(test_labels, dtype=np.int64)
    preds = (scores > threshold).astype(np.int64)

    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))

    tpr = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    precision_test = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    f1_test = (
        2.0 * precision_test * tpr / (precision_test + tpr)
        if (precision_test + tpr) > 0
        else 0.0
    )

    denom = tpr * factory_prior + fpr * (1.0 - factory_prior)
    precision_factory = (tpr * factory_prior) / denom if denom > 0 else 0.0

    return {
        "threshold": float(threshold),
        "tpr": float(tpr),
        "fpr": float(fpr),
        "precision_test": float(precision_test),
        "f1_test": float(f1_test),
        "precision_factory": float(precision_factory),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def paired_stratified_bootstrap_ci(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Paired stratified bootstrap CI on pairwise AUROC differences (AUROC_A - AUROC_B).
    """
    labels = np.asarray(labels, dtype=np.int64)
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        raise ValueError("Both positive and negative samples are required for stratified bootstrap.")

    auroc_a = float(roc_auc_score(labels, scores_a))
    auroc_b = float(roc_auc_score(labels, scores_b))
    obs_diff = auroc_a - auroc_b

    rng = np.random.RandomState(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    boot_labels = np.concatenate([np.ones(pos_idx.size, dtype=np.int64), np.zeros(neg_idx.size, dtype=np.int64)])

    for i in range(n_boot):
        p_sample = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        n_sample = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        idx = np.concatenate([p_sample, n_sample])
        diffs[i] = roc_auc_score(boot_labels, scores_a[idx]) - roc_auc_score(boot_labels, scores_b[idx])

    ci_low = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    significant = bool((ci_low > 0.0) or (ci_high < 0.0))

    return {
        "auroc_a": auroc_a,
        "auroc_b": auroc_b,
        "diff": float(obs_diff),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "significant": significant,
    }


def _bin_per_image_histograms(
    maps: np.ndarray, binary_masks: np.ndarray, n_bins: int = 2048
):
    """Pre-bin per-image pixel scores for fast image-cluster bootstrap Pixel AUROC."""
    lo = float(maps.min())
    hi = float(maps.max())
    if hi <= lo:
        hi = lo + 1e-8
    edges = np.linspace(lo, hi, n_bins + 1)

    n_imgs = maps.shape[0]
    pos_hists = np.zeros((n_imgs, n_bins), dtype=np.int64)
    neg_hists = np.zeros((n_imgs, n_bins), dtype=np.int64)

    for i in range(n_imgs):
        m = maps[i].ravel()
        msk = binary_masks[i].ravel()
        if np.any(msk):
            pos_hists[i], _ = np.histogram(m[msk], bins=edges)
        if np.any(~msk):
            neg_hists[i], _ = np.histogram(m[~msk], bins=edges)
    return pos_hists, neg_hists


def _auroc_from_hists(pos_counts: np.ndarray, neg_counts: np.ndarray) -> float:
    tot_pos = pos_counts.sum()
    tot_neg = neg_counts.sum()
    if tot_pos == 0 or tot_neg == 0:
        return 0.5
    # Reverse order so thresholds sweep from highest bin to lowest
    tpr = np.concatenate([[0.0], np.cumsum(pos_counts[::-1]) / float(tot_pos)])
    fpr = np.concatenate([[0.0], np.cumsum(neg_counts[::-1]) / float(tot_neg)])
    return _trapezoid(tpr, fpr)


def paired_pixel_bootstrap_ci(
    image_labels: np.ndarray,
    masks: np.ndarray,
    maps_a: np.ndarray,
    maps_b: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Image-cluster paired stratified bootstrap CI on Pixel AUROC differences (A - B).
    Resamples images identically across both models while keeping within-image pixel structure intact.
    """
    labels = np.asarray(image_labels, dtype=np.int64)
    binary_masks = np.asarray(masks) > 0.5

    auroc_a = compute_pixel_auroc(maps_a, binary_masks)
    auroc_b = compute_pixel_auroc(maps_b, binary_masks)
    obs_diff = auroc_a - auroc_b

    pos_hists_a, neg_hists_a = _bin_per_image_histograms(maps_a, binary_masks)
    pos_hists_b, neg_hists_b = _bin_per_image_histograms(maps_b, binary_masks)

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    rng = np.random.RandomState(seed)
    diffs = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        p_sample = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        n_sample = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        idx = np.concatenate([p_sample, n_sample])
        auc_a_b = _auroc_from_hists(pos_hists_a[idx].sum(axis=0), neg_hists_a[idx].sum(axis=0))
        auc_b_b = _auroc_from_hists(pos_hists_b[idx].sum(axis=0), neg_hists_b[idx].sum(axis=0))
        diffs[i] = auc_a_b - auc_b_b

    ci_low = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    significant = bool((ci_low > 0.0) or (ci_high < 0.0))

    return {
        "pixel_auroc_a": auroc_a,
        "pixel_auroc_b": auroc_b,
        "diff": float(obs_diff),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "significant": significant,
    }


def count_parameters(model: torch.nn.Module) -> dict:
    """Return total and trainable PyTorch parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def _get_process_rss_mb() -> float:
    """Return current process RSS memory in MB without requiring external psutil."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except ImportError:
        pass

    if sys.platform.startswith("win"):
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
    else:
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        kb = int(line.split()[1])
                        return kb / 1024.0
        except OSError:
            pass
    return 0.0


def measure_inference_telemetry(
    fn,
    sample_input,
    warmup: int = 5,
    runs: int = 20,
    device: str = "cpu",
) -> dict:
    """Measure average inference latency (ms) and peak RAM/VRAM (MB)."""
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()

    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(sample_input)
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        latencies_ms = []
        peak_rss_mb = _get_process_rss_mb()

        for _ in range(runs):
            t0 = time.perf_counter()
            _ = fn(sample_input)
            if use_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
            peak_rss_mb = max(peak_rss_mb, _get_process_rss_mb())

        peak_mem_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if use_cuda
            else peak_rss_mb
        )

    return {
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "std_latency_ms": float(np.std(latencies_ms)),
        "peak_mem_mb": float(peak_mem_mb),
    }
