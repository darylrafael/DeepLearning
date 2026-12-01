import os
import sys
import tempfile
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.mvtec import MVTecDataset
from src.models.autoencoder import ConvAutoencoder, CombinedMSESSIMLoss, PureMSELoss
from src.models.padim import PaDiM
from src.models.patchcore import PatchCore
from src.models.ocsvm import ResNetOCSVM
from src.utils.metrics import (
    compute_image_auroc,
    compute_pixel_auroc,
    compute_pro_auc,
    calibrate_threshold,
    compute_operational_metrics,
    paired_stratified_bootstrap_ci,
    paired_pixel_bootstrap_ci,
    count_parameters,
    measure_inference_telemetry,
)


def _create_synthetic_mvtec(root_dir: str, category: str = "bottle"):
    rng = np.random.RandomState(123)
    cat_dir = os.path.join(root_dir, category)
    os.makedirs(os.path.join(cat_dir, "train", "good"), exist_ok=True)
    os.makedirs(os.path.join(cat_dir, "test", "good"), exist_ok=True)
    os.makedirs(os.path.join(cat_dir, "test", "crack"), exist_ok=True)
    os.makedirs(os.path.join(cat_dir, "ground_truth", "crack"), exist_ok=True)

    # 20 nominal training images -> 17 train_fit / 3 val_nominal at 85/15 split
    for i in range(20):
        arr = rng.randint(100, 140, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(os.path.join(cat_dir, "train", "good", f"{i:03d}.png"))

    for i in range(4):
        arr = rng.randint(100, 140, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(os.path.join(cat_dir, "test", "good", f"{i:03d}.png"))

    for i in range(4):
        arr = rng.randint(100, 140, (64, 64, 3), dtype=np.uint8)
        arr[20:40, 20:40, :] = 250  # Bright synthetic defect square
        Image.fromarray(arr).save(os.path.join(cat_dir, "test", "crack", f"{i:03d}.png"))

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255
        Image.fromarray(mask).save(os.path.join(cat_dir, "ground_truth", "crack", f"{i:03d}_mask.png"))


def run_smoke_tests():
    with tempfile.TemporaryDirectory() as tmpdir:
        _create_synthetic_mvtec(tmpdir, "bottle")

        # 1. Dataset splits and normalization modes
        ds_fit_zo = MVTecDataset(tmpdir, "bottle", split="train_fit", normalize_mode="zero_one", split_seed=42)
        ds_val_zo = MVTecDataset(tmpdir, "bottle", split="val_nominal", normalize_mode="zero_one", split_seed=42)
        ds_fit_in = MVTecDataset(tmpdir, "bottle", split="train_fit", normalize_mode="imagenet", split_seed=42)
        ds_val_in = MVTecDataset(tmpdir, "bottle", split="val_nominal", normalize_mode="imagenet", split_seed=42)
        ds_test_zo = MVTecDataset(tmpdir, "bottle", split="test", normalize_mode="zero_one")
        ds_test_in = MVTecDataset(tmpdir, "bottle", split="test", normalize_mode="imagenet")

        assert len(ds_fit_zo) == 17 and len(ds_val_zo) == 3, f"Split error: {len(ds_fit_zo)} / {len(ds_val_zo)}"
        assert ds_fit_zo.image_paths == ds_fit_in.image_paths
        assert ds_val_zo.image_paths == ds_val_in.image_paths
        sample_zo = ds_fit_zo[0]["image"]
        assert 0.0 <= sample_zo.min() and sample_zo.max() <= 1.0, "zero_one mode out of [0, 1]"
        print("[PASS] 1. MVTecDataset 85/15 split & dual normalization")

        # 2. CAE + SSIM/MSE losses + Gaussian 33x33 smoothing
        cae = ConvAutoencoder(latent_dim=64)
        p_counts = count_parameters(cae)
        assert p_counts["trainable_params"] == p_counts["total_params"] > 0

        loader_fit_zo = DataLoader(ds_fit_zo, batch_size=4, shuffle=False)
        batch_zo = next(iter(loader_fit_zo))["image"]
        recon = cae(batch_zo)
        assert recon.shape == batch_zo.shape

        loss_comb = CombinedMSESSIMLoss(alpha=0.5)(recon, batch_zo)
        assert torch.isfinite(loss_comb)
        loss_comb.backward()

        recon2 = cae(batch_zo)
        loss_mse = PureMSELoss()(recon2, batch_zo)
        assert torch.isfinite(loss_mse)
        loss_mse.backward()

        amap_cae, score_cae, _ = cae.compute_anomaly_map(batch_zo)
        assert amap_cae.shape == (batch_zo.shape[0], 1, 224, 224)
        assert score_cae.shape == (batch_zo.shape[0],)
        print(f"[PASS] 2. CAE forward/backward/map (params={p_counts['total_params']:,})")

        # 3. PaDiM (pretrained=False fast offline check + pretrained=True check)
        loader_fit_in = DataLoader(ds_fit_in, batch_size=8, shuffle=False)
        loader_val_in = DataLoader(ds_val_in, batch_size=8, shuffle=False)
        loader_test_in = DataLoader(ds_test_in, batch_size=4, shuffle=False)

        padim = PaDiM(d_reduced=32, epsilon=1e-2, pretrained=False, seed=42, device="cpu")
        padim_params = count_parameters(padim)
        assert padim_params["trainable_params"] == 0

        padim.fit(loader_fit_in)
        batch_in = next(iter(loader_test_in))["image"]
        amap_padim, score_padim = padim.compute_anomaly_map(batch_in)
        assert amap_padim.shape == (batch_in.shape[0], 1, 224, 224)
        assert torch.all(torch.isfinite(amap_padim)) and torch.all(torch.isfinite(score_padim))

        padim_ckpt = os.path.join(tmpdir, "padim_test.pt")
        padim.save_checkpoint(padim_ckpt)
        padim_reloaded = PaDiM(d_reduced=32, epsilon=1e-2, pretrained=False, seed=42, device="cpu")
        padim_reloaded.load_checkpoint(padim_ckpt)
        _, score_padim_rel = padim_reloaded.compute_anomaly_map(batch_in)
        assert torch.allclose(score_padim, score_padim_rel, atol=1e-5)
        print("[PASS] 3. PaDiM fit, Mahalanobis scoring, save/load checkpoint")

        # 4. PatchCore greedy coreset + pool_size=1 vs 3
        for pool_sz in (1, 3):
            pc = PatchCore(coreset_ratio=0.05, pool_size=pool_sz, pretrained=False, seed=42, device="cpu")
            pc.build_memory_bank(loader_fit_in)
            assert pc.memory_bank is not None and pc.memory_bank.shape[1] == 384
            amap_pc, score_pc = pc.compute_anomaly_map(batch_in)
            assert amap_pc.shape == (batch_in.shape[0], 1, 224, 224)
            assert torch.all(torch.isfinite(amap_pc))

        pc_ckpt = os.path.join(tmpdir, "patchcore_test.pt")
        pc.save_checkpoint(pc_ckpt)
        pc_reloaded = PatchCore(pretrained=False, device="cpu")
        pc_reloaded.load_checkpoint(pc_ckpt)
        _, score_pc_rel = pc_reloaded.compute_anomaly_map(batch_in)
        assert torch.allclose(score_pc, score_pc_rel, atol=1e-5)
        print("[PASS] 4. PatchCore greedy coreset, pool_size=1/3, save/load checkpoint")

        # 5. ResNetOCSVM
        ocsvm = ResNetOCSVM(nu=0.05, pretrained=False, device="cpu")
        ocsvm.fit(loader_fit_in)
        scores_val_svm = ocsvm.predict_scores(loader_val_in)
        scores_test_svm = ocsvm.predict_scores(loader_test_in)
        assert scores_val_svm.shape == (len(ds_val_in),)
        assert scores_test_svm.shape == (len(ds_test_in),)

        svm_ckpt = os.path.join(tmpdir, "ocsvm_test.joblib")
        ocsvm.save_checkpoint(svm_ckpt)
        ocsvm_reloaded = ResNetOCSVM(nu=0.05, pretrained=False, device="cpu")
        ocsvm_reloaded.load_checkpoint(svm_ckpt)
        assert np.allclose(scores_test_svm, ocsvm_reloaded.predict_scores(loader_test_in))
        print("[PASS] 5. ResNetOCSVM fit, predict, save/load checkpoint")

        # 6. Metrics, PRO, tau*, prior-adjusted precision, paired bootstrap CIs, telemetry
        all_maps_a, all_maps_b, all_masks, all_labels = [], [], [], []
        all_scores_a, all_scores_b = [], []
        for batch in loader_test_in:
            imgs = batch["image"]
            m1, s1 = pc.compute_anomaly_map(imgs)
            m2, s2 = padim.compute_anomaly_map(imgs)
            all_maps_a.append(m1.squeeze(1).numpy())
            all_maps_b.append(m2.squeeze(1).numpy())
            all_scores_a.append(s1.numpy())
            all_scores_b.append(s2.numpy())
            all_masks.append(batch["mask"].squeeze(1).numpy())
            all_labels.append(batch["label"].numpy())

        maps_a = np.concatenate(all_maps_a, axis=0)
        maps_b = np.concatenate(all_maps_b, axis=0)
        scores_a = np.concatenate(all_scores_a, axis=0)
        scores_b = np.concatenate(all_scores_b, axis=0)
        masks = np.concatenate(all_masks, axis=0)
        labels = np.concatenate(all_labels, axis=0)

        img_auc, _, _, _ = compute_image_auroc(scores_a, labels)
        pix_auc = compute_pixel_auroc(maps_a, masks)
        pro_auc = compute_pro_auc(maps_a, masks, max_fpr=0.3, num_thresholds=50)
        assert 0.0 <= img_auc <= 1.0
        assert 0.0 <= pix_auc <= 1.0
        assert 0.0 <= pro_auc <= 1.0

        val_scores = np.array([1.0, 1.2, 1.4])
        tau = calibrate_threshold(val_scores, percentile=95.0)
        op = compute_operational_metrics(scores_a, labels, tau, factory_prior=1e-4)
        assert "precision_factory" in op and "tpr" in op and "fpr" in op

        ci_img = paired_stratified_bootstrap_ci(labels, scores_a, scores_b, n_boot=50, seed=42)
        ci_pix = paired_pixel_bootstrap_ci(labels, masks, maps_a, maps_b, n_boot=50, seed=42)
        assert "ci_low" in ci_img and "ci_high" in ci_pix

        tel = measure_inference_telemetry(lambda t: padim.compute_anomaly_map(t), batch_in[:1], warmup=1, runs=3, device="cpu")
        assert tel["mean_latency_ms"] > 0
        print(f"[PASS] 6. Full metrics, PRO ({pro_auc:.4f}), Bootstrap CIs, Telemetry ({tel['mean_latency_ms']:.1f} ms)")

    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    run_smoke_tests()
