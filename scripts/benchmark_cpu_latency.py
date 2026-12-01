import glob
import os
import sys
import pandas as pd
from PIL import Image
import torch
import torchvision.transforms as transforms

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.autoencoder import ConvAutoencoder
from src.models.padim import PaDiM
from src.models.patchcore import PatchCore
from src.models.ocsvm import ResNetOCSVM
from src.utils.metrics import measure_inference_telemetry, count_parameters


SAMPLE_DIRS = {
    "bottle": os.path.join("data", "test_samples"),
    "tile": os.path.join("data", "test_samples_tile"),
    "screw": os.path.join("data", "test_samples_screw"),
}


def _pick_sample_image(cat: str) -> Image.Image:
    files = sorted(glob.glob(os.path.join(SAMPLE_DIRS[cat], "*", "*.png")))
    if not files:
        raise FileNotFoundError(f"No PNG sample images found in {SAMPLE_DIRS[cat]}")
    return Image.open(files[0]).convert("RGB")


def main():
    tf_imagenet = transforms.Compose([
        transforms.Resize((224, 224), Image.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tf_zero_one = transforms.Compose([
        transforms.Resize((224, 224), Image.BILINEAR),
        transforms.ToTensor(),
    ])

    rows = []
    ckpt_dir = os.path.join("data", "checkpoints")

    for cat in ["bottle", "tile", "screw"]:
        pil_img = _pick_sample_image(cat)
        x_in = tf_imagenet(pil_img).unsqueeze(0)
        x_zo = tf_zero_one(pil_img).unsqueeze(0)

        # 1. PatchCore
        pc = PatchCore(coreset_ratio=0.10, pool_size=3, device="cpu")
        pc.load_checkpoint(os.path.join(ckpt_dir, f"patchcore_{cat}_memory.pt"))
        tel_pc = measure_inference_telemetry(lambda t: pc.compute_anomaly_map(t), x_in, warmup=3, runs=15, device="cpu")
        rows.append({"category": cat, "model": "PatchCore", **tel_pc, **count_parameters(pc)})

        # 2. PaDiM
        padim = PaDiM(d_reduced=100, epsilon=1e-2, device="cpu")
        padim.load_checkpoint(os.path.join(ckpt_dir, f"padim_{cat}.pt"))
        tel_padim = measure_inference_telemetry(lambda t: padim.compute_anomaly_map(t), x_in, warmup=3, runs=15, device="cpu")
        rows.append({"category": cat, "model": "PaDiM", **tel_padim, **count_parameters(padim)})

        # 3. CAE
        cae = ConvAutoencoder(latent_dim=64).to("cpu")
        cae.load_state_dict(torch.load(os.path.join(ckpt_dir, f"cae_{cat}.pth"), map_location="cpu", weights_only=True))
        cae.eval()
        tel_cae = measure_inference_telemetry(lambda t: cae.compute_anomaly_map(t), x_zo, warmup=3, runs=15, device="cpu")
        rows.append({"category": cat, "model": "CAE", **tel_cae, **count_parameters(cae)})

        # 4. OC-SVM
        svm = ResNetOCSVM(nu=0.05, device="cpu")
        svm.load_checkpoint(os.path.join(ckpt_dir, f"ocsvm_{cat}.joblib"))
        tel_svm = measure_inference_telemetry(lambda t: svm.predict_scores_from_tensor(t), x_in, warmup=3, runs=15, device="cpu")
        rows.append({"category": cat, "model": "OC-SVM", **tel_svm, **count_parameters(svm)})

    df = pd.DataFrame(rows)
    out_csv = os.path.join("reports", "results", "cpu_latency_benchmark.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved CPU telemetry benchmark to: {out_csv}\n")
    print(df.to_string(index=False))

    max_ms = df["mean_latency_ms"].max()
    print(f"\nMax mean CPU latency across all models/categories: {max_ms:.2f} ms (Target < 1500 ms)")


if __name__ == "__main__":
    main()
