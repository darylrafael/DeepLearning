import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _draw_box(ax, x, y, w, h, title, lines, header_color="#1B365D", fill_color="#F7F9FC", border_color="#3B5B8C"):
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fill_color, edgecolor=border_color, linewidth=1.3, zorder=2
    )
    ax.add_patch(outer)

    header_h = min(0.068, h * 0.28)
    header = FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=header_color, edgecolor=border_color, linewidth=1.0, zorder=3
    )
    ax.add_patch(header)

    ax.text(
        x + w / 2.0, y + h - header_h / 2.0, title,
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=4
    )

    body_text = "\n".join(lines)
    ax.text(
        x + w / 2.0, y + (h - header_h) / 2.0, body_text,
        ha="center", va="center", fontsize=7.5, color="#1A1A1A", linespacing=1.35, zorder=4
    )


def _draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#2B4C7E", lw=1.5),
        zorder=5
    )


def main():
    fig, ax = plt.subplots(figsize=(14, 5.8), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Column 1: Dataset Input
    _draw_box(
        ax, 0.018, 0.14, 0.185, 0.72,
        "1. MVTec AD Input",
        [
            "3 Industrial Domains",
            "(1,119 Total Images):",
            "",
            "Bottle (Aligned Cylinder):",
            "209 train | 83 test",
            "",
            "Tile (Stochastic Marble):",
            "230 train | 117 test",
            "",
            "Screw (Rotated Metal):",
            "320 train | 160 test",
            "",
            "Pixel Masks (0/1 GT)"
        ],
        header_color="#1F4E79", fill_color="#F4F8FB"
    )

    # Column 2: Split & Dual Preprocessing
    _draw_box(
        ax, 0.238, 0.54, 0.195, 0.32,
        "2A. Leakage-Free Split",
        [
            "Nominal Train Only (Seed 42):",
            "85% Train Fit (178 / 196 / 272)",
            "15% Val Nominal (31 / 34 / 48)",
            "Test Set Isolated Until Eval"
        ],
        header_color="#2E6B62", fill_color="#F4FAF8"
    )
    _draw_box(
        ax, 0.238, 0.14, 0.195, 0.33,
        "2B. Dual Preprocessing",
        [
            "Resize to 224 x 224 px",
            "Masks: Nearest > 0.5",
            "",
            "CAE Stream: [0, 1] scale",
            "ResNet-18 Stream: ImageNet",
            "(No random augmentation)"
        ],
        header_color="#2E6B62", fill_color="#F4FAF8"
    )

    # Column 3: Models
    _draw_box(
        ax, 0.468, 0.695, 0.225, 0.165,
        "OC-SVM (Classical Baseline)",
        ["Frozen ResNet-18 GAP (512-d)", "StandardScaler + RBF (nu=0.05)", "Image Score Only"],
        header_color="#5B6770", fill_color="#F7F8F9"
    )
    _draw_box(
        ax, 0.468, 0.510, 0.225, 0.165,
        "Conv Autoencoder (Baseline)",
        ["Symmetric 5-Stage Conv/Deconv", "z=64, AdamW 1e-3, MSE+SSIM", "24 Runs (Patience 10, Max 100 ep)"],
        header_color="#2A5C8A", fill_color="#F5F8FC"
    )
    _draw_box(
        ax, 0.468, 0.325, 0.225, 0.165,
        "PaDiM (Parametric)",
        ["Frozen ResNet-18 L1-L3 (D=100)", "Per-Pixel N(mu, Sigma + eps*I)", "Mahalanobis Distance"],
        header_color="#2A5C8A", fill_color="#F5F8FC"
    )
    _draw_box(
        ax, 0.468, 0.140, 0.225, 0.165,
        "PatchCore (Proposed)",
        ["Frozen ResNet-18 L2-L3 + 3x3 Pool", "10% k-Center Greedy Coreset", "Euclidean Nearest Neighbor"],
        header_color="#8C2D2D", fill_color="#FCF5F5"
    )

    # Column 4: Standardized Scoring & Evaluation
    _draw_box(
        ax, 0.728, 0.54, 0.254, 0.32,
        "4. Unified Scoring & Calibration",
        [
            "Upsample Anomaly Maps -> 224x224",
            "Gaussian Smooth (sigma=4, 33x33)",
            "Score S = max_{(u,v)} M_smoothed",
            "tau* = 95th Pct on Val Nominal"
        ],
        header_color="#4A3F6B", fill_color="#F8F6FC"
    )
    _draw_box(
        ax, 0.728, 0.14, 0.254, 0.33,
        "5. Statistical & Edge Evaluation",
        [
            "Image AUROC, Pixel AUROC, PRO<=0.3",
            "95% Paired Stratified Bootstrap CI",
            "Factory Precision (pi = 0.01%)",
            "T4 GPU Fit Time & Intel CPU ms",
            "Streamlit AOI App + SUS Protocol"
        ],
        header_color="#4A3F6B", fill_color="#F8F6FC"
    )

    # Connecting arrows
    _draw_arrow(ax, 0.203, 0.68, 0.238, 0.70)
    _draw_arrow(ax, 0.203, 0.32, 0.238, 0.30)
    _draw_arrow(ax, 0.335, 0.54, 0.335, 0.47)

    for y_target in [0.777, 0.592, 0.407, 0.222]:
        _draw_arrow(ax, 0.433, 0.48, 0.468, y_target)
        _draw_arrow(ax, 0.693, y_target, 0.728, 0.68)

    _draw_arrow(ax, 0.855, 0.54, 0.855, 0.47)

    out_path = os.path.join("reports", "assets", "fig0_experimental_pipeline.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved pipeline diagram to: {out_path}")


if __name__ == "__main__":
    main()
