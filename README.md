# Unsupervised Visual Anomaly Detection for Industrial Quality Inspection (MVTec AD)

**Course:** COMP6826001 - Deep Learning (BINUS University)  
**Group Members:**
- Daryl Rafael Wiguna (`2802409602`)
- Khen Gracio Daely (`2802475390`)
- Kelvin Yohanes Justinus (`2802447576`)

## Repository Structure

```
├── app/
│   ├── app.py                   # Streamlit AOI Workstation UI (Bottle, Tile, Screw x 4 models)
│   └── inference_utils.py       # Dual preprocessing, model loading, visualization, edge guards
├── data/
│   ├── test_samples/            # Sample test images (bottle) for local Streamlit conveyor demo
│   ├── test_samples_tile/       # Sample test images (tile)
│   └── test_samples_screw/      # Sample test images (screw)
├── notebooks/
│   └── 01_colab_master_benchmark.ipynb  # Complete 72-run Google Colab T4 benchmark + Bootstrap CIs
├── reports/
│   ├── assets/                  # 300-DPI benchmark plots & experimental pipeline diagram
│   ├── results/                 # Raw CSV metrics, Bootstrap CIs, CPU telemetry, 24 CAE loss logs
│   ├── GSLC_PROGRESS_REPORT_INITIAL_EXPERIMENTS.md
│   ├── GSLC_Progress_Report_Initial_Experiments.pdf
│   └── generate_progress_report_pdf.py
├── scripts/
│   ├── smoke_test.py            # Offline unit test suite across all models & metrics
│   ├── benchmark_cpu_latency.py # Local Intel CPU latency and peak RSS benchmark
│   ├── test_app_inference.py    # Automated 3x4 UI inference & edge-case test suite
│   ├── generate_pipeline_diagram.py
│   └── analyze_sus.py           # System Usability Scale (SUS) + 95% t-CI analyzer
├── src/
│   ├── data/mvtec.py            # Deterministic 85/15 Seed 42 split & dual normalization
│   ├── models/
│   │   ├── ocsvm.py             # Frozen ResNet-18 GAP + RBF One-Class SVM baseline
│   │   ├── autoencoder.py       # 5-stage ConvAutoencoder + MSE/SSIM loss objectives
│   │   ├── padim.py             # PaDiM multivariate Gaussian density modeling
│   │   └── patchcore.py         # PatchCore with k-Center greedy coreset subsampling
│   └── utils/
│       ├── metrics.py           # AUROC, PRO (<=0.3), tau*, Bootstrap CIs, Telemetry
│       └── smoothing.py         # Separable 2D Gaussian smoothing (sigma=4.0, k=33x33)
└── user_testing/
    ├── informed_consent.md
    ├── testing_protocol.md
    └── sus_results_template.csv
```

## Reproducing Experiments (Google Colab T4 GPU)

1. Zip `src/` and `requirements.txt` (or use `colab_src_upload.zip`) and upload to Google Drive under `MyDrive/DeepLearningAOL/`.
2. Open [notebooks/01_colab_master_benchmark.ipynb](notebooks/01_colab_master_benchmark.ipynb) in Google Colab with **T4 GPU** runtime.
3. Run Cells 1 to 5 sequentially. Dataset MVTec AD downloads automatically via `kagglehub`, all 72 experimental runs checkpoint to Drive, and results are exported to `reports/results/` and `reports/assets/`.

## Running Locally

Install dependencies:
```bash
pip install -r requirements.txt
```

Run offline verification tests:
```bash
python scripts/smoke_test.py
```

Run the interactive AOI workstation (requires trained model checkpoints extracted into `data/checkpoints/`):
```bash
streamlit run app/app.py
```
