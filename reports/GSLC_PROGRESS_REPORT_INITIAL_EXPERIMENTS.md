# DEEP LEARNING PROGRESS REPORT: INITIAL EXPERIMENTS
**Course:** COMP6826001 - Deep Learning (BINUS University)  
**Project Title:** Unsupervised Visual Anomaly Detection for Industrial Quality Inspection: Comparing Reconstruction and Pretrained Feature Modeling on MVTec AD  

**Proposed by:**
- Daryl Rafael Wiguna (2802409602)
- Khen Gracio Daely (2802475390)
- Kelvin Yohanes Justinus (2802447576)

---

## Introduction

### 1. Problem Statement
Manufacturing plants producing pharmaceutical glass vials, ceramic floor tiles, and threaded fasteners require strict visual inspection so defective parts never reach customers. Many assembly lines still rely on manual checks by human operators. Long shifts cause visual fatigue, concentration drops, and inconsistent rejection standards across inspectors.

Conventional supervised computer vision models, such as multi-class CNN classifiers or YOLO object detectors, struggle in mature factories because physical defects are rare (Bergmann et al., 2021). Gathering and labeling thousands of examples for every failure mode halts production and increases cost. Supervised detectors also assume a closed-world label space, so novel micro-scratches, chemical spots, or stripped threads unseen during training are routinely misclassified as normal.

Classical shallow anomaly detectors, such as One-Class SVM (Scholkopf et al., 2001) or Isolation Forest (Liu et al., 2008), are typically fitted on hand-engineered descriptors because shallow estimators degrade on high-dimensional raw pixels without feature extraction (Ruff et al., 2021). Unsupervised Deep Learning overcomes both constraints by learning only from defect-free images: Convolutional Autoencoders (CAE) learn nominal reconstruction (Bergmann et al., 2019b), while pretrained ResNet-18 models (He et al., 2016) power density modeling in PaDiM (Defard et al., 2021) and memory-bank retrieval in PatchCore (Roth et al., 2022). However, few studies compare all three paradigms together against a deep-feature classical baseline under an identical validation protocol with paired statistical tests across distinct industrial geometries.

### 2. Target User/Stakeholder
Primary target users are factory quality-control operators and production supervisors who need a rapid Automated Optical Inspection (AOI) aid. Through an interactive Streamlit web dashboard, operators inspect incoming product photos, verify PASS/REJECT decisions, adjust sensitivity thresholds, and examine heatmaps pinpointing suspicious surface areas. Broader stakeholders include manufacturing engineers evaluating deployment compute budgets on CPU hardware without GPUs. Because this is an academic prototype, initial usability testing will be conducted with 6 to 8 BINUS student peers and laboratory teaching assistants acting as simulated line operators.

### 3. Problem Objectives
1. Build a leakage-free unsupervised pipeline with a fixed 85/15 nominal split across bottle, tile, and screw categories.
2. Compare three deep anomaly architectures (CAE, PaDiM, PatchCore) and one classical baseline (OC-SVM on deep embeddings) using unified Gaussian smoothing and 95% paired bootstrap confidence intervals.
3. Measure real operational trade-offs, including Per-Region Overlap (PRO), factory-prior precision (0.01% defect rate), and Intel CPU inference latency.
4. Deploy all calibrated models into a Streamlit AOI prototype and evaluate usability via the System Usability Scale (SUS).

---

## Dataset and Data Preparation

### 1. Dataset Source and Characteristics
| Data Aspect | Description |
| :--- | :--- |
| Source | MVTec Anomaly Detection (MVTec AD) benchmark released by MVTec Software GmbH (https://www.mvtec.com/company/research/datasets/mvtec-ad) and mirrored on Kaggle (https://www.kaggle.com/datasets/ipythonx/mvtec-ad) under CC BY-NC-SA 4.0 (Bergmann et al., 2019a, 2021). |
| Selected Categories | Three domains: Bottle (`bottle`, rigid cylindrical glass containers, aligned), Tile (`tile`, glazed marble tiles, stochastic texture), and Screw (`screw`, threaded metal fasteners, random rotation). |
| Content & Labels | High-resolution PNG images (900x900 to 1024x1024 px). Training folders hold strictly defect-free items; test folders hold normal plus 13 defect classes with binary ground-truth masks. |

### 2. Dataset Distribution and Quality
| Category | Nominal Train | Test Good | Test Defect | Defect Sub-Types |
| :--- | :---: | :---: | :---: | :--- |
| Bottle | 209 | 20 | 63 | `broken_large`, `broken_small`, `contamination` (75.90% defective) |
| Tile | 230 | 33 | 84 | `crack`, `glue_strip`, `gray_stroke`, `oil`, `rough` (71.79% defective) |
| Screw | 320 | 41 | 119 | `manipulated_front`, `scratch_head`, `scratch_neck`, `thread_side`, `thread_top` (74.38% defective) |
| Total | 759 | 94 | 266 | 1,119 total images across 13 defect morphologies |

### 3. Data Preprocessing
Every image is resized to 224x224 pixels using bilinear interpolation, while binary ground-truth masks use nearest-neighbor resizing thresholded above 0.5. Two separate normalization streams are applied:
- **ResNet-18 Stream (OC-SVM, PaDiM, PatchCore):** ImageNet standardization (mean = `[0.485, 0.456, 0.406]`, std = `[0.229, 0.224, 0.225]`).
- **Autoencoder Stream (CAE):** Strictly `[0, 1]` scaling matching the Sigmoid output layer and SSIM `data_range = 1.0`.
No random training augmentation is applied so nominal alignment and surface textures remain unaltered.

### 4. Train / Validation / Test Split
Nominal training images are split deterministically with Seed 42 (`np.random.RandomState(42)`) into 85% Training Fit and 15% Nominal Validation Hold-Out.

| Category | Train Fit (85%) | Val Nominal (15%) | Test Good / Defect | Use of Partition |
| :--- | :---: | :---: | :---: | :--- |
| Bottle | 178 | 31 | 20 / 63 (83) | Fit models / early stop + tau* / final eval |
| Tile | 196 | 34 | 33 / 84 (117) | Fit models / early stop + tau* / final eval |
| Screw | 272 | 48 | 41 / 119 (160) | Fit models / early stop + tau* / final eval |

### 5. Dataset Limitations
- High artificial defect prevalence in MVTec test sets (71.79% to 75.90%) vs. factory defect rates near 0.01% (addressed via empirical FPR and factory-prior precision).
- Small nominal validation (31-48) and bottle test-good (20) sets, where 1 false alarm equals 5% FPR.
- Downsampling 1024x1024 screw captures to 224x224 shrinks tiny scratches to roughly 1-3 pixels.
- Unconstrained screw rotation penalizes position-locked Gaussian estimators like PaDiM.
- Clean studio lighting lacks conveyor vibration, glare, and illumination shifts found in live plants.

---

## Deep Learning Fundamentals and Model

### 1. Selected Architecture
All spatial anomaly maps are upsampled to 224x224, smoothed with a separable 2D Gaussian kernel (`sigma = 4.0`, `33x33`), and reduced via global spatial maximum `S = max M_smoothed(u,v)`.

| Role | Model | Params (Trainable) | Feature Dim / Latent | Reason for Selection |
| :--- | :--- | :---: | :---: | :--- |
| DL Proposed | PatchCore (ResNet-18) | 2.78 M (0) | L2+L3 (384-d, 10% coreset) | Rotation-invariant localization via nearest-neighbor lookup |
| DL Parametric | PaDiM (ResNet-18) | 2.78 M (0) | L1-L3 (448 -> 100-d) | Compact per-position Gaussian; tests aligned vs. rotated surfaces |
| DL Baseline | Conv Autoencoder (CAE) | 1.91 M (1.91 M) | Bottleneck 7x7xz (z=64) | From-scratch pixel reconstruction baseline |
| ML Baseline | One-Class SVM (RBF) | 11.18 M (0) | GAP 512-d vector | Evaluates shallow RBF boundary on pretrained ResNet-18 embeddings |
| Neg Control | Random-Init ResNet-18 | 2.78 M (0) | Unpretrained weights | Proves gains depend on ImageNet representation reuse |

OC-SVM, PaDiM, and PatchCore load ImageNet-1K ResNet-18 weights (1.28M natural images across 1,000 object classes; He et al., 2016) with all convolutional and BatchNorm layers strictly frozen (`requires_grad = False`).

### 2. Model Components & Why Selected
- **CAE Loss & Optimizer:** `L_CAE = 0.5 * MSE(x, x_hat) + 0.5 * (1 - SSIM(x, x_hat))` (Wang et al., 2004; Bergmann et al., 2019b), optimized via AdamW (`lr = 1e-3`, `wd = 1e-4`; Loshchilov & Hutter, 2019), batch size 16, up to 100 epochs (early stopping patience 10).
- **PaDiM & PatchCore:** Mahalanobis distance under regularized Gaussians `(Sigma + eps*I)^-1` (`D=100, eps=1e-2`) and Euclidean nearest-neighbor distance to a 10% 128-dim random-projected k-Center greedy coreset.

---

## Experimental Methodology & Initial Results

![Experimental Pipeline](assets/fig0_experimental_pipeline.png)

### Primary Multi-Category Benchmark (3-Seed Mean +- SD, T4 Fit Time, CPU Latency)

| Cat | Model | Image AUROC | Pixel AUROC | PRO (<=0.3) | TPR / FPR | Factory Prec (pi=0.01%) | Fit (T4) | CPU ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bottle | OC-SVM | 0.9905 | N/A | N/A | 0.984 / 0.100 | 0.10% | 7.8s | 112.2 |
| Bottle | CAE (C1) | 0.9066 +- 0.007 | 0.9062 +- 0.013 | 0.7067 +- 0.015 | 0.672 / 0.033 | 0.20% | 689.2s | 47.8 |
| Bottle | PaDiM (E6) | 0.9966 +- 0.001 | **0.9829 +- 0.001** | **0.9467 +- 0.004** | 1.000 / 0.067 | 0.15% | 102.9s | 202.4 |
| Bottle | **PatchCore** | **1.0000 +- 0.000** | 0.9812 +- 0.000 | 0.9297 +- 0.001 | 1.000 / 0.050 | **0.20%** | 12.2s | 339.8 |
| Tile | OC-SVM | 0.9780 | N/A | N/A | 0.881 / 0.030 | 0.29% | 8.4s | 121.9 |
| Tile | CAE (C1) | 0.7584 +- 0.094 | 0.5815 +- 0.065 | 0.4004 +- 0.010 | 0.183 / 0.010 | 0.18% | 299.0s | 46.2 |
| Tile | PaDiM (E6) | 0.9649 +- 0.003 | 0.9187 +- 0.011 | 0.7872 +- 0.012 | 0.766 / 0.020 | **0.38%** | 118.2s | 145.5 |
| Tile | **PatchCore** | **0.9957 +- 0.001** | **0.9349 +- 0.001** | **0.7959 +- 0.002** | 0.956 / 0.061 | 0.16% | 19.2s | 292.2 |
| Screw | OC-SVM | 0.5811 | N/A | N/A | 0.177 / 0.122 | 0.01% | 8.6s | 92.4 |
| Screw | CAE (C1) | 0.8404 +- 0.008 | 0.9828 +- 0.001 | 0.9152 +- 0.006 | 0.339 / 0.041 | 0.08% | 339.1s | 58.6 |
| Screw | PaDiM (E6) | 0.7517 +- 0.037 | 0.9775 +- 0.002 | 0.9048 +- 0.011 | 0.356 / 0.081 | 0.04% | 146.5s | 260.0 |
| Screw | **PatchCore** | **0.9439 +- 0.001** | **0.9897 +- 0.000** | **0.9455 +- 0.000** | 0.787 / 0.065 | **0.12%** | 21.3s | 483.5 |

![CAE Training and Validation Loss Curves](assets/fig1_cae_loss_curves.png)
![ROC Curves](assets/fig2_roc_curves_3cat.png)
![Score Distributions](assets/fig3_score_distributions_tau.png)
![Qualitative Heatmaps](assets/fig4_qualitative_heatmaps_3cat.png)
![Sensitivity Ablations](assets/fig5_sensitivity_ablations.png)

*(Full paired bootstrap CIs, all 18 Seed-42 CAE runs E1-E5, PaDiM/PatchCore sensitivity grids E7-E12, Experimental Procedure, Evaluation Metrics, Next Steps, AI Usage Log, and 12 APA 7th references are formatted in the compiled PDF `reports/GSLC_Progress_Report_Initial_Experiments.pdf`.)*

---

## AI Usage Log

| AI Tool | Purpose | How We Checked the Output |
| :--- | :--- | :--- |
| Antigravity / Gemini | Auditing methodology against data leakage, designing unified Gaussian smoothing and paired bootstrap evaluation, and building Colab benchmark scripts. | Verified 85/15 split counts (178/31, 196/34, 272/48), ran offline synthetic tests (`smoke_test.py`), and executed all 72 runs on Colab T4 GPU. |
| Antigravity / Gemini | Refactoring Streamlit UI inference utilities, CPU latency profiler, and drafting/formatting progress report text and tables. | Ran `test_app_inference.py` (3x4 + edge cases), `benchmark_cpu_latency.py` (< 483.5 ms), cross-checked every table metric against CSVs, and verified DOIs via web search. |

---

## References
1. Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2021). The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. *International Journal of Computer Vision*, 129(4), 1038-1059. https://doi.org/10.1007/s11263-020-01400-4
2. Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019a). MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 9584-9592). IEEE. https://doi.org/10.1109/CVPR.2019.00982
3. Bergmann, P., Lowe, S., Fauser, M., Sattlegger, D., & Steger, C. (2019b). Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders. In *Proceedings of the 14th International Joint Conference on Computer Vision, Imaging and Computer Graphics Theory and Applications (VISAPP)* (Vol. 5, pp. 372-380). SCITEPRESS. https://doi.org/10.5220/0007364503720380
4. Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester, & I. L. McClelland (Eds.), *Usability Evaluation in Industry* (pp. 189-194). Taylor & Francis.
5. Defard, T., Setkov, A., Loesch, A., & Audigier, R. (2021). PaDiM: A patch distribution modeling framework for anomaly detection and localization. In *Pattern Recognition. ICPR International Workshops and Challenges* (pp. 475-489). Springer. https://doi.org/10.1007/978-3-030-68799-1_35
6. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770-778). IEEE. https://doi.org/10.1109/CVPR.2016.90
7. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining (ICDM)* (pp. 413-422). IEEE. https://doi.org/10.1109/ICDM.2008.17
8. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1711.05101
9. Roth, K., Pemula, L., Zepeda, J., Scholkopf, B., Brox, T., & Gehler, P. (2022). Towards total recall in industrial anomaly detection. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 14298-14308). IEEE. https://doi.org/10.1109/CVPR52688.2022.01392
10. Ruff, L., Kauffmann, J. R., Vandermeulen, R. A., Montavon, G., Samek, W., Kloft, M., Dietterich, T. G., & Muller, K.-R. (2021). A unifying review of deep and shallow anomaly detection. *Proceedings of the IEEE*, 109(5), 756-795. https://doi.org/10.1109/JPROC.2021.3052449
11. Scholkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., & Williamson, R. C. (2001). Estimating the support of a high-dimensional distribution. *Neural Computation*, 13(7), 1443-1471. https://doi.org/10.1162/089976601750264965
12. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4), 600-612. https://doi.org/10.1109/TIP.2003.819861
