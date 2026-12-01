import json
import os


def _make_code_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _make_md_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


CELL_INTRO_MD = r"""# MVTec AD Unsupervised Anomaly Detection — Master Benchmark Notebook
**Project:** Unsupervised Visual Anomaly Detection for Industrial Quality Inspection (`bottle`, `tile`, `screw`)  
**Models:** One-Class SVM (Baseline), Convolutional Autoencoder (CAE, 24 unique runs), PaDiM, and PatchCore  
**Workflow:** All results, checkpoints, histories, and figures auto-save to Google Drive (`/content/drive/MyDrive/DeepLearningAOL`) with automatic resume support if Colab disconnects.

### Panduan Menjalankan (Klik Berurutan Cell 1 -> Cell 5):
1. Pastikan **Runtime -> Change runtime type -> T4 GPU**.
2. Upload file `colab_src_upload.zip` ke Google Drive di folder `MyDrive/DeepLearningAOL/` sebelum menjalankan Cell 1 (atau upload saat diminta).
3. Dataset MVTec AD diunduh otomatis via `kagglehub` (siapkan token `KGAT_...` jika diminta login).
"""

CELL_1_SETUP = r"""# ==============================================================================
# CELL 1: MOUNT GOOGLE DRIVE, UNZIP PROJECT SRC, & DOWNLOAD MVTEC AD DATASET
# ==============================================================================
import os
import sys
import zipfile
import shutil
import torch
from google.colab import drive, files

drive.mount('/content/drive')

DRIVE_ROOT = '/content/drive/MyDrive/DeepLearningAOL'
os.makedirs(DRIVE_ROOT, exist_ok=True)
CKPT_DIR = os.path.join(DRIVE_ROOT, 'checkpoints')
RES_DIR = os.path.join(DRIVE_ROOT, 'results')
HIST_DIR = os.path.join(RES_DIR, 'cae_histories')
RAW_DIR = os.path.join(RES_DIR, 'raw_predictions')
FIG_DIR = os.path.join(DRIVE_ROOT, 'figures')
SCREW_SAMPLES_DIR = os.path.join(DRIVE_ROOT, 'test_samples_screw')

for d in [CKPT_DIR, RES_DIR, HIST_DIR, RAW_DIR, FIG_DIR, SCREW_SAMPLES_DIR]:
    os.makedirs(d, exist_ok=True)

PROJECT_DIR = '/content/project'
os.makedirs(PROJECT_DIR, exist_ok=True)

zip_in_drive = os.path.join(DRIVE_ROOT, 'colab_src_upload.zip')
if not os.path.exists(zip_in_drive):
    print('File colab_src_upload.zip belum ditemukan di Google Drive:', zip_in_drive)
    print('Silakan upload colab_src_upload.zip sekarang:')
    uploaded = files.upload()
    for fname in uploaded.keys():
        shutil.move(fname, zip_in_drive)
        break

with zipfile.ZipFile(zip_in_drive, 'r') as zf:
    zf.extractall(PROJECT_DIR)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

print('Project src siap di:', PROJECT_DIR)
print('GPU available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')

# Download MVTec AD via kagglehub (supports KGAT_... KAGGLE_API_TOKEN without legacy kaggle.json)
DATA_ROOT = '/content/mvtec_ad'
if not (os.path.exists(os.path.join(DATA_ROOT, 'bottle', 'train', 'good')) and
        os.path.exists(os.path.join(DATA_ROOT, 'tile', 'train', 'good')) and
        os.path.exists(os.path.join(DATA_ROOT, 'screw', 'train', 'good'))):
    !pip install -q kagglehub
    import getpass
    import kagglehub

    try:
        dl_path = kagglehub.dataset_download('ipythonx/mvtec-ad')
    except Exception:
        if not os.environ.get('KAGGLE_API_TOKEN'):
            os.environ['KAGGLE_API_TOKEN'] = getpass.getpass('Paste Kaggle API Token (KGAT_...) lalu tekan Enter: ').strip()
        dl_path = kagglehub.dataset_download('ipythonx/mvtec-ad')

    found_root = None
    for root, dirs, _ in os.walk(dl_path):
        if 'bottle' in dirs and 'tile' in dirs and 'screw' in dirs:
            found_root = root
            break
    assert found_root is not None, f'Kategori bottle/tile/screw tidak ditemukan di {dl_path}'

    if os.path.islink(DATA_ROOT):
        os.unlink(DATA_ROOT)
    elif os.path.isdir(DATA_ROOT) and not os.listdir(DATA_ROOT):
        os.rmdir(DATA_ROOT)

    if not os.path.exists(DATA_ROOT):
        os.symlink(found_root, DATA_ROOT)
    else:
        DATA_ROOT = found_root

# Verify final structure
for cat in ['bottle', 'tile', 'screw']:
    assert os.path.exists(os.path.join(DATA_ROOT, cat, 'train', 'good')), f'Missing {cat}'
print('Dataset MVTec AD siap untuk kategori: bottle, tile, screw di', DATA_ROOT)
"""

CELL_2_PILOT = r"""# ==============================================================================
# CELL 2: PILOT CHECK — DATA SPLIT VERIFICATION & MODEL PARAMETER AUDIT
# ==============================================================================
import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.mvtec import MVTecDataset
from src.models.autoencoder import ConvAutoencoder
from src.models.padim import PaDiM
from src.models.patchcore import PatchCore
from src.models.ocsvm import ResNetOCSVM
from src.utils.metrics import count_parameters

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CATEGORIES = ['bottle', 'tile', 'screw']

split_rows = []
for cat in CATEGORIES:
    ds_fit = MVTecDataset(DATA_ROOT, cat, split='train_fit', normalize_mode='imagenet', split_seed=42)
    ds_val = MVTecDataset(DATA_ROOT, cat, split='val_nominal', normalize_mode='imagenet', split_seed=42)
    ds_test = MVTecDataset(DATA_ROOT, cat, split='test', normalize_mode='imagenet')
    test_labels = np.array(ds_test.labels)
    n_good = int((test_labels == 0).sum())
    n_def = int((test_labels == 1).sum())
    split_rows.append({
        'category': cat,
        'train_fit_85pct': len(ds_fit),
        'val_nominal_15pct': len(ds_val),
        'test_total': len(ds_test),
        'test_good': n_good,
        'test_defect': n_def,
        'defect_prevalence_pct': round(100.0 * n_def / len(ds_test), 2),
    })

df_splits = pd.DataFrame(split_rows)
df_splits.to_csv(os.path.join(RES_DIR, 'dataset_splits.csv'), index=False)
print('=== DATASET SPLIT AUDIT (SEED 42) ===')
display(df_splits)

# Verify exact parameter counts for all architectures
param_rows = []
for z in [32, 64, 128]:
    m = ConvAutoencoder(latent_dim=z)
    c = count_parameters(m)
    param_rows.append({'model': f'CAE (z={z})', **c})

for name, m in [
    ('PaDiM (ResNet-18, frozen)', PaDiM(d_reduced=100, device='cpu')),
    ('PatchCore (ResNet-18, frozen)', PatchCore(coreset_ratio=0.10, device='cpu')),
    ('One-Class SVM (ResNet-18 GAP, frozen)', ResNetOCSVM(nu=0.05, device='cpu')),
]:
    c = count_parameters(m)
    param_rows.append({'model': name, **c})

df_params = pd.DataFrame(param_rows)
df_params.to_csv(os.path.join(RES_DIR, 'model_params.csv'), index=False)
print('\n=== MODEL PARAMETER AUDIT ===')
display(df_params)

# Copy 15 representative screw test samples (5 good + 10 defects across types) for local Streamlit UI
if len(os.listdir(SCREW_SAMPLES_DIR)) == 0:
    screw_test_dir = os.path.join(DATA_ROOT, 'screw', 'test')
    good_files = sorted([f for f in os.listdir(os.path.join(screw_test_dir, 'good')) if f.endswith('.png')])[:5]
    os.makedirs(os.path.join(SCREW_SAMPLES_DIR, 'good'), exist_ok=True)
    for fname in good_files:
        shutil.copyfile(os.path.join(screw_test_dir, 'good', fname), os.path.join(SCREW_SAMPLES_DIR, 'good', fname))
    defect_dirs = sorted([d for d in os.listdir(screw_test_dir) if d != 'good' and os.path.isdir(os.path.join(screw_test_dir, d))])
    for d in defect_dirs:
        os.makedirs(os.path.join(SCREW_SAMPLES_DIR, d), exist_ok=True)
        d_files = sorted([f for f in os.listdir(os.path.join(screw_test_dir, d)) if f.endswith('.png')])[:2]
        for fname in d_files:
            shutil.copyfile(os.path.join(screw_test_dir, d, fname), os.path.join(SCREW_SAMPLES_DIR, d, fname))
    print('Sample screw untuk Streamlit UI berhasil disalin ke:', SCREW_SAMPLES_DIR)
"""

CELL_3_FEATURE_MODELS = r"""# ==============================================================================
# CELL 3: OC-SVM, PADIM, PATCHCORE & SENSITIVITY + NEGATIVE CONTROL ABLATIONS
# ==============================================================================
import time
import gc
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.mvtec import MVTecDataset
from src.models.padim import PaDiM
from src.models.patchcore import PatchCore
from src.models.ocsvm import ResNetOCSVM
from src.utils.metrics import (
    compute_image_auroc,
    compute_pixel_auroc,
    compute_pro_auc,
    calibrate_threshold,
    compute_operational_metrics,
    count_parameters,
    measure_inference_telemetry,
)

RESULTS_FEAT_CSV = os.path.join(RES_DIR, 'feature_models_results.csv')
THRESHOLDS_JSON = os.path.join(RES_DIR, 'thresholds.json')

existing_df = pd.read_csv(RESULTS_FEAT_CSV) if os.path.exists(RESULTS_FEAT_CSV) else pd.DataFrame()
completed_ids = set(existing_df['run_id'].tolist()) if not existing_df.empty else set()
thresholds = json.load(open(THRESHOLDS_JSON)) if os.path.exists(THRESHOLDS_JSON) else {}


def _eval_spatial_model(model, loader_val, loader_test, device):
    val_scores = []
    with torch.no_grad():
        for b in loader_val:
            _, sc = model.compute_anomaly_map(b['image'].to(device))
            val_scores.append(sc.cpu().numpy())
    val_scores = np.concatenate(val_scores, axis=0)

    test_scores, test_maps, test_masks, test_labels = [], [], [], []
    with torch.no_grad():
        for b in loader_test:
            amap, sc = model.compute_anomaly_map(b['image'].to(device))
            test_scores.append(sc.cpu().numpy())
            test_maps.append(amap.squeeze(1).cpu().numpy())
            test_masks.append(b['mask'].squeeze(1).cpu().numpy())
            test_labels.append(b['label'].numpy())

    test_scores = np.concatenate(test_scores, axis=0)
    test_maps = np.concatenate(test_maps, axis=0)
    test_masks = np.concatenate(test_masks, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    img_auc, _, _, _ = compute_image_auroc(test_scores, test_labels)
    pix_auc = compute_pixel_auroc(test_maps, test_masks)
    pro_auc = compute_pro_auc(test_maps, test_masks, max_fpr=0.3, num_thresholds=200)
    tau = calibrate_threshold(val_scores, percentile=95.0)
    op = compute_operational_metrics(test_scores, test_labels, tau, factory_prior=1e-4)

    sample_in = next(iter(loader_test))['image'][:1].to(device)
    tel = measure_inference_telemetry(lambda x: model.compute_anomaly_map(x), sample_in, warmup=3, runs=15, device=device)

    return {
        'val_scores': val_scores,
        'test_scores': test_scores,
        'test_maps': test_maps,
        'test_masks': test_masks,
        'test_labels': test_labels,
        'image_auroc': img_auc,
        'pixel_auroc': pix_auc,
        'pro_auc': pro_auc,
        **op,
        'gpu_latency_ms': tel['mean_latency_ms'],
        'gpu_peak_mb': tel['peak_mem_mb'],
    }


def _append_row(row_dict):
    global existing_df
    existing_df = pd.concat([existing_df, pd.DataFrame([row_dict])], ignore_index=True)
    existing_df.to_csv(RESULTS_FEAT_CSV, index=False)


def _save_thresholds():
    with open(THRESHOLDS_JSON, 'w') as f:
        json.dump(thresholds, f, indent=2)


for cat in ['bottle', 'tile', 'screw']:
    cat_raw_dir = os.path.join(RAW_DIR, cat)
    os.makedirs(cat_raw_dir, exist_ok=True)

    ds_fit = MVTecDataset(DATA_ROOT, cat, split='train_fit', normalize_mode='imagenet', split_seed=42)
    ds_val = MVTecDataset(DATA_ROOT, cat, split='val_nominal', normalize_mode='imagenet', split_seed=42)
    ds_test = MVTecDataset(DATA_ROOT, cat, split='test', normalize_mode='imagenet')

    loader_fit = DataLoader(ds_fit, batch_size=32, shuffle=False, num_workers=2)
    loader_val = DataLoader(ds_val, batch_size=32, shuffle=False, num_workers=2)
    loader_test = DataLoader(ds_test, batch_size=32, shuffle=False, num_workers=2)

    # Save category ground truth labels & masks once
    gt_path = os.path.join(cat_raw_dir, 'ground_truth.npz')
    if not os.path.exists(gt_path):
        all_masks = np.stack([ds_test[i]['mask'].squeeze(0).numpy().astype(np.uint8) for i in range(len(ds_test))])
        np.savez_compressed(gt_path, labels=np.array(ds_test.labels, dtype=np.int64), masks=all_masks, defect_types=np.array(ds_test.defect_types))

    # 1. Classical Baseline: OC-SVM on ResNet-18 GAP embeddings
    run_id = f'{cat}_ocsvm_default_seed42'
    if run_id not in completed_ids:
        t0 = time.perf_counter()
        svm = ResNetOCSVM(nu=0.05, kernel='rbf', pretrained=True, device=DEVICE)
        svm.fit(loader_fit)
        fit_s = time.perf_counter() - t0
        val_sc = svm.predict_scores(loader_val)
        test_sc = svm.predict_scores(loader_test)
        test_lbl = np.array(ds_test.labels, dtype=np.int64)
        img_auc, _, _, _ = compute_image_auroc(test_sc, test_lbl)
        tau = calibrate_threshold(val_sc, 95.0)
        op = compute_operational_metrics(test_sc, test_lbl, tau, factory_prior=1e-4)
        sample_in = next(iter(loader_test))['image'][:1].to(DEVICE)
        tel = measure_inference_telemetry(lambda x: svm.predict_scores_from_tensor(x), sample_in, warmup=3, runs=15, device=DEVICE)

        svm.save_checkpoint(os.path.join(CKPT_DIR, f'ocsvm_{cat}.joblib'))
        np.savez_compressed(os.path.join(cat_raw_dir, 'ocsvm_default_seed42.npz'), val_scores=val_sc, test_scores=test_sc, test_labels=test_lbl)
        thresholds.setdefault(cat, {})['ocsvm'] = float(tau)
        _save_thresholds()
        _append_row({
            'run_id': run_id, 'category': cat, 'model': 'OC-SVM', 'scenario': 'Classical Baseline',
            'seed': 42, 'pretrained': True, 'hyperparam': 'nu=0.05, RBF',
            'image_auroc': img_auc, 'pixel_auroc': np.nan, 'pro_auc': np.nan,
            **op, 'fit_time_s': fit_s, 'gpu_latency_ms': tel['mean_latency_ms'], 'gpu_peak_mb': tel['peak_mem_mb'],
            **count_parameters(svm),
        })
        completed_ids.add(run_id)
        print(f'[DONE] {run_id}: Image AUROC={img_auc:.4f}')

    # 2. PaDiM Scenarios: Default (3 seeds) + B.1 eps + B.2 D + D.1 Random Init
    padim_configs = [
        ('padim_default_seed42', 'Default (D=100, eps=1e-2)', 100, 1e-2, True, 42, True),
        ('padim_default_seed43', 'Default (3-Seed Eval)', 100, 1e-2, True, 43, False),
        ('padim_default_seed44', 'Default (3-Seed Eval)', 100, 1e-2, True, 44, False),
        ('padim_B1_eps1e-1_seed42', 'B.1 Regularization (eps=1e-1)', 100, 1e-1, True, 42, False),
        ('padim_B1_eps1e-3_seed42', 'B.1 Regularization (eps=1e-3)', 100, 1e-3, True, 42, False),
        ('padim_B2_D50_seed42', 'B.2 Dimensionality (D=50)', 50, 1e-2, True, 42, False),
        ('padim_B2_D200_seed42', 'B.2 Dimensionality (D=200)', 200, 1e-2, True, 42, False),
        ('padim_D1_random_seed42', 'D.1 Negative Control (Random Init)', 100, 1e-2, False, 42, False),
    ]
    for cfg_name, scen_desc, d_red, eps, pretr, seed, is_primary in padim_configs:
        run_id = f'{cat}_{cfg_name}'
        if run_id in completed_ids:
            continue
        t0 = time.perf_counter()
        model = PaDiM(d_reduced=d_red, epsilon=eps, pretrained=pretr, seed=seed, device=DEVICE)
        model.fit(loader_fit)
        fit_s = time.perf_counter() - t0
        res = _eval_spatial_model(model, loader_val, loader_test, DEVICE)

        if is_primary:
            model.save_checkpoint(os.path.join(CKPT_DIR, f'padim_{cat}.pt'))
            thresholds.setdefault(cat, {})['padim'] = float(res['threshold'])
            _save_thresholds()
            np.savez_compressed(
                os.path.join(cat_raw_dir, 'padim_default_seed42.npz'),
                val_scores=res['val_scores'], test_scores=res['test_scores'],
                test_labels=res['test_labels'], test_maps=res['test_maps'].astype(np.float32)
            )
        else:
            np.savez_compressed(
                os.path.join(cat_raw_dir, f'{cfg_name}.npz'),
                val_scores=res['val_scores'], test_scores=res['test_scores'], test_labels=res['test_labels']
            )

        _append_row({
            'run_id': run_id, 'category': cat, 'model': 'PaDiM', 'scenario': scen_desc,
            'seed': seed, 'pretrained': pretr, 'hyperparam': f'D={d_red}, eps={eps}',
            'image_auroc': res['image_auroc'], 'pixel_auroc': res['pixel_auroc'], 'pro_auc': res['pro_auc'],
            'threshold': res['threshold'], 'tpr': res['tpr'], 'fpr': res['fpr'],
            'precision_test': res['precision_test'], 'f1_test': res['f1_test'], 'precision_factory': res['precision_factory'],
            'fit_time_s': fit_s, 'gpu_latency_ms': res['gpu_latency_ms'], 'gpu_peak_mb': res['gpu_peak_mb'],
            **count_parameters(model),
        })
        completed_ids.add(run_id)
        print(f'[DONE] {run_id}: Img={res["image_auroc"]:.4f} | Pix={res["pixel_auroc"]:.4f} | PRO={res["pro_auc"]:.4f}')
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. PatchCore Scenarios: Default (3 seeds) + C.1 Coreset + C.2 Pooling + D.1 Random Init
    pc_configs = [
        ('patchcore_default_seed42', 'Default (10%, 3x3)', 0.10, 3, True, 42, True),
        ('patchcore_default_seed43', 'Default (3-Seed Eval)', 0.10, 3, True, 43, False),
        ('patchcore_default_seed44', 'Default (3-Seed Eval)', 0.10, 3, True, 44, False),
        ('patchcore_C1_ratio0.01_seed42', 'C.1 Coreset Density (1%)', 0.01, 3, True, 42, False),
        ('patchcore_C1_ratio0.05_seed42', 'C.1 Coreset Density (5%)', 0.05, 3, True, 42, False),
        ('patchcore_C2_pool1x1_seed42', 'C.2 Spatial Pooling (1x1)', 0.10, 1, True, 42, False),
        ('patchcore_D1_random_seed42', 'D.1 Negative Control (Random Init)', 0.10, 3, False, 42, False),
    ]
    for cfg_name, scen_desc, ratio, pool_sz, pretr, seed, is_primary in pc_configs:
        run_id = f'{cat}_{cfg_name}'
        if run_id in completed_ids:
            continue
        t0 = time.perf_counter()
        model = PatchCore(coreset_ratio=ratio, pool_size=pool_sz, pretrained=pretr, seed=seed, device=DEVICE)
        model.build_memory_bank(loader_fit)
        fit_s = time.perf_counter() - t0
        res = _eval_spatial_model(model, loader_val, loader_test, DEVICE)

        if is_primary:
            model.save_checkpoint(os.path.join(CKPT_DIR, f'patchcore_{cat}_memory.pt'))
            thresholds.setdefault(cat, {})['patchcore'] = float(res['threshold'])
            _save_thresholds()
            np.savez_compressed(
                os.path.join(cat_raw_dir, 'patchcore_default_seed42.npz'),
                val_scores=res['val_scores'], test_scores=res['test_scores'],
                test_labels=res['test_labels'], test_maps=res['test_maps'].astype(np.float32)
            )
        else:
            np.savez_compressed(
                os.path.join(cat_raw_dir, f'{cfg_name}.npz'),
                val_scores=res['val_scores'], test_scores=res['test_scores'], test_labels=res['test_labels']
            )

        _append_row({
            'run_id': run_id, 'category': cat, 'model': 'PatchCore', 'scenario': scen_desc,
            'seed': seed, 'pretrained': pretr, 'hyperparam': f'ratio={ratio}, pool={pool_sz}x{pool_sz}',
            'image_auroc': res['image_auroc'], 'pixel_auroc': res['pixel_auroc'], 'pro_auc': res['pro_auc'],
            'threshold': res['threshold'], 'tpr': res['tpr'], 'fpr': res['fpr'],
            'precision_test': res['precision_test'], 'f1_test': res['f1_test'], 'precision_factory': res['precision_factory'],
            'fit_time_s': fit_s, 'gpu_latency_ms': res['gpu_latency_ms'], 'gpu_peak_mb': res['gpu_peak_mb'],
            **count_parameters(model),
        })
        completed_ids.add(run_id)
        print(f'[DONE] {run_id}: Img={res["image_auroc"]:.4f} | Pix={res["pixel_auroc"]:.4f} | PRO={res["pro_auc"]:.4f}')
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print('\nSemua eksperimen OC-SVM, PaDiM, dan PatchCore selesai!')
display(existing_df[['category', 'model', 'scenario', 'seed', 'image_auroc', 'pixel_auroc', 'pro_auc', 'precision_factory']])
"""

CELL_4_CAE_RUNS = r"""# ==============================================================================
# CELL 4: CONVOLUTIONAL AUTOENCODER (24 UNIQUE RUNS WITH AUTO-RESUME & CURVES)
# ==============================================================================
import os
import time
import gc
import json
import copy
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.mvtec import MVTecDataset
from src.models.autoencoder import ConvAutoencoder, CombinedMSESSIMLoss, PureMSELoss
from src.utils.metrics import (
    compute_image_auroc,
    compute_pixel_auroc,
    compute_pro_auc,
    calibrate_threshold,
    compute_operational_metrics,
    count_parameters,
    measure_inference_telemetry,
)

RESULTS_CAE_CSV = os.path.join(RES_DIR, 'cae_all_24_runs.csv')
THRESHOLDS_JSON = os.path.join(RES_DIR, 'thresholds.json')

cae_df = pd.read_csv(RESULTS_CAE_CSV) if os.path.exists(RESULTS_CAE_CSV) else pd.DataFrame()
completed_cae = set(cae_df['run_id'].tolist()) if not cae_df.empty else set()
thresholds = json.load(open(THRESHOLDS_JSON)) if os.path.exists(THRESHOLDS_JSON) else {}


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


CAE_GRID = [
    # (config_id, scenario_label, optimizer_name, lr, weight_decay, loss_type, latent_dim, seeds)
    ('C1_default', 'A.0 Default (AdamW 1e-3, MSE+SSIM, z=64)', 'adamw', 1e-3, 1e-4, 'combined', 64, [42, 43, 44]),
    ('C2_lr1e-4',  'A.1 Optimization (AdamW lr=1e-4)',         'adamw', 1e-4, 1e-4, 'combined', 64, [42]),
    ('C3_sgd',     'A.1 Optimization (SGD lr=1e-2, mom=0.9)',  'sgd',   1e-2, 0.0,  'combined', 64, [42]),
    ('C4_mse',     'A.2 Loss Formulation (Pure MSE)',          'adamw', 1e-3, 1e-4, 'mse',      64, [42]),
    ('C5_z128',    'A.3 Capacity (z=128)',                     'adamw', 1e-3, 1e-4, 'combined', 128,[42]),
    ('C6_z32',     'A.3 Capacity (z=32)',                      'adamw', 1e-3, 1e-4, 'combined', 32, [42]),
]

MAX_EPOCHS = 100
PATIENCE = 10

for cat in ['bottle', 'tile', 'screw']:
    cat_raw_dir = os.path.join(RAW_DIR, cat)
    os.makedirs(cat_raw_dir, exist_ok=True)

    ds_fit = MVTecDataset(DATA_ROOT, cat, split='train_fit', normalize_mode='zero_one', split_seed=42)
    ds_val = MVTecDataset(DATA_ROOT, cat, split='val_nominal', normalize_mode='zero_one', split_seed=42)
    ds_test = MVTecDataset(DATA_ROOT, cat, split='test', normalize_mode='zero_one')

    for cfg_id, scen_label, opt_name, lr, wd, loss_type, z_dim, seeds in CAE_GRID:
        for seed in seeds:
            run_id = f'{cat}_cae_{cfg_id}_seed{seed}'
            if run_id in completed_cae:
                continue

            _set_seed(seed)
            loader_fit = DataLoader(ds_fit, batch_size=16, shuffle=True, num_workers=2)
            loader_val = DataLoader(ds_val, batch_size=16, shuffle=False, num_workers=2)
            loader_test = DataLoader(ds_test, batch_size=16, shuffle=False, num_workers=2)

            model = ConvAutoencoder(latent_dim=z_dim).to(DEVICE)
            criterion = CombinedMSESSIMLoss(alpha=0.5).to(DEVICE) if loss_type == 'combined' else PureMSELoss().to(DEVICE)
            optimizer = (
                torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                if opt_name == 'adamw'
                else torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            )

            best_val_loss = float('inf')
            best_state = None
            best_epoch = 0
            epochs_no_improve = 0
            history = []

            t0 = time.perf_counter()
            for epoch in range(1, MAX_EPOCHS + 1):
                model.train()
                train_loss_sum, train_n = 0.0, 0
                for batch in loader_fit:
                    imgs = batch['image'].to(DEVICE)
                    optimizer.zero_grad()
                    recon = model(imgs)
                    loss = criterion(recon, imgs)
                    loss.backward()
                    optimizer.step()
                    train_loss_sum += loss.item() * imgs.size(0)
                    train_n += imgs.size(0)
                train_loss = train_loss_sum / float(train_n)

                model.eval()
                val_loss_sum, val_n = 0.0, 0
                with torch.no_grad():
                    for batch in loader_val:
                        imgs = batch['image'].to(DEVICE)
                        recon = model(imgs)
                        vloss = criterion(recon, imgs)
                        val_loss_sum += vloss.item() * imgs.size(0)
                        val_n += imgs.size(0)
                val_loss = val_loss_sum / float(val_n)

                history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})

                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch = epoch
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= PATIENCE:
                        break

            train_time_s = time.perf_counter() - t0
            model.load_state_dict(best_state)
            model.eval()

            # Save per-epoch training/validation curve CSV immediately
            pd.DataFrame(history).to_csv(os.path.join(HIST_DIR, f'{run_id}.csv'), index=False)

            # Evaluate on val_nominal (for tau*) and test
            val_scores = []
            with torch.no_grad():
                for b in loader_val:
                    _, sc, _ = model.compute_anomaly_map(b['image'].to(DEVICE))
                    val_scores.append(sc.cpu().numpy())
            val_scores = np.concatenate(val_scores, axis=0)

            test_scores, test_maps, test_masks, test_labels = [], [], [], []
            with torch.no_grad():
                for b in loader_test:
                    amap, sc, _ = model.compute_anomaly_map(b['image'].to(DEVICE))
                    test_scores.append(sc.cpu().numpy())
                    test_maps.append(amap.squeeze(1).cpu().numpy())
                    test_masks.append(b['mask'].squeeze(1).cpu().numpy())
                    test_labels.append(b['label'].numpy())

            test_scores = np.concatenate(test_scores, axis=0)
            test_maps = np.concatenate(test_maps, axis=0)
            test_masks = np.concatenate(test_masks, axis=0)
            test_labels = np.concatenate(test_labels, axis=0)

            img_auc, _, _, _ = compute_image_auroc(test_scores, test_labels)
            pix_auc = compute_pixel_auroc(test_maps, test_masks)
            pro_auc = compute_pro_auc(test_maps, test_masks, max_fpr=0.3, num_thresholds=200)
            tau = calibrate_threshold(val_scores, percentile=95.0)
            op = compute_operational_metrics(test_scores, test_labels, tau, factory_prior=1e-4)

            sample_in = next(iter(loader_test))['image'][:1].to(DEVICE)
            tel = measure_inference_telemetry(lambda x: model.compute_anomaly_map(x), sample_in, warmup=3, runs=15, device=DEVICE)

            is_primary = (cfg_id == 'C1_default' and seed == 42)
            if is_primary:
                torch.save(model.state_dict(), os.path.join(CKPT_DIR, f'cae_{cat}.pth'))
                thresholds.setdefault(cat, {})['cae'] = float(tau)
                with open(THRESHOLDS_JSON, 'w') as f:
                    json.dump(thresholds, f, indent=2)
                np.savez_compressed(
                    os.path.join(cat_raw_dir, 'cae_default_seed42.npz'),
                    val_scores=val_scores, test_scores=test_scores,
                    test_labels=test_labels, test_maps=test_maps.astype(np.float32)
                )
            else:
                np.savez_compressed(
                    os.path.join(cat_raw_dir, f'cae_{cfg_id}_seed{seed}.npz'),
                    val_scores=val_scores, test_scores=test_scores, test_labels=test_labels
                )

            row = {
                'run_id': run_id, 'category': cat, 'config_id': cfg_id, 'scenario': scen_label,
                'seed': seed, 'optimizer': opt_name, 'lr': lr, 'loss_type': loss_type, 'latent_dim': z_dim,
                'epochs_ran': len(history), 'best_epoch': best_epoch, 'best_val_loss': best_val_loss,
                'image_auroc': img_auc, 'pixel_auroc': pix_auc, 'pro_auc': pro_auc,
                **op, 'train_time_s': train_time_s, 'gpu_latency_ms': tel['mean_latency_ms'], 'gpu_peak_mb': tel['peak_mem_mb'],
                **count_parameters(model),
            }
            cae_df = pd.concat([cae_df, pd.DataFrame([row])], ignore_index=True)
            cae_df.to_csv(RESULTS_CAE_CSV, index=False)
            completed_cae.add(run_id)
            print(f'[DONE] {run_id} (ep={len(history)}, best={best_epoch}, {train_time_s:.1f}s): Img={img_auc:.4f} | Pix={pix_auc:.4f} | PRO={pro_auc:.4f}')

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

print(f'\nSemua {len(cae_df)} run CAE selesai dan tersimpan di {RESULTS_CAE_CSV}!')
display(cae_df[['category', 'config_id', 'seed', 'epochs_ran', 'image_auroc', 'pixel_auroc', 'pro_auc', 'train_time_s']])
"""

CELL_5_BOOTSTRAP_FIGURES = r"""# ==============================================================================
# CELL 5: PAIRED BOOTSTRAP CIs, 300-DPI PUBLICATION FIGURES & EXPORT BUNDLE
# ==============================================================================
import os
import json
import zipfile
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

from src.data.mvtec import MVTecDataset
from src.utils.metrics import (
    compute_image_auroc,
    paired_stratified_bootstrap_ci,
    paired_pixel_bootstrap_ci,
)

plt.rcParams.update({'font.size': 10, 'figure.dpi': 300, 'savefig.dpi': 300})

CATEGORIES = ['bottle', 'tile', 'screw']
feat_df = pd.read_csv(os.path.join(RES_DIR, 'feature_models_results.csv'))
cae_df = pd.read_csv(os.path.join(RES_DIR, 'cae_all_24_runs.csv'))
thresholds = json.load(open(os.path.join(RES_DIR, 'thresholds.json')))

# ------------------------------------------------------------------------------
# 1. 95% Paired Stratified Bootstrap CIs on Pairwise AUROC Differences (Seed 42)
# ------------------------------------------------------------------------------
ci_rows = []
for cat in CATEGORIES:
    cat_raw = os.path.join(RAW_DIR, cat)
    gt = np.load(os.path.join(cat_raw, 'ground_truth.npz'))
    labels, masks = gt['labels'], gt['masks']

    pred_svm = np.load(os.path.join(cat_raw, 'ocsvm_default_seed42.npz'))
    pred_cae = np.load(os.path.join(cat_raw, 'cae_default_seed42.npz'))
    pred_padim = np.load(os.path.join(cat_raw, 'padim_default_seed42.npz'))
    pred_pc = np.load(os.path.join(cat_raw, 'patchcore_default_seed42.npz'))

    pairs_img = [
        ('PatchCore', 'CAE', pred_pc['test_scores'], pred_cae['test_scores']),
        ('PatchCore', 'OC-SVM', pred_pc['test_scores'], pred_svm['test_scores']),
        ('PatchCore', 'PaDiM', pred_pc['test_scores'], pred_padim['test_scores']),
        ('PaDiM', 'CAE', pred_padim['test_scores'], pred_cae['test_scores']),
        ('PaDiM', 'OC-SVM', pred_padim['test_scores'], pred_svm['test_scores']),
        ('CAE', 'OC-SVM', pred_cae['test_scores'], pred_svm['test_scores']),
    ]
    for a_name, b_name, sc_a, sc_b in pairs_img:
        res_img = paired_stratified_bootstrap_ci(labels, sc_a, sc_b, n_boot=1000, seed=42)
        ci_rows.append({'category': cat, 'level': 'Image AUROC', 'model_a': a_name, 'model_b': b_name, **res_img})

    pairs_pix = [
        ('PatchCore', 'CAE', pred_pc['test_maps'], pred_cae['test_maps']),
        ('PatchCore', 'PaDiM', pred_pc['test_maps'], pred_padim['test_maps']),
        ('PaDiM', 'CAE', pred_padim['test_maps'], pred_cae['test_maps']),
    ]
    for a_name, b_name, mp_a, mp_b in pairs_pix:
        res_pix = paired_pixel_bootstrap_ci(labels, masks, mp_a, mp_b, n_boot=1000, seed=42)
        ci_rows.append({
            'category': cat, 'level': 'Pixel AUROC', 'model_a': a_name, 'model_b': b_name,
            'auroc_a': res_pix['pixel_auroc_a'], 'auroc_b': res_pix['pixel_auroc_b'],
            'diff': res_pix['diff'], 'ci_low': res_pix['ci_low'], 'ci_high': res_pix['ci_high'],
            'significant': res_pix['significant'],
        })

df_ci = pd.DataFrame(ci_rows)
df_ci.to_csv(os.path.join(RES_DIR, 'bootstrap_ci.csv'), index=False)
print('=== 95% PAIRED STRATIFIED BOOTSTRAP CIs ===')
display(df_ci)

# ------------------------------------------------------------------------------
# 2. Primary Summary Table (Mean +- SD across 3 seeds for Default models + OC-SVM)
# ------------------------------------------------------------------------------
summary_rows = []
for cat in CATEGORIES:
    # OC-SVM
    sub = feat_df[(feat_df['category'] == cat) & (feat_df['model'] == 'OC-SVM')]
    for _, r in sub.iterrows():
        summary_rows.append({
            'Category': cat, 'Model': 'OC-SVM (Baseline)', 'Seeds': '1',
            'Image AUROC': f"{r['image_auroc']:.4f}", 'Pixel AUROC': 'N/A', 'PRO (<=0.3)': 'N/A',
            'TPR @ tau*': f"{r['tpr']:.4f}", 'FPR @ tau*': f"{r['fpr']:.4f}",
            'Precision (Factory 0.01%)': f"{r['precision_factory']*100:.2f}%",
        })
    # CAE Default 3 seeds
    sub_cae = cae_df[(cae_df['category'] == cat) & (cae_df['config_id'] == 'C1_default')]
    summary_rows.append({
        'Category': cat, 'Model': 'CAE (Default)', 'Seeds': '3 (42-44)',
        'Image AUROC': f"{sub_cae['image_auroc'].mean():.4f} +- {sub_cae['image_auroc'].std():.4f}",
        'Pixel AUROC': f"{sub_cae['pixel_auroc'].mean():.4f} +- {sub_cae['pixel_auroc'].std():.4f}",
        'PRO (<=0.3)': f"{sub_cae['pro_auc'].mean():.4f} +- {sub_cae['pro_auc'].std():.4f}",
        'TPR @ tau*': f"{sub_cae['tpr'].mean():.4f}", 'FPR @ tau*': f"{sub_cae['fpr'].mean():.4f}",
        'Precision (Factory 0.01%)': f"{sub_cae['precision_factory'].mean()*100:.2f}%",
    })
    # PaDiM & PatchCore Default 3 seeds
    for mod_name in ['PaDiM', 'PatchCore']:
        sub_m = feat_df[(feat_df['category'] == cat) & (feat_df['model'] == mod_name) & (feat_df['scenario'].str.startswith('Default'))]
        summary_rows.append({
            'Category': cat, 'Model': f'{mod_name} (Default)', 'Seeds': '3 (42-44)',
            'Image AUROC': f"{sub_m['image_auroc'].mean():.4f} +- {sub_m['image_auroc'].std():.4f}",
            'Pixel AUROC': f"{sub_m['pixel_auroc'].mean():.4f} +- {sub_m['pixel_auroc'].std():.4f}",
            'PRO (<=0.3)': f"{sub_m['pro_auc'].mean():.4f} +- {sub_m['pro_auc'].std():.4f}",
            'TPR @ tau*': f"{sub_m['tpr'].mean():.4f}", 'FPR @ tau*': f"{sub_m['fpr'].mean():.4f}",
            'Precision (Factory 0.01%)': f"{sub_m['precision_factory'].mean()*100:.2f}%",
        })

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(os.path.join(RES_DIR, 'primary_summary_table.csv'), index=False)
print('\n=== PRIMARY BENCHMARK SUMMARY TABLE ===')
display(df_summary)

# ------------------------------------------------------------------------------
# 3. Figure 1: CAE Training & Validation Loss Curves (3 Categories x 2 Panels)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(13, 12))
cfg_styles = [
    ('C1_default', 'Default: AdamW lr=1e-3, z=64', '#1f77b4', '-'),
    ('C2_lr1e-4',  'E1: AdamW lr=1e-4',            '#ff7f0e', '--'),
    ('C3_sgd',     'E2: SGD lr=1e-2, mom=0.9',     '#d62728', ':'),
    ('C5_z128',    'E4: Bottleneck z=128',         '#2ca02c', '-.'),
    ('C6_z32',     'E5: Bottleneck z=32',          '#9467bd', '--'),
]

for row_idx, cat in enumerate(CATEGORIES):
    ax_left, ax_right = axes[row_idx, 0], axes[row_idx, 1]
    for cfg_id, lbl, col, ls in cfg_styles:
        h_path = os.path.join(HIST_DIR, f'{cat}_cae_{cfg_id}_seed42.csv')
        if os.path.exists(h_path):
            h = pd.read_csv(h_path)
            ax_left.plot(h['epoch'], h['val_loss'], label=lbl, color=col, linestyle=ls, linewidth=1.8)

    ax_left.set_title(f'{cat.capitalize()} — Validation Loss Across Configs (MSE+SSIM)', fontweight='bold')
    ax_left.set_xlabel('Epoch')
    ax_left.set_ylabel('Validation Loss')
    ax_left.grid(alpha=0.3)
    if row_idx == 0:
        ax_left.legend(fontsize=8, loc='upper right')

    h_def = pd.read_csv(os.path.join(HIST_DIR, f'{cat}_cae_C1_default_seed42.csv'))
    ax_right.plot(h_def['epoch'], h_def['train_loss'], label='Train Loss (MSE+SSIM)', color='#1f77b4', linewidth=2.0)
    ax_right.plot(h_def['epoch'], h_def['val_loss'], label='Nominal Val Loss', color='#ff7f0e', linestyle='--', linewidth=2.0)
    best_ep = int(h_def.loc[h_def['val_loss'].idxmin(), 'epoch'])
    ax_right.axvline(best_ep, color='green', linestyle=':', linewidth=1.5, label=f'Best Epoch ({best_ep})')
    ax_right.set_title(f'{cat.capitalize()} — Default CAE Train vs Val Convergence', fontweight='bold')
    ax_right.set_xlabel('Epoch')
    ax_right.set_ylabel('Loss')
    ax_right.grid(alpha=0.3)
    ax_right.legend(fontsize=8, loc='upper right')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig1_cae_loss_curves.png'), bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------------------
# 4. Figure 2: Image-Level ROC Curves Across 3 Categories
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
model_plot_specs = [
    ('patchcore_default_seed42.npz', 'PatchCore', '#d62728', '-'),
    ('padim_default_seed42.npz',     'PaDiM',     '#2ca02c', '--'),
    ('cae_default_seed42.npz',       'CAE',       '#1f77b4', '-.'),
    ('ocsvm_default_seed42.npz',     'OC-SVM',    '#7f7f7f', ':'),
]

for idx, cat in enumerate(CATEGORIES):
    ax = axes[idx]
    cat_raw = os.path.join(RAW_DIR, cat)
    labels = np.load(os.path.join(cat_raw, 'ground_truth.npz'))['labels']
    for fname, mname, col, ls in model_plot_specs:
        d = np.load(os.path.join(cat_raw, fname))
        auc_val, fpr, tpr, _ = compute_image_auroc(d['test_scores'], labels)
        ax.plot(fpr, tpr, label=f'{mname} ({auc_val:.4f})', color=col, linestyle=ls, linewidth=2.0)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.35, linewidth=1.0)
    ax.set_title(f'Category: {cat.capitalize()}', fontweight='bold')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate' if idx == 0 else '')
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right', fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig2_roc_curves_3cat.png'), bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------------------
# 5. Figure 3: Anomaly Score Distributions & Threshold Calibration (tau*)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
spatial_specs = [
    ('cae_default_seed42.npz', 'CAE', 'cae'),
    ('padim_default_seed42.npz', 'PaDiM', 'padim'),
    ('patchcore_default_seed42.npz', 'PatchCore', 'patchcore'),
]
for r, cat in enumerate(CATEGORIES):
    cat_raw = os.path.join(RAW_DIR, cat)
    labels = np.load(os.path.join(cat_raw, 'ground_truth.npz'))['labels']
    for c, (fname, mlabel, th_key) in enumerate(spatial_specs):
        ax = axes[r, c]
        scores = np.load(os.path.join(cat_raw, fname))['test_scores']
        tau = thresholds[cat][th_key]
        ax.hist(scores[labels == 0], bins=15, alpha=0.65, color='#2ca02c', label='Normal (Good)', density=True)
        ax.hist(scores[labels == 1], bins=15, alpha=0.65, color='#d62728', label='Defective', density=True)
        ax.axvline(tau, color='black', linestyle='--', linewidth=1.8, label=f'tau*={tau:.2f}')
        ax.set_title(f'{cat.capitalize()} — {mlabel}', fontweight='bold', fontsize=9.5)
        ax.grid(alpha=0.25)
        if r == 0 and c == 2:
            ax.legend(fontsize=8)
        else:
            ax.legend(fontsize=7.5)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig3_score_distributions_tau.png'), bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------------------
# 6. Figure 4: Qualitative Localization Heatmaps (Bottle, Tile, Screw)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
col_titles = ['Original Defect Image', 'Ground Truth Mask', 'CAE Heatmap', 'PaDiM Heatmap', 'PatchCore Heatmap']

for r, cat in enumerate(CATEGORIES):
    cat_raw = os.path.join(RAW_DIR, cat)
    gt = np.load(os.path.join(cat_raw, 'ground_truth.npz'))
    defect_indices = np.where(gt['labels'] == 1)[0]
    pick_idx = int(defect_indices[len(defect_indices) // 3])

    ds_test_vis = MVTecDataset(DATA_ROOT, cat, split='test', normalize_mode='zero_one')
    orig_img = (ds_test_vis[pick_idx]['image'].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    mask_img = gt['masks'][pick_idx] * 255

    cae_map = np.load(os.path.join(cat_raw, 'cae_default_seed42.npz'))['test_maps'][pick_idx]
    pad_map = np.load(os.path.join(cat_raw, 'padim_default_seed42.npz'))['test_maps'][pick_idx]
    pc_map = np.load(os.path.join(cat_raw, 'patchcore_default_seed42.npz'))['test_maps'][pick_idx]

    panels = [orig_img, mask_img]
    for amap in [cae_map, pad_map, pc_map]:
        norm = ((amap - amap.min()) / (amap.max() - amap.min() + 1e-8) * 255).astype(np.uint8)
        hm = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        blend = cv2.addWeighted(orig_img, 0.45, hm, 0.55, 0)
        panels.append(blend)

    for c, img_panel in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(img_panel, cmap='gray' if c == 1 else None)
        ax.axis('off')
        if r == 0:
            ax.set_title(col_titles[c], fontweight='bold', fontsize=10)
        if c == 0:
            ax.text(-12, 112, f"{cat.capitalize()}\n({gt['defect_types'][pick_idx]})",
                    va='center', ha='right', fontsize=9, fontweight='bold', rotation=90)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig4_qualitative_heatmaps_3cat.png'), bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------------------
# 7. Figure 5: Sensitivity Grids & Negative Control Ablation D.1
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Panel A: D.1 Pretraining Collapse (ImageNet vs Random Init)
ax = axes[0]
pretrain_vals, rand_vals, x_labels = [], [], []
for cat in CATEGORIES:
    for mod, mkey in [('PaDiM', 'padim'), ('PatchCore', 'patchcore')]:
        p_val = feat_df.loc[feat_df['run_id'] == f'{cat}_{mkey}_default_seed42', 'image_auroc'].values[0]
        r_val = feat_df.loc[feat_df['run_id'] == f'{cat}_{mkey}_D1_random_seed42', 'image_auroc'].values[0]
        pretrain_vals.append(p_val)
        rand_vals.append(r_val)
        x_labels.append(f'{cat[:3].title()}\n{mod}')
x = np.arange(len(x_labels))
w = 0.36
ax.bar(x - w/2, pretrain_vals, w, label='Pretrained ImageNet', color='#1f77b4')
ax.bar(x + w/2, rand_vals, w, label='Random Init (D.1)', color='#d62728')
ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=8)
ax.set_ylim(0, 1.08)
ax.set_title('D.1 Negative Control: Role of Pretraining', fontweight='bold')
ax.set_ylabel('Image AUROC')
ax.grid(axis='y', alpha=0.3)
ax.legend(fontsize=8)

# Panel B: C.1 PatchCore Coreset Density Ratio (1%, 5%, 10%)
ax = axes[1]
for cat, col in zip(CATEGORIES, ['#1f77b4', '#2ca02c', '#d62728']):
    rids = [
        f'{cat}_patchcore_C1_ratio0.01_seed42',
        f'{cat}_patchcore_C1_ratio0.05_seed42',
        f'{cat}_patchcore_default_seed42',
    ]
    vals = [feat_df.loc[feat_df['run_id'] == rid, 'image_auroc'].values[0] for rid in rids]
    ax.plot([1, 5, 10], vals, marker='o', label=cat.capitalize(), color=col, linewidth=2.0)
ax.set_xticks([1, 5, 10])
ax.set_xticklabels(['1%', '5%', '10%'])
ax.set_ylim(0.5, 1.03)
ax.set_title('C.1 PatchCore Coreset Subsampling Ratio', fontweight='bold')
ax.set_xlabel('Coreset Ratio')
ax.set_ylabel('Image AUROC')
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5)

# Panel C: B.1 PaDiM Sensitivity (epsilon)
ax = axes[2]
for cat, col in zip(CATEGORIES, ['#1f77b4', '#2ca02c', '#d62728']):
    rids = [
        f'{cat}_padim_B1_eps1e-3_seed42',
        f'{cat}_padim_default_seed42',
        f'{cat}_padim_B1_eps1e-1_seed42',
    ]
    vals = [feat_df.loc[feat_df['run_id'] == rid, 'image_auroc'].values[0] for rid in rids]
    ax.plot(['1e-3', '1e-2', '1e-1'], vals, marker='s', label=cat.capitalize(), color=col, linewidth=2.0)
ax.set_ylim(0.5, 1.03)
ax.set_title('B.1 PaDiM Covariance Regularization (eps)', fontweight='bold')
ax.set_xlabel('Regularization Offset (epsilon)')
ax.set_ylabel('Image AUROC')
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig5_sensitivity_ablations.png'), bbox_inches='tight')
plt.close()

print('5 grafik 300-DPI berhasil dibuat di:', FIG_DIR)

# ------------------------------------------------------------------------------
# 8. Package Deliverables into 1 Zip for Local Download (excluding large raw_predictions)
# ------------------------------------------------------------------------------
bundle_path = os.path.join(DRIVE_ROOT, 'deliverables_from_colab.zip')
with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for folder, rel_prefix in [
        (CKPT_DIR, 'data/checkpoints'),
        (SCREW_SAMPLES_DIR, 'data/test_samples_screw'),
        (FIG_DIR, 'reports/assets'),
        (RES_DIR, 'reports/results'),
    ]:
        for root, _, files_list in os.walk(folder):
            if os.path.basename(root) == 'raw_predictions' or 'raw_predictions' in root:
                continue
            for fname in files_list:
                full_p = os.path.join(root, fname)
                arc_p = os.path.join(rel_prefix, os.path.relpath(full_p, folder)).replace('\\', '/')
                zf.write(full_p, arc_p)

print('=== SELESAI ===')
print('Unduh file ini dari Google Drive dan ekstrak ke folder root DeepLearningAOL:')
print(bundle_path)
"""


def build_notebook():
    cells = [
        _make_md_cell(CELL_INTRO_MD),
        _make_code_cell(CELL_1_SETUP),
        _make_code_cell(CELL_2_PILOT),
        _make_code_cell(CELL_3_FEATURE_MODELS),
        _make_code_cell(CELL_4_CAE_RUNS),
        _make_code_cell(CELL_5_BOOTSTRAP_FIGURES),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_path = os.path.join("notebooks", "01_colab_master_benchmark.ipynb")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created valid Jupyter notebook: {out_path}")


if __name__ == "__main__":
    build_notebook()
