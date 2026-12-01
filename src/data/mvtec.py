import os
from glob import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class MVTecDataset(Dataset):
    """
    PyTorch Dataset loader for MVTec Anomaly Detection with leakage-free nominal validation split.

    Supports splits:
      - "train_fit" (or "train"): 85% nominal training images (deterministic via split_seed)
      - "val_nominal": 15% nominal validation hold-out images
      - "train_all": 100% nominal training images
      - "test": nominal + all defective test categories with binary ground-truth masks

    Supports normalize_mode:
      - "imagenet": standard ImageNet mean/std normalization for ResNet-18 models
      - "zero_one": [0, 1] scaling for Convolutional Autoencoder (Sigmoid + SSIM data_range=1.0)
    """

    VALID_SPLITS = {"train", "train_fit", "val_nominal", "train_all", "test"}
    VALID_NORMALIZE_MODES = {"imagenet", "zero_one"}

    def __init__(
        self,
        root_dir: str,
        category: str,
        split: str = "train_fit",
        img_size: int = 224,
        normalize_mode: str = "imagenet",
        val_ratio: float = 0.15,
        split_seed: int = 42,
    ):
        if split not in self.VALID_SPLITS:
            raise ValueError(f"Unsupported split '{split}'. Expected one of {sorted(self.VALID_SPLITS)}")
        if normalize_mode not in self.VALID_NORMALIZE_MODES:
            raise ValueError(
                f"Unsupported normalize_mode '{normalize_mode}'. Expected one of {sorted(self.VALID_NORMALIZE_MODES)}"
            )

        self.root_dir = root_dir
        self.category = category
        self.split = "train_fit" if split == "train" else split
        self.img_size = img_size
        self.normalize_mode = normalize_mode
        self.val_ratio = val_ratio
        self.split_seed = split_seed

        self.cat_dir = os.path.join(root_dir, category)
        if not os.path.exists(self.cat_dir):
            raise FileNotFoundError(f"Category directory not found: {self.cat_dir}")

        img_transforms = [
            transforms.Resize((img_size, img_size), Image.BILINEAR),
            transforms.ToTensor(),
        ]
        if normalize_mode == "imagenet":
            img_transforms.append(
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            )
        self.transform_img = transforms.Compose(img_transforms)

        self.transform_mask = transforms.Compose([
            transforms.Resize((img_size, img_size), Image.NEAREST),
            transforms.ToTensor(),
        ])

        self.image_paths = []
        self.labels = []
        self.mask_paths = []
        self.defect_types = []

        self._load_dataset()

    def _load_dataset(self):
        if self.split in {"train_fit", "val_nominal", "train_all"}:
            train_good_files = sorted(glob(os.path.join(self.cat_dir, "train", "good", "*.png")))
            n_total = len(train_good_files)
            if n_total == 0:
                raise RuntimeError(f"No nominal training images found in {os.path.join(self.cat_dir, 'train', 'good')}")

            if self.split == "train_all":
                selected_files = train_good_files
            else:
                rng = np.random.RandomState(self.split_seed)
                perm = rng.permutation(n_total)
                n_val = max(1, int(round(n_total * self.val_ratio)))
                val_idx = sorted(perm[:n_val].tolist())
                fit_idx = sorted(perm[n_val:].tolist())
                chosen_idx = val_idx if self.split == "val_nominal" else fit_idx
                selected_files = [train_good_files[i] for i in chosen_idx]

            self.image_paths.extend(selected_files)
            self.labels.extend([0] * len(selected_files))
            self.mask_paths.extend([None] * len(selected_files))
            self.defect_types.extend(["good"] * len(selected_files))
            return

        test_dir = os.path.join(self.cat_dir, "test")
        defect_dirs = sorted(os.listdir(test_dir))

        for defect in defect_dirs:
            defect_path = os.path.join(test_dir, defect)
            if not os.path.isdir(defect_path):
                continue

            img_files = sorted(glob(os.path.join(defect_path, "*.png")))
            if defect == "good":
                self.image_paths.extend(img_files)
                self.labels.extend([0] * len(img_files))
                self.mask_paths.extend([None] * len(img_files))
                self.defect_types.extend(["good"] * len(img_files))
            else:
                self.image_paths.extend(img_files)
                self.labels.extend([1] * len(img_files))
                self.defect_types.extend([defect] * len(img_files))
                for f in img_files:
                    fname = os.path.splitext(os.path.basename(f))[0]
                    mask_file = os.path.join(self.cat_dir, "ground_truth", defect, f"{fname}_mask.png")
                    self.mask_paths.append(mask_file)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        mask_path = self.mask_paths[idx]

        image = Image.open(img_path).convert("RGB")
        image_tensor = self.transform_img(image)

        if label == 0 or mask_path is None or not os.path.exists(mask_path):
            mask_tensor = torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)
        else:
            mask_img = Image.open(mask_path).convert("L")
            mask_tensor = self.transform_mask(mask_img)
            mask_tensor = (mask_tensor > 0.5).float()

        return {
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "mask": mask_tensor,
            "path": img_path,
            "defect_type": self.defect_types[idx],
        }
