import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from torchvision.models import resnet18, ResNet18_Weights


class ResNetOCSVM(nn.Module):
    """
    Classical Anomaly Detection Baseline on Deep Embeddings:
    Frozen ResNet-18 Global Average Pooling (512-dim) + StandardScaler + RBF One-Class SVM.
    """

    def __init__(
        self,
        nu: float = 0.05,
        kernel: str = "rbf",
        gamma: str = "scale",
        pretrained: bool = True,
        seed: int = 42,
        device: str = "cpu",
    ):
        super().__init__()
        self.nu = nu
        self.kernel = kernel
        self.gamma = gamma
        self.pretrained = pretrained
        self.seed = seed
        self.device = torch.device(device)

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        if not pretrained:
            torch.manual_seed(seed)
        backbone = resnet18(weights=weights)
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad = False

        # Keep everything up to avgpool (excludes classification fc head)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_extractor.to(self.device)

        self.scaler = StandardScaler()
        self.ocsvm = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
        self.is_fitted = False

    def extract_tensor_embeddings(self, x: torch.Tensor) -> np.ndarray:
        """Extract 512-dim L2-raw GAP embeddings from an image tensor batch (B, 3, H, W)."""
        self.feature_extractor.eval()
        with torch.no_grad():
            feats = self.feature_extractor(x.to(self.device))
            feats = torch.flatten(feats, start_dim=1)
        return feats.cpu().numpy()

    def extract_embeddings(self, dataloader) -> np.ndarray:
        """Extract 512-dim GAP embeddings across a PyTorch DataLoader."""
        embs = []
        for batch in dataloader:
            embs.append(self.extract_tensor_embeddings(batch["image"]))
        return np.concatenate(embs, axis=0)

    def fit(self, dataloader) -> None:
        """Fit StandardScaler and One-Class SVM on nominal training embeddings."""
        embs = self.extract_embeddings(dataloader)
        scaled = self.scaler.fit_transform(embs)
        self.ocsvm.fit(scaled)
        self.is_fitted = True

    def predict_scores_from_tensor(self, x: torch.Tensor) -> np.ndarray:
        """Return image-level anomaly scores (negated decision_function, higher = more anomalous)."""
        if not self.is_fitted:
            raise RuntimeError("ResNetOCSVM is not fitted yet. Call fit() or load_checkpoint() first.")
        embs = self.extract_tensor_embeddings(x)
        scaled = self.scaler.transform(embs)
        return -self.ocsvm.decision_function(scaled)

    def predict_scores(self, dataloader) -> np.ndarray:
        """Evaluate anomaly scores across a DataLoader (higher = more anomalous)."""
        if not self.is_fitted:
            raise RuntimeError("ResNetOCSVM is not fitted yet. Call fit() or load_checkpoint() first.")
        embs = self.extract_embeddings(dataloader)
        scaled = self.scaler.transform(embs)
        return -self.ocsvm.decision_function(scaled)

    def save_checkpoint(self, path: str) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted ResNetOCSVM checkpoint.")
        payload = {
            "nu": self.nu,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "pretrained": self.pretrained,
            "scaler": self.scaler,
            "ocsvm": self.ocsvm,
        }
        joblib.dump(payload, path)

    def load_checkpoint(self, path: str) -> None:
        payload = joblib.load(path)
        self.nu = payload["nu"]
        self.kernel = payload["kernel"]
        self.gamma = payload["gamma"]
        self.scaler = payload["scaler"]
        self.ocsvm = payload["ocsvm"]
        self.is_fitted = True
