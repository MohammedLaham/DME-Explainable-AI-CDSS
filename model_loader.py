import os
import joblib
import torch
import torch.nn as nn
from torchvision import models
from huggingface_hub import hf_hub_download

REPO_ID = os.environ.get("HF_MODEL_REPO", "mohammed072002/dme-explainable-multimodal-ai")

class MultimodalFusionModel(nn.Module):
    def __init__(self, backbone, clinical_input_dim=17):
        super().__init__()
        self.backbone = backbone
        self.clinical_branch = nn.Sequential(
            nn.Linear(clinical_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.fusion_classifier = nn.Sequential(
            nn.Linear(512 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 2)
        )

    def forward(self, image, clinical):
        image_features = self.backbone(image)
        clinical_features = self.clinical_branch(clinical)
        combined = torch.cat([image_features, clinical_features], dim=1)
        return self.fusion_classifier(combined)

def _download(filename):
    return hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="model",
        token=os.environ.get("HF_TOKEN")
    )

def load_models():
    device = torch.device("cpu")

    rf = joblib.load(_download("random_forest.joblib"))
    preprocessor = joblib.load(_download("clinical_preprocessor.joblib"))

    oct_ckpt = torch.load(
        _download("oct_only_resnet18_best.pth"),
        map_location=device,
        weights_only=False
    )
    oct_model = models.resnet18(weights=None)
    oct_model.fc = nn.Linear(oct_model.fc.in_features, 2)
    oct_model.load_state_dict(oct_ckpt["model_state_dict"], strict=True)
    oct_model.eval()

    mm_ckpt = torch.load(
        _download("multimodal_fusion_best.pth"),
        map_location=device,
        weights_only=False
    )
    backbone = models.resnet18(weights=None)
    backbone.fc = nn.Identity()
    mm_model = MultimodalFusionModel(backbone, clinical_input_dim=17)
    mm_model.load_state_dict(mm_ckpt["model_state_dict"], strict=True)
    mm_model.eval()

    return {
        "rf": rf,
        "preprocessor": preprocessor,
        "oct": oct_model,
        "multimodal": mm_model
    }
