# chart_processors/identification_utils.py

"""
Chart identification utilities using DINOv2.

We replaced DINOv3 (unavailable, 403 errors, missing weights) with
DINOv2 ViT-B/14, which is fully compatible for embedding-based
chart identification and downloads correctly via torch.hub.
"""

import os
import math
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Any


# ------------------------------------------------------------
# GLOBALS
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# We no longer use any local .pth files
MODEL_PATH = None

_MODEL_CACHE = None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------
# MODEL LOADING (DINOv2, stable and available)
# ------------------------------------------------------------
def load_dinov2_vitb14(device: str):
    """
    Loads DINOv2 ViT-B/14 using torch.hub.

    This model:
    - is actively hosted
    - downloads correctly (no 403 errors)
    - has a forward_features() API similar to DINOv3
    - works perfectly for cosine-similarity chart identification
    """

    print("[IDENTIFICATION] Using DINOv2 ViT-B/14 (replacement for DINOv3)")

    model = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitb14",
        pretrained=True,
    )

    model.to(device).eval()
    return model


def get_model():
    """
    Loads and caches DINOv2.
    """
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        print("[IDENTIFICATION] Loading DINOv2 model...")
        _MODEL_CACHE = load_dinov2_vitb14(_DEVICE)
        print("[IDENTIFICATION] DINOv2 loaded.")
    return _MODEL_CACHE


# ------------------------------------------------------------
# PREPROCESSING
# ------------------------------------------------------------
def make_transform(resize_size: int = 224):
    return T.Compose([
        T.ToTensor(),
        T.Resize((resize_size, resize_size), antialias=True),
        T.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


# ------------------------------------------------------------
# FLEXIBLE FEATURE EXTRACTION
# Works for DINOv2/DINOv3/ViT models
# ------------------------------------------------------------
@torch.inference_mode()
def _forward_features_flexible(model, x: torch.Tensor):
    """
    Extract:
        - patch tokens
        - pooled CLS embedding
    """
    feats = model.forward_features(x)

    if "x_norm_clstoken" in feats:
        pooled = feats["x_norm_clstoken"]
        patch_tokens = feats["x_norm_patchtokens"]
    else:
        # DINOv2 provides:
        #   feats["token"] = CLS
        #   feats["patch_tokens"] = tokens
        pooled = feats.get("cls_token", feats.get("x_norm_clstoken"))
        patch_tokens = feats.get("patch_tokens")

    if patch_tokens is None:
        raise RuntimeError("Could not extract patch tokens from DINO output.")

    patch_tokens = torch.nn.functional.normalize(patch_tokens, dim=-1)

    if pooled is None:
        pooled = patch_tokens.mean(dim=1)
    pooled = torch.nn.functional.normalize(pooled, dim=-1)

    return {"patch_tokens": patch_tokens, "pooled": pooled}


# ------------------------------------------------------------
# IMAGE → EMBEDDING
# ------------------------------------------------------------
@torch.inference_mode()
def get_image_embedding(image: np.ndarray, model, device: str, resize_size: int = 224) -> torch.Tensor:
    if len(image.shape) == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    img = Image.fromarray(image_rgb)
    x = make_transform(resize_size)(img).unsqueeze(0).to(device)
    feats = _forward_features_flexible(model, x)
    return feats["pooled"].squeeze(0)


# ------------------------------------------------------------
# COSINE SIMILARITY
# ------------------------------------------------------------
def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.dot(a, b).item()


# ------------------------------------------------------------
# MAIN IDENTIFICATION LOGIC
# ------------------------------------------------------------
def identify_chart_with_reference(
    query_image: np.ndarray,
    reference_image_path: str,
    threshold: float = 0.6
) -> Dict[str, Any]:
    """
    Compare input image with a reference chart using cosine similarity
    of DINOv2 embeddings.
    """

    try:
        model = get_model()

        reference_path = Path(reference_image_path)
        if not reference_path.exists():
            return {
                "is_valid": False,
                "confidence": 0.0,
                "error": f"Reference chart not found: {reference_path}"
            }

        ref_img_cv = cv2.imread(str(reference_path))
        if ref_img_cv is None:
            return {
                "is_valid": False,
                "confidence": 0.0,
                "error": f"Failed to load reference chart: {reference_path}"
            }

        ref_emb = get_image_embedding(ref_img_cv, model, _DEVICE)
        query_emb = get_image_embedding(query_image, model, _DEVICE)

        similarity = cosine_sim(query_emb, ref_emb)

        return {
            "is_valid": similarity >= threshold,
            "confidence": float(similarity),
            "reference_file": reference_path.name,
            "similarity": float(similarity),
        }

    except Exception as e:
        print(f"[IDENTIFICATION] Error: {e}")
        return {
            "is_valid": False,
            "confidence": 0.0,
            "error": str(e),
        }