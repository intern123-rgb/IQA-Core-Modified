#!/usr/bin/env python3
"""
Multi-Reference Image Matcher using DINOv3

This script compares a query image against multiple reference images
and identifies the closest match using DINOv2/v3 embeddings and cosine similarity.
"""

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torchvision.transforms as T
from PIL import Image


class MultipleChartsDetectedError(Exception):
    """Raised when multiple references have similar scores (ambiguous match)."""
    pass


def load_dinov3_vitb16(weights_path: str, device: str, repo_dir: str | None = None):
    """
    Loads DINOv3 ViT-B/16 using torch.hub.
    
    Args:
        weights_path: Path to local weights file
        device: Device to load model on ('cpu' or 'cuda')
        repo_dir: Optional local repository directory for offline loading
        
    Returns:
        Loaded DINOv3 model in eval mode
    """
    repo_spec = repo_dir if (repo_dir and os.path.isdir(repo_dir)) else "facebookresearch/dinov3"
    source = "local" if repo_dir and os.path.isdir(repo_dir) else "github"

    model = torch.hub.load(
        repo_spec,
        "dinov3_vitb16",
        source=source,
        weights=weights_path,
    )
    model.to(device).eval()
    return model


def make_transform(resize_size: int = 224):
    """
    Create image preprocessing transform pipeline.
    Args:
        resize_size: Target size for resizing (default 224 for DINOv3)
    Returns:
        Composed torchvision transform
    """
    return T.Compose([
        T.ToTensor(),
        T.Resize((resize_size, resize_size), antialias=True),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


@torch.inference_mode()
def _forward_features_flexible(model, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Extract features from model, handling different API formats.
    
    Returns:
        Dict with 'patch_tokens' (B, N, D) and 'pooled' (B, D), both L2-normalized
    """
    feats = model.forward_features(x) if hasattr(model, "forward_features") else model(x)

    patch_tokens, pooled = None, None

    if isinstance(feats, dict):
        patch_tokens = feats.get("x_norm_patchtokens", feats.get("patch_tokens"))
        pooled = feats.get("x_norm_clstoken", feats.get("cls_token"))

    elif isinstance(feats, (list, tuple)):
        cand3 = [t for t in feats if torch.is_tensor(t) and t.ndim == 3]
        if cand3:
            t = max(cand3, key=lambda z: z.shape[1])
            if t.shape[1] > 1:
                is_square = int(math.sqrt(t.shape[1])) ** 2 == t.shape[1]
                patch_tokens = t if is_square else t[:, 1:, :]
                if not is_square:
                    pooled = t[:, 0, :]
        if pooled is None:
            cand2 = [t for t in feats if torch.is_tensor(t) and t.ndim == 2]
            if cand2:
                pooled = cand2[0]

    elif torch.is_tensor(feats):
        if feats.ndim == 3 and feats.shape[1] > 1:
            patch_tokens, pooled = feats[:, 1:, :], feats[:, 0, :]
        elif feats.ndim == 2:
            pooled = feats

    if patch_tokens is None and hasattr(model, "get_intermediate_layers"):
        tokens = model.get_intermediate_layers(x, n=1)[0]
        patch_tokens, pooled = tokens[:, 1:, :], tokens[:, 0, :]

    if patch_tokens is None:
        raise RuntimeError("Could not extract patch tokens from model outputs.")

    patch_tokens = torch.nn.functional.normalize(patch_tokens, dim=-1)
    if pooled is None:
        pooled = patch_tokens.mean(dim=1)
    pooled = torch.nn.functional.normalize(pooled, dim=-1)

    return {"patch_tokens": patch_tokens, "pooled": pooled}


@torch.inference_mode()
def get_image_embedding(image_path: str, model, device: str, resize_size: int = 224) -> torch.Tensor:
    """
    Extract embedding vector for a single image.
    
    Args:
        image_path: Path to image file
        model: Loaded DINOv3 model
        device: Device to use
        resize_size: Size to resize image to
        
    Returns:
        L2-normalized embedding vector (D,)
    """
    img = Image.open(image_path).convert("RGB")
    x = make_transform(resize_size)(img).unsqueeze(0).to(device)
    feats = _forward_features_flexible(model, x)
    return feats["pooled"].squeeze(0)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """
    Compute cosine similarity between two L2-normalized vectors.
    
    Args:
        a, b: L2-normalized embedding vectors
        
    Returns:
        Cosine similarity score (0 to 1)
    """
    return torch.dot(a, b).item()


def ensure_file(p: str, label: str) -> Path:
    """
    Verify file exists and return resolved path.
    
    Args:
        p: Path to check
        label: Description for error message
        
    Returns:
        Resolved Path object
        
    Raises:
        SystemExit if file doesn't exist
    """
    path = Path(p).expanduser()
    if not path.exists():
        print(f"[ERROR] {label} does not exist: {path}", file=sys.stderr)
        sys.exit(1)
    return path.resolve()


def find_closest_reference(
    query_path: str,
    reference_paths: list[str],
    weights_path: str,
    device: str = "cpu",
    resize_size: int = 224,
    tie_margin: float = 0.05,
    repo_dir: str | None = None
) -> Tuple[str, Dict[str, float]]:
    """
    Find the closest matching reference image to the query.
    
    Args:
        query_path: Path to query image
        reference_paths: List of paths to reference images (2-5 images)
        weights_path: Path to DINOv3 weights file
        device: Device to use ('cpu' or 'cuda')
        resize_size: Size to resize images to
        tie_margin: Margin for detecting ambiguous matches
        repo_dir: Optional local torch hub repo directory
        
    Returns:
        Tuple of (closest_reference_path, similarity_scores_dict)
        
    Raises:
        MultipleChartsDetectedError: If top matches are too close (ambiguous)
        ValueError: If invalid number of references provided
    """
    # Validate inputs
    if not (2 <= len(reference_paths) <= 5):
        raise ValueError(f"Expected 2-5 reference images, got {len(reference_paths)}")
    
    # Verify all paths exist
    query_path = ensure_file(query_path, "Query image")
    weights_path = ensure_file(weights_path, "Weights file")
    reference_paths = [ensure_file(ref, f"Reference {i+1}") for i, ref in enumerate(reference_paths)]
    
    # Load model
    print(f"Loading DINOv3 model on {device}...")
    model = load_dinov3_vitb16(str(weights_path), device, repo_dir)
    
    # Extract query embedding
    print(f"Processing query image: {query_path.name}")
    query_emb = get_image_embedding(str(query_path), model, device, resize_size)
    
    # Extract reference embeddings and compute similarities
    similarities = {}
    print("\nComputing similarities:")
    for i, ref_path in enumerate(reference_paths):
        print(f"  Reference {i+1}: {ref_path.name}")
        ref_emb = get_image_embedding(str(ref_path), model, device, resize_size)
        sim = cosine_sim(query_emb, ref_emb)
        similarities[str(ref_path)] = sim
        print(f"    Similarity: {sim:.6f}")
    
    # Find top 2 matches
    sorted_refs = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    best_ref, best_sim = sorted_refs[0]
    second_ref, second_sim = sorted_refs[1]
    
    # Check for ambiguous result
    diff = best_sim - second_sim
    print(f"\nDifference between top 2: {diff:.6f} (tie margin: {tie_margin})")
    
    if diff < tie_margin:
        error_msg = (
            f"Ambiguous match detected. Top 2 references have similar scores:\n"
            f"  1. {Path(best_ref).name}: {best_sim:.6f}\n"
            f"  2. {Path(second_ref).name}: {second_sim:.6f}\n"
            f"  Difference: {diff:.6f} < margin: {tie_margin}\n"
            f"Please provide more distinctive reference images or adjust tie_margin."
        )
        print(f"\n[ERROR] {error_msg}", file=sys.stderr)
        raise MultipleChartsDetectedError(error_msg)
    
    # Return closest match
    print(f"\n[RESULT] Closest match: {Path(best_ref).name} (score: {best_sim:.6f})")
    return best_ref, similarities


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Find closest matching reference image using DINOv3 embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare query against 3 references
  python %(prog)s query.jpg ref1.jpg ref2.jpg ref3.jpg -w weights.pth
  
  # Use GPU and custom tie margin
  python %(prog)s query.jpg ref1.jpg ref2.jpg ref3.jpg ref4.jpg ref5.jpg \\
      -w weights.pth --device cuda --tie-margin 0.1
  
  # Use custom resize dimension
  python %(prog)s query.jpg ref1.jpg ref2.jpg -w weights.pth --resize 518
        """
    )
    
    parser.add_argument(
        "query",
        type=str,
        help="Path to query image"
    )
    parser.add_argument(
        "references",
        type=str,
        nargs="+",
        help="Paths to 2-5 reference images"
    )
    parser.add_argument(
        "-w", "--weights",
        type=str,
        required=True,
        help="Path to DINOv3 weights file (e.g., dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth)"
    )
    parser.add_argument(
        "-d", "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to use for inference (default: cpu)"
    )
    parser.add_argument(
        "-r", "--resize",
        type=int,
        default=224,
        help="Image resize dimension (default: 224)"
    )
    parser.add_argument(
        "-t", "--tie-margin",
        type=float,
        default=0.05,
        help="Minimum difference between top 2 matches to avoid ambiguity (default: 0.05)"
    )
    parser.add_argument(
        "--repo-dir",
        type=str,
        default=None,
        help="Local torch hub repository directory for offline loading"
    )
    
    args = parser.parse_args()
    
    # Validate number of references
    if not (2 <= len(args.references) <= 5):
        parser.error(f"Expected 2-5 reference images, got {len(args.references)}")
    
    try:
        # Run matching
        closest_ref, similarities = find_closest_reference(
            query_path=args.query,
            reference_paths=args.references,
            weights_path=args.weights,
            device=args.device,
            resize_size=args.resize,
            tie_margin=args.tie_margin,
            repo_dir=args.repo_dir
        )
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print(f"Query: {Path(args.query).name}")
        print("\nSimilarity Scores:")
        for ref_path, score in sorted(similarities.items(), key=lambda x: x[1], reverse=True):
            marker = " ← MATCH" if ref_path == closest_ref else ""
            print(f"  {Path(ref_path).name}: {score:.6f}{marker}")
        print(f"\nClosest Match: {Path(closest_ref).name}")
        print("="*60)
        
        return 0
        
    except MultipleChartsDetectedError as e:
        return 1
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
