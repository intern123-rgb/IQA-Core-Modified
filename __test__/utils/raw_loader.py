"""
RAW image loading and conversion utilities for testing.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import cv2


def load_raw_image(
    raw_path: str,
    width: int = 1280,
    height: int = 720,
    bit_depth: int = 10,
    bayer_pattern: str = "RGGB"
) -> np.ndarray:
    """
    Load a Bayer RAW image from file.
    
    Args:
        raw_path: Path to the RAW file
        width: Image width in pixels
        height: Image height in pixels
        bit_depth: Bit depth (8, 10, 12, 14, 16)
        bayer_pattern: Bayer pattern (RGGB, BGGR, GRBG, GBRG)
    
    Returns:
        numpy array of shape (height, width) with RAW Bayer data
    """
    raw_path = Path(raw_path)
    
    if not raw_path.exists():
        raise FileNotFoundError(f"RAW file not found: {raw_path}")
    
    # Calculate expected file size
    if bit_depth <= 8:
        dtype = np.uint8
        bytes_per_pixel = 1
    elif bit_depth <= 16:
        dtype = np.uint16
        bytes_per_pixel = 2
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")
    
    expected_size = width * height * bytes_per_pixel
    actual_size = raw_path.stat().st_size
    
    # Read RAW data
    with open(raw_path, 'rb') as f:
        raw_data = np.fromfile(f, dtype=dtype, count=width * height)
    
    # Reshape to image dimensions
    raw_image = raw_data.reshape((height, width))
    
    # Scale to full bit depth range if needed
    if bit_depth < 16 and dtype == np.uint16:
        max_val = (1 << bit_depth) - 1
        raw_image = (raw_image.astype(np.float32) / max_val * 65535).astype(np.uint16)
    
    return raw_image


def convert_raw_to_rgb(
    raw_image: np.ndarray,
    bayer_pattern: str = "RGGB",
    demosaic_algorithm: str = "bilinear"
) -> np.ndarray:
    """
    Convert Bayer RAW image to RGB using simple demosaicing.
    
    Args:
        raw_image: Bayer RAW image array (height, width)
        bayer_pattern: Bayer pattern (RGGB, BGGR, GRBG, GBRG)
        demosaic_algorithm: Demosaicing algorithm ('bilinear', 'vng', 'edge_aware')
    
    Returns:
        RGB image array of shape (height, width, 3)
    """
    # Map bayer pattern to OpenCV code
    bayer_codes = {
        "RGGB": cv2.COLOR_BAYER_BG2RGB,  # OpenCV uses BG for RGGB
        "BGGR": cv2.COLOR_BAYER_RG2RGB,
        "GRBG": cv2.COLOR_BAYER_GB2RGB,
        "GBRG": cv2.COLOR_BAYER_GR2RGB,
    }
    
    if bayer_pattern not in bayer_codes:
        raise ValueError(f"Unsupported Bayer pattern: {bayer_pattern}")
    
    # Convert to 8-bit for OpenCV demosaicing
    if raw_image.dtype == np.uint16:
        raw_8bit = (raw_image / 256).astype(np.uint8)
    else:
        raw_8bit = raw_image.astype(np.uint8)
    
    # Demosaic using OpenCV
    rgb_image = cv2.cvtColor(raw_8bit, bayer_codes[bayer_pattern])
    
    return rgb_image


def create_synthetic_raw_image(
    width: int = 1280,
    height: int = 720,
    pattern: str = "gradient",
    bayer_pattern: str = "RGGB",
    bit_depth: int = 10
) -> np.ndarray:
    """
    Create a synthetic Bayer RAW image for testing.
    
    Args:
        width: Image width
        height: Image height
        pattern: Pattern type ('gradient', 'checkerboard', 'uniform', 'noise')
        bayer_pattern: Bayer pattern
        bit_depth: Bit depth
    
    Returns:
        Synthetic Bayer RAW image
    """
    max_val = (1 << bit_depth) - 1
    
    if pattern == "gradient":
        # Create horizontal gradient
        gradient = np.linspace(0, max_val, width, dtype=np.uint16)
        raw_image = np.tile(gradient, (height, 1))
    
    elif pattern == "checkerboard":
        # Create checkerboard pattern
        block_size = 64
        raw_image = np.zeros((height, width), dtype=np.uint16)
        for i in range(0, height, block_size):
            for j in range(0, width, block_size):
                if ((i // block_size) + (j // block_size)) % 2 == 0:
                    raw_image[i:i+block_size, j:j+block_size] = max_val
    
    elif pattern == "uniform":
        # Create uniform gray
        raw_image = np.full((height, width), max_val // 2, dtype=np.uint16)
    
    elif pattern == "noise":
        # Create random noise
        raw_image = np.random.randint(0, max_val + 1, (height, width), dtype=np.uint16)
    
    else:
        raise ValueError(f"Unsupported pattern: {pattern}")
    
    return raw_image


def save_raw_image(
    raw_image: np.ndarray,
    output_path: str,
    bit_depth: int = 10
) -> None:
    """
    Save a Bayer RAW image to file.
    
    Args:
        raw_image: Bayer RAW image array
        output_path: Output file path
        bit_depth: Bit depth
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Ensure correct dtype
    if bit_depth <= 8:
        raw_image = raw_image.astype(np.uint8)
    else:
        raw_image = raw_image.astype(np.uint16)
    
    # Write to file
    with open(output_path, 'wb') as f:
        raw_image.tofile(f)

