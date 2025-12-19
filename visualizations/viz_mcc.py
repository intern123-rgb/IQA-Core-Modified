"""
MCC (MacBeth Color Checker) visualization functions.

Creates Imatest-style visualizations for MCC results.
"""

from typing import Dict, Any, List, Tuple, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
# from metrices import KPIType
import numpy as np
import json
from pathlib import Path


def _load_reference_colors() -> List[Tuple[int, int, int]]:
    """
    Load MCC reference colors from JSON.
    Supports multiple MCC schema variants safely.
    """
    possible_paths = [
        Path(__file__).parent.parent / "reference_data" / "color_patches_mcc.json",
        Path("reference_data/color_patches_mcc.json"),
    ]

    for mcc_path in possible_paths:
        if not mcc_path.exists():
            continue

        with open(mcc_path, "r") as f:
            data = json.load(f)

        # -------------------------------
        # Format 1:
        # { "color_patches": [ {R,G,B}, ... ] }
        # -------------------------------
        if isinstance(data, dict) and "color_patches" in data:
            return [(p["R"], p["G"], p["B"]) for p in data["color_patches"]]

        # -------------------------------
        # Format 2:
        # Flat list [ {R,G,B}, ... ]
        # -------------------------------
        if isinstance(data, list) and "R" in data[0]:
            return [(p["R"], p["G"], p["B"]) for p in data]

        # -------------------------------
        # Format 3:
        # { "patches": [ {...}, {...} ] }
        # -------------------------------
        if isinstance(data, dict) and "patches" in data:
            colors = []
            for p in data["patches"]:

                # Case 3a: explicit RGB dict (YOUR CURRENT FILE)
                if "RGB" in p:
                    rgb = p["RGB"]
                    colors.append((rgb["R"], rgb["G"], rgb["B"]))

                # Case 3b: flat RGB
                elif all(k in p for k in ("R", "G", "B")):
                    colors.append((p["R"], p["G"], p["B"]))

                # Case 3c: rgb array
                elif "rgb" in p:
                    colors.append(tuple(p["rgb"]))

                # Case 3d: lowercase
                elif all(k in p for k in ("r", "g", "b")):
                    colors.append((p["r"], p["g"], p["b"]))

                else:
                    raise ValueError(
                        f"Unsupported MCC patch format: keys={list(p.keys())}"
                    )

            return colors

        raise ValueError(f"Unsupported MCC reference JSON format: {mcc_path}")

    # -------------------------------
    # Final fallback (never crash MCC)
    # -------------------------------
    print("[VIZ-WARNING] Could not load MCC reference JSON, using fallback colors")
    return [
        (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67),
        (133, 128, 177), (103, 189, 170), (214, 126, 44), (80, 91, 166),
        (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
        (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31),
        (187, 86, 149), (8, 133, 161), (243, 243, 242), (200, 200, 200),
        (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52)
    ]


def _create_color_comparison_grid(ax, delta_e_values: List[float],
                                   reference_colors: List[Tuple[int, int, int]],
                                   actual_colors: Optional[List[Tuple[int, int, int]]] = None):
    """
    Create Imatest-style color comparison grid with concentric squares.

    Args:
        ax: Matplotlib axis
        delta_e_values: List of ΔE00 values for each patch
        reference_colors: List of reference RGB colors
        actual_colors: List of actual measured RGB colors (optional)
    """
    # MCC layout: 4 rows x 6 columns
    rows, cols = 4, 6

    # Clear axis
    ax.clear()
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect('equal')
    ax.axis('off')

    # Patch size
    patch_size = 0.9
    inner_size = 0.6  # Size of inner square (actual color)

    patch_idx = 0
    for row in range(rows):
        for col in range(cols):
            if patch_idx >= len(delta_e_values):
                break

            # Calculate position (flip row to match standard MCC layout)
            x = col
            y = rows - 1 - row

            # Get colors
            if patch_idx < len(reference_colors):
                ref_color = np.array(reference_colors[patch_idx]) / 255.0
            else:
                ref_color = np.array([0.5, 0.5, 0.5])  # neutral gray fallback

            if actual_colors and patch_idx < len(actual_colors):
                actual_color = np.array(actual_colors[patch_idx]) / 255.0
            else:
                # If no actual color data, simulate based on Delta E
                # For visualization purposes, slightly shift the reference color
                delta_e = delta_e_values[patch_idx]
                # Simple simulation: add some noise proportional to Delta E
                noise = np.random.RandomState(patch_idx).uniform(-delta_e/50, delta_e/50, 3)
                actual_color = np.clip(ref_color + noise, 0, 1)

            # Draw outer square (reference color)
            outer_rect = mpatches.Rectangle(
                (x + (1 - patch_size) / 2, y + (1 - patch_size) / 2),
                patch_size, patch_size,
                facecolor=ref_color,
                edgecolor='black',
                linewidth=1.5
            )
            ax.add_patch(outer_rect)

            # Draw inner square (actual color)
            inner_offset = (patch_size - inner_size) / 2
            inner_rect = mpatches.Rectangle(
                (x + (1 - patch_size) / 2 + inner_offset,
                 y + (1 - patch_size) / 2 + inner_offset),
                inner_size, inner_size,
                facecolor=actual_color,
                edgecolor='white',
                linewidth=1
            )
            ax.add_patch(inner_rect)

            # Add Delta E text
            delta_e = delta_e_values[patch_idx]
            text_color = 'white' if np.mean(actual_color) < 0.5 else 'black'
            ax.text(x + 0.5, y + 0.15, f'ΔE={delta_e:.1f}',
                   ha='center', va='center', fontsize=7, fontweight='bold',
                   color=text_color,
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.3, edgecolor='none'))

            # Add patch number
            ax.text(x + 0.5, y + 0.85, f'{patch_idx + 1}',
                   ha='center', va='center', fontsize=6,
                   color=text_color,
                   bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.5, edgecolor='none'))

            patch_idx += 1

    ax.set_title('Color Accuracy: Reference (outer) vs Actual (inner)',
                fontsize=11, fontweight='bold', pad=10)


def create_mcc_results_visualization(kpi_results: Dict[str, Any], output_path: str) -> None:
    """
    Create Imatest-style visualization for MCC/ColorChecker results.

    Shows per-patch metrics for all KPIs.

    Args:
        kpi_results: Dictionary of KPI results
        output_path: Path to save visualization
    """
    # Create figure with subplots (5 rows x 2 columns for better layout)
    fig = plt.figure(figsize=(16, 16))
    gs = fig.add_gridspec(5, 2, hspace=0.35, wspace=0.3)

    # Extract data from results (handle both lowercase and capitalized keys)
    snr_result = kpi_results.get('snr_y', {})
    color_accuracy_result = kpi_results.get('Color_Accuracy_Error', kpi_results.get('color_accuracy_error', {}))
    exposure_result = kpi_results.get('Mean_Exposure_Error', kpi_results.get('mean_exposure_error', {}))
    wb_result = kpi_results.get('Mean_White_Balance_Error', kpi_results.get('mean_white_balance_error', {}))
    chroma_result = kpi_results.get('Mean_Chroma_Saturation_Error', kpi_results.get('mean_chroma_saturation_error', {}))
    
    # Plot 1: SNR per patch (Multi-channel: R, G, B, Y) - NEUTRAL PATCHES ONLY
    ax1 = fig.add_subplot(gs[0, 0])
    if isinstance(snr_result, dict):
        # Check if we have multi-channel SNR data at top level (Imatest-style)
        if ('per_patch_snr_R' in snr_result and 'per_patch_snr_G' in snr_result and
            'per_patch_snr_B' in snr_result and 'per_patch_snr_Y' in snr_result):

            # SNR calculator already returns only neutral patches (6 values)
            # No need to slice - these are already the 6 neutral patches
            per_patch_snr_R = snr_result['per_patch_snr_R']
            per_patch_snr_G = snr_result['per_patch_snr_G']
            per_patch_snr_B = snr_result['per_patch_snr_B']
            per_patch_snr_Y = snr_result['per_patch_snr_Y']

            num_neutral_patches = len(per_patch_snr_R)
            x = np.arange(1, num_neutral_patches + 1)

            print(f"[VIZ-DEBUG] Plotting SNR for {num_neutral_patches} neutral patches (4 channels: R, G, B, Y)")
            if num_neutral_patches > 0:
                print(f"[VIZ-DEBUG] SNR R range: {min(per_patch_snr_R):.2f} to {max(per_patch_snr_R):.2f}")
                print(f"[VIZ-DEBUG] SNR G range: {min(per_patch_snr_G):.2f} to {max(per_patch_snr_G):.2f}")
                print(f"[VIZ-DEBUG] SNR B range: {min(per_patch_snr_B):.2f} to {max(per_patch_snr_B):.2f}")
                print(f"[VIZ-DEBUG] SNR Y range: {min(per_patch_snr_Y):.2f} to {max(per_patch_snr_Y):.2f}")

            # Only plot if we have data
            if num_neutral_patches > 0:
                # Line plot (Imatest/DxO-style) - easier to see trends across patches
                ax1.plot(x, per_patch_snr_R, marker='o', linewidth=2, markersize=5,
                        label='Red', color='#FF6B6B', alpha=0.9)
                ax1.plot(x, per_patch_snr_G, marker='s', linewidth=2, markersize=5,
                        label='Green', color='#4ECDC4', alpha=0.9)
                ax1.plot(x, per_patch_snr_B, marker='^', linewidth=2, markersize=5,
                        label='Blue', color='#45B7D1', alpha=0.9)
                ax1.plot(x, per_patch_snr_Y, marker='D', linewidth=2, markersize=5,
                        label='Luminance', color='#95A5A6', alpha=0.9)

                # X-axis labels for neutral patches
                neutral_labels = ['White\n(19)', 'N8\n(20)', 'N6.5\n(21)', 'N5\n(22)', 'N3.5\n(23)', 'Black\n(24)']
                ax1.set_xlabel('Neutral Patch', fontsize=10, fontweight='bold')
                ax1.set_ylabel('SNR (dB)', fontsize=10, fontweight='bold')
                ax1.set_title('SNR - Neutral Patches Only (R, G, B, Y)', fontsize=11, fontweight='bold')
                ax1.legend(loc='best', fontsize=9, framealpha=0.9)
                ax1.grid(True, alpha=0.3, linestyle='--')
                ax1.set_xticks(x)
                ax1.set_xticklabels(neutral_labels[:num_neutral_patches], fontsize=8)
                ax1.set_xlim(0.5, num_neutral_patches + 0.5)
            else:
                ax1.text(0.5, 0.5, 'SNR data\nnot available', ha='center', va='center')
                ax1.set_title('SNR per Patch')

        # Fallback: Single-channel SNR (legacy format) - check nested structure
        elif 'metrics' in snr_result:
            snr_data = snr_result.get('metrics', {}).get('snr', {})
            if 'per_patch_snr' in snr_data:
                per_patch_snr = snr_data['per_patch_snr']
                patch_indices = list(range(1, len(per_patch_snr) + 1))

                print(f"[VIZ-DEBUG] Plotting SNR for {len(per_patch_snr)} patches (single channel)")
                print(f"[VIZ-DEBUG] SNR range: {min(per_patch_snr):.2f} to {max(per_patch_snr):.2f}")

                ax1.bar(patch_indices, per_patch_snr, color='lightcoral', alpha=0.7, edgecolor='darkred')
                avg_snr = snr_data.get('average_snr', {}).get('luminance', 0)
                ax1.axhline(y=avg_snr, color='red', linestyle='--', label=f"Mean: {avg_snr:.2f}")
                ax1.set_xlabel('Patch Number', fontsize=10, fontweight='bold')
                ax1.set_ylabel('SNR (dB)', fontsize=10, fontweight='bold')
                ax1.set_title('SNR per Patch', fontsize=11, fontweight='bold')
                ax1.legend()
                ax1.grid(axis='y', alpha=0.3)
            else:
                ax1.text(0.5, 0.5, 'SNR data\nnot available', ha='center', va='center')
                ax1.set_title('SNR per Patch')
        else:
            ax1.text(0.5, 0.5, 'SNR data\nnot available', ha='center', va='center')
            ax1.set_title('SNR per Patch')
    else:
        ax1.text(0.5, 0.5, 'SNR data\nnot available', ha='center', va='center')
        ax1.set_title('SNR per Patch')

    # Plot 2: Color Comparison Grid (Imatest-style)
    ax2 = fig.add_subplot(gs[0, 1])
    if isinstance(color_accuracy_result, dict) and 'metrics' in color_accuracy_result:
        delta_e_data = color_accuracy_result.get('metrics', {}).get('color_difference', {})
        if 'per_patch_deltaE00' in delta_e_data:
            delta_e_values = delta_e_data['per_patch_deltaE00']

            print(f"[VIZ-DEBUG] Creating color comparison grid for {len(delta_e_values)} patches")
            print(f"[VIZ-DEBUG] DeltaE00 range: {min(delta_e_values):.2f} to {max(delta_e_values):.2f}")

            # Load reference colors
            reference_colors = _load_reference_colors()

            # Check if actual colors are provided in the result
            actual_colors = delta_e_data.get('actual_colors', None)

            # Create color comparison grid
            _create_color_comparison_grid(ax2, delta_e_values, reference_colors, actual_colors)
    else:
        ax2.text(0.5, 0.5, 'Color accuracy\ndata not available', ha='center', va='center')
        ax2.set_title('Color Accuracy Comparison')
    
    # Plot 3a: Exposure Analysis Log (Left plot - row 2, column 0)
    ax3a = fig.add_subplot(gs[2, 0])

    # Plot 3b: Pixel/Max vs Gray Patch (Right plot - row 2, column 1)
    ax3b = fig.add_subplot(gs[2, 1])

    if isinstance(exposure_result, dict) and 'metrics' in exposure_result:
        exp_data = exposure_result.get('metrics', {}).get('exposure_error', {})
        if 'per_patch_exposure' in exp_data:
            # Exposure calculator already returns only neutral patches (6 values)
            neutral_exp_Y = exp_data['per_patch_exposure']
            neutral_exp_R = exp_data.get('per_patch_exposure_R', neutral_exp_Y)
            neutral_exp_G = exp_data.get('per_patch_exposure_G', neutral_exp_Y)
            neutral_exp_B = exp_data.get('per_patch_exposure_B', neutral_exp_Y)

            # Get gamma value
            gamma = exp_data.get('gamma', 0.5)
            exposure_error = exp_data.get('exposure_error', 0.0)

            print(f"[VIZ-DEBUG] Plotting Exposure Analysis for {len(neutral_exp_Y)} neutral patches")
            print(f"[VIZ-DEBUG] Gamma: {gamma:.3f}, Exposure Error: {exposure_error:.3f}")
            if len(neutral_exp_Y) > 0:
                print(f"[VIZ-DEBUG] Neutral R range: {min(neutral_exp_R):.3f} to {max(neutral_exp_R):.3f}")
                print(f"[VIZ-DEBUG] Neutral G range: {min(neutral_exp_G):.3f} to {max(neutral_exp_G):.3f}")
                print(f"[VIZ-DEBUG] Neutral B range: {min(neutral_exp_B):.3f} to {max(neutral_exp_B):.3f}")
                print(f"[VIZ-DEBUG] Neutral Y range: {min(neutral_exp_Y):.3f} to {max(neutral_exp_Y):.3f}")

            # Reference luminance values for neutral patches (normalized 0-1)
            # These represent the expected luminance values for the 6 neutral patches
            # From MCC reference: White(243), N8(200), N6.5(160), N5(122), N3.5(85), Black(52)
            ref_values = np.array([243, 200, 160, 122, 85, 52]) / 255.0

            # Calculate log values for the left plot
            epsilon = 0.01  # Small offset to avoid log(0)
            log_ref = np.log10(ref_values + epsilon)

            # Convert to numpy arrays
            neutral_exp_R = np.array(neutral_exp_R)
            neutral_exp_G = np.array(neutral_exp_G)
            neutral_exp_B = np.array(neutral_exp_B)
            neutral_exp_Y = np.array(neutral_exp_Y)

            if len(neutral_exp_Y) != len(ref_values):
                ax3a.text(
                    0.5, 0.5, 'Exposure data unavailable',
                    ha='center', va='center',
                    transform=ax3a.transAxes
                )
                ax3a.set_title('Exposure Analysis Log')
                ax3b.text(
                    0.5, 0.5, 'Exposure data unavailable',
                    ha='center', va='center',
                    transform=ax3b.transAxes
                )
                ax3b.set_title('Pixel/Max vs Gray Patch')
            
            else:
                def safe_log10(arr, eps=1e-6):
                    arr = np.array(arr, dtype=float)
                    out = np.full_like(arr, np.nan)
                    valid = arr > 0
                    out[valid] = np.log10(arr[valid] + eps)
                    return out

                log_measured_R = safe_log10(neutral_exp_R)
                log_measured_G = safe_log10(neutral_exp_G)
                log_measured_B = safe_log10(neutral_exp_B)
                log_measured_Y = safe_log10(neutral_exp_Y)

                # Debug: Print actual values
                print(f"[VIZ-DEBUG] Log Reference values: {log_ref}")
                print(f"[VIZ-DEBUG] Log Measured Y values: {log_measured_Y}")
                print(f"[VIZ-DEBUG] Neutral exp Y values: {neutral_exp_Y}")
                print(f"[VIZ-DEBUG] Ref values: {ref_values}")

                # LEFT PLOT: Exposure Analysis Log
                # Plot scatter points, connecting lines (solid), and fitted lines (dotted)

                # ---------- RED CHANNEL ----------
                valid_R = np.isfinite(log_ref) & np.isfinite(log_measured_R)

                ax3a.scatter(
                    log_ref[valid_R], log_measured_R[valid_R],
                    color='#FF6B6B', s=60, alpha=0.8, marker='o',
                    edgecolors='darkred', linewidths=1, zorder=3
                )
                ax3a.plot(
                    log_ref[valid_R], log_measured_R[valid_R],
                    color='#FF6B6B', linewidth=2, alpha=0.9,
                    linestyle='-', label='Red', zorder=2
                )

                if np.sum(valid_R) >= 2:
                    z_R = np.polyfit(log_ref[valid_R], log_measured_R[valid_R], 1)
                    p_R = np.poly1d(z_R)
                    ax3a.plot(
                        log_ref[valid_R], p_R(log_ref[valid_R]),
                        color='#FF6B6B', linewidth=1.5,
                        alpha=0.6, linestyle=':', zorder=1
                    )


                # ---------- GREEN CHANNEL ----------
                valid_G = np.isfinite(log_ref) & np.isfinite(log_measured_G)

                ax3a.scatter(
                    log_ref[valid_G], log_measured_G[valid_G],
                    color='#4ECDC4', s=60, alpha=0.8, marker='s',
                    edgecolors='darkgreen', linewidths=1, zorder=3
                )
                ax3a.plot(
                    log_ref[valid_G], log_measured_G[valid_G],
                    color='#4ECDC4', linewidth=2, alpha=0.9,
                    linestyle='-', label='Green', zorder=2
                )

                if np.sum(valid_G) >= 2:
                    z_G = np.polyfit(log_ref[valid_G], log_measured_G[valid_G], 1)
                    p_G = np.poly1d(z_G)
                    ax3a.plot(
                        log_ref[valid_G], p_G(log_ref[valid_G]),
                        color='#4ECDC4', linewidth=1.5,
                        alpha=0.6, linestyle=':', zorder=1
                    )


                # ---------- BLUE CHANNEL ----------
                valid_B = np.isfinite(log_ref) & np.isfinite(log_measured_B)

                ax3a.scatter(
                    log_ref[valid_B], log_measured_B[valid_B],
                    color='#45B7D1', s=60, alpha=0.8, marker='^',
                    edgecolors='darkblue', linewidths=1, zorder=3
                )
                ax3a.plot(
                    log_ref[valid_B], log_measured_B[valid_B],
                    color='#45B7D1', linewidth=2, alpha=0.9,
                    linestyle='-', label='Blue', zorder=2
                )

                if np.sum(valid_B) >= 2:
                    z_B = np.polyfit(log_ref[valid_B], log_measured_B[valid_B], 1)
                    p_B = np.poly1d(z_B)
                    ax3a.plot(
                        log_ref[valid_B], p_B(log_ref[valid_B]),
                        color='#45B7D1', linewidth=1.5,
                        alpha=0.6, linestyle=':', zorder=1
                    )


                # ---------- LUMINANCE (Y) CHANNEL ----------
                valid_Y = np.isfinite(log_ref) & np.isfinite(log_measured_Y)

                ax3a.scatter(
                    log_ref[valid_Y], log_measured_Y[valid_Y],
                    color='#95A5A6', s=60, alpha=0.8, marker='D',
                    edgecolors='black', linewidths=1, zorder=3
                )
                ax3a.plot(
                    log_ref[valid_Y], log_measured_Y[valid_Y],
                    color='#95A5A6', linewidth=2, alpha=0.9,
                    linestyle='-', label='Luminance', zorder=2
                )

                if np.sum(valid_Y) >= 2:
                    z_Y = np.polyfit(log_ref[valid_Y], log_measured_Y[valid_Y], 1)
                    p_Y = np.poly1d(z_Y)
                    ax3a.plot(
                        log_ref[valid_Y], p_Y(log_ref[valid_Y]),
                        color='#95A5A6', linewidth=1.5,
                        alpha=0.6, linestyle=':', zorder=1
                    )


                # ---------- R² COMPUTATION (SAFE) ----------
                if np.sum(valid_Y) >= 2:
                    y_ref = log_ref[valid_Y]
                    y_meas = log_measured_Y[valid_Y]

                    if np.std(y_meas) > 0 and np.std(y_ref) > 0:
                        r = np.corrcoef(y_ref, y_meas)[0, 1]
                        r_squared = r ** 2
                    else:
                        r_squared = np.nan
                else:
                    r_squared = np.nan


                # ---------- AXIS / TITLE ----------
                ax3a.set_xlabel('Log Reference', fontsize=10, fontweight='bold')
                ax3a.set_ylabel('Log Measured', fontsize=10, fontweight='bold')
                ax3a.set_title(
                    f'Exposure Analysis Log\nGamma: {gamma:.2f}  R²: {r_squared:.3f}\n'
                    '(Solid=Actual, Dotted=Fitted)',
                    fontsize=10, fontweight='bold'
                )
                ax3a.legend(loc='best', fontsize=9)
                ax3a.grid(True, alpha=0.3, linestyle='--')

                # RIGHT PLOT: Pixel/Max vs Gray Patch
                x_patches = np.arange(1, len(neutral_exp_Y) + 1)

                # Plot the normalized exposure values for each channel
                ax3b.plot(x_patches, neutral_exp_R, marker='o', linewidth=2, markersize=6,
                        color='#FF6B6B', alpha=0.9, label='Red')
                ax3b.plot(x_patches, neutral_exp_G, marker='s', linewidth=2, markersize=6,
                        color='#4ECDC4', alpha=0.9, label='Green')
                ax3b.plot(x_patches, neutral_exp_B, marker='^', linewidth=2, markersize=6,
                        color='#45B7D1', alpha=0.9, label='Blue')
                ax3b.plot(x_patches, neutral_exp_Y, marker='D', linewidth=2, markersize=6,
                        color='#95A5A6', alpha=0.9, label='Luminance')

                # Calculate dynamic Y-axis limits based on actual data range
                all_values = np.concatenate([neutral_exp_R, neutral_exp_G, neutral_exp_B, neutral_exp_Y])
                y_min = max(0, np.min(all_values) - 0.1)  # Add 10% margin, but don't go below 0
                y_max = np.max(all_values) + 0.1  # Add 10% margin above max

                ax3b.set_xlabel('Gray Patch', fontsize=10, fontweight='bold')
                ax3b.set_ylabel('Value', fontsize=10, fontweight='bold')
                ax3b.set_title(f'Pixel/Max vs Gray Patch\nMean Exposure Error: {exposure_error:.2f}',fontsize=11, fontweight='bold')
                ax3b.legend(loc='best', fontsize=9)
                ax3b.grid(True, alpha=0.3, linestyle='--')
                ax3b.set_xticks(x_patches)
                ax3b.set_xlim(0.5, len(neutral_exp_Y) + 0.5)
                ax3b.set_ylim(y_min, y_max)

    else:
        ax3a.text(0.5, 0.5, 'Exposure data\nnot available', ha='center', va='center')
        ax3a.set_title('Exposure Analysis Log')
        ax3b.text(0.5, 0.5, 'Exposure data\nnot available', ha='center', va='center')
        ax3b.set_title('Pixel/Max vs Gray Patch')

    # Plot 4: White Balance Error (Neutral Patches Only) - LAB chroma deviation
    ax4 = fig.add_subplot(gs[3, 0])
    if isinstance(wb_result, dict) and 'metrics' in wb_result:
        wb_data = wb_result.get('metrics', {}).get('white_balance', {})

        # White Balance Error: sqrt(a*^2 + b*^2) for neutral patches (18-23)
        if 'per_patch_wb' in wb_data:
            per_patch_wb = wb_data['per_patch_wb']
            # Neutral patches are indices 18-23, but in the per_patch_wb array they're 0-5
            neutral_patch_labels = ['White (19)', 'N8 (20)', 'N6.5 (21)', 'N5 (22)', 'N3.5 (23)', 'Black (24)']
            patch_indices = list(range(1, len(per_patch_wb) + 1))

            print(f"[VIZ-DEBUG] Plotting White Balance Error for {len(per_patch_wb)} neutral patches")
            print(f"[VIZ-DEBUG] WB range: {min(per_patch_wb):.2f} to {max(per_patch_wb):.2f}")

            # Color bars based on WB error value (lower is better)
            colors = []
            for wb in per_patch_wb:
                if wb < 2.0:
                    colors.append('#4ECDC4')  # Teal (excellent)
                elif wb < 4.0:
                    colors.append('#95E1D3')  # Light green (good)
                elif wb < 6.0:
                    colors.append('#FFE66D')  # Yellow (acceptable)
                else:
                    colors.append('#FF6B6B')  # Red (poor)

            ax4.bar(patch_indices, per_patch_wb, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

            # Add mean line
            wb_mean = wb_data.get('White Balance Error Mean', np.mean(per_patch_wb))
            ax4.axhline(y=wb_mean, color='red', linestyle='--', linewidth=2, label=f"Mean: {wb_mean:.2f}")

            ax4.set_xlabel('Neutral Patch', fontsize=10, fontweight='bold')
            ax4.set_ylabel('WB Error (LAB Chroma)', fontsize=10, fontweight='bold')
            ax4.set_title('White Balance Error (Neutral Patches 19-24)', fontsize=11, fontweight='bold')
            ax4.set_xticks(patch_indices)
            ax4.set_xticklabels(neutral_patch_labels, rotation=45, ha='right', fontsize=8)
            ax4.legend(loc='upper right', fontsize=8)
            ax4.grid(axis='y', alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'White Balance\ndata not available', ha='center', va='center')
            ax4.set_title('White Balance Error (Neutral Patches)')
    else:
        ax4.text(0.5, 0.5, 'White Balance\ndata not available', ha='center', va='center')
        ax4.set_title('White Balance Error (Neutral Patches)')
    
    # Plot 5: Chroma Saturation Error (Chromatic Patches Only)
    ax5 = fig.add_subplot(gs[3, 1])
    if isinstance(chroma_result, dict) and 'per_patch_saturation_error' in chroma_result:
        per_patch_saturation_error = chroma_result['per_patch_saturation_error']

        # Extract only chromatic patches (indices 0-17)
        chromatic_indices = list(range(0, 18))
        chromatic_saturation_errors = [per_patch_saturation_error[i] for i in chromatic_indices if i < len(per_patch_saturation_error)]
        chromatic_patch_labels = list(range(1, len(chromatic_saturation_errors) + 1))

        print(f"[VIZ-DEBUG] Plotting Chroma Saturation Error for {len(chromatic_saturation_errors)} chromatic patches")
        print(f"[VIZ-DEBUG] Saturation Error range: {min(chromatic_saturation_errors):.2f} to {max(chromatic_saturation_errors):.2f}")

        # Color bars based on saturation error (closer to 0 is better)
        colors = []
        for err in chromatic_saturation_errors:
            abs_err = abs(err)
            if abs_err < 0.1:
                colors.append('#4ECDC4')  # Teal (excellent)
            elif abs_err < 0.2:
                colors.append('#95E1D3')  # Light green (good)
            elif abs_err < 0.3:
                colors.append('#FFE66D')  # Yellow (acceptable)
            else:
                colors.append('#FF6B6B')  # Red (poor)

        ax5.bar(chromatic_patch_labels, chromatic_saturation_errors, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

        # Add mean line for chromatic patches
        chroma_mean = chroma_result.get('mean_saturation_error_chromatic', np.mean(chromatic_saturation_errors))
        ax5.axhline(y=chroma_mean, color='red', linestyle='--', linewidth=2, label=f"Mean: {chroma_mean:.3f}")
        ax5.axhline(y=0, color='green', linestyle='-', linewidth=1, alpha=0.5, label='Ideal (0)')

        ax5.set_xlabel('Chromatic Patch Number (1-18)', fontsize=10, fontweight='bold')
        ax5.set_ylabel('Saturation Error', fontsize=10, fontweight='bold')
        ax5.set_title('Chroma Saturation Error (Chromatic Patches 1-18)', fontsize=11, fontweight='bold')
        ax5.legend(loc='best', fontsize=8)
        ax5.grid(axis='y', alpha=0.3)
    else:
        ax5.text(0.5, 0.5, 'Chroma Saturation\ndata not available', ha='center', va='center')
        ax5.set_title('Chroma Saturation Error (Chromatic Patches)')

    # Plot 6: Summary statistics (spans bottom row, both columns)
    ax6 = fig.add_subplot(gs[4, :])

    summary_text = ""

    # SNR summary (multi-channel)
    if isinstance(snr_result, dict):
        # Check top-level for multi-channel data
        if 'per_patch_snr_R' in snr_result:
            summary_text += f"SNR (dB) - Multi-channel:\n"
            summary_text += f"  R: {np.mean(snr_result['per_patch_snr_R']):.2f} "
            summary_text += f"({min(snr_result['per_patch_snr_R']):.1f}-{max(snr_result['per_patch_snr_R']):.1f})\n"
            summary_text += f"  G: {np.mean(snr_result['per_patch_snr_G']):.2f} "
            summary_text += f"({min(snr_result['per_patch_snr_G']):.1f}-{max(snr_result['per_patch_snr_G']):.1f})\n"
            summary_text += f"  B: {np.mean(snr_result['per_patch_snr_B']):.2f} "
            summary_text += f"({min(snr_result['per_patch_snr_B']):.1f}-{max(snr_result['per_patch_snr_B']):.1f})\n"
            summary_text += f"  Y: {np.mean(snr_result['per_patch_snr_Y']):.2f} "
            summary_text += f"({min(snr_result['per_patch_snr_Y']):.1f}-{max(snr_result['per_patch_snr_Y']):.1f})\n\n"
        # Fallback: Single-channel SNR in nested structure
        elif 'metrics' in snr_result:
            snr_data = snr_result.get('metrics', {}).get('snr', {})
            if 'per_patch_snr' in snr_data:
                snr_patches = snr_data['per_patch_snr']
                summary_text += f"SNR (dB):\n"
                summary_text += f"  Mean: {np.mean(snr_patches):.2f}\n"
                summary_text += f"  Range: {min(snr_patches):.2f} - {max(snr_patches):.2f}\n\n"

    # Color Accuracy summary
    if isinstance(color_accuracy_result, dict) and 'metrics' in color_accuracy_result:
        delta_e_data = color_accuracy_result.get('metrics', {}).get('color_difference', {})
        if 'per_patch_deltaE00' in delta_e_data:
            summary_text += f"Color Accuracy (ΔE00):\n"
            summary_text += f"  Mean: {delta_e_data.get('mean_deltaE00', 0):.2f}\n"
            summary_text += f"  Range: {delta_e_data.get('min_deltaE00', 0):.2f} - {delta_e_data.get('max_deltaE00', 0):.2f}\n\n"

    # Exposure summary
    if isinstance(exposure_result, dict) and 'metrics' in exposure_result:
        exp_data = exposure_result.get('metrics', {}).get('exposure_error', {})
        if 'per_patch_exposure' in exp_data:
            exp_patches = exp_data['per_patch_exposure']
            summary_text += f"Exposure Error:\n"
            summary_text += f"  Mean: {np.mean(exp_patches):.2f}\n"
            summary_text += f"  Range: {min(exp_patches):.2f} - {max(exp_patches):.2f}\n\n"

    # White Balance Error summary (Neutral patches only)
    if isinstance(wb_result, dict) and 'metrics' in wb_result:
        wb_data = wb_result.get('metrics', {}).get('white_balance', {})
        if 'per_patch_wb' in wb_data:
            wb_patches = wb_data['per_patch_wb']
            summary_text += f"White Balance Error (Neutral Patches):\n"
            summary_text += f"  Mean: {np.mean(wb_patches):.2f}\n"
            summary_text += f"  Range: {min(wb_patches):.2f} - {max(wb_patches):.2f}\n\n"

    # Chroma Saturation Error summary (Chromatic patches only)
    if isinstance(chroma_result, dict) and 'per_patch_saturation_error' in chroma_result:
        # Extract chromatic patches (0-17)
        chromatic_indices = list(range(0, 18))
        per_patch_saturation_error = chroma_result['per_patch_saturation_error']
        chromatic_errors = [per_patch_saturation_error[i] for i in chromatic_indices if i < len(per_patch_saturation_error)]

        if chromatic_errors:
            mean_error = chroma_result.get('mean_saturation_error_chromatic', np.mean(chromatic_errors))
            summary_text += f"Chroma Saturation Error (Chromatic Patches):\n"
            summary_text += f"  Mean: {mean_error:.3f}\n"
            summary_text += f"  Range: {min(chromatic_errors):.3f} - {max(chromatic_errors):.3f}\n"
            summary_text += f"  Patches analyzed: {len(chromatic_errors)}/18\n"

    if summary_text:
        ax6.text(0.05, 0.95, summary_text, fontsize=9, verticalalignment='top',
                family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                transform=ax6.transAxes)
        ax6.set_title('Summary Statistics', fontsize=11, fontweight='bold')
    else:
        ax6.text(0.5, 0.5, 'No summary\ndata available', ha='center', va='center')
        ax6.set_title('Summary Statistics')

    ax6.axis('off')
    
    fig.suptitle('MCC ColorChecker Analysis', fontsize=14, fontweight='bold', y=0.995)
    
    # Save
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"[VIZ] Saved MCC results visualization: {output_path}")

