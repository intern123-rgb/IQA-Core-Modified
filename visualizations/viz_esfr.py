"""
eSFR visualization functions.

Creates Imatest-style visualizations for eSFR/MTF results.
"""

from typing import Dict, Any
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def create_esfr_results_visualization(kpi_results: Dict[str, Any], output_path: str) -> None:
    """
    Create Imatest-style visualization for eSFR/MTF results.

    Shows MTF curves and sharpness metrics.

    Args:
        kpi_results: Dictionary of KPI results
        output_path: Path to save visualization
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    fig.suptitle('eSFR MTF Analysis', fontsize=16, fontweight='bold')

    # Extract MTF data
    mtf50_result = kpi_results.get('mtf50', {})
    mtf20_result = kpi_results.get('mtf20', {})
    dr_result = kpi_results.get('dr_result', {})

    # Extract per-region values and calculate means
    per_region_mtf50 = mtf50_result.get('per_region_mtf50', []) if isinstance(mtf50_result, dict) else []
    per_region_mtf20 = mtf20_result.get('per_region_mtf20', []) if isinstance(mtf20_result, dict) else []

    # Calculate mean values from per-region data
    import numpy as np
    mtf50_value = np.mean(per_region_mtf50) if len(per_region_mtf50) > 0 else 0
    mtf20_value = np.mean(per_region_mtf20) if len(per_region_mtf20) > 0 else 0

    # Plot 1: MTF50 and MTF20 mean values
    ax1 = axes[0, 0]
    metrics = ['MTF50 (Mean)', 'MTF20 (Mean)']
    values = [mtf50_value, mtf20_value]
    ax1.bar(metrics, values, color=['steelblue', 'coral'], alpha=0.7, edgecolor='navy')
    ax1.set_ylabel('MTF Value (cycles/pixel)', fontsize=11, fontweight='bold')
    ax1.set_title('MTF Sharpness Metrics', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    for i, v in enumerate(values):
        ax1.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')

    # Plot 2: MTF curve - ENHANCED WITH INDUSTRY STANDARD MARKERS
    ax2 = axes[0, 1]
    mtf_curve_data = None
    if isinstance(mtf50_result, dict) and 'mtf_curve' in mtf50_result:
        mtf_curve_data = mtf50_result['mtf_curve']

    if mtf_curve_data and 'frequencies' in mtf_curve_data and 'mtf_values' in mtf_curve_data:
        frequencies = mtf_curve_data['frequencies']
        mtf_values_curve = [v * 100 for v in mtf_curve_data['mtf_values']]

        # Plot MTF curve
        ax2.plot(frequencies, mtf_values_curve, 'b-', linewidth=2.5, marker='o', markersize=3,
                label='MTF Response', zorder=3)

        # ENHANCEMENT 1: Add Nyquist frequency marker (0.5 cycles/pixel)
        ax2.axvline(x=0.5, color='green', linestyle=':', linewidth=2, alpha=0.7,
                   label='Nyquist (0.5 c/p)', zorder=1)

        # Horizontal threshold lines
        ax2.axhline(y=50, color='r', linestyle='--', alpha=0.5, linewidth=1.5, zorder=1)
        ax2.axhline(y=20, color='orange', linestyle='--', alpha=0.5, linewidth=1.5, zorder=1)

        # ENHANCEMENT 2: Mark MTF50 and MTF20 points on the curve
        if mtf50_value > 0 and mtf50_value <= 1.0:
            ax2.plot(mtf50_value, 50, 'ro', markersize=10, markeredgewidth=2,
                    markeredgecolor='darkred', zorder=4,
                    label=f'MTF50 = {mtf50_value:.3f} c/p')
            ax2.plot([mtf50_value, mtf50_value], [0, 50], 'r--', linewidth=1, alpha=0.4, zorder=2)

        if mtf20_value > 0 and mtf20_value <= 1.0:
            ax2.plot(mtf20_value, 20, 'o', color='orange', markersize=10,
                    markeredgewidth=2, markeredgecolor='darkorange', zorder=4,
                    label=f'MTF20 = {mtf20_value:.3f} c/p')
            ax2.plot([mtf20_value, mtf20_value], [0, 20], color='orange',
                    linestyle='--', linewidth=1, alpha=0.4, zorder=2)

        ax2.set_xlabel('Frequency (cycles/pixel)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('MTF (%)', fontsize=11, fontweight='bold')
        ax2.set_title('MTF vs Frequency (ISO 12233)', fontsize=11, fontweight='bold')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax2.minorticks_on()
        ax2.set_ylim([0, 105])
        ax2.set_xlim([0, max(1.0, max(frequencies))])
    else:
        ax2.text(0.5, 0.5, 'MTF curve data\nnot available',
                ha='center', va='center', fontsize=12, transform=ax2.transAxes)
        ax2.set_title('MTF vs Frequency')

    # Plot 3: Per-region MTF50 and MTF20
    ax3 = axes[1, 0]
    if len(per_region_mtf50) > 0 and len(per_region_mtf20) > 0:
        regions = list(range(1, len(per_region_mtf50) + 1))
        x = np.arange(len(regions))
        width = 0.35

        ax3.bar(x - width/2, per_region_mtf50, width, label='MTF50',
                color='steelblue', alpha=0.7, edgecolor='navy')
        ax3.bar(x + width/2, per_region_mtf20, width, label='MTF20',
                color='coral', alpha=0.7, edgecolor='darkred')

        ax3.set_xlabel('Region Number', fontsize=11, fontweight='bold')
        ax3.set_ylabel('MTF Value (cycles/pixel)', fontsize=11, fontweight='bold')
        ax3.set_title('MTF50 & MTF20 per Region', fontsize=12, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(regions)
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Per-region data\nnot available',
                ha='center', va='center', fontsize=12, transform=ax3.transAxes)
        ax3.set_title('MTF per Region')

    # Plot 4: Summary info (and LCA if available)
    ax4 = axes[1, 1]

    # Calculate statistics
    mtf50_min = np.min(per_region_mtf50) if len(per_region_mtf50) > 0 else 0
    mtf50_max = np.max(per_region_mtf50) if len(per_region_mtf50) > 0 else 0
    mtf20_min = np.min(per_region_mtf20) if len(per_region_mtf20) > 0 else 0
    mtf20_max = np.max(per_region_mtf20) if len(per_region_mtf20) > 0 else 0

    # Extract LCA data if available
    lca_result = kpi_results.get('lca_result', {})
    lca_text = ""
    if lca_result:
        lca_max = lca_result.get('lca_max_pixels', 0.0)
        lca_rg = lca_result.get('lca_red_green', 0.0)
        lca_bg = lca_result.get('lca_blue_green', 0.0)

        lca_text = f"""
    LCA (Lateral Chromatic Aberration):
      Max Shift: {lca_max:.4f} pixels
      R-G Shift: {lca_rg:.4f} pixels
      B-G Shift: {lca_bg:.4f} pixels

      (Ideally < 1.0 pixel)
        """

    summary_text = f"""
    MTF Analysis Summary

    MTF50 (cycles/pixel):
      Mean:  {mtf50_value:.4f}
      Range: {mtf50_min:.4f} - {mtf50_max:.4f}

    MTF20 (cycles/pixel):
      Mean:  {mtf20_value:.4f}
      Range: {mtf20_min:.4f} - {mtf20_max:.4f}

    Regions analyzed: {len(per_region_mtf50)}
    {lca_text}
    MTF50: Frequency at 50% contrast
    MTF20: Frequency at 20% contrast

    Higher values = better sharpness
    """
    ax4.text(0.05, 0.5, summary_text, fontsize=9, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax4.axis('off')

    # # Plot 5: OECF / Tonal Response
    # ax5 = axes[2, 0]
    # tonal_response = dr_result.get('tonal_response', {})
    # if tonal_response:
    #     measured_y = tonal_response.get('measured_luminance', [])
    #     indices = tonal_response.get('patch_indices', [])

    #     if measured_y:
    #         ax5.plot(indices, measured_y, 'o-', color='black', label='Luminance')
    #         ax5.set_xlabel('Patch Index (Bright to Dark)', fontsize=11, fontweight='bold')
    #         ax5.set_ylabel('Pixel Level (Normalized)', fontsize=11, fontweight='bold')
    #         ax5.set_title('OECF (Tonal Response)', fontsize=12, fontweight='bold')
    #         ax5.grid(True, alpha=0.3)
    #         ax5.legend()
    # else:
    #     ax5.text(0.5, 0.5, 'OECF data not available\n(No grayscale patches detected)',
    #             ha='center', va='center', fontsize=12, transform=ax5.transAxes)
    #     ax5.set_title('OECF (Tonal Response)')

    # # Plot 6: SNR
    # ax6 = axes[2, 1]
    # snr_y = dr_result.get('per_patch_snr_Y', [])
    # if snr_y:
    #     indices = list(range(len(snr_y)))
    #     ax6.plot(indices, snr_y, 'o-', color='purple', label='SNR (dB)')
    #     ax6.set_xlabel('Patch Index (Bright to Dark)', fontsize=11, fontweight='bold')
    #     ax6.set_ylabel('SNR (dB)', fontsize=11, fontweight='bold')
    #     ax6.set_title('Signal-to-Noise Ratio', fontsize=12, fontweight='bold')
    #     ax6.grid(True, alpha=0.3)

    #     # Add threshold line (e.g., 20dB is decent)
    #     ax6.axhline(y=20, color='r', linestyle='--', alpha=0.5, label='20dB Threshold')
    #     ax6.legend()
    # else:
    #     ax6.text(0.5, 0.5, 'SNR data not available',
    #             ha='center', va='center', fontsize=12, transform=ax6.transAxes)
    #     ax6.set_title('Signal-to-Noise Ratio')

    # Save
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"[VIZ] Saved eSFR results visualization: {output_path}")
