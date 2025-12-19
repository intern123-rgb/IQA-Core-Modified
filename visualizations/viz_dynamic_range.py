"""
Dynamic Range visualization functions.

Creates Imatest-style visualizations for Dynamic Range results.
"""

from typing import Dict, Any
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def create_dynamic_range_results_visualization(kpi_results: Dict[str, Any], output_path: str) -> None:
    """
    Create Imatest-style visualization for Dynamic Range results.

    Shows tonal response, SNR, and dynamic range metrics with comprehensive per-patch data.

    Args:
        kpi_results: Dictionary of KPI results
        output_path: Path to save visualization
    """
    import numpy as np

    # Create figure with 3 rows x 2 columns for comprehensive visualization
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

    fig.suptitle('Dynamic Range / HDR Analysis (Imatest Standard)', fontsize=16, fontweight='bold')

    # Extract dynamic range data
    dr_result = kpi_results.get('dynamic_range', {})

    # ==================== SAFETY GUARD ====================
    # If no patches were used, skip detailed plots
    steps_used = dr_result.get('steps_used', 0) if isinstance(dr_result, dict) else 0

    if steps_used == 0:
        print("[VIZ] No patches used for DR. Generating summary-only visualization.")

        fig = plt.figure(figsize=(10, 6))
        fig.suptitle('Dynamic Range / HDR Analysis', fontsize=16, fontweight='bold')

        ax = fig.add_subplot(111)

        dr_value = dr_result.get('dynamic_range', 0)
        dr_db = dr_result.get('dynamic_range_db', 0)

        summary_text = f"""
        ╔══════════════════════════════════════╗
        ║   DYNAMIC RANGE ANALYSIS             ║
        ╚══════════════════════════════════════╝

        ⚠ NO PATCHES DETECTED ⚠

        The Dynamic Range chart was identified,
        but no valid grayscale patches could be
        detected in the image.

        Possible reasons:
        • Image too small or cropped
        • Reference mismatch
        • SIFT feature failure

        Reported values:
        • Dynamic Range: {dr_value:.2f} stops
        • Dynamic Range: {dr_db:.1f} dB

        Suggestion:
        • Enable manual marking
        • Use higher resolution image
        • Verify chart alignment
        """

        ax.text(
                0.5, 0.5, summary_text,
                ha='center', va='center',
                fontsize=10, family='monospace',
                bbox=dict(boxstyle='round', facecolor='#FFF3CD', edgecolor='#FFAA00', linewidth=2)
        )

        ax.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"[VIZ] Saved summary-only DR visualization: {output_path}")
        return
        # ==================== END SAFETY GUARD ====================

    # Extract scalar values
    dr_value = dr_result.get('dynamic_range', dr_result) if isinstance(dr_result, dict) else dr_result
    dr_db = dr_result.get('dynamic_range_db', 60.0) if isinstance(dr_result, dict) else 60.0
    global_dr_db = dr_result.get('global_dr_db', 60.0) if isinstance(dr_result, dict) else 60.0
    steps_used = dr_result.get('steps_used', 0) if isinstance(dr_result, dict) else 0
    total_loss = dr_result.get('total_loss', 1.0) if isinstance(dr_result, dict) else 1.0

    print(f"[VIZ-DEBUG] DR Value: {dr_value:.2f} stops, DR dB: {dr_db:.2f}, Global DR dB: {global_dr_db:.2f}")
    print(f"[VIZ-DEBUG] Steps used: {steps_used}, Total loss: {total_loss:.4f}")

    # ========== ROW 0: Dynamic Range Metrics ==========

    # Plot 1 (Row 0, Col 0): Dynamic Range Value (Stops and dB)
    ax1 = fig.add_subplot(gs[0, 0])
    if isinstance(dr_value, (int, float)):
        # Show both stepwise and global DR
        x_pos = [0, 1]
        values = [dr_value, global_dr_db / 6.020599913279624]  # Convert global dB to stops
        colors = ['steelblue', 'lightsteelblue']
        labels = ['Stepwise DR', 'Global DR']

        bars = ax1.bar(x_pos, values, color=colors, alpha=0.8, edgecolor='navy', width=0.6)
        ax1.set_ylabel('Stops', fontsize=11, fontweight='bold')
        ax1.set_title(f'Dynamic Range\nStepwise: {dr_value:.2f} stops ({dr_db:.1f} dB)\nGlobal: {values[1]:.2f} stops ({global_dr_db:.1f} dB)',
                     fontsize=11, fontweight='bold')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(labels, fontsize=10)

        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim(0, max(values) * 1.2)
    else:
        ax1.text(0.5, 0.5, 'Dynamic range\ndata not available',
                ha='center', va='center', fontsize=12, transform=ax1.transAxes)
        ax1.set_title('Dynamic Range')

    # Plot 2 (Row 0, Col 1): Tonal Response Curve (Linear) - WITH CHANNEL OVERLAY OPTION
    ax2 = fig.add_subplot(gs[0, 1])
    tonal_data = None
    if isinstance(dr_result, dict) and 'tonal_response' in dr_result:
        tonal_data = dr_result['tonal_response']

    # ENHANCEMENT: Add option to show all 4 channels (Imatest-style overlay)
    show_channel_overlay = True  # Set to True for Imatest-style multi-channel display

    if tonal_data and 'ideal_luminance' in tonal_data and 'measured_luminance' in tonal_data:
        ideal_lum = tonal_data['ideal_luminance']
        measured_lum = tonal_data['measured_luminance']
        patch_indices = tonal_data.get('patch_indices', list(range(len(ideal_lum))))

        # Debug output
        print(f"[VIZ-DEBUG] Plotting Tonal Response curve with {len(patch_indices)} patches")
        print(f"[VIZ-DEBUG] Ideal luminance range: {min(ideal_lum):.3f} to {max(ideal_lum):.3f}")
        print(f"[VIZ-DEBUG] Measured luminance range: {min(measured_lum):.3f} to {max(measured_lum):.3f}")

        if show_channel_overlay and 'measured_red' in tonal_data:
            # ENHANCEMENT: Imatest-style multi-channel overlay
            measured_R = tonal_data.get('measured_red', [])
            measured_G = tonal_data.get('measured_green', [])
            measured_B = tonal_data.get('measured_blue', [])

            if measured_R and measured_G and measured_B:
                # Plot all 4 channels overlaid (Imatest standard)
                ax2.plot(patch_indices, measured_R, color='#FF6B6B', linestyle='-', linewidth=2,
                        label='Red', alpha=0.8, marker='o', markersize=4)
                ax2.plot(patch_indices, measured_G, color='#4ECDC4', linestyle='-', linewidth=2,
                        label='Green', alpha=0.8, marker='s', markersize=4)
                ax2.plot(patch_indices, measured_B, color='#45B7D1', linestyle='-', linewidth=2,
                        label='Blue', alpha=0.8, marker='^', markersize=4)
                ax2.plot(patch_indices, measured_lum, color='#95A5A6', linestyle='-', linewidth=2.5,
                        label='Luminance (Y)', alpha=0.9, marker='D', markersize=5)

                # Plot reference as dashed line
                ax2.plot(patch_indices, ideal_lum, color='#2ECC71', linestyle='--', linewidth=2,
                        label='Reference', alpha=0.6, marker='s', markersize=3)

                ax2.set_title('Tonal Response (Multi-Channel Overlay)\nImatest Standard',
                             fontsize=11, fontweight='bold')
            else:
                # Fallback to luminance only
                ax2.plot(patch_indices, ideal_lum, color='#2ECC71', linestyle='--', linewidth=2.5,
                        label='Reference', alpha=0.8, marker='s', markersize=5)
                ax2.plot(patch_indices, measured_lum, color='#3498DB', linestyle='-', linewidth=2.5,
                        label='Measured', marker='o', markersize=6, markerfacecolor='white', markeredgewidth=2)
                ax2.set_title('Tonal Response Curve (Linear Scale)', fontsize=12, fontweight='bold')
        else:
            # Original: Plot reference (ideal) and measured luminance only
            ax2.plot(patch_indices, ideal_lum, color='#2ECC71', linestyle='--', linewidth=2.5,
                    label='Reference', alpha=0.8, marker='s', markersize=5)
            ax2.plot(patch_indices, measured_lum, color='#3498DB', linestyle='-', linewidth=2.5,
                    label='Measured', marker='o', markersize=6, markerfacecolor='white', markeredgewidth=2)
            ax2.set_title('Tonal Response Curve (Linear Scale)', fontsize=12, fontweight='bold')

        ax2.set_xlabel('Patch Index (Bright → Dark)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Luminance (Normalized 0-1)', fontsize=11, fontweight='bold')
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(alpha=0.3, linestyle='--')
        ax2.set_ylim(0, max(max(ideal_lum), max(measured_lum)) * 1.1)
    else:
        print(f"[VIZ-DEBUG] Tonal response data NOT available")
        print(f"[VIZ-DEBUG] tonal_data: {tonal_data}")
        ax2.text(0.5, 0.5, 'Tonal response\ndata not available',
                ha='center', va='center', fontsize=12, transform=ax2.transAxes)
        ax2.set_title('Tonal Response Curve')

    # ========== ROW 1: Log-scale Tonal Response and Multi-Channel SNR ==========

    # Plot 3 (Row 1, Col 0): Tonal Response Curve (Log-Log Scale)
    ax3 = fig.add_subplot(gs[1, 0])
    if tonal_data and 'ideal_luminance' in tonal_data and 'measured_luminance' in tonal_data:
        ideal_lum = np.array(tonal_data['ideal_luminance'])
        measured_lum = np.array(tonal_data['measured_luminance'])
        patch_indices = tonal_data.get('patch_indices', list(range(len(ideal_lum))))

        # Add epsilon to avoid log(0)
        epsilon = 0.001
        ideal_lum_safe = np.maximum(ideal_lum, epsilon)
        measured_lum_safe = np.maximum(measured_lum, epsilon)

        # Log-log plot
        log_ideal = np.log10(ideal_lum_safe)
        log_measured = np.log10(measured_lum_safe)

        print(f"[VIZ-DEBUG] Log-log tonal response: ideal range {log_ideal.min():.3f} to {log_ideal.max():.3f}")
        print(f"[VIZ-DEBUG] Log-log tonal response: measured range {log_measured.min():.3f} to {log_measured.max():.3f}")

        # Scatter points
        ax3.scatter(log_ideal, log_measured, color='#E74C3C', s=60, alpha=0.8,
                   marker='o', edgecolors='darkred', linewidths=1.5, zorder=3, label='Measured')

        # Connecting line (solid)
        ax3.plot(log_ideal, log_measured, color='#E74C3C', linewidth=2, alpha=0.9,
                linestyle='-', zorder=2)

        # Fitted line (dotted) - ideal 1:1 relationship
        ax3.plot(log_ideal, log_ideal, color='#2ECC71', linewidth=2, alpha=0.7,
                linestyle=':', zorder=1, label='Ideal 1:1')

        ax3.set_xlabel('Log₁₀ Reference Luminance', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Log₁₀ Measured Luminance', fontsize=11, fontweight='bold')
        ax3.set_title('Tonal Response (Log-Log)\n(Solid=Actual, Dotted=Ideal)',
                     fontsize=11, fontweight='bold')
        ax3.legend(loc='best', fontsize=9)
        ax3.grid(alpha=0.3, linestyle='--')
    else:
        ax3.text(0.5, 0.5, 'Log-log tonal response\ndata not available',
                ha='center', va='center', fontsize=12, transform=ax3.transAxes)
        ax3.set_title('Tonal Response (Log-Log)')

    # Plot 4 (Row 1, Col 1): Multi-Channel SNR (Line Plot) - WITH QUALITY LEVEL INDICATORS
    ax4 = fig.add_subplot(gs[1, 1])
    if isinstance(dr_result, dict) and 'per_patch_snr_Y' in dr_result:
        snr_Y = dr_result.get('per_patch_snr_Y', [])
        snr_R = dr_result.get('per_patch_snr_R', [])
        snr_G = dr_result.get('per_patch_snr_G', [])
        snr_B = dr_result.get('per_patch_snr_B', [])

        if snr_Y and len(snr_Y) > 0:
            patch_nums = list(range(len(snr_Y)))

            # Debug output
            print(f"[VIZ-DEBUG] Plotting multi-channel SNR for {len(snr_Y)} patches")
            print(f"[VIZ-DEBUG] SNR Y range: {min(snr_Y):.2f} to {max(snr_Y):.2f} dB")

            # Plot all 4 channels
            if snr_R and len(snr_R) == len(snr_Y):
                ax4.plot(patch_nums, snr_R, marker='o', linewidth=2, markersize=5,
                        color='#FF6B6B', alpha=0.9, label='Red')
            if snr_G and len(snr_G) == len(snr_Y):
                ax4.plot(patch_nums, snr_G, marker='s', linewidth=2, markersize=5,
                        color='#4ECDC4', alpha=0.9, label='Green')
            if snr_B and len(snr_B) == len(snr_Y):
                ax4.plot(patch_nums, snr_B, marker='^', linewidth=2, markersize=5,
                        color='#45B7D1', alpha=0.9, label='Blue')
            ax4.plot(patch_nums, snr_Y, marker='D', linewidth=2.5, markersize=6,
                    color='#95A5A6', alpha=0.9, label='Luminance')

            # ENHANCEMENT: Add quality level indicators (Imatest standard)
            # Quality levels: High (20 dB), M-H (12 dB), Med (6 dB), Low (0 dB)
            quality_levels = [
                (20, 'High', '#27AE60', '--'),
                (12, 'M-H', '#F39C12', '--'),
                (6, 'Med', '#E67E22', '--'),
                (0, 'Low', '#C0392B', '--')
            ]

            for snr_level, label, color, linestyle in quality_levels:
                ax4.axhline(y=snr_level, color=color, linestyle=linestyle,
                           linewidth=1.5, alpha=0.5, zorder=1)
                # Add label at the right edge
                ax4.text(len(patch_nums) - 0.5, snr_level + 0.5, label,
                        fontsize=8, color=color, fontweight='bold',
                        ha='right', va='bottom', alpha=0.8)

            ax4.set_xlabel('Patch Index', fontsize=11, fontweight='bold')
            ax4.set_ylabel('SNR (dB)', fontsize=11, fontweight='bold')
            ax4.set_title(f'SNR per Patch (Multi-Channel)\nMean SNR: {np.mean(snr_Y):.1f} dB\n(Quality Levels: High≥20, M-H≥12, Med≥6, Low≥0 dB)',
                         fontsize=10, fontweight='bold')
            ax4.legend(loc='best', fontsize=9)
            ax4.grid(alpha=0.3, linestyle='--')
        else:
            ax4.text(0.5, 0.5, 'SNR data not available',
                    ha='center', va='center', fontsize=12, transform=ax4.transAxes)
            ax4.set_title('SNR per Patch')
    else:
        print(f"[VIZ-DEBUG] Per-patch SNR data NOT available")
        ax4.text(0.5, 0.5, 'Per-patch SNR\ndata not available',
                ha='center', va='center', fontsize=12, transform=ax4.transAxes)
        ax4.set_title('SNR per Patch')

    # ========== ROW 2: Channel Analysis and Summary ==========

    # Plot 5 (Row 2, Col 0): Channel Analysis (DR per channel)
    ax5 = fig.add_subplot(gs[2, 0])
    if isinstance(dr_result, dict) and 'channel_analysis' in dr_result:
        channel_analysis = dr_result['channel_analysis']

        channels = []
        dr_values_db = []
        mean_snr_values = []

        for ch_name in ['red', 'green', 'blue', 'luminance']:
            if ch_name in channel_analysis:
                ch_data = channel_analysis[ch_name]
                channels.append(ch_name.capitalize())
                dr_values_db.append(ch_data.get('dynamic_range_db', 0))
                mean_snr_values.append(ch_data.get('mean_snr', 0))

        if channels:
            x_pos = np.arange(len(channels))
            width = 0.35

            # Create grouped bar chart
            bars1 = ax5.bar(x_pos - width/2, dr_values_db, width, label='DR (dB)',
                           color='steelblue', alpha=0.8, edgecolor='navy')
            bars2 = ax5.bar(x_pos + width/2, mean_snr_values, width, label='Mean SNR (dB)',
                           color='lightcoral', alpha=0.8, edgecolor='darkred')

            ax5.set_xlabel('Channel', fontsize=11, fontweight='bold')
            ax5.set_ylabel('Value (dB)', fontsize=11, fontweight='bold')
            ax5.set_title('Per-Channel Analysis (DR & SNR)', fontsize=12, fontweight='bold')
            ax5.set_xticks(x_pos)
            ax5.set_xticklabels(channels, fontsize=10)
            ax5.legend(loc='best', fontsize=9)
            ax5.grid(axis='y', alpha=0.3)

            print(f"[VIZ-DEBUG] Channel analysis: {len(channels)} channels plotted")
        else:
            ax5.text(0.5, 0.5, 'Channel analysis\ndata not available',
                    ha='center', va='center', fontsize=12, transform=ax5.transAxes)
            ax5.set_title('Channel Analysis')
    else:
        ax5.text(0.5, 0.5, 'Channel analysis\ndata not available',
                ha='center', va='center', fontsize=12, transform=ax5.transAxes)
        ax5.set_title('Channel Analysis')

    # Plot 6 (Row 2, Col 1): Summary Statistics
    ax6 = fig.add_subplot(gs[2, 1])

    # Extract additional metrics
    channel_analysis = dr_result.get('channel_analysis', {}) if isinstance(dr_result, dict) else {}
    lum_analysis = channel_analysis.get('luminance', {})
    mean_snr = lum_analysis.get('mean_snr', 0.0)
    max_snr = lum_analysis.get('max_snr', 0.0)

    summary_text = f"""
╔══════════════════════════════════════╗
║   DYNAMIC RANGE SUMMARY              ║
╚══════════════════════════════════════╝

[DR] Dynamic Range Metrics:
   • Stepwise DR:  {dr_value:.2f} stops ({dr_db:.1f} dB)
   • Global DR:    {global_dr_db / 6.020599913279624:.2f} stops ({global_dr_db:.1f} dB)
   • Steps Used:   {steps_used}

[SNR] Signal Quality:
   • Mean SNR:     {mean_snr:.1f} dB
   • Max SNR:      {max_snr:.1f} dB

[INFO] About Dynamic Range:
   Dynamic Range measures the ratio
   between the brightest and darkest
   tones that can be captured with
   detail and acceptable noise.

   Higher values indicate better
   performance in high-contrast scenes
   (HDR capability).

   Industry Standard: 10-14 stops (good)
                      14+ stops (excellent)
    """

    ax6.text(0.05, 0.5, summary_text, fontsize=9, verticalalignment='center',
            family='monospace',
            bbox=dict(boxstyle='round', facecolor='#E8F4F8', alpha=0.9, edgecolor='#3498DB', linewidth=2))
    ax6.axis('off')

    # Save
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"[VIZ] Saved Dynamic Range results visualization: {output_path}")
