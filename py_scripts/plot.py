import pandas as pd
import matplotlib.pyplot as plt
import scienceplots
import numpy as np
import os

plt.style.use(['nature','no-latex'])

# ============================================
# SPECIFY YOUR FILES HERE
# ============================================
files_to_plot = [
    "../result/main_total_elph_suite/H2_1_sto3g_2_2_pyscf/mkct_elph_suite_diagonal_vmc_H2_1_2e_2o/H2_1_sto3g_2_2_pyscf_spectral_MKCT_NQS_0.001.csv",
    "../result/main_total_elph_suite/H2_1_sto3g_2_2_pyscf/mkct_elph_suite_diagonal_vmc_H2_1_2e_2o/H2_1_sto3g_2_2_pyscf_spectral_MKCT_0.001.csv",
]

# ============================================
# SAVE SETTINGS
# ============================================
output_dir = "./plots/"
os.makedirs(output_dir, exist_ok=True)

# ============================================
# PLOT WITH DIFFERENT STYLES FOR OVERLAY
# ============================================

title = input("input spectral title:    ")

if not files_to_plot:
    print("No files specified!")
else:
    print(f"Plotting {len(files_to_plot)} files...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Define different styles for each file
    line_styles = ['-', '--', '-.', ':', (0, (1, 1)), (0, (5, 5))]
    markers = ['o', 's', '^', 'D', 'v', 'p']
    colors = [
        '#1f77b4',  # Better blue (matplotlib default blue)
        '#d62728',  # Red
        '#2ca02c',  # Green
        '#ff7f0e',  # Orange
        '#9467bd',  # Purple
        '#8c564b',  # Brown
        '#e377c2',  # Pink
        '#7f7f7f',  # Gray
        '#bcbd22',  # Yellow-green
        '#17becf'   # Cyan
    ]
    
    for idx, file_path in enumerate(files_to_plot):
        if not os.path.exists(file_path):
            print(f"Warning: File not found - {file_path}")
            continue
        
        df = pd.read_csv(file_path)
        
        energy = df['energy_eV'].values
        intensity = df['intensity'].values
        
        if intensity.max() > 0:
            intensity = intensity / intensity.max()
        
        filename = os.path.basename(file_path).replace('.csv', '')
        
        # Use different styles for each line
        style = line_styles[idx % len(line_styles)]
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        
        # Plot with different line style AND slightly offset
        ax.plot(energy, intensity, 
                color=color,
                linestyle=style,
                linewidth=2.0, 
                label=filename,
                alpha=0.9)
        
        print(f"  Loaded: {filename}")
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Energy (eV)", fontsize=12)
    ax.set_ylabel("Normalized Intensity (a.u.)", fontsize=12)
    ax.set_xlim(0,50)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    plt.savefig(os.path.join(output_dir, f"{title}_spectral_overlay.png"), dpi=300, bbox_inches='tight')