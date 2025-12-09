"""
Module 1: Comprehensive Visualization Module
Generates all charts, distributions, and outputs for every phase
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from typing import Dict, List, Tuple
import seaborn as sns
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim


class Module1Visualizer:
    """Comprehensive visualizer for Module 1"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 150
        plt.rcParams['savefig.dpi'] = 150
    
    def visualize_filtering_methods(
        self,
        original: np.ndarray,
        gaussian: np.ndarray,
        median: np.ndarray,
        bilateral: np.ndarray,
        save_path: Path
    ):
        """Visualize filtering methods with distribution charts"""
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
        
        # Original image
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(original)
        ax1.set_title('Original Image', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Gaussian filtered
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(gaussian)
        ax2.set_title('Gaussian Filter\n(σ=1.0, 5×5 kernel)', fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        # Median filtered
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(median)
        ax3.set_title('Median Filter\n(5×5 window)', fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        # Bilateral filtered
        ax4 = fig.add_subplot(gs[0, 3])
        ax4.imshow(bilateral)
        ax4.set_title('Bilateral Filter\n(Edge-preserving)', fontsize=12, fontweight='bold')
        ax4.axis('off')
        
        # Intensity distributions
        if len(original.shape) == 3:
            orig_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            gauss_gray = cv2.cvtColor(gaussian, cv2.COLOR_RGB2GRAY)
            med_gray = cv2.cvtColor(median, cv2.COLOR_RGB2GRAY)
            bil_gray = cv2.cvtColor(bilateral, cv2.COLOR_RGB2GRAY)
        else:
            orig_gray = original
            gauss_gray = gaussian
            med_gray = median
            bil_gray = bilateral
        
        # Histogram comparison
        ax5 = fig.add_subplot(gs[1, :])
        bins = np.arange(0, 256, 2)
        ax5.hist(orig_gray.flatten(), bins=bins, alpha=0.6, label='Original', color='black', density=True)
        ax5.hist(gauss_gray.flatten(), bins=bins, alpha=0.6, label='Gaussian', color='blue', density=True)
        ax5.hist(med_gray.flatten(), bins=bins, alpha=0.6, label='Median', color='green', density=True)
        ax5.hist(bil_gray.flatten(), bins=bins, alpha=0.6, label='Bilateral', color='red', density=True)
        ax5.set_xlabel('Pixel Intensity', fontsize=11)
        ax5.set_ylabel('Normalized Frequency', fontsize=11)
        ax5.set_title('Intensity Distribution Comparison', fontsize=12, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Frequency domain comparison
        ax6 = fig.add_subplot(gs[2, 0])
        orig_fft = np.fft.fft2(orig_gray)
        orig_mag = np.abs(np.fft.fftshift(orig_fft))
        ax6.imshow(np.log(orig_mag + 1), cmap='hot')
        ax6.set_title('Original (Frequency)', fontsize=10)
        ax6.axis('off')
        
        ax7 = fig.add_subplot(gs[2, 1])
        gauss_fft = np.fft.fft2(gauss_gray)
        gauss_mag = np.abs(np.fft.fftshift(gauss_fft))
        ax7.imshow(np.log(gauss_mag + 1), cmap='hot')
        ax7.set_title('Gaussian (Frequency)', fontsize=10)
        ax7.axis('off')
        
        ax8 = fig.add_subplot(gs[2, 2])
        med_fft = np.fft.fft2(med_gray)
        med_mag = np.abs(np.fft.fftshift(med_fft))
        ax8.imshow(np.log(med_mag + 1), cmap='hot')
        ax8.set_title('Median (Frequency)', fontsize=10)
        ax8.axis('off')
        
        ax9 = fig.add_subplot(gs[2, 3])
        bil_fft = np.fft.fft2(bil_gray)
        bil_mag = np.abs(np.fft.fftshift(bil_fft))
        ax9.imshow(np.log(bil_mag + 1), cmap='hot')
        ax9.set_title('Bilateral (Frequency)', fontsize=10)
        ax9.axis('off')
        
        plt.suptitle('Filtering Methods Analysis', fontsize=16, fontweight='bold', y=0.995)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_color_correction(
        self,
        original: np.ndarray,
        white_balanced: np.ndarray,
        hist_eq: np.ndarray,
        clahe: np.ndarray,
        save_path: Path
    ):
        """Visualize color correction with histogram distributions"""
        fig = plt.figure(figsize=(20, 14))
        gs = GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.3)
        
        # Images row
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(original)
        ax1.set_title('Original Image', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(white_balanced)
        ax2.set_title('White Balance\n(Gray World)', fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(hist_eq)
        ax3.set_title('Histogram Equalization\n(Global)', fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        ax4 = fig.add_subplot(gs[0, 3])
        ax4.imshow(clahe)
        ax4.set_title('CLAHE\n(Tile: 8×8, Clip: 2.0)', fontsize=12, fontweight='bold')
        ax4.axis('off')
        
        # RGB channel histograms for each method
        methods = [
            ('Original', original),
            ('White Balance', white_balanced),
            ('Histogram Equalization', hist_eq),
            ('CLAHE', clahe)
        ]
        
        colors = ['red', 'green', 'blue']
        channel_names = ['R', 'G', 'B']
        
        for idx, (name, img) in enumerate(methods):
            ax = fig.add_subplot(gs[1, idx])
            for c in range(3):
                channel = img[:, :, c].flatten()
                ax.hist(channel, bins=50, alpha=0.6, color=colors[c], 
                       label=channel_names[c], density=True)
            ax.set_xlabel('Intensity', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'{name}\nRGB Distribution', fontsize=11, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Cumulative distribution functions
        for idx, (name, img) in enumerate(methods):
            ax = fig.add_subplot(gs[2, idx])
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            else:
                gray = img
            
            hist, bins = np.histogram(gray.flatten(), bins=256, range=(0, 256))
            cdf = np.cumsum(hist)
            cdf_normalized = cdf / cdf.max()
            
            ax.plot(bins[:-1], cdf_normalized, linewidth=2, color='black')
            ax.set_xlabel('Intensity', fontsize=10)
            ax.set_ylabel('Cumulative Probability', fontsize=10)
            ax.set_title(f'{name}\nCDF', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 255)
        
        # Statistics comparison
        ax_stats = fig.add_subplot(gs[3, :])
        stats_data = []
        for name, img in methods:
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            else:
                gray = img
            
            stats_data.append({
                'Method': name,
                'Mean': gray.mean(),
                'Std': gray.std(),
                'Contrast': gray.std() / (gray.mean() + 1e-6)
            })
        
        methods_names = [s['Method'] for s in stats_data]
        means = [s['Mean'] for s in stats_data]
        stds = [s['Std'] for s in stats_data]
        contrasts = [s['Contrast'] for s in stats_data]
        
        x = np.arange(len(methods_names))
        width = 0.25
        
        ax_stats.bar(x - width, means, width, label='Mean', alpha=0.8, color='blue')
        ax_stats.bar(x, stds, width, label='Std Dev', alpha=0.8, color='green')
        ax_stats.bar(x + width, [c * 10 for c in contrasts], width, label='Contrast (×10)', alpha=0.8, color='red')
        
        ax_stats.set_xlabel('Method', fontsize=11)
        ax_stats.set_ylabel('Value', fontsize=11)
        ax_stats.set_title('Statistical Comparison', fontsize=12, fontweight='bold')
        ax_stats.set_xticks(x)
        ax_stats.set_xticklabels(methods_names, rotation=15, ha='right')
        ax_stats.legend()
        ax_stats.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Color Correction Techniques Analysis', fontsize=16, fontweight='bold', y=0.995)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_white_balance(
        self,
        original: np.ndarray,
        white_balanced: np.ndarray,
        save_path: Path
    ):
        """Detailed white balance visualization"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Original and corrected
        axes[0, 0].imshow(original)
        axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(white_balanced)
        axes[0, 1].set_title('White Balanced Image', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Difference
        diff = np.abs(original.astype(float) - white_balanced.astype(float))
        axes[0, 2].imshow(diff.astype(np.uint8))
        axes[0, 2].set_title('Difference Map', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        # RGB channel comparison
        for c, (color, name) in enumerate(zip(['red', 'green', 'blue'], ['R', 'G', 'B'])):
            ax = axes[1, c]
            orig_channel = original[:, :, c].flatten()
            wb_channel = white_balanced[:, :, c].flatten()
            
            ax.hist(orig_channel, bins=50, alpha=0.6, color=color, label=f'Original {name}', density=True)
            ax.hist(wb_channel, bins=50, alpha=0.6, color='gray', label=f'WB {name}', density=True)
            ax.set_xlabel('Intensity', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'{name} Channel Distribution', fontsize=11, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('White Balance Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_histogram_equalization(
        self,
        original: np.ndarray,
        hist_eq: np.ndarray,
        save_path: Path
    ):
        """Detailed histogram equalization visualization"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Convert to grayscale for analysis
        if len(original.shape) == 3:
            orig_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            eq_gray = cv2.cvtColor(hist_eq, cv2.COLOR_RGB2GRAY)
        else:
            orig_gray = original
            eq_gray = hist_eq
        
        # Images
        axes[0, 0].imshow(orig_gray, cmap='gray')
        axes[0, 0].set_title('Original', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(eq_gray, cmap='gray')
        axes[0, 1].set_title('Histogram Equalized', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Histogram comparison
        axes[0, 2].hist(orig_gray.flatten(), bins=256, alpha=0.6, label='Original', color='blue', density=True)
        axes[0, 2].hist(eq_gray.flatten(), bins=256, alpha=0.6, label='Equalized', color='red', density=True)
        axes[0, 2].set_xlabel('Intensity', fontsize=10)
        axes[0, 2].set_ylabel('Frequency', fontsize=10)
        axes[0, 2].set_title('Histogram Comparison', fontsize=11, fontweight='bold')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # CDF comparison
        hist_orig, bins = np.histogram(orig_gray.flatten(), bins=256, range=(0, 256))
        cdf_orig = np.cumsum(hist_orig) / hist_orig.sum()
        
        hist_eq, _ = np.histogram(eq_gray.flatten(), bins=256, range=(0, 256))
        cdf_eq = np.cumsum(hist_eq) / hist_eq.sum()
        
        axes[1, 0].plot(bins[:-1], cdf_orig, label='Original CDF', linewidth=2, color='blue')
        axes[1, 0].plot(bins[:-1], cdf_eq, label='Equalized CDF', linewidth=2, color='red')
        axes[1, 0].set_xlabel('Intensity', fontsize=10)
        axes[1, 0].set_ylabel('Cumulative Probability', fontsize=10)
        axes[1, 0].set_title('CDF Comparison', fontsize=11, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Transformation function
        axes[1, 1].plot(bins[:-1], cdf_eq * 255, linewidth=2, color='green')
        axes[1, 1].set_xlabel('Input Intensity', fontsize=10)
        axes[1, 1].set_ylabel('Output Intensity', fontsize=10)
        axes[1, 1].set_title('Transformation Function', fontsize=11, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Statistics
        stats = {
            'Original': {
                'Mean': orig_gray.mean(),
                'Std': orig_gray.std(),
                'Min': orig_gray.min(),
                'Max': orig_gray.max()
            },
            'Equalized': {
                'Mean': eq_gray.mean(),
                'Std': eq_gray.std(),
                'Min': eq_gray.min(),
                'Max': eq_gray.max()
            }
        }
        
        ax_stats = axes[1, 2]
        metrics = ['Mean', 'Std', 'Min', 'Max']
        x = np.arange(len(metrics))
        width = 0.35
        
        orig_vals = [stats['Original'][m] for m in metrics]
        eq_vals = [stats['Equalized'][m] for m in metrics]
        
        ax_stats.bar(x - width/2, orig_vals, width, label='Original', alpha=0.8, color='blue')
        ax_stats.bar(x + width/2, eq_vals, width, label='Equalized', alpha=0.8, color='red')
        ax_stats.set_xlabel('Metric', fontsize=10)
        ax_stats.set_ylabel('Value', fontsize=10)
        ax_stats.set_title('Statistics Comparison', fontsize=11, fontweight='bold')
        ax_stats.set_xticks(x)
        ax_stats.set_xticklabels(metrics)
        ax_stats.legend()
        ax_stats.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Histogram Equalization Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_clahe(
        self,
        original: np.ndarray,
        clahe: np.ndarray,
        save_path: Path
    ):
        """Detailed CLAHE visualization"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        if len(original.shape) == 3:
            orig_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            clahe_gray = cv2.cvtColor(clahe, cv2.COLOR_RGB2GRAY)
        else:
            orig_gray = original
            clahe_gray = clahe
        
        # Images
        axes[0, 0].imshow(orig_gray, cmap='gray')
        axes[0, 0].set_title('Original', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(clahe_gray, cmap='gray')
        axes[0, 1].set_title('CLAHE\n(Tile: 8×8, Clip: 2.0)', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Difference
        diff = np.abs(orig_gray.astype(float) - clahe_gray.astype(float))
        axes[0, 2].imshow(diff, cmap='hot')
        axes[0, 2].set_title('Enhancement Map', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        # Histogram comparison
        axes[1, 0].hist(orig_gray.flatten(), bins=256, alpha=0.6, label='Original', color='blue', density=True)
        axes[1, 0].hist(clahe_gray.flatten(), bins=256, alpha=0.6, label='CLAHE', color='red', density=True)
        axes[1, 0].set_xlabel('Intensity', fontsize=10)
        axes[1, 0].set_ylabel('Frequency', fontsize=10)
        axes[1, 0].set_title('Histogram Comparison', fontsize=11, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Local histogram analysis (sample regions)
        h, w = orig_gray.shape
        regions = [
            (0, 0, h//4, w//4),
            (h//2, w//2, h//4, w//4)
        ]
        
        for idx, (y, x, dy, dx) in enumerate(regions):
            ax = axes[1, idx + 1]
            orig_region = orig_gray[y:y+dy, x:x+dx]
            clahe_region = clahe_gray[y:y+dy, x:x+dx]
            
            ax.hist(orig_region.flatten(), bins=50, alpha=0.6, label='Original', color='blue', density=True)
            ax.hist(clahe_region.flatten(), bins=50, alpha=0.6, label='CLAHE', color='red', density=True)
            ax.set_xlabel('Intensity', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'Local Histogram\nRegion {idx+1}', fontsize=11, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('CLAHE Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def create_comprehensive_module1_report(
        self,
        original: np.ndarray,
        filtered_results: Dict,
        color_correction_results: Dict,
        metrics: Dict
    ):
        """Create comprehensive Module 1 report with all visualizations"""
        # Use the output_dir directly, don't create nested directory
        module1_dir = self.output_dir
        module1_dir.mkdir(parents=True, exist_ok=True)
        
        # Filtering visualizations
        self.visualize_filtering_methods(
            original,
            filtered_results['gaussian'],
            filtered_results['median'],
            filtered_results['bilateral'],
            module1_dir / "filtering_methods_analysis.png"
        )
        
        # Color correction visualizations
        self.visualize_color_correction(
            original,
            color_correction_results['white_balance'],
            color_correction_results['histogram_equalization'],
            color_correction_results['clahe'],
            module1_dir / "color_correction_analysis.png"
        )
        
        # Individual detailed visualizations
        self.visualize_white_balance(
            original,
            color_correction_results['white_balance'],
            module1_dir / "white_balance_detailed.png"
        )
        
        self.visualize_histogram_equalization(
            original,
            color_correction_results['histogram_equalization'],
            module1_dir / "histogram_equalization_detailed.png"
        )
        
        self.visualize_clahe(
            original,
            color_correction_results['clahe'],
            module1_dir / "clahe_detailed.png"
        )
        
        print(f"✓ Module 1 comprehensive visualizations saved to: {module1_dir}")
