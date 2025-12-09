"""
Module 3: Comprehensive Visualization Module
Generates all charts, comparisons, and explainability visualizations
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from typing import Dict, List, Tuple
import seaborn as sns
from sklearn.metrics import confusion_matrix


class Module3Visualizer:
    """Comprehensive visualizer for Module 3"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 150
        plt.rcParams['savefig.dpi'] = 150
    
    def visualize_model_comparison(
        self,
        cnn_metrics: Dict,
        transformer_metrics: Dict,
        hybrid_metrics: Dict,
        save_path: Path
    ):
        """Compare CNN, Transformer, and Hybrid models"""
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        models = ['CNN', 'Transformer', 'Hybrid']
        metrics_data = {
            'Accuracy': [cnn_metrics.get('accuracy', 0), 
                        transformer_metrics.get('accuracy', 0),
                        hybrid_metrics.get('accuracy', 0)],
            'Precision': [cnn_metrics.get('precision', 0),
                         transformer_metrics.get('precision', 0),
                         hybrid_metrics.get('precision', 0)],
            'Recall': [cnn_metrics.get('recall', 0),
                      transformer_metrics.get('recall', 0),
                      hybrid_metrics.get('recall', 0)],
            'F1-Score': [cnn_metrics.get('f1_score', 0),
                        transformer_metrics.get('f1_score', 0),
                        hybrid_metrics.get('f1_score', 0)]
        }
        
        # Bar chart comparison
        ax1 = fig.add_subplot(gs[0, :])
        x = np.arange(len(models))
        width = 0.2
        colors = ['blue', 'green', 'orange', 'red']
        
        for idx, (metric, values) in enumerate(metrics_data.items()):
            ax1.bar(x + idx * width, values, width, label=metric, 
                   color=colors[idx], alpha=0.8, edgecolor='black')
        
        ax1.set_xlabel('Model Architecture', fontsize=12)
        ax1.set_ylabel('Score', fontsize=12)
        ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax1.set_xticks(x + width * 1.5)
        ax1.set_xticklabels(models)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.set_ylim([0, 1.1])
        
        # Training curves
        ax2 = fig.add_subplot(gs[1, 0])
        has_data = False
        if 'training_history' in cnn_metrics:
            history = cnn_metrics['training_history']
            train_acc = history.get('train_accuracies', [])
            val_acc = history.get('val_accuracies', [])
            if len(train_acc) > 0:
                epochs = range(1, len(train_acc) + 1)
                ax2.plot(epochs, train_acc, label='CNN Train', linewidth=2, color='blue')
                if len(val_acc) > 0:
                    ax2.plot(epochs, val_acc, label='CNN Val', linewidth=2, linestyle='--', color='blue', alpha=0.7)
                has_data = True
        
        if 'training_history' in transformer_metrics:
            history = transformer_metrics['training_history']
            train_acc = history.get('train_accuracies', [])
            val_acc = history.get('val_accuracies', [])
            if len(train_acc) > 0:
                epochs = range(1, len(train_acc) + 1)
                ax2.plot(epochs, train_acc, label='Transformer Train', linewidth=2, color='green')
                if len(val_acc) > 0:
                    ax2.plot(epochs, val_acc, label='Transformer Val', linewidth=2, linestyle='--', color='green', alpha=0.7)
                has_data = True
        
        if 'training_history' in hybrid_metrics:
            history = hybrid_metrics['training_history']
            train_acc = history.get('train_accuracies', [])
            val_acc = history.get('val_accuracies', [])
            if len(train_acc) > 0:
                epochs = range(1, len(train_acc) + 1)
                ax2.plot(epochs, train_acc, label='Hybrid Train', linewidth=2, color='orange')
                if len(val_acc) > 0:
                    ax2.plot(epochs, val_acc, label='Hybrid Val', linewidth=2, linestyle='--', color='orange', alpha=0.7)
                has_data = True
        
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('Accuracy', fontsize=11)
        ax2.set_title('Training Curves', fontsize=12, fontweight='bold')
        if has_data:
            ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Loss curves
        ax3 = fig.add_subplot(gs[1, 1])
        has_data = False
        if 'training_history' in cnn_metrics:
            history = cnn_metrics['training_history']
            train_loss = history.get('train_losses', [])
            val_loss = history.get('val_losses', [])
            if len(train_loss) > 0:
                epochs = range(1, len(train_loss) + 1)
                ax3.plot(epochs, train_loss, label='CNN Train', linewidth=2, color='blue')
                if len(val_loss) > 0:
                    ax3.plot(epochs, val_loss, label='CNN Val', linewidth=2, linestyle='--', color='blue', alpha=0.7)
                has_data = True
        
        if 'training_history' in transformer_metrics:
            history = transformer_metrics['training_history']
            train_loss = history.get('train_losses', [])
            val_loss = history.get('val_losses', [])
            if len(train_loss) > 0:
                epochs = range(1, len(train_loss) + 1)
                ax3.plot(epochs, train_loss, label='Transformer Train', linewidth=2, color='green')
                if len(val_loss) > 0:
                    ax3.plot(epochs, val_loss, label='Transformer Val', linewidth=2, linestyle='--', color='green', alpha=0.7)
                has_data = True
        
        if 'training_history' in hybrid_metrics:
            history = hybrid_metrics['training_history']
            train_loss = history.get('train_losses', [])
            val_loss = history.get('val_losses', [])
            if len(train_loss) > 0:
                epochs = range(1, len(train_loss) + 1)
                ax3.plot(epochs, train_loss, label='Hybrid Train', linewidth=2, color='orange')
                if len(val_loss) > 0:
                    ax3.plot(epochs, val_loss, label='Hybrid Val', linewidth=2, linestyle='--', color='orange', alpha=0.7)
                has_data = True
        
        ax3.set_xlabel('Epoch', fontsize=11)
        ax3.set_ylabel('Loss', fontsize=11)
        ax3.set_title('Loss Curves', fontsize=12, fontweight='bold')
        if has_data:
            ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Model parameters comparison
        ax4 = fig.add_subplot(gs[1, 2])
        params = [
            cnn_metrics.get('num_parameters', 0),
            transformer_metrics.get('num_parameters', 0),
            hybrid_metrics.get('num_parameters', 0)
        ]
        colors_bar = ['blue', 'green', 'orange']
        bars = ax4.bar(models, params, color=colors_bar, alpha=0.7, edgecolor='black')
        ax4.set_ylabel('Parameters (millions)', fontsize=11)
        ax4.set_title('Model Complexity', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Format y-axis
        ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
        
        # Add value labels
        for bar, param in zip(bars, params):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{param/1e6:.1f}M', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.suptitle('Deep Learning Models Comparison', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_psnr_ssim_comparison(
        self,
        module2_psnr: float,
        module2_ssim: float,
        module3_cnn_psnr: float,
        module3_cnn_ssim: float,
        module3_transformer_psnr: float,
        module3_transformer_ssim: float,
        module3_hybrid_psnr: float,
        module3_hybrid_ssim: float,
        save_path: Path
    ):
        """Compare PSNR and SSIM metrics"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        methods = ['Module 2\n(Classical)', 'CNN', 'Transformer', 'Hybrid']
        psnr_values = [module2_psnr, module3_cnn_psnr, module3_transformer_psnr, module3_hybrid_psnr]
        ssim_values = [module2_ssim, module3_cnn_ssim, module3_transformer_ssim, module3_hybrid_ssim]
        
        # PSNR comparison
        colors = ['gray', 'blue', 'green', 'orange']
        bars1 = axes[0].bar(methods, psnr_values, color=colors, alpha=0.8, edgecolor='black')
        axes[0].set_ylabel('PSNR (dB)', fontsize=12)
        axes[0].set_title('PSNR Comparison\n(Higher is Better)', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].tick_params(axis='x', rotation=15)
        
        # Add value labels
        for bar, val in zip(bars1, psnr_values):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # SSIM comparison
        bars2 = axes[1].bar(methods, ssim_values, color=colors, alpha=0.8, edgecolor='black')
        axes[1].set_ylabel('SSIM', fontsize=12)
        axes[1].set_title('SSIM Comparison\n(Higher is Better)', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        axes[1].tick_params(axis='x', rotation=15)
        axes[1].set_ylim([0, 1.1])
        
        # Add value labels
        for bar, val in zip(bars2, ssim_values):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.suptitle('Module 2 vs Module 3: Quality Metrics Comparison', 
                    fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_explainability_comprehensive(
        self,
        original: np.ndarray,
        gradcam: np.ndarray,
        saliency: np.ndarray,
        integrated_gradients: np.ndarray,
        predicted_class: int,
        confidence: float,
        save_path: Path
    ):
        """Comprehensive explainability visualization"""
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Original image
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(original)
        ax1.set_title(f'Original Image\nPredicted: Class {predicted_class} ({confidence:.2%})',
                     fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Grad-CAM
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(gradcam)
        ax2.set_title('Grad-CAM\n(Gradient-weighted Activation)', fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        # Saliency Map
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(saliency)
        ax3.set_title('Saliency Map\n(Input Gradient)', fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        # Integrated Gradients
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(integrated_gradients, cmap='hot')
        ax4.set_title('Integrated Gradients\n(Attribution)', fontsize=12, fontweight='bold')
        ax4.axis('off')
        
        # Overlay comparison
        ax5 = fig.add_subplot(gs[1, 1])
        # Combine all explanations
        combined = (gradcam.astype(float) + saliency.astype(float) + 
                   integrated_gradients.astype(float)) / 3.0
        combined = (combined / combined.max() * 255).astype(np.uint8)
        overlay = cv2.addWeighted(original, 0.5, 
                                 cv2.applyColorMap(combined, cv2.COLORMAP_JET), 0.5, 0)
        ax5.imshow(overlay)
        ax5.set_title('Combined Explanations', fontsize=12, fontweight='bold')
        ax5.axis('off')
        
        # Attention regions (top-k)
        ax6 = fig.add_subplot(gs[1, 2])
        # Create attention map
        attention_map = (gradcam + saliency + integrated_gradients) / 3.0
        attention_map = (attention_map / attention_map.max() * 255).astype(np.uint8)
        
        # Threshold to get top regions
        threshold = np.percentile(attention_map, 90)
        mask = attention_map > threshold
        
        highlighted = original.copy()
        highlighted[mask] = [255, 0, 0]  # Highlight in red
        
        ax6.imshow(highlighted)
        ax6.set_title('Top Attention Regions\n(90th percentile)', fontsize=12, fontweight='bold')
        ax6.axis('off')
        
        plt.suptitle('Model Explainability Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_confusion_matrices_comparison(
        self,
        module2_cm: np.ndarray,
        module3_cnn_cm: np.ndarray,
        module3_transformer_cm: np.ndarray,
        module3_hybrid_cm: np.ndarray,
        class_names: List[str],
        save_path: Path
    ):
        """Compare confusion matrices"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        cms = [
            ('Module 2\n(Classical)', module2_cm),
            ('CNN', module3_cnn_cm),
            ('Transformer', module3_transformer_cm),
            ('Hybrid', module3_hybrid_cm)
        ]
        
        for idx, (title, cm) in enumerate(cms):
            ax = axes[idx // 2, idx % 2]
            # Convert to int if needed, handle float arrays
            cm_int = cm.astype(int) if cm.dtype != np.int64 else cm
            sns.heatmap(cm_int, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=class_names, yticklabels=class_names)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Predicted', fontsize=11)
            ax.set_ylabel('Actual', fontsize=11)
        
        plt.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def create_comprehensive_module3_report(
        self,
        model_results: Dict,
        explainability_results: Dict,
        module2_comparison: Dict,
        save_dir: Path
    ):
        """Create comprehensive Module 3 report"""
        module3_dir = self.output_dir / "module3_comprehensive"
        module3_dir.mkdir(parents=True, exist_ok=True)
        
        # Model comparison
        self.visualize_model_comparison(
            model_results.get('cnn', {}),
            model_results.get('transformer', {}),
            model_results.get('hybrid', {}),
            module3_dir / "model_comparison.png"
        )
        
        # PSNR/SSIM comparison (if available)
        if 'psnr' in module2_comparison and 'ssim' in module2_comparison:
            self.visualize_psnr_ssim_comparison(
                module2_comparison['psnr'],
                module2_comparison['ssim'],
                model_results.get('cnn', {}).get('psnr', 0),
                model_results.get('cnn', {}).get('ssim', 0),
                model_results.get('transformer', {}).get('psnr', 0),
                model_results.get('transformer', {}).get('ssim', 0),
                model_results.get('hybrid', {}).get('psnr', 0),
                model_results.get('hybrid', {}).get('ssim', 0),
                module3_dir / "psnr_ssim_comparison.png"
            )
        
        # Confusion matrices comparison
        if 'confusion_matrices' in module2_comparison:
            self.visualize_confusion_matrices_comparison(
                module2_comparison['confusion_matrices']['module2'],
                model_results.get('cnn', {}).get('confusion_matrix', np.zeros((2, 2))),
                model_results.get('transformer', {}).get('confusion_matrix', np.zeros((2, 2))),
                model_results.get('hybrid', {}).get('confusion_matrix', np.zeros((2, 2))),
                module2_comparison.get('class_names', ['Class 0', 'Class 1']),
                module3_dir / "confusion_matrices_comparison.png"
            )
        
        print(f"✓ Module 3 comprehensive visualizations saved to: {module3_dir}")
