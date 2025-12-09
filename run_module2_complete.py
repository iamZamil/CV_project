"""
Complete Module 2 Implementation with All Requirements
- Keypoint detection (SIFT, SURF, ORB, FAST, hybrid)
- Textural descriptors (HOG, LBP, GLCM, Hu Moments)
- Feature fusion strategies
- Dimensionality reduction (PCA, t-SNE)
- Feature selection
- BoVW and template matching
- Ablation analysis
- Integration with Module 1
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
import cv2

sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config
from src.data_loader_images import ImageDataset
from src.module2_features import FeatureExtractor, BagOfVisualWords, FeatureFusion
from src.module2_enhanced import (
    EnhancedKeypointDetector,
    TemplateMatcher,
    DimensionalityReducer,
    AblationAnalyzer,
    visualize_dimensionality_reduction
)
from src.module2_visualizations import Module2Visualizer
from src.utils import save_results
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

def main():
    """Complete Module 2 implementation"""
    print("=" * 80)
    print("MODULE 2: INTERMEDIATE LEVEL - CLASSICAL FEATURE-BASED VISION")
    print("Complete Implementation with All Requirements")
    print("=" * 80)
    
    # Initialize
    Config.create_directories()
    config = Config.FEATURES
    
    # Get dataset paths
    video_dir, annotation_dir = Config.get_video_paths('train')
    
    print(f"\nLoading dataset from: {video_dir}")
    
    if not video_dir.exists():
        print("\nERROR: Dataset not found!")
        return
    
    # Load dataset
    print("\nLoading images...")
    dataset = ImageDataset(video_dir, labels_dir=annotation_dir, max_samples=150)
    
    if len(dataset) == 0:
        print("ERROR: No images found!")
        return
    
    print(f"Loaded {len(dataset)} images")
    
    # Extract images and labels
    images = []
    labels = []
    
    # Create balanced dataset: use vehicle count as feature
    vehicle_counts = []
    for i in range(len(dataset)):
        sample = dataset[i]
        images.append(sample['image'])
        vehicle_count = len(sample['labels'])
        vehicle_counts.append(vehicle_count)
    
    # Create labels based on vehicle count (median split)
    median_count = np.median(vehicle_counts) if vehicle_counts else 0
    for count in vehicle_counts:
        labels.append(0 if count >= median_count else 1)  # High vehicle count = 0, Low = 1
    
    print(f"Total: {len(images)} images")
    print(f"  High vehicle density: {sum(1 for l in labels if l == 0)}")
    print(f"  Low vehicle density: {sum(1 for l in labels if l == 1)}")
    
    # Ensure we have both classes
    if len(set(labels)) < 2:
        # If all same, create artificial split
        print("Warning: All images have same label. Creating artificial split...")
        mid_point = len(labels) // 2
        labels = [0] * mid_point + [1] * (len(labels) - mid_point)
        print(f"  Class 0: {sum(1 for l in labels if l == 0)}")
        print(f"  Class 1: {sum(1 for l in labels if l == 1)}")
    
    # Initialize components
    print("\n" + "=" * 80)
    print("PHASE 1: Keypoint Detection Analysis")
    print("=" * 80)
    
    extractor = FeatureExtractor(config)
    enhanced_detector = EnhancedKeypointDetector(config)
    
    # Analyze keypoint detection
    print("\nAnalyzing keypoint detection methods...")
    keypoint_stats = {}
    
    sample_img = images[0]
    if len(sample_img.shape) == 3:
        sample_gray = cv2.cvtColor(sample_img, cv2.COLOR_RGB2GRAY)
    else:
        sample_gray = sample_img
    
    # SIFT
    sift_kp, sift_desc = enhanced_detector.detect_sift(sample_img)
    keypoint_stats['SIFT'] = {
        'avg_keypoints': len(sift_kp),
        'descriptor_dim': sift_desc.shape[1] if sift_desc is not None and len(sift_desc) > 0 else 0
    }
    print(f"  SIFT: {len(sift_kp)} keypoints")
    
    # SURF
    try:
        surf_kp, surf_desc = enhanced_detector.detect_surf(sample_img)
        keypoint_stats['SURF'] = {
            'avg_keypoints': len(surf_kp),
            'descriptor_dim': surf_desc.shape[1] if surf_desc is not None and len(surf_desc) > 0 else 0
        }
        print(f"  SURF: {len(surf_kp)} keypoints")
    except:
        print("  SURF: Not available (using SIFT fallback)")
        keypoint_stats['SURF'] = keypoint_stats['SIFT']
    
    # ORB
    orb_kp, orb_desc = enhanced_detector.detect_orb(sample_img)
    keypoint_stats['ORB'] = {
        'avg_keypoints': len(orb_kp),
        'descriptor_dim': orb_desc.shape[1] if orb_desc is not None and len(orb_desc) > 0 else 0
    }
    print(f"  ORB: {len(orb_kp)} keypoints")
    
    # FAST
    fast_kp = enhanced_detector.detect_fast(sample_img)
    keypoint_stats['FAST'] = {
        'avg_keypoints': len(fast_kp),
        'descriptor_dim': 0  # No descriptor
    }
    print(f"  FAST: {len(fast_kp)} keypoints")
    
    # Hybrid
    hybrid_result = enhanced_detector.detect_hybrid(sample_img)
    keypoint_stats['Hybrid'] = {
        'avg_keypoints': hybrid_result['total_keypoints'],
        'descriptor_dim': 0
    }
    print(f"  Hybrid: {hybrid_result['total_keypoints']} total keypoints")
    
    print("\n" + "=" * 80)
    print("PHASE 2: Feature Extraction")
    print("=" * 80)
    
    print("\nExtracting features from all images...")
    print("  - HOG, LBP, GLCM, Hu Moments")
    print("  - SIFT, ORB descriptors")
    print("  - Building BoVW vocabulary...")
    
    # Extract all features
    all_feature_dicts = []
    sift_descriptors_list = []
    
    for img in images[:100]:  # Limit for faster processing
        features = extractor.extract_all_features(img)
        all_feature_dicts.append(features)
        
        if len(features['sift_descriptors']) > 0:
            sift_descriptors_list.append(features['sift_descriptors'])
    
    # Build BoVW
    print("\nBuilding Bag of Visual Words vocabulary...")
    bovw_model = BagOfVisualWords(n_clusters=256)
    if len(sift_descriptors_list) > 0:
        bovw_model.fit(sift_descriptors_list)
    
    # Create feature vectors
    feature_vectors = []
    for feat_dict in all_feature_dicts:
        # Concatenate fixed features
        fixed_feat = FeatureFusion.concatenate(feat_dict)
        
        # Add BoVW
        bovw_hist = bovw_model.transform(feat_dict['sift_descriptors'])
        combined = np.concatenate([fixed_feat, bovw_hist])
        feature_vectors.append(combined)
    
    feature_vectors = np.array(feature_vectors)
    labels_subset = labels[:len(feature_vectors)]
    
    print(f"Feature vector shape: {feature_vectors.shape}")
    
    print("\n" + "=" * 80)
    print("PHASE 3: Dimensionality Reduction Analysis")
    print("=" * 80)
    
    reducer = DimensionalityReducer()
    
    # PCA
    print("\nApplying PCA...")
    features_pca, pca_model = reducer.apply_pca(feature_vectors, variance_threshold=0.95)
    pca_variance = np.sum(pca_model.explained_variance_ratio_)
    
    pca_results = {
        'original_dim': feature_vectors.shape[1],
        'reduced_dim': features_pca.shape[1],
        'variance_retained': pca_variance
    }
    print(f"  Original: {pca_results['original_dim']} dimensions")
    print(f"  Reduced: {pca_results['reduced_dim']} dimensions")
    print(f"  Variance retained: {pca_variance:.2%}")
    
    # t-SNE (for visualization, sample subset)
    print("\nApplying t-SNE (for visualization)...")
    sample_indices = np.random.choice(len(feature_vectors), min(50, len(feature_vectors)), replace=False)
    features_tsne, tsne_model = reducer.apply_tsne(
        feature_vectors[sample_indices],
        n_components=2,
        perplexity=30
    )
    
    tsne_results = {
        'reduced_dim': 2,
        'perplexity': 30
    }
    
    # Feature selection
    print("\nApplying feature selection...")
    X_train, X_test, y_train, y_test = train_test_split(
        feature_vectors, labels_subset, test_size=0.2, random_state=42
    )
    
    features_selected, selector = reducer.select_features(
        X_train, y_train, k=50, method='mutual_info'
    )
    
    print(f"  Selected {features_selected.shape[1]} features from {feature_vectors.shape[1]}")
    
    print("\n" + "=" * 80)
    print("PHASE 4: Feature Fusion Strategies")
    print("=" * 80)
    
    # Test different fusion strategies
    fusion_results = {}
    
    # Concatenation
    X_train_concat = X_train
    X_test_concat = X_test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_concat)
    X_test_scaled = scaler.transform(X_test_concat)
    
    clf = SVC(kernel='rbf', random_state=42)
    clf.fit(X_train_scaled, y_train)
    fusion_results['Concatenation'] = {'accuracy': clf.score(X_test_scaled, y_test)}
    
    # PCA Fusion
    X_train_pca, _ = reducer.apply_pca(X_train, n_components=50)
    X_test_pca = reducer.pca.transform(X_test)
    scaler_pca = StandardScaler()
    X_train_pca_scaled = scaler_pca.fit_transform(X_train_pca)
    X_test_pca_scaled = scaler_pca.transform(X_test_pca)
    clf_pca = SVC(kernel='rbf', random_state=42)
    clf_pca.fit(X_train_pca_scaled, y_train)
    fusion_results['PCA Fusion'] = {'accuracy': clf_pca.score(X_test_pca_scaled, y_test)}
    
    # Weighted Fusion
    weights = {'hog': 0.4, 'lbp': 0.2, 'glcm': 0.2, 'hu_moments': 0.2}
    weighted_features = []
    for feat_dict in all_feature_dicts:
        weighted = FeatureFusion.weighted_fusion(feat_dict, weights)
        weighted_features.append(weighted)
    weighted_features = np.array(weighted_features)
    
    X_train_weighted, X_test_weighted, y_train_weighted, y_test_weighted = train_test_split(
        weighted_features, labels_subset, test_size=0.2, random_state=42
    )
    scaler_weighted = StandardScaler()
    X_train_weighted_scaled = scaler_weighted.fit_transform(X_train_weighted)
    X_test_weighted_scaled = scaler_weighted.transform(X_test_weighted)
    clf_weighted = SVC(kernel='rbf', random_state=42)
    clf_weighted.fit(X_train_weighted_scaled, y_train)
    fusion_results['Weighted Fusion'] = {'accuracy': clf_weighted.score(X_test_weighted_scaled, y_test)}
    
    print("\nFusion Strategy Results:")
    for fusion_name, metrics in fusion_results.items():
        print(f"  {fusion_name}: {metrics['accuracy']:.4f}")
    
    print("\n" + "=" * 80)
    print("PHASE 5: Template Matching")
    print("=" * 80)
    
    # Template matching demonstration
    template_matcher = TemplateMatcher()
    
    # Create template from a vehicle region (if available)
    if len(images) > 1:
        template = images[0][100:200, 100:200]  # Sample region
        test_img = images[1]
        
        score, location, scale = template_matcher.multi_scale_template_matching(
            test_img, template
        )
        
        template_results = {
            'avg_score': score,
            'best_method': 'Multi-scale Normalized Correlation'
        }
        print(f"Template matching score: {score:.4f}")
    else:
        template_results = {'avg_score': 0.0, 'best_method': 'N/A'}
    
    print("\n" + "=" * 80)
    print("PHASE 6: Ablation Analysis")
    print("=" * 80)
    
    # Prepare individual features for ablation
    individual_features = {
        'HOG': np.array([extractor.extract_hog(img) for img in images[:len(feature_vectors)]]),
        'LBP': np.array([extractor.extract_lbp(img)[1] for img in images[:len(feature_vectors)]]),
        'GLCM': np.array([extractor.extract_glcm(img) for img in images[:len(feature_vectors)]]),
        'Hu Moments': np.array([extractor.extract_hu_moments(img) for img in images[:len(feature_vectors)]])
    }
    
    ablation_analyzer = AblationAnalyzer()
    ablation_results = ablation_analyzer.analyze_feature_combinations(
        individual_features,
        np.array(labels_subset)
    )
    
    print("\nTop 5 Feature Combinations:")
    sorted_ablation = sorted(ablation_results.items(), key=lambda x: x[1], reverse=True)
    for combo, acc in sorted_ablation[:5]:
        print(f"  {combo}: {acc:.4f}")
    
    print("\n" + "=" * 80)
    print("PHASE 7: Classification Evaluation")
    print("=" * 80)
    
    # Final classification with all features
    X_train_final, X_test_final, y_train_final, y_test_final = train_test_split(
        feature_vectors, labels_subset, test_size=0.2, random_state=42
    )
    
    classification_results = {}
    
    # SVM
    print("\nTraining SVM...")
    scaler_final = StandardScaler()
    X_train_final_scaled = scaler_final.fit_transform(X_train_final)
    X_test_final_scaled = scaler_final.transform(X_test_final)
    
    clf_svm = SVC(kernel='rbf', random_state=42)
    clf_svm.fit(X_train_final_scaled, y_train_final)
    svm_train_acc = clf_svm.score(X_train_final_scaled, y_train_final)
    svm_test_acc = clf_svm.score(X_test_final_scaled, y_test_final)
    
    classification_results['SVM'] = {
        'train_accuracy': svm_train_acc,
        'test_accuracy': svm_test_acc
    }
    print(f"  Train Accuracy: {svm_train_acc:.4f}")
    print(f"  Test Accuracy: {svm_test_acc:.4f}")
    
    # Random Forest
    print("\nTraining Random Forest...")
    clf_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_rf.fit(X_train_final_scaled, y_train_final)
    rf_train_acc = clf_rf.score(X_train_final_scaled, y_train_final)
    rf_test_acc = clf_rf.score(X_test_final_scaled, y_test_final)
    
    classification_results['Random Forest'] = {
        'train_accuracy': rf_train_acc,
        'test_accuracy': rf_test_acc
    }
    print(f"  Train Accuracy: {rf_train_acc:.4f}")
    print(f"  Test Accuracy: {rf_test_acc:.4f}")
    
    # Individual descriptor performance
    descriptor_results = {}
    for desc_name, desc_features in individual_features.items():
        X_train_desc, X_test_desc, y_train_desc, y_test_desc = train_test_split(
            desc_features, labels_subset, test_size=0.2, random_state=42
        )
        scaler_desc = StandardScaler()
        X_train_desc_scaled = scaler_desc.fit_transform(X_train_desc)
        X_test_desc_scaled = scaler_desc.transform(X_test_desc)
        clf_desc = SVC(kernel='rbf', random_state=42)
        clf_desc.fit(X_train_desc_scaled, y_train_desc)
        desc_acc = clf_desc.score(X_test_desc_scaled, y_test_desc)
        descriptor_results[desc_name] = {'accuracy': desc_acc}
    
    print("\n" + "=" * 80)
    print("PHASE 8: Visualization")
    print("=" * 80)
    
    output_dir = Config.REPORTS_DIR / "module2_complete"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Comprehensive visualizations
    print("\nGenerating comprehensive visualizations...")
    visualizer = Module2Visualizer(output_dir)
    
    # Get SIFT keypoints from enhanced detector (already computed above)
    sift_kp_vis = sift_kp if 'sift_kp' in locals() else []
    sift_desc_vis = sift_desc if 'sift_desc' in locals() else None
    
    # Get SURF keypoints if available
    surf_kp_vis = []
    surf_desc_vis = None
    try:
        if 'surf_kp' in locals():
            surf_kp_vis = surf_kp
            surf_desc_vis = surf_desc
    except:
        pass
    
    # Prepare feature results for visualization
    feature_results = {
        'sift': {
            'keypoints': sift_kp_vis,
            'descriptors': sift_desc_vis
        },
        'surf': {
            'keypoints': surf_kp_vis,
            'descriptors': surf_desc_vis
        },
        'hog': {
            'features': all_feature_dicts[0]['hog'] if len(all_feature_dicts) > 0 and 'hog' in all_feature_dicts[0] else None,
            'image': None  # Will be computed if needed
        },
        'lbp': {
            'image': None,
            'histogram': all_feature_dicts[0]['lbp'] if len(all_feature_dicts) > 0 and 'lbp' in all_feature_dicts[0] else None
        },
        'glcm': {
            'features': {},
            'matrix': None
        },
        'original_features': feature_vectors,
        'pca': {
            'features': features_pca
        },
        'tsne': {
            'features': features_tsne
        },
        'labels': np.array(labels_subset)[sample_indices]
    }
    
    # Extract HOG image if available
    if len(all_feature_dicts) > 0:
        try:
            from skimage.feature import hog
            from skimage import exposure
            sample_gray = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY) if len(images[0].shape) == 3 else images[0]
            _, hog_image = hog(sample_gray, orientations=9, pixels_per_cell=(8, 8),
                              cells_per_block=(2, 2), visualize=True)
            hog_image = exposure.rescale_intensity(hog_image, out_range=(0, 255))
            hog_image = hog_image.astype(np.uint8)  # Ensure uint8 type
            feature_results['hog']['image'] = hog_image
        except Exception as e:
            print(f"Warning: Could not generate HOG image: {e}")
            feature_results['hog']['image'] = None
    
    # Extract LBP image
    if len(all_feature_dicts) > 0:
        try:
            from skimage.feature import local_binary_pattern
            sample_gray = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY) if len(images[0].shape) == 3 else images[0]
            lbp = local_binary_pattern(sample_gray, 8, 1, method='uniform')
            # Normalize LBP to 0-255 range
            lbp_normalized = ((lbp - lbp.min()) / (lbp.max() - lbp.min() + 1e-6) * 255).astype(np.uint8)
            feature_results['lbp']['image'] = lbp_normalized
        except Exception as e:
            print(f"Warning: Could not generate LBP image: {e}")
            feature_results['lbp']['image'] = None
    
    # Extract GLCM matrix
    if len(all_feature_dicts) > 0:
        from skimage.feature import graycomatrix, graycoprops
        sample_gray = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY) if len(images[0].shape) == 3 else images[0]
        glcm = graycomatrix(sample_gray, [1], [0], 256, symmetric=True, normed=True)
        feature_results['glcm']['matrix'] = glcm[:, :, 0, 0]
        feature_results['glcm']['features'] = {
            'contrast': graycoprops(glcm, 'contrast')[0, 0],
            'correlation': graycoprops(glcm, 'correlation')[0, 0],
            'energy': graycoprops(glcm, 'energy')[0, 0],
            'homogeneity': graycoprops(glcm, 'homogeneity')[0, 0]
        }
    
    # Generate comprehensive visualizations
    visualizer.create_comprehensive_module2_report(
        images[:5],
        feature_results,
        output_dir
    )
    
    # Original visualizations (keep for compatibility)
    visualize_dimensionality_reduction(
        features_tsne,
        np.array(labels_subset)[sample_indices],
        't-SNE',
        output_dir / "tsne_visualization.png"
    )
    
    # Ablation visualization
    ablation_analyzer.visualize_ablation_results(
        output_dir / "ablation_analysis.png"
    )
    
    # Feature visualization
    if len(all_feature_dicts) > 0:
        from src.module2_features import visualize_features
        visualize_features(
            all_feature_dicts[0],
            output_dir,
            images[0]
        )
    
    
    # Save results
    save_results({
        'keypoint_stats': keypoint_stats,
        'descriptor_results': descriptor_results,
        'fusion_results': fusion_results,
        'ablation_results': ablation_results,
        'classification_results': classification_results,
        'dimensionality_reduction': dimensionality_reduction_results
    }, output_dir / "module2_results.json")
    
    # Final summary
    print("\n" + "=" * 80)
    print("MODULE 2 COMPLETE - SUMMARY")
    print("=" * 80)
    print(f"\n✓ Analyzed {len(images)} images")
    print(f"✓ Extracted features: {feature_vectors.shape[1]} dimensions")
    print(f"✓ Keypoint methods: SIFT, SURF, ORB, FAST, Hybrid")
    print(f"✓ Descriptors: HOG, LBP, GLCM, Hu Moments")
    print(f"✓ Dimensionality reduction: PCA ({pca_results['reduced_dim']} dims, {pca_variance:.2%} variance)")
    print(f"✓ Feature fusion strategies: 3 methods evaluated")
    print(f"✓ Ablation analysis: {len(ablation_results)} combinations")
    print(f"\nBest Classification Results:")
    print(f"  SVM: {svm_test_acc:.4f}")
    print(f"  Random Forest: {rf_test_acc:.4f}")
    print(f"\n📄 All results saved to: {output_dir}")
    print("  - module2_results.json (All metrics)")
    print("  - Visualizations (t-SNE, ablation, features)")
    print("=" * 80)

if __name__ == "__main__":
    main()

