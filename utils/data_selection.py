# Smart Dataset Subset Selection for ControlNet + LoRA Training
# Training on ALL ~12,850 images is expensive and often unnecessary.
# This module selects a high-quality subset for better results with less compute.

import os
import random
import numpy as np
from PIL import Image
from collections import defaultdict

def select_training_subset(image_dir, sketch_dir, num_samples=2000, strategy='quality', seed=42):
    """
    Select a subset of training images for optimal training results.

    Strategies:
        'random'  : Random sampling (baseline)
        'quality' : Filter by image quality metrics (sharpness, size, contrast)
        'diverse' : Select diverse samples using image statistics clustering

    Why subset training works better:
        1. Removes low-quality / corrupted images that hurt training
        2. Reduces duplicate/near-duplicate images
        3. Faster iteration cycles (experiment with hyperparameters)
        4. Less overfitting risk on a focused, clean dataset

    Recommended sizes:
        - Quick test:       200 images  (~30 min on GPU)
        - Good results:   1,000 images  (~2-3 hours on GPU)  
        - Best results:   2,000 images  (~4-6 hours on GPU)
        - Full training: 12,850 images  (~24+ hours on GPU)

    Args:
        image_dir: Path to shoe images directory
        sketch_dir: Path to sketch images directory
        num_samples: Number of samples to select
        strategy: Selection strategy ('random', 'quality', 'diverse')
        seed: Random seed for reproducibility

    Returns:
        List of indices into the sorted paired filenames
    """
    random.seed(seed)
    np.random.seed(seed)

    # Get paired filenames
    image_files = set(f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg')))
    sketch_files = set(f for f in os.listdir(sketch_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg')))
    paired_files = sorted(image_files & sketch_files)

    total = len(paired_files)
    num_samples = min(num_samples, total)

    print(f'\n--- Dataset Subset Selection ---')
    print(f'Total paired images: {total}')
    print(f'Selecting: {num_samples} images')
    print(f'Strategy: {strategy}')

    if strategy == 'random':
        indices = _random_selection(total, num_samples)

    elif strategy == 'quality':
        indices = _quality_selection(image_dir, sketch_dir, paired_files, num_samples)

    elif strategy == 'diverse':
        indices = _diverse_selection(image_dir, paired_files, num_samples)

    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'random', 'quality', or 'diverse'.")

    print(f'Selected {len(indices)} indices')
    return indices


def _random_selection(total, num_samples):
    """Simple random sampling."""
    return sorted(random.sample(range(total), num_samples))


def _quality_selection(image_dir, sketch_dir, paired_files, num_samples):
    """
    Select images based on quality metrics:
        - Sharpness (Laplacian variance) - reject blurry images
        - Minimum resolution - reject tiny images
        - Sketch edge density - reject empty/oversaturated sketches
    """
    import cv2

    scores = []
    print('Computing quality scores...')

    for i, filename in enumerate(paired_files):
        if i % 500 == 0:
            print(f'  Processing {i}/{len(paired_files)}...')

        try:
            # Score the shoe image (sharpness + size)
            img_path = os.path.join(image_dir, filename)
            img = cv2.imread(img_path)
            if img is None:
                scores.append((i, -1))
                continue

            # Sharpness: Laplacian variance (higher = sharper)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

            # Resolution penalty: prefer larger images
            h, w = img.shape[:2]
            size_score = min(h, w) / 512.0  # Normalize to 512

            # Score the sketch (edge density should be moderate)
            sketch_path = os.path.join(sketch_dir, filename)
            sketch = cv2.imread(sketch_path, cv2.IMREAD_GRAYSCALE)
            if sketch is None:
                scores.append((i, -1))
                continue

            # Edge density: ratio of non-zero pixels
            edge_density = np.count_nonzero(sketch) / sketch.size
            # Penalize too sparse (< 5%) or too dense (> 60%) sketches
            density_score = 1.0 if 0.05 < edge_density < 0.60 else 0.3

            # Combined score
            combined = sharpness * size_score * density_score
            scores.append((i, combined))

        except Exception:
            scores.append((i, -1))

    # Sort by score (descending) and take top num_samples
    scores.sort(key=lambda x: x[1], reverse=True)
    # Remove invalid entries
    valid_scores = [(idx, s) for idx, s in scores if s > 0]
    selected = [idx for idx, _ in valid_scores[:num_samples]]

    print(f'Quality filtering: {len(valid_scores)} valid out of {len(paired_files)}')
    return sorted(selected)


def _diverse_selection(image_dir, paired_files, num_samples):
    """
    Select diverse samples by clustering image statistics.
    Uses mean color and brightness to ensure variety in the training set.
    """
    import cv2

    # Compute simple features for each image
    features = []
    valid_indices = []
    print('Computing image features for diversity selection...')

    for i, filename in enumerate(paired_files):
        if i % 500 == 0:
            print(f'  Processing {i}/{len(paired_files)}...')
        try:
            img_path = os.path.join(image_dir, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Simple feature: mean and std of each channel + brightness
            img_resized = cv2.resize(img, (64, 64))
            mean_color = img_resized.mean(axis=(0, 1))
            std_color = img_resized.std(axis=(0, 1))
            brightness = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY).mean()

            feature = np.concatenate([mean_color, std_color, [brightness]])
            features.append(feature)
            valid_indices.append(i)

        except Exception:
            continue

    features = np.array(features)

    # Simple clustering: divide feature space into bins and sample from each
    # Normalize features
    features_norm = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)

    # Use k-means-like selection: greedily select most distant points
    selected = [0]  # Start with first image
    min_distances = np.full(len(features_norm), np.inf)

    for _ in range(min(num_samples - 1, len(features_norm) - 1)):
        # Update minimum distances to selected set
        last_selected_feature = features_norm[selected[-1]]
        distances = np.linalg.norm(features_norm - last_selected_feature, axis=1)
        min_distances = np.minimum(min_distances, distances)

        # Select the point farthest from all selected points
        # Exclude already selected
        min_distances_copy = min_distances.copy()
        for s in selected:
            min_distances_copy[s] = -1

        next_idx = np.argmax(min_distances_copy)
        selected.append(next_idx)

    # Map back to original indices
    original_indices = [valid_indices[s] for s in selected]
    return sorted(original_indices)


def get_recommended_config(num_images):
    """
    Get recommended training hyperparameters based on dataset size.

    Returns dict with recommended settings.
    """
    if num_images <= 500:
        return {
            'num_epochs': 30,
            'learning_rate': 1e-4,
            'batch_size': 1,
            'gradient_accumulation_steps': 4,
            'save_every_n_steps': 100,
            'note': 'Small dataset: higher epochs to compensate, watch for overfitting'
        }
    elif num_images <= 2000:
        return {
            'num_epochs': 15,
            'learning_rate': 5e-5,
            'batch_size': 1,
            'gradient_accumulation_steps': 4,
            'save_every_n_steps': 250,
            'note': 'Medium dataset: sweet spot for quality vs training time'
        }
    elif num_images <= 5000:
        return {
            'num_epochs': 8,
            'learning_rate': 5e-5,
            'batch_size': 2,
            'gradient_accumulation_steps': 2,
            'save_every_n_steps': 500,
            'note': 'Large dataset: fewer epochs needed, stable training'
        }
    else:
        return {
            'num_epochs': 5,
            'learning_rate': 1e-5,
            'batch_size': 2,
            'gradient_accumulation_steps': 2,
            'save_every_n_steps': 1000,
            'note': 'Full dataset: careful with learning rate to avoid forgetting'
        }


# --- Production Verification ---
if __name__ == "__main__":
    print("--- Testing Data Selection ---")

    image_dir = "data/training/raw_shoes"
    sketch_dir = "data/training/sketches"

    if os.path.exists(image_dir) and os.path.exists(sketch_dir):
        # Test random selection
        indices_random = select_training_subset(
            image_dir, sketch_dir, num_samples=100, strategy='random'
        )
        print(f"Random selection: {len(indices_random)} indices")
        print(f"First 10: {indices_random[:10]}")

        # Get recommended config
        config = get_recommended_config(len(indices_random))
        print(f"\nRecommended config for {len(indices_random)} images:")
        for k, v in config.items():
            print(f"  {k}: {v}")
    else:
        print(f"Data directories not found. Run prepare_dataset.py first.")
        print(f"  Expected: {image_dir}")
        print(f"  Expected: {sketch_dir}")
