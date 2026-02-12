# Dataset for paired shoe images and sketch conditioning images.
# Each sample contains: (target_image, sketch_conditioning, text_prompt)
# The target image is the real shoe photo, the sketch is the Canny edge map / hand-drawn sketch.

import os
import torch
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

class ShoeSketchDataset(Dataset):
    """
    Dataset for ControlNet training on shoe sketch-to-image pairs.

    Directory Structure:
        data/training/raw_shoes/   -> Target shoe images (RGB photos)
        data/training/sketches/    -> Conditioning images (Canny edges / sketches)

    Each sample returns:
        - target_image:  [3, 512, 512] normalized to [-1, 1] (for VAE encoding)
        - sketch:        [3, 512, 512] normalized to [0, 1] (for ControlNet conditioning)
        - prompt:        Tokenized text caption for CLIP
    """

    def __init__(self, image_dir, sketch_dir, tokenizer=None, size=512, 
                 prompt="a photograph of a shoe, product photography, studio lighting",
                 subset_indices=None):
        """
        Args:
            image_dir (str): Path to directory with target shoe images
            sketch_dir (str): Path to directory with sketch/edge images
            tokenizer: CLIP tokenizer instance (optional, will use default if None)
            size (int): Image resolution (default 512 for SD v1.5)
            prompt (str): Default text prompt for all training samples
            subset_indices (list): Optional list of indices for subset training
        """

        self.image_dir = image_dir
        self.sketch_dir = sketch_dir
        self.size = size
        self.prompt = prompt

        # Get paired filenames (only files that exist in both directories)
        image_files = set(f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg')))
        sketch_files = set(f for f in os.listdir(sketch_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg')))
        
        # Only keep files that have both an image and a sketch
        paired_files = sorted(image_files & sketch_files)
        
        if len(paired_files) == 0:
            raise ValueError(
                f"No paired files found!\n"
                f"  Image dir ({image_dir}): {len(image_files)} files\n"
                f"  Sketch dir ({sketch_dir}): {len(sketch_files)} files\n"
                f"  Make sure filenames match between directories."
            )

        self.filenames = paired_files

        # Apply subset selection if provided
        if subset_indices is not None:
            self.filenames = [self.filenames[i] for i in subset_indices if i < len(self.filenames)]
            print(f'Using subset: {len(self.filenames)} / {len(paired_files)} images')

        print(f'Dataset loaded: {len(self.filenames)} paired samples')

        # Transforms for the target image (shoe photo) -> normalized to [-1, 1]
        self.image_transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # Maps [0,1] -> [-1,1]
        ])

        # Transforms for the conditioning image (sketch) -> normalized to [0, 1]
        # ControlNet expects conditioning images in [0, 1] range
        self.sketch_transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            # No normalization! ControlNet expects [0, 1]
        ])

        # Tokenizer for text prompts
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]

        # Load target shoe image
        img_path = os.path.join(self.image_dir, filename)
        image = Image.open(img_path).convert("RGB")
        image = self.image_transform(image)

        # Load sketch / edge conditioning image
        sketch_path = os.path.join(self.sketch_dir, filename)
        sketch = Image.open(sketch_path).convert("RGB")
        sketch = self.sketch_transform(sketch)

        # Tokenize the prompt
        sample = {
            "pixel_values": image,           # [3, 512, 512] in [-1, 1]
            "conditioning_pixel_values": sketch,  # [3, 512, 512] in [0, 1]
            "caption": self.prompt,
        }

        if self.tokenizer is not None:
            tokens = self.tokenizer(
                self.prompt,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt"
            )
            sample["input_ids"] = tokens.input_ids.squeeze(0)

        return sample


def create_dataloader(image_dir, sketch_dir, tokenizer=None, batch_size=1, 
                      size=512, subset_indices=None, num_workers=0, shuffle=True):
    """
    Helper function to create a DataLoader for training.
    
    Args:
        image_dir: Path to shoe images
        sketch_dir: Path to sketch images
        tokenizer: CLIP tokenizer
        batch_size: Training batch size (keep small for memory: 1-4)
        size: Image resolution
        subset_indices: Indices for subset training
        num_workers: DataLoader workers
        shuffle: Whether to shuffle data
    
    Returns:
        DataLoader instance
    """
    dataset = ShoeSketchDataset(
        image_dir=image_dir,
        sketch_dir=sketch_dir,
        tokenizer=tokenizer,
        size=size,
        subset_indices=subset_indices
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Drop incomplete batches for stable training
    )

    return dataloader


# --- Production Verification ---
if __name__ == "__main__":
    print("--- Testing ShoeSketchDataset ---")
    
    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    
    dataset = ShoeSketchDataset(
        image_dir="data/training/raw_shoes",
        sketch_dir="data/training/sketches",
        tokenizer=tokenizer,
        size=512,
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    sample = dataset[0]
    print(f"Target image shape: {sample['pixel_values'].shape}")
    print(f"Sketch shape: {sample['conditioning_pixel_values'].shape}")
    print(f"Caption: {sample['caption']}")
    print(f"Token IDs shape: {sample['input_ids'].shape}")
    
    print(f"Target range: [{sample['pixel_values'].min():.2f}, {sample['pixel_values'].max():.2f}]")
    print(f"Sketch range: [{sample['conditioning_pixel_values'].min():.2f}, {sample['conditioning_pixel_values'].max():.2f}]")
    print("Dataset is ready for training.")
