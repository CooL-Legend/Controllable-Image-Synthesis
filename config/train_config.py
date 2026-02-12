# Training Configuration for ControlNet + LoRA
# All hyperparameters and paths in one place for easy experimentation.

import os
from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class TrainingConfig:
    """
    Complete configuration for ControlNet + LoRA training.
    
    Modify these values to experiment with different settings.
    The defaults are tuned for a ~2000 image subset on a single GPU (12-24GB VRAM).
    """

    # ========================
    # Data Configuration
    # ========================
    image_dir: str = "data/training/raw_shoes"
    sketch_dir: str = "data/training/sketches"
    output_dir: str = "output"
    image_size: int = 512

    # Subset selection
    num_training_samples: int = 2000        # How many images to train on (from ~12,850)
    subset_strategy: str = "quality"        # 'random', 'quality', or 'diverse'
    subset_seed: int = 42                   # Seed for reproducible subset selection

    # Text prompt for all training images
    prompt: str = "a photograph of a shoe, product photography, studio lighting"

    # ========================
    # Model Configuration
    # ========================
    sd_model_id: str = "sd-legacy/stable-diffusion-v1-5"
    controlnet_model_id: str = "lllyasviel/sd-controlnet-canny"

    # Start from pretrained ControlNet (True) or train from scratch (False)
    # Recommended: True (transfer learning from Canny edge model)
    use_pretrained_controlnet: bool = True

    # LoRA Configuration
    lora_rank: int = 4                      # Rank of LoRA matrices (4-16, lower = less params)
    lora_alpha: int = 32                    # LoRA scaling factor
    lora_dropout: float = 0.1              # Dropout for regularization

    # What to train: 'both', 'controlnet_only', 'lora_only'
    training_mode: str = "both"

    # ========================
    # Training Hyperparameters
    # ========================
    num_epochs: int = 15                    # Number of training epochs
    batch_size: int = 1                     # Batch size per device (keep small: 1-4)
    gradient_accumulation_steps: int = 4    # Effective batch size = batch_size * this
    
    learning_rate: float = 5e-5             # Learning rate for both ControlNet and LoRA
    controlnet_lr: Optional[float] = None   # Override LR for ControlNet (None = use learning_rate)
    lora_lr: Optional[float] = None         # Override LR for LoRA (None = use learning_rate)
    
    weight_decay: float = 0.01             # AdamW weight decay
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0             # Gradient clipping

    # Learning rate scheduler
    lr_scheduler: str = "cosine"            # 'cosine', 'linear', 'constant', 'constant_with_warmup'
    warmup_steps: int = 100                 # LR warmup steps

    # ========================
    # Diffusion Configuration
    # ========================
    num_train_timesteps: int = 1000
    noise_offset: float = 0.0              # Noise offset for training (0.0 = disabled)
    conditioning_scale: float = 1.0        # ControlNet conditioning strength during training

    # ========================
    # Logging & Checkpointing
    # ========================
    save_every_n_steps: int = 250           # Save checkpoint every N steps
    log_every_n_steps: int = 10             # Log metrics every N steps
    validate_every_n_steps: int = 500       # Run validation every N steps
    num_validation_images: int = 4          # Number of images to generate for validation

    # Validation prompts (used to visually track training progress)
    validation_prompts: List[str] = field(default_factory=lambda: [
        "a photograph of a shoe, product photography, studio lighting",
        "a red sneaker on white background",
        "a leather boot, high quality photo",
        "a running shoe, professional product shot",
    ])

    # ========================
    # Hardware Configuration
    # ========================
    mixed_precision: str = "fp16"           # 'no', 'fp16', 'bf16' (fp16 recommended for most GPUs)
    num_workers: int = 4                    # DataLoader workers
    seed: int = 42                          # Global random seed

    # ========================
    # Experiment Tracking
    # ========================
    experiment_name: str = "shoe_controlnet_lora"
    use_wandb: bool = False                 # Set to True to log to Weights & Biases

    def __post_init__(self):
        """Validate and set derived values."""
        # Set per-component learning rates if not overridden
        if self.controlnet_lr is None:
            self.controlnet_lr = self.learning_rate
        if self.lora_lr is None:
            self.lora_lr = self.learning_rate

        # Create output directories
        self.checkpoint_dir = os.path.join(self.output_dir, self.experiment_name, "checkpoints")
        self.log_dir = os.path.join(self.output_dir, self.experiment_name, "logs")
        self.sample_dir = os.path.join(self.output_dir, self.experiment_name, "samples")

        # Validate training mode
        assert self.training_mode in ['both', 'controlnet_only', 'lora_only'], \
            f"training_mode must be 'both', 'controlnet_only', or 'lora_only', got '{self.training_mode}'"

        # Effective batch size
        self.effective_batch_size = self.batch_size * self.gradient_accumulation_steps

    def print_config(self):
        """Pretty print the configuration."""
        print("\n" + "=" * 60)
        print("  TRAINING CONFIGURATION")
        print("=" * 60)
        
        sections = {
            "Data": ['image_dir', 'sketch_dir', 'num_training_samples', 'subset_strategy', 'image_size'],
            "Model": ['sd_model_id', 'controlnet_model_id', 'use_pretrained_controlnet', 
                      'lora_rank', 'lora_alpha', 'training_mode'],
            "Training": ['num_epochs', 'batch_size', 'gradient_accumulation_steps', 'effective_batch_size',
                        'learning_rate', 'controlnet_lr', 'lora_lr', 'lr_scheduler', 'warmup_steps'],
            "Hardware": ['mixed_precision', 'num_workers', 'seed'],
            "Logging": ['save_every_n_steps', 'log_every_n_steps', 'experiment_name'],
        }

        for section, keys in sections.items():
            print(f"\n  [{section}]")
            for key in keys:
                value = getattr(self, key, 'N/A')
                print(f"    {key}: {value}")

        print("\n" + "=" * 60)


# Quick configs for common scenarios
def quick_test_config():
    """For quick testing - 200 images, 5 epochs."""
    return TrainingConfig(
        num_training_samples=10,
        num_epochs=5,
        learning_rate=1e-4,
        save_every_n_steps=50,
        validate_every_n_steps=50,
        experiment_name="quick_test",
    )

def recommended_config():
    """Recommended config for good results - 2000 images, 15 epochs."""
    return TrainingConfig(
        num_training_samples=2000,
        num_epochs=15,
        learning_rate=5e-5,
        experiment_name="recommended_run",
    )

def full_training_config():
    """Full dataset training - all images, 5 epochs."""
    return TrainingConfig(
        num_training_samples=99999,  # Will be capped to total available
        num_epochs=5,
        learning_rate=1e-5,
        batch_size=2,
        gradient_accumulation_steps=2,
        save_every_n_steps=1000,
        experiment_name="full_training",
    )


if __name__ == "__main__":
    config = TrainingConfig()
    config.print_config()
