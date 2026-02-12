# Main Training Script for ControlNet + LoRA on Shoe Sketch Dataset
# This script trains both a ControlNet (spatial conditioning from sketches) and 
# LoRA adapters (style adaptation) on the shoe dataset.
#
# Usage:
#   python train.py                          # Train with default config (2000 images)
#   python train.py --mode quick_test        # Quick test with 200 images
#   python train.py --mode full              # Train on all images
#   python train.py --num_samples 500        # Custom subset size

import os
import sys
import math
import time
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

from config.train_config import TrainingConfig, quick_test_config, recommended_config, full_training_config
from models.controlnet import ControlNet
from models.lora import LoRAUNet
from models.clip_encoder import CLIPTextEmbedder
from models.vae import VAE
from pipeline.pndms_scheduler import DiffusionScheduler
from utils.dataset import ShoeSketchDataset, create_dataloader
from utils.data_selection import select_training_subset, get_recommended_config


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Detect the best available device."""
    if torch.cuda.is_available():
        device = "cuda"
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple Silicon (MPS)")
    else:
        device = "cpu"
        print("WARNING: No GPU detected. Training will be very slow.")
    return device


def compute_loss(noise_pred, noise_target):
    """
    Compute the training loss: MSE between predicted and actual noise.
    
    This is the core diffusion training objective:
        L = ||epsilon_predicted - epsilon_actual||^2
    
    The model learns to predict the noise that was added to an image,
    so that during inference it can reverse the process.
    """
    return F.mse_loss(noise_pred, noise_target, reduction="mean")


def save_checkpoint(controlnet, lora_unet, optimizer, scheduler_state, epoch, step, config):
    """Save training checkpoint."""
    checkpoint_path = os.path.join(config.checkpoint_dir, f"checkpoint-{step}")
    os.makedirs(checkpoint_path, exist_ok=True)

    # Save ControlNet weights
    if config.training_mode in ['both', 'controlnet_only']:
        controlnet_path = os.path.join(checkpoint_path, "controlnet")
        controlnet.model.save_pretrained(controlnet_path)
        print(f"  Saved ControlNet to {controlnet_path}")

    # Save LoRA weights (very small: ~5-20 MB)
    if config.training_mode in ['both', 'lora_only']:
        lora_path = os.path.join(checkpoint_path, "lora")
        lora_unet.save_lora_weights(lora_path)

    # Save training state
    state = {
        'epoch': epoch,
        'global_step': step,
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(state, os.path.join(checkpoint_path, "training_state.pt"))
    print(f"  Checkpoint saved at step {step}")


def generate_validation_images(controlnet, lora_unet, clip, vae, scheduler, 
                                validation_sketches, config, step):
    """Generate validation images to visually track training progress."""
    sample_dir = os.path.join(config.sample_dir, f"step-{step}")
    os.makedirs(sample_dir, exist_ok=True)

    controlnet.model.eval()
    lora_unet.model.eval()

    sketch_transform = __import__('torchvision').transforms.Compose([
        __import__('torchvision').transforms.Resize((512, 512)),
        __import__('torchvision').transforms.ToTensor(),
    ])

    device = controlnet.device

    for i, (sketch_path, prompt) in enumerate(zip(validation_sketches, config.validation_prompts)):
        try:
            # Load and preprocess sketch
            sketch_img = Image.open(sketch_path).convert("RGB")
            sketch_tensor = sketch_transform(sketch_img).unsqueeze(0).to(device)

            # Encode text
            text_emb = clip([prompt])
            uncond_emb = clip([""])
            text_emb = torch.cat([uncond_emb, text_emb])

            # Generate
            scheduler.set_timesteps(num_inference_steps=30)
            generator = torch.Generator(device="cpu").manual_seed(config.seed + i)
            latents = scheduler.get_initial_noise(batch_size=1, generator=generator)

            with torch.no_grad():
                for t in scheduler.timesteps:
                    latent_input = torch.cat([latents] * 2)
                    sketch_input = torch.cat([sketch_tensor] * 2)

                    # ControlNet
                    down_res, mid_res = controlnet(
                        latent_input, t, text_emb, sketch_input,
                        conditioning_scale=config.conditioning_scale
                    )

                    # UNet with LoRA
                    noise_pred = lora_unet(
                        latent_input, t, text_emb,
                        down_block_additional_residuals=down_res,
                        mid_block_additional_residual=mid_res
                    )

                    noise_uncond, noise_text = noise_pred.chunk(2)
                    noise_pred = noise_uncond + 7.5 * (noise_text - noise_uncond)
                    latents = scheduler.step(noise_pred, t, latents)

                image = vae.decode(latents)
                image = (image / 2 + 0.5).clamp(0, 1)
                image = image.cpu().permute(0, 2, 3, 1).float().numpy()[0]
                image = (image * 255).astype(np.uint8)
                Image.fromarray(image).save(os.path.join(sample_dir, f"sample_{i}.png"))

        except Exception as e:
            print(f"  Validation image {i} failed: {e}")

    # Set back to training mode
    if config.training_mode in ['both', 'controlnet_only']:
        controlnet.model.train()
    if config.training_mode in ['both', 'lora_only']:
        lora_unet.model.train()

    print(f"  Validation images saved to {sample_dir}")


def train(config: TrainingConfig):
    """
    Main training loop for ControlNet + LoRA.

    Training Strategy:
        1. Select a subset of high-quality training images
        2. Freeze the SD UNet base weights
        3. Train ControlNet to process sketch inputs
        4. Train LoRA adapters for shoe-specific style
        5. Both are optimized together with the diffusion loss

    The training loop:
        For each batch:
            1. Encode target shoe image to latents (VAE)
            2. Sample random timestep and noise
            3. Add noise to latents: x_t = schedule(x_0, noise, t)
            4. ControlNet processes (x_t, sketch, text) -> residuals
            5. UNet+LoRA predicts noise from (x_t, text, residuals)
            6. Loss = MSE(predicted_noise, actual_noise)
            7. Backprop through ControlNet + LoRA only
    """
    
    config.print_config()
    set_seed(config.seed)
    device = get_device()

    # ========================
    # Create Output Directories
    # ========================
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(config.sample_dir, exist_ok=True)

    # ========================
    # Step 1: Select Training Subset
    # ========================
    print("\n--- Step 1: Dataset Selection ---")
    subset_indices = select_training_subset(
        image_dir=config.image_dir,
        sketch_dir=config.sketch_dir,
        num_samples=config.num_training_samples,
        strategy=config.subset_strategy,
        seed=config.subset_seed,
    )

    # Get recommended hyperparameters based on subset size
    rec = get_recommended_config(len(subset_indices))
    print(f"Recommendation for {len(subset_indices)} images: {rec['note']}")

    # ========================
    # Step 2: Load Models
    # ========================
    print("\n--- Step 2: Loading Models ---")

    # CLIP encoder (frozen - used for text embeddings)
    clip = CLIPTextEmbedder(device=device)

    # VAE (frozen - used for encoding images to latents)
    vae = VAE()

    # Scheduler (for adding/removing noise)
    noise_scheduler = DiffusionScheduler()

    # ControlNet (trainable)
    controlnet = ControlNet(
        model_id=config.controlnet_model_id,
        pretrained=config.use_pretrained_controlnet
    )

    # UNet with LoRA (LoRA layers are trainable, base UNet is frozen)
    lora_unet = LoRAUNet(
        model_id=config.sd_model_id,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
    )

    # ========================
    # Step 3: Configure Trainable Parameters
    # ========================
    print("\n--- Step 3: Configuring Optimizer ---")

    trainable_params = []

    if config.training_mode in ['both', 'controlnet_only']:
        controlnet.unfreeze()
        trainable_params.append({
            'params': controlnet.get_trainable_params(),
            'lr': config.controlnet_lr,
        })
        print(f"  ControlNet: {controlnet.num_trainable_params():,} trainable params")
    else:
        controlnet.freeze()

    if config.training_mode in ['both', 'lora_only']:
        lora_params = lora_unet.get_trainable_params()
        trainable_params.append({
            'params': lora_params,
            'lr': config.lora_lr,
        })
        num_lora = sum(p.numel() for p in lora_params)
        print(f"  LoRA: {num_lora:,} trainable params")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_epsilon,
        weight_decay=config.weight_decay,
    )

    # ========================
    # Step 4: Create Dataset & DataLoader
    # ========================
    print("\n--- Step 4: Creating DataLoader ---")

    tokenizer = clip.tokenizer

    dataloader = create_dataloader(
        image_dir=config.image_dir,
        sketch_dir=config.sketch_dir,
        tokenizer=tokenizer,
        batch_size=config.batch_size,
        size=config.image_size,
        subset_indices=subset_indices,
        num_workers=config.num_workers,
        shuffle=True,
    )

    total_steps = len(dataloader) * config.num_epochs
    print(f"  Batches per epoch: {len(dataloader)}")
    print(f"  Total training steps: {total_steps}")

    # Learning rate scheduler
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
    if config.lr_scheduler == 'cosine':
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-7)
    elif config.lr_scheduler == 'linear':
        lr_scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.01, total_iters=total_steps)
    else:
        lr_scheduler = None

    # Get validation sketches (first few from the dataset)
    validation_sketches = []
    sketch_files = sorted(os.listdir(config.sketch_dir))[:config.num_validation_images]
    for f in sketch_files:
        validation_sketches.append(os.path.join(config.sketch_dir, f))

    # ========================
    # Step 5: Training Loop
    # ========================
    print("\n" + "=" * 60)
    print("  STARTING TRAINING")
    print("=" * 60)

    global_step = 0
    best_loss = float('inf')
    loss_history = []
    start_time = time.time()

    for epoch in range(config.num_epochs):
        epoch_loss = 0.0
        epoch_start = time.time()

        # Set models to training mode
        if config.training_mode in ['both', 'controlnet_only']:
            controlnet.model.train()
        if config.training_mode in ['both', 'lora_only']:
            lora_unet.model.train()

        progress_bar = tqdm(
            dataloader, 
            desc=f"Epoch {epoch + 1}/{config.num_epochs}",
            leave=True
        )

        for batch_idx, batch in enumerate(progress_bar):
            # ---- Forward Pass ----

            # 1. Get target images and sketches from batch
            target_images = batch["pixel_values"].to(device)        # [B, 3, 512, 512]
            sketches = batch["conditioning_pixel_values"].to(device)  # [B, 3, 512, 512]

            # 2. Encode target images to latent space
            with torch.no_grad():
                latents = vae.encode(target_images)  # [B, 4, 64, 64]

            # 3. Sample random noise and timestep
            noise = torch.randn_like(latents)
            batch_size = latents.shape[0]

            # Random timestep for each sample in batch
            timesteps = torch.randint(
                0, noise_scheduler.scheduler.config.num_train_timesteps,
                (batch_size,), device=device
            ).long()

            # 4. Add noise to latents at the sampled timestep
            #    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # 5. Encode text prompt
            with torch.no_grad():
                if "input_ids" in batch:
                    # Use pre-tokenized IDs
                    input_ids = batch["input_ids"].to(device)
                    encoder_hidden_states = clip.transformer(input_ids).last_hidden_state
                else:
                    captions = batch["caption"]
                    if isinstance(captions, str):
                        captions = [captions]
                    encoder_hidden_states = clip(list(captions))

            # 6. ControlNet forward: get residuals from sketch conditioning
            down_block_res_samples, mid_block_res_sample = controlnet(
                sample=noisy_latents,
                timestep=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=sketches,
                conditioning_scale=config.conditioning_scale,
            )

            # 7. UNet + LoRA forward: predict noise
            noise_pred = lora_unet(
                sample=noisy_latents,
                timestep=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=[d.detach() if config.training_mode == 'lora_only' else d 
                                                  for d in down_block_res_samples],
                mid_block_additional_residual=mid_block_res_sample.detach() if config.training_mode == 'lora_only' 
                                              else mid_block_res_sample,
            )

            # 8. Compute loss
            loss = compute_loss(noise_pred, noise)
            loss = loss / config.gradient_accumulation_steps

            # ---- Backward Pass ----
            loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
                # Clip gradients to prevent explosion
                if config.training_mode in ['both', 'controlnet_only']:
                    torch.nn.utils.clip_grad_norm_(
                        controlnet.get_trainable_params(), config.max_grad_norm
                    )
                if config.training_mode in ['both', 'lora_only']:
                    torch.nn.utils.clip_grad_norm_(
                        lora_unet.get_trainable_params(), config.max_grad_norm
                    )

                optimizer.step()
                if lr_scheduler is not None:
                    lr_scheduler.step()
                optimizer.zero_grad()

            # ---- Logging ----
            current_loss = loss.item() * config.gradient_accumulation_steps
            epoch_loss += current_loss
            global_step += 1

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
                'step': global_step,
            })

            # Detailed logging
            if global_step % config.log_every_n_steps == 0:
                loss_history.append(current_loss)

            # Save checkpoint
            if global_step % config.save_every_n_steps == 0:
                print(f"\n  Saving checkpoint at step {global_step}...")
                save_checkpoint(controlnet, lora_unet, optimizer, None, epoch, global_step, config)

            # Generate validation images
            if global_step % config.validate_every_n_steps == 0 and len(validation_sketches) > 0:
                print(f"\n  Generating validation images at step {global_step}...")
                generate_validation_images(
                    controlnet, lora_unet, clip, vae, noise_scheduler,
                    validation_sketches, config, global_step
                )

        # ---- End of Epoch ----
        avg_epoch_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start

        print(f"\n  Epoch {epoch + 1}/{config.num_epochs} complete")
        print(f"  Average loss: {avg_epoch_loss:.4f}")
        print(f"  Time: {epoch_time / 60:.1f} minutes")

        # Save best model
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            print(f"  New best loss! Saving best model...")
            save_checkpoint(controlnet, lora_unet, optimizer, None, epoch, f"best", config)

    # ========================
    # Training Complete
    # ========================
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Total time: {total_time / 3600:.2f} hours")
    print(f"  Best loss: {best_loss:.4f}")
    print(f"  Total steps: {global_step}")
    print(f"  Checkpoints saved to: {config.checkpoint_dir}")
    print(f"  Validation samples saved to: {config.sample_dir}")

    # Save final checkpoint
    save_checkpoint(controlnet, lora_unet, optimizer, None, config.num_epochs, "final", config)

    # Save loss history
    loss_path = os.path.join(config.log_dir, "loss_history.npy")
    np.save(loss_path, np.array(loss_history))
    print(f"  Loss history saved to: {loss_path}")

    return controlnet, lora_unet


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train ControlNet + LoRA for shoe sketch-to-image")
    
    parser.add_argument('--mode', type=str, default='recommended',
                        choices=['quick_test', 'recommended', 'full'],
                        help='Training mode preset (default: recommended)')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Override number of training samples')
    parser.add_argument('--num_epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--training_mode', type=str, default=None,
                        choices=['both', 'controlnet_only', 'lora_only'],
                        help='What to train')
    parser.add_argument('--subset_strategy', type=str, default=None,
                        choices=['random', 'quality', 'diverse'],
                        help='Subset selection strategy')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Select base config
    if args.mode == 'quick_test':
        config = quick_test_config()
    elif args.mode == 'full':
        config = full_training_config()
    else:
        config = recommended_config()

    # Apply overrides
    if args.num_samples is not None:
        config.num_training_samples = args.num_samples
    if args.num_epochs is not None:
        config.num_epochs = args.num_epochs
    if args.lr is not None:
        config.learning_rate = args.lr
        config.controlnet_lr = args.lr
        config.lora_lr = args.lr
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.training_mode is not None:
        config.training_mode = args.training_mode
    if args.subset_strategy is not None:
        config.subset_strategy = args.subset_strategy
    if args.seed is not None:
        config.seed = args.seed

    # Train
    train(config)
