# LoRA (Low-Rank Adaptation) for Stable Diffusion UNet
# Instead of fine-tuning the entire UNet (860M params), LoRA injects small trainable matrices
# into the attention layers, reducing trainable parameters by ~99% while maintaining quality.

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel
from peft import LoraConfig, get_peft_model

class LoRAUNet(nn.Module):
    """
    Wrapper that applies LoRA adapters to the Stable Diffusion UNet.

    How LoRA works:
        For a pretrained weight matrix W (d x d), LoRA adds:
            W' = W + (alpha/rank) * B @ A
        Where A (d x rank) and B (rank x d) are small trainable matrices.
        
        With rank=4 and d=320, we go from 102,400 params to 2,560 params per layer.

    Target Modules:
        - Cross-attention layers (text-to-image conditioning)
        - Self-attention layers (spatial coherence)
        Both Q, K, V, and output projections are targeted.
    """

    def __init__(self, model_id='sd-legacy/stable-diffusion-v1-5', lora_rank=4, lora_alpha=32, lora_dropout=0.1):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        
        print(f'Loading UNet for LoRA: {model_id}')
        self.model = UNet2DConditionModel.from_pretrained(model_id, subfolder='unet')

        # Define LoRA configuration targeting attention layers
        lora_config = LoraConfig(
            r=lora_rank,                    # Rank of the low-rank matrices
            lora_alpha=lora_alpha,          # Scaling factor (alpha/rank)
            lora_dropout=lora_dropout,      # Dropout for regularization
            target_modules=[                # Which layers to apply LoRA to
                "to_q", "to_k", "to_v",     # Attention QKV projections
                "to_out.0",                  # Attention output projection
            ],
            init_lora_weights="gaussian"    # Initialize with small Gaussian noise
        )

        # Apply LoRA to the UNet
        self.model = get_peft_model(self.model, lora_config)
        self.model.to(self.device)

        # Print parameter summary
        self._print_param_summary()

    def _print_param_summary(self):
        """Print a summary of trainable vs frozen parameters."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        frozen = total - trainable
        
        print(f'\n--- LoRA Parameter Summary ---')
        print(f'  Total parameters:     {total:>12,}')
        print(f'  Frozen parameters:    {frozen:>12,}')
        print(f'  Trainable (LoRA):     {trainable:>12,}')
        print(f'  Trainable ratio:      {100 * trainable / total:.2f}%')
        print(f'  Memory saved:         ~{(frozen * 4) / (1024**3):.2f} GB (vs full fine-tuning)\n')

    def forward(self, sample, timestep, encoder_hidden_states, 
                down_block_additional_residuals=None, mid_block_additional_residual=None):
        """
        Forward pass through the LoRA-adapted UNet.

        Args:
            sample (torch.Tensor): Noisy latents [Batch, 4, 64, 64]
            timestep (torch.Tensor): Current diffusion timestep
            encoder_hidden_states (torch.Tensor): CLIP text embeddings [Batch, 77, 768]
            down_block_additional_residuals: ControlNet down block residuals (optional)
            mid_block_additional_residual: ControlNet mid block residual (optional)

        Returns:
            torch.Tensor: Predicted noise [Batch, 4, 64, 64]
        """

        # Expand timestep to match batch size if necessary
        if timestep.ndim == 0:
            timestep = timestep.expand(sample.shape[0])
        elif timestep.ndim == 1 and timestep.shape[0] == 1:
            timestep = timestep.expand(sample.shape[0])

        output = self.model(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_block_additional_residuals,
            mid_block_additional_residual=mid_block_additional_residual
        ).sample

        return output

    def get_trainable_params(self):
        """Return list of trainable parameters for the optimizer."""
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_lora_weights(self, path):
        """Save only the LoRA weights (small file, ~5-20 MB)."""
        self.model.save_pretrained(path)
        print(f'LoRA weights saved to: {path}')

    def load_lora_weights(self, path):
        """Load LoRA weights from a saved checkpoint."""
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.model.base_model, path)
        self.model.to(self.device)
        print(f'LoRA weights loaded from: {path}')


# --- Production Verification ---
if __name__ == "__main__":
    print("--- Initializing LoRA UNet ---")
    lora_unet = LoRAUNet(lora_rank=4, lora_alpha=32)
    
    batch_size = 1
    
    # A. Noisy latents
    latents = torch.randn(batch_size, 4, 64, 64).to(lora_unet.device)
    
    # B. Timestep
    timestep = torch.tensor([500]).to(lora_unet.device)
    
    # C. Text embeddings
    encoder_hidden_states = torch.randn(batch_size, 77, 768).to(lora_unet.device)
    
    print("Running forward pass...")
    noise_pred = lora_unet(latents, timestep, encoder_hidden_states)
    
    print(f"Output Shape: {noise_pred.shape}")
    assert noise_pred.shape == latents.shape, "Output shape must match input latent shape!"
    print("LoRA UNet is ready for training.")
