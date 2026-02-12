# ControlNet wrapper for Stable Diffusion v1.5
# ControlNet adds spatial conditioning (sketches, edges, depth maps) to guide image generation.
# It creates a trainable copy of the SD encoder blocks while keeping the original UNet frozen.

import torch
import torch.nn as nn
from diffusers import ControlNetModel

class ControlNet(nn.Module):
    """
    Wrapper for ControlNet that adds spatial conditioning to the UNet.

    Architecture:
        - Takes a conditioning image (sketch/edge map) as input
        - Produces residual features that are added to the UNet's encoder blocks
        - The UNet itself stays frozen; only ControlNet weights are trained

    Input Conditioning Image: [Batch, 3, 512, 512] (sketch/edge map)
    Output: down_block_residuals + mid_block_residual (injected into UNet)
    """

    def __init__(self, model_id='lllyasviel/sd-controlnet-canny', pretrained=True):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

        if pretrained:
            print(f'Loading Pretrained ControlNet: {model_id}')
            self.model = ControlNetModel.from_pretrained(model_id, torch_dtype=torch.float32)
        else:
            # Initialize from the SD v1.5 UNet encoder (for training from scratch)
            print('Initializing ControlNet from SD v1.5 UNet encoder...')
            self.model = ControlNetModel.from_unet(
                self._load_unet_for_init()
            )
        
        self.model.to(self.device)

        # ControlNet is trainable by default (unfrozen)
        # Call freeze() if you want to use it for inference only
        print(f'ControlNet loaded on {self.device} | Trainable: True')

    def _load_unet_for_init(self):
        """Load the SD v1.5 UNet to initialize ControlNet from its encoder."""
        from diffusers import UNet2DConditionModel
        return UNet2DConditionModel.from_pretrained(
            'sd-legacy/stable-diffusion-v1-5', subfolder='unet'
        )

    def freeze(self):
        """Freeze all ControlNet parameters for inference."""
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        print('ControlNet frozen for inference.')

    def unfreeze(self):
        """Unfreeze all ControlNet parameters for training."""
        self.model.train()
        for param in self.model.parameters():
            param.requires_grad = True
        print('ControlNet unfrozen for training.')

    def forward(self, sample, timestep, encoder_hidden_states, controlnet_cond, 
                conditioning_scale=1.0, return_dict=False):
        """
        Forward pass through ControlNet.

        Args:
            sample (torch.Tensor): Noisy latents [Batch, 4, 64, 64]
            timestep (torch.Tensor): Current diffusion timestep
            encoder_hidden_states (torch.Tensor): CLIP text embeddings [Batch, 77, 768]
            controlnet_cond (torch.Tensor): Conditioning image (sketch) [Batch, 3, 512, 512]
            conditioning_scale (float): How strongly the sketch controls generation (0.0 = ignore, 1.0 = full control)
            return_dict (bool): Whether to return as dict

        Returns:
            down_block_res_samples: Tuple of residuals for UNet down blocks
            mid_block_res_sample: Residual for UNet mid block
        """

        # Expand timestep to match batch size if necessary
        if timestep.ndim == 0:
            timestep = timestep.expand(sample.shape[0])
        elif timestep.ndim == 1 and timestep.shape[0] == 1:
            timestep = timestep.expand(sample.shape[0])

        output = self.model(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=controlnet_cond,
            conditioning_scale=conditioning_scale,
            return_dict=True
        )

        return output.down_block_res_samples, output.mid_block_res_sample

    def get_trainable_params(self):
        """Return list of trainable parameters for the optimizer."""
        return [p for p in self.model.parameters() if p.requires_grad]

    def num_trainable_params(self):
        """Return the number of trainable parameters."""
        total = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'ControlNet trainable parameters: {total:,}')
        return total


# --- Production Verification ---
if __name__ == "__main__":
    print("--- Initializing ControlNet ---")
    controlnet = ControlNet(pretrained=True)
    controlnet.num_trainable_params()
    
    batch_size = 1
    
    # A. Noisy latents (from scheduler)
    latents = torch.randn(batch_size, 4, 64, 64).to(controlnet.device)
    
    # B. Timestep
    timestep = torch.tensor([500]).to(controlnet.device)
    
    # C. Text embeddings (from CLIP)
    encoder_hidden_states = torch.randn(batch_size, 77, 768).to(controlnet.device)
    
    # D. Conditioning image (sketch) - 512x512 RGB
    sketch = torch.randn(batch_size, 3, 512, 512).to(controlnet.device)
    
    print("Running forward pass...")
    down_samples, mid_sample = controlnet(
        latents, timestep, encoder_hidden_states, sketch
    )
    
    print(f"Down block residuals: {len(down_samples)} tensors")
    for i, d in enumerate(down_samples):
        print(f"  Block {i}: {d.shape}")
    print(f"Mid block residual: {mid_sample.shape}")
    print("ControlNet is ready for the pipeline.")
