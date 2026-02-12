import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel

class UNet2D(nn.Module):
    '''
        Wrapper for Stable Diffusion UNET

        The model predicts the noise residula added to the latent image
        Conditional Data
        1. Timestep t
        2. Text Embeddings (via cross attention) 
    '''

    def __init__(self, model_id = 'sd-legacy/stable-diffusion-v1-5'):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = UNet2DConditionModel.from_pretrained(model_id, subfolder = 'unet').to(self.device)

        # For out sketch image generation we freeze the actual UNET and train the controlnet 
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False        

    def forward(self, sample, t, encoder_hidden_states):
        # ...
        # Expand timestep to match batch size if necessary
        if t.ndim == 0:
            t = t.expand(sample.shape[0])
        elif t.ndim == 1 and t.shape[0] == 1:
            t = t.expand(sample.shape[0])
            
        with torch.no_grad():
            output = self.model(
                sample,
                t,
                encoder_hidden_states = encoder_hidden_states
            ).sample

        return output

# --- Production Verification ---
if __name__ == "__main__":
    # 1. Setup
    print("--- Initializing UNet ---")
    unet = UNet2D()
    
    # 2. Create Dummy Inputs (Simulating a real inference step)
    batch_size = 1
    
    # A. Latents: Standard SD latents are 64x64 with 4 channels
    latents = torch.randn(batch_size, 4, 64, 64).to(unet.device)
    
    # B. Timestep: A random step in the diffusion process (e.g., 500 out of 1000)
    timestep = torch.tensor([500]).to(unet.device)
    
    # C. Text Embeddings: Output from your CLIP Encoder
    # Shape: [Batch, 77, 768]
    encoder_hidden_states = torch.randn(batch_size, 77, 768).to(unet.device)
    
    # 3. Run Forward Pass
    print("Running forward pass...")
    noise_pred = unet(latents, timestep, encoder_hidden_states)
    
    # 4. Validate
    print(f"Output Shape: {noise_pred.shape}")
    
    # Check shape consistency
    assert noise_pred.shape == latents.shape, "Output shape must match Input Latent shape!"
    print("✅ UNet is ready for the pipeline.")