# Wrapper Implementation for Huggingface

import torch
import torch.nn as nn
from diffusers import AutoencoderKL

class VAE(nn.Module):
    """
      Wrapper for the Stable Diffusion VAE (Variational Autoencoder).
      
      Role: Compresses high-res images (Pixel Space) into low-res tensors (Latent Space)
      and expands them back.
      
      Compression Ratio: 8x
      Input: [Batch, 3, 512, 512] -> Latent: [Batch, 4, 64, 64]
    """

    def __init__(self,model_id = 'sd-legacy/stable-diffusion-v1-5'):
      super().__init__()
      self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
      self.model = AutoencoderKL.from_pretrained(model_id, subfolder = 'vae').to(self.device)

      self.model.eval()
      for params in self.model.parameters():
        params.requires_grad = False

      # Scaling Factor
      self.scaling_factor = 0.18215
      '''
        This number comes from the original CompVis research. When they trained the VAE, the resulting latent vectors had a very high standard deviation. 
        To make diffusion training stable (so the noise scheduler works correctly), they calculated the std deviation of the training set latents and found it was ~1/0.18215.
      '''

    def encode(self, image):
     """
        Args:
            image: [Batch, 3, H, W] - Normalized between -1 and 1
        Returns:
            latents: [Batch, 4, H/8, W/8] - Scaled by the magic number
     """

     with torch.no_grad():
      # 1. Encode to distribution
      dist = self.model.encode(image).latent_dist

      # Sample from this distribution and take a sample, for inference
      latents = dist.sample()

      # Scale the latents
      latents = latents * self.scaling_factor

      return latents

    def decode(self,latents):  
      """
      Args:
          latents: [Batch, 4, H/8, W/8]
      Returns:
          image: [Batch, 3, H, W] - Normalized between -1 and 1
      """      
      with torch.no_grad():
        latents = latents / self.scaling_factor

        # Decode the latents
        image = self.model.decode(latents).sample

        return image
        
# --- Production Verification ---
if __name__ == "__main__":
    # 1. Setup
    vae = VAE()
    
    # 2. Create Dummy Input (Standard SD resolution)
    # Shape: [Batch=1, Channels=3, Height=512, Width=512]
    # Values: Random pixel data between -1 and 1
    dummy_image = torch.randn(1, 3, 512, 512).to(vae.device).clamp(-1, 1)
    
    print("--- Testing VAE Compression ---")
    
    # 3. Test Encode
    latents = vae.encode(dummy_image)
    print(f"Original Shape: {dummy_image.shape}")
    print(f"Latent Shape:   {latents.shape}")
    
    # Validation: Dimensions should be divided by 8
    assert latents.shape[2] == 64 and latents.shape[3] == 64
    print("✅ Compression successful (512x512 -> 64x64)")
    
    # 4. Test Decode
    reconstruction = vae.decode(latents)
    print(f"Reconstructed Shape: {reconstruction.shape}")
    
    assert reconstruction.shape == dummy_image.shape
    print("✅ Decompression successful")