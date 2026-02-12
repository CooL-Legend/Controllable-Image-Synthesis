import torch
import numpy as np
from diffusers import PNDMScheduler

class DiffusionScheduler:
    """
        Wrapper for the PNDM (Pseudo Numerical Methods for Diffusion Models) Scheduler.
        
        This class manages the discrete time steps and the 'step' function that
        updates the latent image during generation.
    """

    def __init__(self,num_train_timesteps = 1000, beta_start = 0.00085, beta_end = 0.012):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

        self.scheduler = PNDMScheduler(
            num_train_timesteps = num_train_timesteps,
            beta_start = beta_start,
            beta_end = beta_end,
            beta_schedule = "scaled_linear",
            set_alpha_to_one = False,
            skip_prk_steps = True # Optimized step skipping
        )

    def set_timesteps(self, num_inference_steps = 50):
        '''
            Sets the discrete timesteps for inference (e.g 50 steps)
        '''
        self.scheduler.set_timesteps(num_inference_steps)
        self.timesteps = self.scheduler.timesteps.to(self.device)
        print(f"Scheduler ready. Inference steps: {num_inference_steps}")

    def step(self, model_output, timestep, sample):
        """
        Performs one step of the reverse diffusion process: x_t -> x_{t-1}
        
        Args:
            model_output (torch.Tensor): The noise predicted by the UNet.
            timestep (int): The current step index.
            sample (torch.Tensor): The current noisy latent (x_t).
            
        Returns:
            torch.Tensor: The slightly denoised latent (x_{t-1}).
        """

        # The scheduler returns a scheduler_output object and we need the .prev_sample to get the tensor.
        step_output = self.scheduler.step(
            model_output,
            timestep,
            sample
        )

        return step_output.prev_sample

    def add_noise(self,original_sample, noise, timestep):
        '''
            Adds noise to an image (or latent) at a given timestep.
            x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
        '''

        return self.scheduler.add_noise(original_sample, noise, timestep)
 
    def get_initial_noise(self, batch_size, height = 64, width = 64, generator = None):
        """
        Generates a random noise tensor to start the diffusion process.
        Noise Shape: Latent Shape: B * 4 * 64 * 64
        """
        shape = (batch_size, 4 ,height, width)
        # Generate on CPU if generator is provided, then move to device
        # This avoids "Expected a 'mps' device type for generator but found 'cpu'" errors
        if generator is not None:
            return torch.randn(shape, generator=generator, device="cpu").to(self.device)
        return torch.randn(shape, device=self.device)

if __name__ == "__main__":
    # 1. Setup
    scheduler = DiffusionScheduler()
    
    # 2. Configure for 50 inference steps
    scheduler.set_timesteps(num_inference_steps=50)
    
    # 3. Simulate a Denoising Step
    # Assume we are at the very first step (Timestep 981 in PNDM usually)
    current_timestep = scheduler.timesteps[0] 
    
    # Dummy Data (Batch 1, 4 channels, 64x64 latents)
    noisy_latent = torch.randn(1, 4, 64, 64).to(scheduler.device)
    predicted_noise = torch.randn(1, 4, 64, 64).to(scheduler.device)
    
    print(f"Step Test: Denoising from t={current_timestep}...")
    
    # 4. Run Step
    # This mathematically removes a tiny bit of 'predicted_noise' from 'noisy_latent'
    prev_latent = scheduler.step(predicted_noise, current_timestep, noisy_latent)
    
    # 5. Check
    print(f"Input Shape: {noisy_latent.shape}")
    print(f"Output Shape: {prev_latent.shape}")
    
    # The output should be different from input (it changed)
    diff = torch.abs(noisy_latent - prev_latent).sum()
    print(f"Total Change (Delta): {diff.item():.4f}")
    
    assert prev_latent.shape == noisy_latent.shape
    print("✅ Scheduler is functioning correctly.")