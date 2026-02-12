# ControlNet Inference Pipeline for Sketch-to-Shoe Generation
# This pipeline takes a sketch image and generates a realistic shoe photo
# using Stable Diffusion + ControlNet (spatial control) + LoRA (style adaptation).

import torch
import numpy as np
from PIL import Image
from torchvision import transforms

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.clip_encoder import CLIPTextEmbedder
from models.vae import VAE
from pipeline.pndms_scheduler import DiffusionScheduler


class ControlNetPipeline:
    """
    Complete sketch-to-image generation pipeline.

    Flow:
        1. Encode text prompt with CLIP
        2. Preprocess sketch image for ControlNet
        3. Generate initial noise
        4. Denoising loop:
            a. ControlNet processes sketch + latents -> residuals
            b. UNet predicts noise (with ControlNet residuals + LoRA adaptations)
            c. Scheduler removes predicted noise
        5. VAE decodes final latents to image
    """

    def __init__(self, controlnet_path=None, lora_path=None, device=None):
        """
        Initialize the ControlNet pipeline.

        Args:
            controlnet_path: Path to trained ControlNet weights (None = pretrained Canny model)
            lora_path: Path to trained LoRA weights (None = no LoRA)
            device: Force specific device (None = auto-detect)
        """
        self.device = device or (
            "cuda" if torch.cuda.is_available() 
            else "mps" if torch.backends.mps.is_available() 
            else "cpu"
        )
        print(f"Initializing ControlNet Pipeline on {self.device}...")

        # 1. Load CLIP text encoder
        self.clip = CLIPTextEmbedder(device=self.device)

        # 2. Load VAE
        self.vae = VAE()

        # 3. Load Scheduler
        self.scheduler = DiffusionScheduler()

        # 4. Load ControlNet
        self._load_controlnet(controlnet_path)

        # 5. Load UNet (with optional LoRA)
        self._load_unet(lora_path)

        # Preprocessing transform for sketch input
        self.sketch_transform = transforms.Compose([
            transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])

        print("Pipeline ready!")

    def _load_controlnet(self, controlnet_path):
        """Load ControlNet - either custom trained or pretrained."""
        from diffusers import ControlNetModel

        if controlnet_path and os.path.exists(controlnet_path):
            print(f'Loading custom ControlNet from: {controlnet_path}')
            self.controlnet = ControlNetModel.from_pretrained(controlnet_path)
        else:
            print('Loading pretrained ControlNet (Canny)...')
            self.controlnet = ControlNetModel.from_pretrained('lllyasviel/sd-controlnet-canny')

        self.controlnet.to(self.device)
        self.controlnet.eval()

    def _load_unet(self, lora_path):
        """Load UNet with optional LoRA weights."""
        from diffusers import UNet2DConditionModel

        self.unet = UNet2DConditionModel.from_pretrained(
            'sd-legacy/stable-diffusion-v1-5', subfolder='unet'
        ).to(self.device)

        if lora_path and os.path.exists(lora_path):
            print(f'Loading LoRA weights from: {lora_path}')
            from peft import PeftModel
            self.unet = PeftModel.from_pretrained(self.unet, lora_path)
            print('LoRA weights loaded successfully.')

        self.unet.eval()

    def preprocess_sketch(self, sketch_image):
        """
        Preprocess a sketch image for ControlNet input.

        Args:
            sketch_image: PIL Image, numpy array, or file path

        Returns:
            torch.Tensor [1, 3, 512, 512] in range [0, 1]
        """
        if isinstance(sketch_image, str):
            sketch_image = Image.open(sketch_image)

        if isinstance(sketch_image, np.ndarray):
            sketch_image = Image.fromarray(sketch_image)

        # Ensure RGB
        sketch_image = sketch_image.convert("RGB")

        # Transform to tensor [0, 1]
        sketch_tensor = self.sketch_transform(sketch_image)
        sketch_tensor = sketch_tensor.unsqueeze(0).to(self.device)

        return sketch_tensor

    @torch.no_grad()
    def generate(self, prompt, sketch_image, num_inference_steps=50, 
                 guidance_scale=7.5, controlnet_conditioning_scale=1.0, 
                 seed=None, negative_prompt=""):
        """
        Generate a shoe image from a sketch.

        Args:
            prompt (str): Text description of the desired shoe
            sketch_image: Sketch/edge image (PIL, numpy, or path)
            num_inference_steps (int): Denoising steps (20-100, default 50)
            guidance_scale (float): How strongly to follow the prompt (5-15, default 7.5)
            controlnet_conditioning_scale (float): Sketch influence strength (0.0-2.0, default 1.0)
            seed (int): Random seed for reproducibility (None = random)
            negative_prompt (str): What to avoid in generation

        Returns:
            PIL.Image: Generated shoe image (512x512)
        """
        print(f"\nGenerating: '{prompt}'")
        print(f"  Steps: {num_inference_steps} | Guidance: {guidance_scale} | ControlNet scale: {controlnet_conditioning_scale}")

        # 1. Preprocess sketch
        controlnet_cond = self.preprocess_sketch(sketch_image)

        # 2. Encode text prompt
        text_embeddings = self.clip([prompt])
        uncond_embeddings = self.clip([negative_prompt if negative_prompt else ""])
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

        # 3. Set up scheduler and initial noise
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps)
        
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        latents = self.scheduler.get_initial_noise(
            batch_size=1, height=64, width=64, generator=generator
        )

        # 4. Denoising loop
        for i, t in enumerate(self.scheduler.timesteps):
            # Expand for classifier-free guidance (2x batch: uncond + cond)
            latent_model_input = torch.cat([latents] * 2)
            controlnet_cond_input = torch.cat([controlnet_cond] * 2)

            # a. ControlNet forward pass
            down_block_res_samples, mid_block_res_sample = self.controlnet(
                sample=latent_model_input,
                timestep=t,
                encoder_hidden_states=text_embeddings,
                controlnet_cond=controlnet_cond_input,
                conditioning_scale=controlnet_conditioning_scale,
                return_dict=False
            )

            # b. UNet forward pass (with ControlNet residuals)
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings,
                down_block_additional_residuals=down_block_res_samples,
                mid_block_additional_residual=mid_block_res_sample,
            ).sample

            # c. Classifier-free guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # d. Scheduler step
            latents = self.scheduler.step(noise_pred, t, latents)

            if (i + 1) % 10 == 0:
                print(f"  Step {i + 1}/{num_inference_steps}")

        # 5. Decode latents to image
        image = self.vae.decode(latents.to(self.vae.device, dtype=torch.float32))

        # 6. Convert to PIL
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()[0]
        image = (image * 255).astype(np.uint8)
        result = Image.fromarray(image)

        print("Generation complete!")
        return result


# --- Production Verification ---
if __name__ == "__main__":
    print("--- Testing ControlNet Pipeline ---")
    
    pipeline = ControlNetPipeline(
        controlnet_path=None,  # Use pretrained Canny model
        lora_path=None,        # No LoRA
    )

    # Create a dummy sketch (white image with some black lines)
    sketch = Image.new("RGB", (512, 512), (255, 255, 255))
    # Draw some simple lines to simulate a shoe sketch
    import cv2
    sketch_np = np.array(sketch)
    cv2.rectangle(sketch_np, (100, 200), (400, 400), (0, 0, 0), 3)
    cv2.ellipse(sketch_np, (250, 400), (150, 50), 0, 0, 180, (0, 0, 0), 3)
    sketch = Image.fromarray(sketch_np)

    result = pipeline.generate(
        prompt="a red sneaker on white background, product photography",
        sketch_image=sketch,
        num_inference_steps=30,
        guidance_scale=7.5,
        controlnet_conditioning_scale=1.0,
        seed=42
    )

    result.save("test_controlnet_output.png")
    print(f"Saved test output to test_controlnet_output.png")
