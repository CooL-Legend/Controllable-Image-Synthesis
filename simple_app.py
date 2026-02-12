import time
import argparse
import torch
import torch.nn as nn
from PIL import Image

from models.clip_encoder import CLIPTextEmbedder
from models.unet_2d import UNet2D
from models.vae import VAE
from pipeline.pndms_scheduler import DiffusionScheduler

class SimplePipeline:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"🚀 Loading models on {self.device}...")
        
        self.clip = CLIPTextEmbedder(device=self.device)
        self.unet = UNet2D()
        self.vae = VAE()
        self.scheduler = DiffusionScheduler()
        
        print("✅ Models loaded!")
    
    def generate(self, prompt, num_steps=50, guidance=7.5):
        """Generate image from text prompt"""
        # Setup
        self.scheduler.set_timesteps(num_steps)
        
        # Encode prompt
        text_emb = self.clip([prompt])
        uncond_emb = self.clip([""])
        text_emb = torch.cat([uncond_emb, text_emb])
        
        # Initial noise
        latents = self.scheduler.get_initial_noise(batch_size=1)
        
        # Denoise
        for i, t in enumerate(self.scheduler.timesteps):
            latent_input = torch.cat([latents] * 2)
            
            with torch.no_grad():
                noise_pred = self.unet(latent_input, t, text_emb)
            
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance * (noise_text - noise_uncond)
            
            latents = self.scheduler.step(noise_pred, t, latents)
            
            if (i + 1) % 10 == 0:
                print(f"Step {i + 1}/{num_steps}")
        
        # Decode to image
        with torch.no_grad():
            image = self.vae.decode(latents)
        
        # Convert to PIL
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).astype(np.uint8)
        
        return Image.fromarray(image)

# Initialize
print("Initializing pipeline...")
pipeline = SimplePipeline()

def test_generation_with_timing(prompt="A white tshirt with blue stripes", num_steps=30, guidance=7.5):
    """Test pipeline generation with detailed timing per 10 steps"""
    print("="*60)
    print("GENERATION TEST WITH TIMING")
    print("="*60)
    print(f"Prompt: {prompt}")
    print(f"Inference steps: {num_steps}")
    print(f"Device: {pipeline.device}")
    print("="*60)
    
    # Monkey-patch the generate method to add timing
    original_generate = pipeline.generate
    
    def timed_generate(prompt, num_steps, guidance):
        # Setup
        pipeline.scheduler.set_timesteps(num_steps)
        
        # Encode prompt
        print("\n[1/3] Encoding text prompt...")
        start = time.time()
        text_emb = pipeline.clip([prompt])
        uncond_emb = pipeline.clip([""])
        text_emb = pipeline.cat([uncond_emb, text_emb])
        print(f"  ✓ Encoding took {time.time() - start:.2f}s")
        
        # Initial noise
        print("[2/3] Generating initial noise...")
        start = time.time()
        latents = pipeline.scheduler.get_initial_noise(batch_size=1)
        print(f"  ✓ Noise generation took {time.time() - start:.2f}s")
        
        # Denoise with timing
        print(f"[3/3] Denoising loop ({num_steps} steps)...")
        segment_start = time.time()
        total_start = time.time()
        
        for i, t in enumerate(pipeline.scheduler.timesteps):
            latent_input = pipeline.cat([latents] * 2)
            
            with pipeline.no_grad():
                noise_pred = pipeline.unet(latent_input, t, text_emb)
            
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance * (noise_text - noise_uncond)
            
            latents = pipeline.scheduler.step(noise_pred, t, latents)
            
            if (i + 1) % 10 == 0:
                segment_time = time.time() - segment_start
                print(f"  ✓ Steps {i-8:2d}-{i+1:2d}: {segment_time:.2f}s ({segment_time/10:.3f}s per step)")
                segment_start = time.time()
        
        total_denoise = time.time() - total_start
        print(f"  ✓ Total denoising: {total_denoise:.2f}s (avg {total_denoise/num_steps:.3f}s per step)")
        
        # Decode
        print("\n[4/4] Decoding latents to image...")
        start = time.time()
        with pipeline.no_grad():
            image = pipeline.vae.decode(latents)
        
        # Convert to PIL
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).astype("uint8")
        
        from PIL import Image
        result = Image.fromarray(image)
        decode_time = time.time() - start
        print(f"  ✓ Decoding took {decode_time:.2f}s")
        
        return result
    
    # Add torch utilities to pipeline for the monkey-patched function
    import torch
    pipeline.cat = torch.cat
    pipeline.no_grad = torch.no_grad
    
    try:
        overall_start = time.time()
        result = timed_generate(prompt, num_steps, 7.5)
        overall_time = time.time() - overall_start
        
        print("\n" + "="*60)
        print(f"🎉 TOTAL TIME: {overall_time:.2f}s")
        print("="*60)
        
        if result:
            result.save("Generated Image.png")
            print(f"\n✅ Image saved to Generated Image.png")
            print(f"📐 Image size: {result.size}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test image generation with timing")
    parser.add_argument("--steps", type=int, default=30, help="Number of inference steps (default: 30)")
    parser.add_argument("--prompt", type=str, default="A white tshirt with blue stripes", help="Text prompt for generation")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale (default: 7.5)")
    
    args = parser.parse_args()
    
    test_generation_with_timing(
        prompt=args.prompt,
        num_steps=args.steps,
        guidance=args.guidance
    )
