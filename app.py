import torch
import gradio as gr
import numpy as np
from PIL import Image

from models.clip_encoder import CLIPTextEmbedder
from models.unet_2d import UNet2D
from models.vae import VAE
from pipeline.pndms_scheduler import DiffusionScheduler


class StableDiffusionPipeline:
    """
    Complete text-to-image generation pipeline using Stable Diffusion v1.5
    """
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Initializing Stable Diffusion Pipeline on {self.device}...")
        
        # Initialize components
        self.clip = CLIPTextEmbedder(device=self.device)
        self.unet = UNet2D()
        self.vae = VAE()
        self.scheduler = DiffusionScheduler()
        
        import time
        time.sleep(1) # Small buffer time for resource allocation
        print("✅ Pipeline ready!")
    
    def generate(self, prompt, num_inference_steps=50, guidance_scale=7.5, seed=None):
        print(f"\n[DEBUG] Starting generation for: {prompt}")
        log_file = "error_log.txt"
        with open(log_file, "a") as f:
            f.write(f"\n\n--- NEW GENERATION: {prompt} ---\n")
            
        try:
            # Set up scheduler
            print("[DEBUG] Setting up scheduler...")
            self.scheduler.set_timesteps(num_inference_steps=num_inference_steps)
            
            # Set seed for reproducibility - Use CPU for generator to avoid MPS issues
            generator = None
            if seed is not None:
                generator = torch.Generator(device="cpu").manual_seed(seed)
            
            # 1. Encode text prompt to embeddings
            print("[DEBUG] Encoding prompt...")
            with open(log_file, "a") as f: f.write("1. Encoding prompt...\n")
            text_embeddings = self.clip([prompt])
            uncond_embeddings = self.clip([""])
            
            # Concatenate for batched processing
            text_embeddings = torch.cat([uncond_embeddings, text_embeddings])
            
            # 2. Generate initial random noise in latent space
            print("[DEBUG] Generating initial noise...")
            with open(log_file, "a") as f: f.write("2. Generating initial noise...\n")
            latents = self.scheduler.get_initial_noise(
                batch_size=1,
                height=64,
                width=64,
                generator=generator
            )
            
            # 3. Denoising loop
            print(f"[DEBUG] Starting denoising loop on {self.device}...")
            with open(log_file, "a") as f: f.write(f"3. Denoising loop on {self.device}...\n")
            for i, t in enumerate(self.scheduler.timesteps):
                # Expand latents for classifier-free guidance
                latent_model_input = torch.cat([latents] * 2)
                
                # Predict noise residual
                with torch.no_grad():
                    noise_pred = self.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=text_embeddings
                    )
                
                # Perform classifier-free guidance
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                
                # Compute previous noisy sample x_t -> x_t-1
                latents = self.scheduler.step(noise_pred, t, latents)
                
                if (i + 1) % 5 == 0 or i == num_inference_steps - 1:
                    print(f"[DEBUG] Step {i + 1}/{num_inference_steps} complete.")
                    with open(log_file, "a") as f: f.write(f"   Step {i + 1} complete.\n")
            
            # 4. Decode latents to image
            print("[DEBUG] Decoding with VAE...")
            with open(log_file, "a") as f: f.write("4. VAE Decode...\n")
            with torch.no_grad():
                image = self.vae.decode(latents.to(self.vae.device, dtype=torch.float32))
            
            # 5. Convert to PIL Image
            print("[DEBUG] Converting to PIL...")
            with open(log_file, "a") as f: f.write("5. PIL Conversion...\n")
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).float().numpy()[0]
            image = (image * 255).astype(np.uint8)
            
            result = Image.fromarray(image)
            print("[DEBUG] ✅ SUCCESS!")
            with open(log_file, "a") as f: f.write("✅ SUCCESS!\n")
            return result
            
        except Exception as e:
            print(f"[DEBUG] ❌ FAILED: {str(e)}")
            with open(log_file, "a") as f:
                import traceback
                f.write(f"❌ FAILED: {str(e)}\n")
                f.write(traceback.format_exc())
            raise e

# Initialize pipeline globally
print("Loading Stable Diffusion models...")
pipeline = StableDiffusionPipeline()

def generate_image(prompt, steps, guidance, seed):
    """
    Gradio interface function
    """
    try:
        if not prompt or not prompt.strip():
            print("[DEBUG] Empty prompt, skipping.")
            return None
        
        # Use None if seed is -1 (random)
        seed_value = None if seed == -1 else int(seed)
        
        return pipeline.generate(
            prompt=prompt,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            seed=seed_value
        )
    
    except Exception as e:
        print(f"CRITICAL ERROR in generate_image: {e}")
        import traceback
        traceback.print_exc()
        return None


# Create Gradio interface
with gr.Blocks(title="Stable Diffusion Text-to-Image") as demo:
    gr.Markdown("# 🎨 Stable Diffusion Text-to-Image Generator")
    gr.Markdown("Generate images from text prompts using Stable Diffusion v1.5")
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="Prompt",
                placeholder="Enter your image description here...",
                lines=3
            )
            
            with gr.Row():
                steps_slider = gr.Slider(
                    minimum=10,
                    maximum=100,
                    value=50,
                    step=1,
                    label="Inference Steps",
                    info="More steps = better quality but slower"
                )
                
                guidance_slider = gr.Slider(
                    minimum=1.0,
                    maximum=20.0,
                    value=7.5,
                    step=0.5,
                    label="Guidance Scale",
                    info="How closely to follow the prompt (7-8 recommended)"
                )
            
            seed_input = gr.Number(
                label="Seed",
                value=-1,
                precision=0,
                info="Set to -1 for random seed"
            )
            
            generate_btn = gr.Button("Generate Image", variant="primary")
        
        with gr.Column():
            output_image = gr.Image(label="Generated Image", type="pil")
    
    # Examples
    gr.Examples(
        examples=[
            ["a red sneaker on white background, product photography", 50, 7.5, 42],
            ["a futuristic athletic shoe with neon lights", 50, 7.5, 123],
            ["elegant leather dress shoe, studio lighting", 50, 7.5, 456],
        ],
        inputs=[prompt_input, steps_slider, guidance_slider, seed_input],
        outputs=output_image,
        fn=generate_image,
        cache_examples=False,
    )
    
    # Connect button to function
    generate_btn.click(
        fn=generate_image,
        inputs=[prompt_input, steps_slider, guidance_slider, seed_input],
        outputs=output_image
    )


if __name__ == "__main__":
    # Close any existing Gradio apps to free up the port
    gr.close_all()
    
    # Launch with automatic port selection if needed
    demo.queue().launch(share=False, server_name="127.0.0.1")
