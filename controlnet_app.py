# Gradio Web Interface for Sketch-to-Shoe Generation
# Upload a sketch or draw one, and generate a realistic shoe image.

import torch
import gradio as gr
import numpy as np
from PIL import Image

from pipeline.controlnet_pipeline import ControlNetPipeline

# ========================
# Configuration
# ========================
# Set these paths to your trained model checkpoints
# Leave as None to use the pretrained Canny ControlNet without LoRA
CONTROLNET_PATH = None  # e.g., "output/recommended_run/checkpoints/checkpoint-best/controlnet"
LORA_PATH = None        # e.g., "output/recommended_run/checkpoints/checkpoint-best/lora"


# ========================
# Initialize Pipeline
# ========================
print("Loading ControlNet Sketch-to-Shoe pipeline...")
pipeline = ControlNetPipeline(
    controlnet_path=CONTROLNET_PATH,
    lora_path=LORA_PATH,
)


def generate_from_sketch(sketch_image, prompt, negative_prompt, steps, guidance, 
                          controlnet_scale, seed):
    """
    Generate a shoe image from a sketch input.
    
    Args:
        sketch_image: Input sketch (from upload or drawing canvas)
        prompt: Text description of the desired shoe
        negative_prompt: What to avoid
        steps: Number of denoising steps
        guidance: Classifier-free guidance scale
        controlnet_scale: How strongly the sketch controls generation
        seed: Random seed (-1 for random)
    """
    try:
        if sketch_image is None:
            return None

        # Handle different input types from Gradio
        if isinstance(sketch_image, dict):
            # From Sketchpad - get the composite image
            sketch_image = sketch_image.get('composite', sketch_image.get('image'))
        
        if isinstance(sketch_image, np.ndarray):
            sketch_image = Image.fromarray(sketch_image)
        
        if not prompt or not prompt.strip():
            prompt = "a photograph of a shoe, product photography, studio lighting"

        seed_value = None if seed == -1 else int(seed)

        result = pipeline.generate(
            prompt=prompt,
            sketch_image=sketch_image,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            controlnet_conditioning_scale=float(controlnet_scale),
            seed=seed_value,
            negative_prompt=negative_prompt if negative_prompt else "",
        )

        return result

    except Exception as e:
        print(f"Generation failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# ========================
# Gradio Interface
# ========================
with gr.Blocks(title="Sketch-to-Shoe Generator", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Sketch-to-Shoe Generator
        ### Controllable Image Synthesis with ControlNet + LoRA
        Upload a shoe sketch or draw one, and generate a realistic shoe image.
        """
    )

    with gr.Row():
        # Left column: Input
        with gr.Column(scale=1):
            gr.Markdown("### Input Sketch")
            
            with gr.Tab("Upload Sketch"):
                sketch_upload = gr.Image(
                    label="Upload a sketch image",
                    type="pil",
                    height=400,
                )
            
            with gr.Tab("Draw Sketch"):
                sketch_draw = gr.Sketchpad(
                    label="Draw a shoe sketch",
                    height=400,
                    brush=gr.Brush(default_size=3, colors=["#000000"], color_mode="fixed"),
                    canvas_size=(512, 512),
                )

            prompt_input = gr.Textbox(
                label="Prompt",
                value="a photograph of a shoe, product photography, studio lighting",
                lines=2,
                placeholder="Describe the shoe you want to generate..."
            )

            negative_prompt_input = gr.Textbox(
                label="Negative Prompt",
                value="blurry, low quality, deformed, distorted",
                lines=2,
                placeholder="What to avoid in the generation..."
            )

        # Right column: Output and Controls
        with gr.Column(scale=1):
            gr.Markdown("### Generated Shoe")
            output_image = gr.Image(label="Result", type="pil", height=400)

            with gr.Row():
                steps_slider = gr.Slider(
                    minimum=10, maximum=100, value=50, step=1,
                    label="Inference Steps",
                    info="More steps = better quality but slower"
                )
                guidance_slider = gr.Slider(
                    minimum=1.0, maximum=20.0, value=7.5, step=0.5,
                    label="Guidance Scale",
                    info="How strongly to follow the prompt"
                )

            with gr.Row():
                controlnet_slider = gr.Slider(
                    minimum=0.0, maximum=2.0, value=1.0, step=0.1,
                    label="ControlNet Scale",
                    info="How strongly the sketch controls the output"
                )
                seed_input = gr.Number(
                    label="Seed", value=-1, precision=0,
                    info="-1 for random"
                )

            with gr.Row():
                generate_upload_btn = gr.Button(
                    "Generate from Upload", variant="primary", size="lg"
                )
                generate_draw_btn = gr.Button(
                    "Generate from Drawing", variant="primary", size="lg"
                )

    # Examples
    gr.Markdown("### Example Prompts")
    gr.Markdown(
        """
        - *"a red sneaker on white background, product photography"*
        - *"a futuristic athletic shoe with neon lights, concept art"*
        - *"elegant leather dress shoe, studio lighting, high quality"*
        - *"a hiking boot, rugged outdoor photography"*
        - *"minimalist white canvas shoe, clean design"*
        """
    )

    # Connect buttons
    generate_upload_btn.click(
        fn=generate_from_sketch,
        inputs=[sketch_upload, prompt_input, negative_prompt_input,
                steps_slider, guidance_slider, controlnet_slider, seed_input],
        outputs=output_image,
    )

    generate_draw_btn.click(
        fn=generate_from_sketch,
        inputs=[sketch_draw, prompt_input, negative_prompt_input,
                steps_slider, guidance_slider, controlnet_slider, seed_input],
        outputs=output_image,
    )


if __name__ == "__main__":
    gr.close_all()
    demo.queue().launch(share=False, server_name="127.0.0.1")
