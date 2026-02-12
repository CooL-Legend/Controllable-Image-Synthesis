# Controllable Image Synthesis

> Generate realistic shoe images from sketches using Stable Diffusion v1.5 + ControlNet + LoRA
---

## About

This project takes a hand-drawn sketch (or Canny edge map) of a shoe and generates a photorealistic image matching that shape. It combines two techniques on top of Stable Diffusion:

- **ControlNet** — spatial conditioning that makes the output follow the sketch outline
- **LoRA** — lightweight fine-tuning (~1.6M params instead of 860M) that adapts the model to the shoe domain

Trained on **~12,850 paired shoe/sketch images** with smart subset selection for optimal results.

---

## Quick Start

### Setup
```bash
conda env create -f environment.yml
conda activate diff-dev
```

### Train
```bash
python train.py --mode quick_test       # ~30 min, 200 images
python train.py --mode recommended      # ~5 hrs, 2000 images (best quality/time)
python train.py --mode full             # ~24 hrs, all 12,850 images
```

### Run
```bash
python controlnet_app.py                # Sketch-to-shoe web UI
python app.py                           # Text-to-image web UI
```

---

## Project Structure

```
├── train.py                    # Main training script
├── controlnet_app.py           # Sketch-to-shoe Gradio app
├── app.py                      # Text-to-image Gradio app
├── environment.yml             # Conda environment
├── TRAINING_GUIDE.md           # Full training documentation
│
├── config/
│   └── train_config.py         # Hyperparameters & presets
│
├── models/
│   ├── controlnet.py           # ControlNet (trainable)
│   ├── lora.py                 # LoRA adapters (trainable)
│   ├── clip_encoder.py         # Text encoder (frozen)
│   ├── unet_2d.py              # UNet denoiser (frozen)
│   └── vae.py                  # Image encoder/decoder (frozen)
│
├── pipeline/
│   ├── controlnet_pipeline.py  # End-to-end inference
│   └── pndms_scheduler.py      # Noise scheduler
│
└── utils/
    ├── dataset.py              # Paired shoe/sketch dataloader
    ├── data_selection.py       # Subset selection (random/quality/diverse)
    ├── prepare_dataset.py      # Canny edge extraction
    └── attention.py            # Self-attention module
```

---

## How It Works

```
Sketch (512x512)              "a red sneaker, studio lighting"
      |                                    |
      v                                    v
 ControlNet                          CLIP Encoder
 (spatial features)                  (text embeddings)
      |                                    |
      +------>  UNet + LoRA  <-------------+
                    |
                    v
               VAE Decoder
                    |
                    v
          Generated Shoe (512x512)
```

| Component | Status | Params |
|-----------|--------|--------|
| ControlNet | Trainable | ~361M |
| LoRA Adapters | Trainable | ~1.6M |
| UNet (base) | Frozen | 860M |
| CLIP | Frozen | 123M |
| VAE | Frozen | 83M |

---

## Training Tips

- **Don't train on all 12,850 images** — a curated subset of 2,000 gives better results in less time
- Use `quality` subset strategy to filter out blurry/low-contrast images automatically
- Start with `--mode quick_test` to verify your setup before committing to a long run
- See **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)** for hardware configs, hyperparameter tables, and troubleshooting

---

## Tech Stack

PyTorch | Diffusers | Transformers | PEFT | Gradio | OpenCV
