# Training Guide: ControlNet + LoRA for Sketch-to-Shoe Generation

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Dataset Preparation](#dataset-preparation)
4. [Why Subset Training?](#why-subset-training)
5. [Training Steps](#training-steps)
6. [Recommended Configurations](#recommended-configurations)
7. [Monitoring Training](#monitoring-training)
8. [Inference](#inference)
9. [Troubleshooting](#troubleshooting)

---

## Overview

This project trains a **Stable Diffusion v1.5** model to generate realistic shoe images from sketch/edge map inputs using two complementary techniques:

- **ControlNet**: Adds spatial conditioning from sketches — it tells the model *where* things should be
- **LoRA (Low-Rank Adaptation)**: Fine-tunes the UNet's attention layers for the shoe domain — it teaches the model *what* shoes look like

Together, they allow precise control over the generated shoe's shape (from the sketch) while producing photorealistic results (from LoRA adaptation).

---

## Architecture

```
Input Sketch (512x512)          Text Prompt: "a red sneaker..."
       │                                │
       ▼                                ▼
  ┌─────────────┐                ┌──────────────┐
  │  ControlNet  │                │ CLIP Encoder │
  │  (trainable) │                │  (frozen)    │
  └──────┬──────┘                └──────┬───────┘
         │ residuals                    │ text embeddings
         ▼                              ▼
  ┌────────────────────────────────────────────┐
  │          UNet + LoRA Adapters              │
  │  (base frozen, LoRA layers trainable)      │
  │                                            │
  │  Denoising: x_t → x_{t-1} → ... → x_0     │
  └────────────────────┬───────────────────────┘
                       │ denoised latents
                       ▼
                ┌─────────────┐
                │  VAE Decoder │
                │  (frozen)    │
                └──────┬──────┘
                       │
                       ▼
              Generated Shoe Image (512x512)
```

### What Gets Trained vs Frozen

| Component | Status | Parameters | Purpose |
|-----------|--------|-----------|---------|
| CLIP Encoder | **Frozen** | 123M | Text understanding — already excellent |
| VAE | **Frozen** | 83M | Image encoding/decoding — already excellent |
| UNet (base) | **Frozen** | 860M | Core denoising — preserved knowledge |
| ControlNet | **Trainable** | ~361M | Learns sketch → spatial features |
| LoRA Adapters | **Trainable** | ~1.6M | Learns shoe-specific style |

Total trainable: ~362M out of ~1.4B (26%), but LoRA alone is only ~1.6M (0.1%).

---

## Dataset Preparation

### Current Dataset
- **~12,850 shoe images** in `data/training/raw_shoes/`
- **~12,850 sketch images** in `data/training/sketches/` (Canny edge maps)

### Generating Sketches from New Images

If you add new shoe images, generate their corresponding sketches:

```bash
python utils/prepare_dataset.py
```

This extracts Canny edges from each shoe image. You can adjust the thresholds in the script:
- Lower threshold (100): Controls weak edge sensitivity
- Upper threshold (200): Controls strong edge sensitivity

### Data Quality Checklist
- [ ] Images are at least 256x256 pixels (512x512 preferred)
- [ ] Filenames match between `raw_shoes/` and `sketches/` directories
- [ ] No corrupted/empty images
- [ ] Sketches have visible edges (not blank, not solid)

---

## Why Subset Training?

**Training on ALL 12,850 images is NOT recommended** for most scenarios. Here's why:

### Problems with Full Dataset Training
1. **Noise accumulation**: Low-quality, blurry, or poorly-lit images hurt the model
2. **Duplicate/similar images**: Near-duplicates cause memorization, not generalization
3. **Slow iteration**: 12,850 images × 5 epochs = 64,250 steps. At 2 sec/step = ~36 hours
4. **Diminishing returns**: Going from 2,000 to 12,000 images improves quality by <5% in most cases

### Benefits of Subset Training
1. **Quality filter**: Removes blurry, tiny, and edge-case images
2. **Diversity**: Smart selection ensures variety (colors, styles, angles)
3. **Speed**: 2,000 images × 15 epochs = 30,000 steps. At 2 sec/step = ~17 hours
4. **Experimentation**: Faster cycles to tune hyperparameters

### Subset Selection Strategies

| Strategy | Speed | Quality | Best For |
|----------|-------|---------|----------|
| `random` | Instant | Good | Quick experiments |
| `quality` | ~5 min | Best | Production training |
| `diverse` | ~5 min | Great | When dataset has many similar images |

**Recommendation**: Use `quality` with 2,000 images for best results-to-time ratio.

---

## Training Steps

### Step 0: Install Dependencies

```bash
# Create the conda environment from scratch
conda env create -f environment.yml

# Or update an existing environment
conda env update -f environment.yml --prune

# Activate it
conda activate diff-dev
```

### Step 1: Quick Test (Verify Everything Works)

```bash
python train.py --mode quick_test
```

This trains on 200 images for 5 epochs (~30 min on GPU). Check that:
- No errors or crashes
- Loss decreases over time
- Validation images appear in `output/quick_test/samples/`

### Step 2: Recommended Training

```bash
python train.py --mode recommended
```

**Settings**: 2,000 images, 15 epochs, quality subset selection.

Expected timeline (single GPU):
- **RTX 3090/4090 (24GB)**: ~4-6 hours
- **RTX 3080 (10GB)**: ~6-8 hours (may need batch_size=1)
- **Apple M1/M2 Pro**: ~12-18 hours
- **CPU only**: ~5-7 days (not recommended)

### Step 3: Full Training (Optional)

```bash
python train.py --mode full
```

**Settings**: All 12,850 images, 5 epochs. Only use if recommended training results aren't sufficient.

### Custom Training

```bash
# Train only ControlNet (faster, if shoe style is already good)
python train.py --num_samples 1000 --training_mode controlnet_only --num_epochs 20

# Train only LoRA (if spatial control is already good)
python train.py --num_samples 1000 --training_mode lora_only --num_epochs 10

# Custom subset with diverse selection
python train.py --num_samples 3000 --subset_strategy diverse --lr 3e-5

# Different seed for reproducibility experiments
python train.py --seed 123
```

---

## Recommended Configurations

### By Dataset Size

| Samples | Epochs | Learning Rate | Grad Accum | Est. Time (GPU) |
|---------|--------|---------------|------------|------------------|
| 200 | 30 | 1e-4 | 4 | ~30 min |
| 500 | 20 | 1e-4 | 4 | ~1.5 hours |
| 1,000 | 15 | 5e-5 | 4 | ~3 hours |
| 2,000 | 15 | 5e-5 | 4 | ~5 hours |
| 5,000 | 8 | 5e-5 | 2 | ~10 hours |
| 12,850 | 5 | 1e-5 | 2 | ~24 hours |

### By Hardware

**High VRAM (24GB+)** — RTX 3090, 4090, A100:
```python
batch_size = 2
gradient_accumulation_steps = 2
mixed_precision = "fp16"
num_workers = 4
```

**Medium VRAM (10-16GB)** — RTX 3080, 4080:
```python
batch_size = 1
gradient_accumulation_steps = 4
mixed_precision = "fp16"
num_workers = 2
```

**Apple Silicon (M1/M2/M3)**:
```python
batch_size = 1
gradient_accumulation_steps = 4
mixed_precision = "no"  # MPS doesn't fully support fp16 training
num_workers = 0         # MPS works best with num_workers=0
```

### LoRA Rank Selection

| Rank | Params | Training Speed | Quality | Best For |
|------|--------|---------------|---------|----------|
| 2 | ~800K | Fastest | Good | Quick style transfer |
| 4 | ~1.6M | Fast | Great | **Recommended default** |
| 8 | ~3.2M | Medium | Excellent | Complex style changes |
| 16 | ~6.4M | Slower | Excellent | Maximum expressiveness |

**Rule of thumb**: Start with rank 4. Only increase if generated shoes lack detail or style accuracy.

---

## Monitoring Training

### Loss Curve

A healthy training run should show:
1. **Rapid drop** in first 100-500 steps
2. **Gradual decrease** through training
3. **Plateau** near the end (convergence)

**Warning signs**:
- Loss increases → learning rate too high
- Loss stuck at initial value → learning rate too low or data issue
- Loss oscillates wildly → batch size too small, increase gradient accumulation
- Loss drops to near-zero → overfitting, reduce epochs or increase data

### Validation Images

Check `output/{experiment_name}/samples/` periodically:

- **Early training** (steps 0-500): Mostly noise, some vague shoe shape
- **Mid training** (steps 500-2000): Recognizable shoes, following sketch shape
- **Late training** (steps 2000+): Clean, detailed shoes matching sketch exactly

### What Good Results Look Like

1. **Shape fidelity**: The generated shoe outline matches the input sketch
2. **Texture quality**: Realistic material textures (leather, fabric, rubber)
3. **Lighting**: Consistent, natural-looking illumination
4. **No artifacts**: No floating blobs, distorted proportions, or color bleeds

---

## Inference

### Using the Gradio App

```bash
python controlnet_app.py
```

Before launching, update the model paths in `controlnet_app.py`:

```python
CONTROLNET_PATH = "output/recommended_run/checkpoints/checkpoint-best/controlnet"
LORA_PATH = "output/recommended_run/checkpoints/checkpoint-best/lora"
```

### Programmatic Usage

```python
from pipeline.controlnet_pipeline import ControlNetPipeline
from PIL import Image

pipeline = ControlNetPipeline(
    controlnet_path="output/recommended_run/checkpoints/checkpoint-best/controlnet",
    lora_path="output/recommended_run/checkpoints/checkpoint-best/lora",
)

sketch = Image.open("my_sketch.png")
result = pipeline.generate(
    prompt="a red sneaker on white background, product photography",
    sketch_image=sketch,
    num_inference_steps=50,
    guidance_scale=7.5,
    controlnet_conditioning_scale=1.0,
    seed=42,
)
result.save("generated_shoe.png")
```

### Inference Parameters

| Parameter | Range | Default | Effect |
|-----------|-------|---------|--------|
| `num_inference_steps` | 20-100 | 50 | More steps = sharper details |
| `guidance_scale` | 1.0-20.0 | 7.5 | Higher = more prompt-faithful |
| `controlnet_conditioning_scale` | 0.0-2.0 | 1.0 | Higher = more sketch-faithful |
| `seed` | any int | random | Fixed seed = reproducible results |

**Tips**:
- Start with defaults, adjust `controlnet_conditioning_scale` first
- If shoe ignores the sketch: increase `controlnet_conditioning_scale` to 1.2-1.5
- If shoe looks "stamped" or artificial: decrease to 0.7-0.8
- If shoe doesn't match prompt text: increase `guidance_scale` to 10-12

---

## Troubleshooting

### Out of Memory (OOM)

```
RuntimeError: CUDA out of memory
```

**Fix**: Reduce `batch_size` to 1 and increase `gradient_accumulation_steps` to 4 or 8.

### MPS Backend Errors (Apple Silicon)

```
RuntimeError: MPS backend out of memory
```

**Fix**: Set `num_workers=0` and `mixed_precision="no"` in config. If persists, reduce image size to 256.

### Loss is NaN

**Cause**: Learning rate too high or corrupted data.
**Fix**: 
1. Reduce learning rate by 10x
2. Run data quality check: `python utils/data_selection.py` 
3. Ensure `mixed_precision="fp16"` (not `"no"` on CUDA)

### Generated Images are Blank/Noise

**Cause**: Model hasn't trained enough or checkpoint is corrupted.
**Fix**:
1. Check that training loss actually decreased
2. Ensure you're loading the correct checkpoint path
3. Try the `checkpoint-best` instead of `checkpoint-final`

### Sketch Has No Effect on Output

**Cause**: ControlNet conditioning too weak or not trained properly.
**Fix**:
1. Increase `controlnet_conditioning_scale` to 1.5
2. Ensure sketches have clear, visible edges (not too faint)
3. If using custom-trained ControlNet, train for more epochs

### Training is Very Slow

**Optimization checklist**:
- [ ] Mixed precision enabled (`fp16` on CUDA)
- [ ] `num_workers` > 0 for data loading (except MPS)
- [ ] Images are pre-resized to 512x512
- [ ] Using SSD storage for data (not HDD)
- [ ] No other GPU-intensive processes running

---

## Project Structure

```
Controllable Image Synthesis/
├── app.py                          # Original text-to-image Gradio app
├── controlnet_app.py               # Sketch-to-shoe Gradio app (new)
├── simple_app.py                   # CLI text-to-image test
├── train.py                        # Main training script (new)
├── environment.yml                 # Conda environment (new)
├── TRAINING_GUIDE.md               # This guide (new)
│
├── config/
│   ├── __init__.py
│   └── train_config.py             # Training hyperparameters (new)
│
├── models/
│   ├── __init__.py
│   ├── clip_encoder.py             # CLIP text encoder (frozen)
│   ├── controlnet.py               # ControlNet wrapper (new, trainable)
│   ├── lora.py                     # LoRA UNet wrapper (new, trainable)
│   ├── unet_2d.py                  # UNet wrapper (frozen)
│   └── vae.py                      # VAE wrapper (frozen)
│
├── pipeline/
│   ├── controlnet_pipeline.py      # ControlNet inference pipeline (new)
│   └── pndms_scheduler.py          # PNDM noise scheduler
│
├── utils/
│   ├── __init__.py
│   ├── attention.py                # Self-attention module (fixed)
│   ├── data_selection.py           # Smart subset selection (new)
│   ├── dataset.py                  # Shoe-sketch dataset (fixed & completed)
│   └── prepare_dataset.py          # Canny edge extraction
│
├── data/
│   └── training/
│       ├── raw_shoes/              # ~12,850 shoe images
│       └── sketches/               # ~12,850 edge maps
│
└── output/                         # Training outputs (created during training)
    └── {experiment_name}/
        ├── checkpoints/            # Model checkpoints
        ├── logs/                   # Loss history
        └── samples/                # Validation images
```
