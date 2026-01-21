# DLIM - Project : Diffusion Model

## Group members
- Maëlys Sam-You
- Théo Hénon

## Quick start

To create virtual environment and install dependencies:

```bash
uv venv .venv
source .venv/bin/activate
uv sync
```

To train the diffusion model:

```bash
python src/main.py \
--train \
--batch-size 64 \
--num-workers 16 \
--num-epochs 100 \
--checkpoints 10 \
--checkpoints-path ./models
```
This will train the model and save checkpoints every 10 epochs in the `./models` directory. The filenames pattern will be `unet_ddpm-cifar10-T{diffusion_steps}-e{epoch}.pth`.

To generate samples from a trained model (supposing you have a model checkpoint at `./models/unet_ddpm-cifar10-T1000-e100.pth`):

```bash
python src/main.py \
--sample \
--n-samples 16 \
--sample-size 32 32 \
--sample-output ./samples.png \
--seed 42 \
--model-path ./models/unet_ddpm-cifar10-T1000-e100.pth
```
