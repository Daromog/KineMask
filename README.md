<div align="center">

# Learning to Generate Rigid Body Interactions<br>with Video Diffusion Models

<h3><a href="https://eccv.ecva.net/">ECCV 2026</a></h3>

[![Paper](https://img.shields.io/badge/arXiv-2402.10698-b31b1b.svg)](https://arxiv.org/pdf/2510.02284)
[![HuggingFace](https://img.shields.io/badge/🤗-Hugging%20Face-yellow)](https://huggingface.co/datasets/Daromog/Kinemask_Dataset)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://daromog.github.io/KineMask/)

</div>

<p align="center">
  <a href="https://daromog.github.io/KineMask/"><img src="assets/readme/grid_1.gif" width="32%" alt="Velocity masks and generated interactions: milk bottles and a glass on a stool"></a>
  <a href="https://daromog.github.io/KineMask/"><img src="assets/readme/grid_2.gif" width="32%" alt="Velocity masks and generated interactions: a toaster and can, and a plant and bin"></a>
  <a href="https://daromog.github.io/KineMask/"><img src="assets/readme/grid_3.gif" width="32%" alt="Velocity masks and generated interactions: a pushed box and two burners"></a>
</p>


## QuickStart
1. First, clone this repository and install the dependencies:
```
git clone https://github.com/Daromog/KineMask.git
cd KineMask
conda env create -f cogvideo.yml
conda activate cogvideo
```
2. Install diffusers from source:
```
cd diffusers
pip install -e .
cd ..
```

## Running Inference

### 1. Download the inference checkpoint

**Only the second-stage checkpoint is needed for KineMask inference.** Download it from [Hugging Face](https://huggingface.co/Daromog/KineMask) by running the following commands from the root of the `KineMask` repository:

```bash
python -m pip install --upgrade huggingface_hub

hf download Daromog/KineMask \
  --include "Second_Stage_Checkpoint/*" \
  --local-dir checkpoints
```

This downloads the second-stage checkpoint (approximately 2.15 GB) into:

```text
checkpoints/
└── Second_Stage_Checkpoint/
    └── controlnet-558.safetensors
```

You can rerun the download command; files that are already up to date will not be downloaded again. See the [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/guides/cli#download-to-a-local-folder) for details.

<details>
<summary>Optional: first-stage checkpoint for training or evaluation</summary>

The first-stage checkpoint is needed only to initialize second-stage training or to evaluate the first-stage ControlNet with all masks as conditioning. It is not required for KineMask inference with the second-stage checkpoint.

```bash
hf download Daromog/KineMask \
  --include "First_Stage_Checkpoint/*" \
  --local-dir checkpoints
```

</details>


Sorry due to coming ICLR duties for a new project, I'm late on the code release for this project, I will release it as soon as I can.
