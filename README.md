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

<details>
<summary>1. Download the inference checkpoint</summary>

**Only the second-stage checkpoint is needed for KineMask real-world inference.** Download it from [Hugging Face](https://huggingface.co/Daromog/KineMask) by running the following commands from the root of the `KineMask` repository:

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

<details>
<summary>Optional: first-stage checkpoint for training or evaluation</summary>

The first-stage ControlNet is trained with velocity masks for every video frame. Use this checkpoint to initialize second-stage training with mask dropout, or to evaluate the first-stage model with a full sequence of velocity masks. Here, "full sequence" means masks across all frames for the initially moving objects, rather than masks for every object in the scene.

The second-stage checkpoint already contains the fine-tuned ControlNet weights and supports inference using only the initial velocity mask. You do not need to load the first-stage checkpoint alongside it. The pretrained video diffusion backbone is still required. See [Section 3.2 of the paper](https://arxiv.org/html/2510.02284#S3.SS2) for the training procedure.

```bash
hf download Daromog/KineMask \
  --include "First_Stage_Checkpoint/*" \
  --local-dir checkpoints
```

</details>

<details>
<summary>Hugging Face authentication</summary>

If authentication is required to download the model, set your token before running inference:

```bash
export HF_TOKEN="your_hugging_face_token"
```

</details>

</details>

<details>
<summary>2. Run inference</summary>

Use the modified Diffusers version provided with this repository, following the installation instructions.

From the root of the KineMask repository, run the following example:

```bash
python finetrainers/examples/_legacy/training/cogvideox/test_generations_detailed_descriptions_for_real.py \
  --controlnet_model_path checkpoints/Second_Stage_Checkpoint/controlnet-558.safetensors \
  --image_path KineMask/example/tv.png \
  --mask_path KineMask/example/tv_velmask_right_2.3_low.mp4 \
  --prompt "In a dimly lit room, there are two televisions placed side by side in front of a couch. The television on the left begins to move to the right. It approaches the television on the right and eventually collides slightly with it. The contact causes the television on the right to shift a little from its original position. After the collision, both televisions remain next to each other in their new spots, while the couch in the background stays unchanged throughout the sequence." \
  --output_path /Users/david.romero/Desktop/David/PhD/PhD-Project/First_Project/KineMask/example/generated_video.mp4
```

This command runs inference for the low velocity setup for the TV example.

<details>
<summary>Optional: try the mid- and high-velocity TV examples</summary>

Use the corresponding velocity-mask video and replace `--prompt` with one of the following prompts:

- Mid Velocity: "In a dimly lit room, there is a black sofa in the background and two old televisions with blue screens placed on the floor in the foreground. The television on the left starts moving slowly to the right. It continues its motion and eventually collides slightly with the television on the right. After the collision, both televisions remain stationary next to each other in front of the sofa."
- High Velocity: "In a dimly lit room, there are two televisions placed side by side in front of a couch. The television on the left begins to move slowly to the right. It approaches the television on the right and collides slightly with it. The contact shifts the television on the right a little further to the side. After the collision, both televisions remain positioned next to each other in their new spots, while the couch in the background stays unchanged throughout the sequence."
</details>

<p align="center">
  <a href="https://daromog.github.io/KineMask/assets/videos/causality_v2.mp4"><img src="assets/readme/causality_v2.gif" width="100%" alt="KineMask examples showing how initial velocity affects the generated interactions"></a>
</p>

The script uses only the first frame of the velocity-mask video and sets subsequent mask frames to zero. It creates the output directory automatically and saves the generated video to `--output_path`. You can adapt the example to your own scene and expected interaction.

</details>


<details>
<summary>3. Prepare your own scene</summary>

Prepare an initial scene image and a velocity-mask video, then pass them to the inference script.

<details>
<summary>3.1. Create a binary object mask</summary>

Choose your scene image and use a segmentation tool such as SAM 3 to select the object you want to move.

Export a binary mask with the selected object in white and everything else in black. Keep the mask dimensions and alignment identical to the scene image.

Perform segmentation separately using your preferred tool.

</details>

<details>
<summary>3.2. Convert the mask into a static video</summary>

Open `static_video.py` and set:

- `input_image_path` to your binary mask image.
- `output_video_path` to the destination mask video.

Run the script to repeat the mask image across all frames. The provided settings produce a six-second video at 60 FPS.

</details>

<details>
<summary>3.3. Set the velocity and generate the velocity-mask video</summary>

Open `create_vel_masks_for_real.py`. Set the input path to the static mask video and the output path to your velocity-mask video.

Set `vx`, `vy`, and `vz` using the camera convention from our synthetic training scenes:

| Component | Positive values | Negative values |
|---|---|---|
| `vx` | Toward the camera along the ground plane | Away from the camera along the ground plane |
| `vy` | Right | Left |

Set `vz = 0.0`.

For example, to move an object to the right:

```python
vx = 0.0
vy = 1.0
vz = 0.0
```

Use values within approximately `[-1.5, 1.5]` for each component. Keep the normalization constants and channel ordering provided in the script.

These velocities use the simulation coordinate system. Their apparent motion in real-world scenes depends on perspective and the model's prediction.

Or you can move objects as you want in our blender simulation script and then apply the same vx, vy and vz values to the velocity-mask video, you can get this information in the exported json file, when you run the simulation blender script.

</details>

<details>
<summary>3.4. Run inference on your scene</summary>

From the repository root:

```bash
python finetrainers/examples/_legacy/training/cogvideox/test_generations_detailed_descriptions_for_real.py \
  --controlnet_model_path checkpoints/Second_Stage_Checkpoint/controlnet-558.safetensors \
  --image_path /path/to/scene.png \
  --mask_path /path/to/velocity_masks.mp4 \
  --prompt "Describe your scene and expected interaction." \
  --output_path outputs/generated_video.mp4
```

Stage 2 inference uses the first velocity-mask frame to condition the object's initial motion. The script creates the output directory automatically.

</details>

</details>

## Training

KineMask uses two training stages. Stage 1 trains ControlNet with full velocity-mask sequences. Stage 2 initializes from a Stage 1 checkpoint and applies random dropout to future masks.

Follow the installation instructions above before training.


<details>
<summary>1. Download and prepare the dataset</summary>

From the root of the KineMask repository, download the dataset:

```bash
hf download Daromog/Kinemask_Dataset \
  --repo-type dataset \
  --local-dir data/KineMask_Dataset
```

<details>
<summary>Preprocessing</summary>

The videos and velocity masks are distributed across `batch_1` and `batch_2` subfolders. Move their files directly into `videos/` and `vel_masks/`, then remove the empty batch folders:

```bash
for folder in videos vel_masks; do
  for batch in batch_1 batch_2; do
    batch_dir="data/KineMask_Dataset/$folder/$batch"
    if [ -d "$batch_dir" ]; then
      mv -n "$batch_dir"/* "data/KineMask_Dataset/$folder/"
      rmdir "$batch_dir"
    fi
  done
done
```
The resulting structure should be:

```text
data/KineMask_Dataset/
├── descriptions.txt
├── video_paths.txt
├── videos/
│   ├── main_0.mp4
│   ├── main_1.mp4
│   └── ...
└── vel_masks/
    └── ...
```

</details>

</details>

<details>
<summary>2. Configure training</summary>

Open the training launcher:

```text
finetrainers/examples/_legacy/training/train_image_to_video_lora.sh
```

Replace the placeholder paths with paths on your machine:

- `ACCELERATE_CONFIG_FILE` — the included `finetrainers/accelerate_configs/uncompiled_1.yaml`.
- The Python script path after `accelerate launch` — your local `cogvideox_image_to_video_lora.py`.
- `DATA_ROOT` — the prepared `data/KineMask_Dataset` directory.
- `output_dir` — your default training output directory.
- `--validation_images` and `--validation_masks` — your validation images and matching velocity-mask videos.

The launcher defaults to GPU `0` with a single-GPU Accelerate configuration. For multiple GPUs, update both `GPU_IDS` and the Accelerate configuration (uncompiled_1.yaml). Online Weights & Biases logging is enabled by default. Configure your W&B account, or set `WANDB_MODE="offline"` in the launcher.

</details>


<details>
<summary>3. Train Stage 1</summary>

From the root of the KineMask repository:

```bash
bash finetrainers/examples/_legacy/training/train_image_to_video_lora.sh \
  --output_dir outputs/stage1
```

Stage 1 uses full velocity-mask sequences during training and validation. Checkpoints are saved as `outputs/stage1/controlnet-<step>.safetensors`.


</details>

<details>
<summary>4. Train Stage 2</summary>

Initialize Stage 2 from a Stage 1 checkpoint:

```bash
bash finetrainers/examples/_legacy/training/train_image_to_video_lora.sh \
  --pretrained_controlnet_path "outputs/stage1/controlnet-<step>.safetensors" \
  --output_dir outputs/stage2
```

Providing `--pretrained_controlnet_path` enables random dropout of future masks during training. The initial mask is preserved, and validation uses only the initial mask.

Use the resulting Stage 2 checkpoints for real-world inference.

</details>


## Synthetic Data Generation

You can download our existing [dataset from Hugging Face](https://huggingface.co/datasets/Daromog/Kinemask_Dataset). Run the following command from the root of the KineMask repository:

```bash
hf download Daromog/Kinemask_Dataset \
  --repo-type dataset \
  --local-dir data/KineMask_Dataset
```

We provide a Blender script in the "Simulation_Blender" folder for generating synthetic rigid-body interaction scenes. The script randomizes object geometry, placement, appearance, and initial motion, then simulates interactions using Blender’s rigid-body physics.

For each scene, it exports:

- `main_<index>.mp4` — the rendered RGB video.
- `masks_<index>.mp4` — color-coded object segmentation masks.
- `json_<index>.json` — scene metadata and per-frame motion information for the initially moving objects, including velocities and force estimates derived from their trajectories.

Videos are rendered at 720 × 480 resolution and 60 FPS.

Before running the script in Blender, update the texture directory paths and output locations. Adjust the loop at the end of the script to generate the desired number of scenes.

<p align="center">
  <a href="https://daromog.github.io/KineMask/assets/videos/simulations_first.mov"><img src="assets/readme/simulations_first.gif" width="49%" alt="Blender simulation examples, first video"></a>
  <a href="https://daromog.github.io/KineMask/assets/videos/simulation_second.mov"><img src="assets/readme/simulation_second.gif" width="49%" alt="Blender simulation examples, second video"></a>
</p>

## Acknowledgments

We thank the authors of the works we build upon:

- [CogVideoX](https://github.com/zai-org/CogVideo)
- [Finetrainers](https://github.com/huggingface/finetrainers)

## BibTeX

If you find this work useful in your research, please cite:

```bibtex
@misc{romero2026learninggeneraterigidbody,
  title={Learning to Generate Rigid Body Interactions with Video Diffusion Models},
  author={David Romero and Ariana Bermudez and Viacheslav Iablochnikov and Hao Li and Fabio Pizzati and Ivan Laptev},
  year={2026},
  eprint={2510.02284},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2510.02284},
}
```
