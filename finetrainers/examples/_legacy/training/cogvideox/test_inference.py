import torch
from diffusers import CogVideoXImageToVideoPipeline, CogVideoXDPMScheduler
from diffusers.utils import export_to_video, load_image
import transformers
from transformers import AutoTokenizer, T5EncoderModel
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDPMScheduler,
    CogVideoXImageToVideoPipeline,
    CogVideoXTransformer3DModel,
)
from cogvideo_controlnet import CogVideoXControlnet
from PIL import Image
from torchvision.transforms.functional import resize
from torchvision import transforms

'''
prompt = "A person in a kitchen washing a spatula with a sponge."
image = load_image(image="/data3/david_romero/CLEVRER/real_test_images/P01_102_EK_Example_frame_15.900s.jpg")

pipe = CogVideoXImageToVideoPipeline.from_pretrained("THUDM/CogVideoX-5b-I2V",torch_dtype=torch.bfloat16).to("cuda")
pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config)

lora_path="/data3/david_romero/finetrainers/training/output_models/cogvideox-lora_optimizer_adamw_steps__lr-schedule_cosine_learning-rate_1e-3/checkpoint-626"
#pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors", adapter_name="default")
#pipe.set_adapters(["default"], [1.0])

pipe.enable_sequential_cpu_offload()
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()

video = pipe(
    prompt=prompt,
    image=image,
    num_videos_per_prompt=1,
    num_inference_steps=50,
    num_frames=49,
    generator=torch.Generator(device="cuda").manual_seed(42),
).frames[0]

export_to_video(video, "EK_examples.mp4", fps=8)
'''

def scale_transform(x):
    return x / 255.0

def generate_video(
        prompt:str,
        description:str,
        mask_path:str,
        image_path:str,
        base_model_path:str,
        controlnet_model_path:str,
        controlnet_weights: float=0.5,
        lora_path:str = None,
        output_path: str = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 6.0,
        num_videos_per_prompt: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 42,
):
    
    tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            subfolder="tokenizer")
    
    text_encoder = T5EncoderModel.from_pretrained(
        base_model_path,
        subfolder="text_encoder")
    
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        base_model_path,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
    )

    vae = AutoencoderKLCogVideoX.from_pretrained(
        base_model_path,
        subfolder="vae",
    )

    scheduler = CogVideoXDPMScheduler.from_pretrained(
        base_model_path, 
        subfolder="scheduler",
    )


    # First, create the model with the right configuration
    controlnet = CogVideoXControlnet(
        num_layers=6,
        downscale_coef=8,
        in_channels=3,
        num_attention_heads=48,
    )

    # Then load the state dict directly
    state_dict = torch.load(controlnet_model_path)
    if 'state_dict' in state_dict:  # Handle the case where it's wrapped in a dict
        state_dict = state_dict['state_dict']
    controlnet.load_state_dict(state_dict)
    controlnet = controlnet.to(dtype=torch.bfloat16)


    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        pretrained_model_name_or_path=base_model_path,
        controlnet=controlnet,
        scheduler=scheduler,
        torch_dtype=torch.bfloat16
    ).to("cuda")

    image = load_image(image=image_path)

    pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors", adapter_name="default")
    pipe.set_adapters(["default"], [1.0])
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config)

    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()

    video_generate = pipe(
        image=image,
        prompt=prompt,
        description=description,
        mask=mask_path,
        guidance_scale=guidance_scale,
        height=480,
        width=720,
        controlnet_weights=controlnet_weights,
        generator=torch.Generator(device="cuda").manual_seed(42),
    ).frames[0]

    export_to_video(video_generate, output_path, fps=8)


if __name__ == "__main__":
    generate_video(
        description="",
        prompt="",
        mask_path="/data3/david_romero/CLEVRER/velocity_tests/mask_09943_0.2.png",
        image_path="/data3/david_romero/CLEVRER/velocity_tests/velocity_frames/video_09943.jpg",
        base_model_path="THUDM/CogVideoX-5b-I2V",
        controlnet_model_path="/data3/david_romero/finetrainers/examples/_legacy/training/cogvideox/output/controlnet_motion_1_3epochs/controlnet-288.safetensors",
        #controlnet_model_path="/data3/david_romero/finetrainers/examples/_legacy/training/cogvideox/output/Controlnet_test_1/controlnet-576.safetensors",
        lora_path="/data3/david_romero/2_finetrainers/examples/_legacy/training/output/Appearance_Lora/checkpoint-96",
        output_path="test_4_02.mp4"
    )