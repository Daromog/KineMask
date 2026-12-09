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
import re
import os

from huggingface_hub import login
login(token="your_token")

def prepare_model(base_model_path:str,
                controlnet_model_path:str):

    transformer = CogVideoXTransformer3DModel.from_pretrained(
        base_model_path,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        revision=None,
        variant=None,
    )

    controlnet = CogVideoXControlnet(
        num_layers=8,
        downscale_coef=8,
        in_channels=3,
        num_attention_heads=48,
    )

    ckpt = torch.load(controlnet_model_path, map_location='cpu', weights_only=False)
    controlnet_state_dict = {}
    for name, params in ckpt['state_dict'].items():
        controlnet_state_dict[name] = params
    m, u = controlnet.load_state_dict(controlnet_state_dict, strict=False)
    print(f'[ Weights from pretrained controlnet was loaded into controlnet ] [M: {len(m)} | U: {len(u)}]')
    
    scheduler = CogVideoXDPMScheduler.from_pretrained(base_model_path, subfolder="scheduler")

    transformer.requires_grad_(False)
    controlnet.requires_grad_(False)

    transformer = transformer.to(dtype=torch.bfloat16)
    controlnet = controlnet.to(dtype=torch.bfloat16)

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        pretrained_model_name_or_path=base_model_path,
        transformer=transformer,
        controlnet=controlnet,
        scheduler=scheduler,
        revision=None,
        variant=None,
        torch_dtype=torch.bfloat16
    ).to("cuda")

    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()

    return pipe
    
def generate_video(
        pipe,
        prompt:str,
        mask_path:str,
        image_path:str,
        controlnet_weights: float=0.5,
        output_path: str = None,
        guidance_scale: float = 7.0,
        seed: int = 42,
        ):
    
    print("prompt: ", prompt)
    print("mask_path: ", mask_path)
    print("image_path: ",image_path)


    image = load_image(image=image_path)

    video_generate = pipe(
        image=image,
        prompt=prompt,
        mask=mask_path,
        first_mask_only=True,
        guidance_scale=guidance_scale,
        height=480,
        width=720,
        max_sequence_length=226,
        use_dynamic_cfg=False,
        controlnet_weights=controlnet_weights,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        output_type="np"
    ).frames[0]

    export_to_video(video_generate, output_path, fps=8)


if __name__ == "__main__":
    
    pipe=prepare_model(base_model_path="THUDM/CogVideoX-5b-I2V",
                  controlnet_model_path="..../controlnet-558.safetensors")

    
    #For evaluating single examples -----------------------------------------------------------------
    # Use prompt 1 for low velocity, prompt 2 for mid velocity and prompt 3 for high velocity: 
    # Prompt 1: "In a dimly lit room, there are two televisions placed side by side in front of a couch. The television on the left begins to move to the right. It approaches the television on the right and eventually collides slightly with it. The contact causes the television on the right to shift a little from its original position. After the collision, both televisions remain next to each other in their new spots, while the couch in the background stays unchanged throughout the sequence."
    # Prompt 2: "In a dimly lit room, there is a black sofa in the background and two old televisions with blue screens placed on the floor in the foreground. The television on the left starts moving slowly to the right. It continues its motion and eventually collides slightly with the television on the right. After the collision, both televisions remain stationary next to each other in front of the sofa."
    # Prompt 3: "In a dimly lit room, there are two televisions placed side by side in front of a couch. The television on the left begins to move slowly to the right. It approaches the television on the right and collides slightly with it. The contact shifts the television on the right a little further to the side. After the collision, both televisions remain positioned next to each other in their new spots, while the couch in the background stays unchanged throughout the sequence."

    generate_video(
            pipe=pipe,
            prompt="In a dimly lit room, there are two televisions placed side by side in front of a couch. The television on the left begins to move to the right. It approaches the television on the right and eventually collides slightly with it. The contact causes the television on the right to shift a little from its original position. After the collision, both televisions remain next to each other in their new spots, while the couch in the background stays unchanged throughout the sequence.",
            mask_path=f"example/tv_velmask_right_2.3_low.mp4",
            image_path=f"example/tv.png",
            output_path=f"example/gen_tv_2.3_w0.5_gs7.0_Detailed_description.mp4"
        )