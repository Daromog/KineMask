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

#from huggingface_hub import login
#login(token="your_token")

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
    parser = argparse.ArgumentParser(
        description="Generate a KineMask video using a second-stage checkpoint."
    )
    parser.add_argument(
        "--controlnet_model_path",
        type=str,
        required=True,
        help="Path to the second-stage ControlNet checkpoint.",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to the initial scene image.",
    )
    parser.add_argument(
        "--mask_path",
        type=str,
        required=True,
        help="Path to the velocity-mask video. Only the first mask is used.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Description of the scene and expected interaction.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Destination path for the generated MP4 video.",
    )
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="THUDM/CogVideoX-5b-I2V",
        help="Base model identifier or local model directory.",
    )
    parser.add_argument(
        "--controlnet_weights",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=7.0,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    args = parser.parse_args()

    output_directory = os.path.dirname(os.path.abspath(args.output_path))
    os.makedirs(output_directory, exist_ok=True)

    pipe = prepare_model(
        base_model_path=args.base_model_path,
        controlnet_model_path=args.controlnet_model_path,
    )

    generate_video(
        pipe=pipe,
        prompt=args.prompt,
        mask_path=args.mask_path,
        image_path=args.image_path,
        controlnet_weights=args.controlnet_weights,
        output_path=args.output_path,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )