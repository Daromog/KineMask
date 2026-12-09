
import torch
from cogvideo_controlnet import CogVideoXControlnet

# Load the model from Hugging Face hub
model = CogVideoXControlnet.from_pretrained("TheDenk/cogvideox-5b-controlnet-canny-v1",low_cpu_mem_usage=False, ignore_mismatched_sizes=True)

# Zero out only the new (unloaded) portion of the mismatched weights
with torch.no_grad():
    weight = model.patch_embed.proj.weight  # Shape: [1920, 80, 2, 2]
    pretrained_in_channels = 64  # Based on checkpoint
    if weight.shape[1] > pretrained_in_channels:
        print(f"Zeroing extra {weight.shape[1] - pretrained_in_channels} channels in patch_embed.proj.weight")
        weight[:, pretrained_in_channels:, :, :] = 0.0
        
# Save its state_dict
checkpoint = {
    'state_dict': model.state_dict()
}
torch.save(checkpoint, "cogvideox_5b_controlnet_canny_v1_full.pt")