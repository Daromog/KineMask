import cv2
import numpy as np
import json
import os
from tqdm import tqdm
import random

random.seed(42)
np.random.seed(42)

def apply_color_mask(input_video, output_video, background_color=(127.5, 127.5, 127.5)):
    """
    Apply custom colors to white and black pixels in a mask video
    
    Args:
        input_video: path to input video
        output_video: path to output video
        white_color: BGR color for white pixels (default: green)
        black_color: BGR color for black pixels (default: blue)
    """
    # --- Load velocity info ---
    print("")
    print("input_video",input_video)
    #with open(json_file, 'r') as f:
    #    data = json.load(f)

    min_velocity = -1.5146130323410034
    max_velocity = 1.5151205286383629

    velocity_range = max_velocity - min_velocity

    cap = cv2.VideoCapture(input_video)
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    c=0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        vx=-1.0135946494968648e-13
        vy=1.2354643642902374
        vz=0.004583448171615601

        c+=1
        vx_norm = float((vx - min_velocity) / velocity_range) * 255
        vy_norm = float((vy - min_velocity) / velocity_range) * 255
        vz_norm = float((vz - min_velocity) / velocity_range) * 255

        # Convert to grayscale for easier processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Create output frame
        colored_frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        white_mask = gray > 200
        colored_frame[white_mask] = (vx_norm,vy_norm,vz_norm)
        
        black_mask = gray < 50 
        colored_frame[black_mask] = (127.54564197603646,127.54564197603646,127.54564197603646)

        white_mask = gray > 20
        colored_frame[white_mask] = (vx_norm,vy_norm,vz_norm)
        
        # Write frame
        out.write(colored_frame)
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()

apply_color_mask(
    os.path.join("...../output_example_mask.mp4"),
    os.path.join("...../output_velocity_mask.mp4"),
    background_color=(127.5, 127.5, 127.5)
)