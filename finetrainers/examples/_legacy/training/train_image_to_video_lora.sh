export TORCH_LOGS="+dynamo,recompiles,graph_breaks"
export TORCHDYNAMO_VERBOSE=1
export WANDB_MODE="online"
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0
export TOKENIZERS_PARALLELISM=false


GPU_IDS="0"

# Training Configurations
# Experiment with as many hyperparameters as you want!
LEARNING_RATES=("1e-4")
LR_SCHEDULES=("cosine_with_restarts")
OPTIMIZERS=("adamw")
MAX_TRAIN_EPOCHS=("4")

# Single GPU uncompiled training
ACCELERATE_CONFIG_FILE="/path_to/finetrainers/accelerate_configs/uncompiled_1.yaml"

# Absolute path to where the data is located. Make sure to have read the README for how to prepare data.
DATA_ROOT="/path_to/OPID/Collisions_Dataset_Cube_Cylinder/KineMask_Dataset"
CAPTION_COLUMN="descriptions.txt"
VIDEO_COLUMN="video_paths.txt"
MASKS_ROOT="$DATA_ROOT/vel_masks"

# Launch experiments with different hyperparameters
for learning_rate in "${LEARNING_RATES[@]}"; do
  for lr_schedule in "${LR_SCHEDULES[@]}"; do
    for optimizer in "${OPTIMIZERS[@]}"; do
      for epochs in "${MAX_TRAIN_EPOCHS[@]}"; do
        output_dir="/path_to/finetrainers/examples/_legacy/training/cogvideox/output/cogvideox-lora_optimizer_${optimizer}_steps_${epochs}_lr-schedule_${lr_schedule}_learning-rate_${learning_rate}/"

        cmd="accelerate launch --config_file $ACCELERATE_CONFIG_FILE --gpu_ids $GPU_IDS /path_to/finetrainers/examples/_legacy/training/cogvideox/cogvideox_image_to_video_lora.py \
          --pretrained_model_name_or_path THUDM/CogVideoX-5b-I2V \
          --data_root $DATA_ROOT \
          --controlnet_masks $MASKS_ROOT \
          --caption_column $CAPTION_COLUMN \
          --video_column $VIDEO_COLUMN \
          --id_token None \
          --height_buckets 480 \
          --width_buckets 720 \
          --frame_buckets 49 \
          --dataloader_num_workers 8 \
          --pin_memory \
          --validation_prompt \"On a tiled floor, a yellow cylinder and three cubes, one yellow, one red, and one beige, are present. The beige cube moves towards the yellow cylinder and collides with it. The beige cube continues to push the yellow cylinder slightly. The yellow cylinder remains stationary after the collision. The red cube and the yellow cube remain in their original positions throughout the sequence.:::On a brick-paved ground, there are four 3D shapes: a green cylinder, a purple cube, a gray cylinder, and a pink cylinder. The gray cylinder starts moving to the right, gradually approaching the pink cylinder. The gray cylinder continues to move until it collides with the pink cylinder. The gray cylinder then stops, and both cylinders remain stationary.:::On a checkered floor with a green marble pattern, there are four 3D shapes: a blue cube, a yellow cube, a purple cylinder, and a light blue cylinder. The blue cube moves towards the purple cylinder and the yellow cube moves towards the light blue cylinder. The blue cube collides with the purple cylinder and the yellow cube collides with the light blue cylinder, and they both come to a stop.\" \
          --validation_images \"/path_to/OPID/Collisions_Dataset_Cube_Cylinder/initial_frames_eval/frame_14471.png:::/path_to/OPID/Collisions_Dataset_Cube_Cylinder/initial_frames_eval/frame_14472.png:::/path_to/OPID/Collisions_Dataset_Cube_Cylinder/initial_frames_eval/frame_14767.png\" \
          --validation_masks \"/path_to/OPID/Collisions_Dataset_Cube_Cylinder/additional_masks_data/masks_14471.mp4:::/path_to/OPID/Collisions_Dataset_Cube_Cylinder/additional_masks_data/masks_14472.mp4:::/path_to/OPID/Collisions_Dataset_Cube_Cylinder/additional_masks_data/masks_14767.mp4\" \
          --validation_prompt_separator ::: \
          --num_validation_videos 1 \
          --validation_steps 62 \
          --seed 42 \
          --rank 64 \
          --lora_alpha 64 \
          --mixed_precision bf16 \
          --output_dir $output_dir \
          --max_num_frames 49 \
          --prompt_dropout 0.3 \
          --controlnet_weights 0.5 \
          --controlnet_transformer_num_layers 8 \
          --downscale_coef 8 \
          --controlnet_input_channels 3 \
          --train_batch_size 5 \
          --num_train_epochs $epochs \
          --checkpointing_steps 6 \
          --gradient_accumulation_steps 1 \
          --gradient_checkpointing \
          --learning_rate $learning_rate \
          --lr_scheduler $lr_schedule \
          --lr_warmup_steps 75 \
          --lr_num_cycles 1 \
          --enable_slicing \
          --enable_tiling \
          --noised_image_dropout 0.05 \
          --optimizer $optimizer \
          --beta1 0.9 \
          --beta2 0.95 \
          --weight_decay 0.001 \
          --max_grad_norm 1.0 \
          --allow_tf32 \
          --report_to wandb \
          --nccl_timeout 1800"
        
        echo "Running command: $cmd"
        eval "$cmd" '"$@"'
        echo -ne "-------------------- Finished executing script --------------------\n\n"
      done
    done
  done
done
