import os
# Configuration
MODEL_NAME = "mlx-community/Llama-3.2-3B-Instruct-4bit" # Small, fast, good for starting
DATA_PATH = "training_data.jsonl"
ADAPTER_PATH = "adapters"

def run_training():
    print(f"Loading model: {MODEL_NAME}...")
    
    # We will use the CLI command for simplicity and stability as it handles the loop
    # But here is the command structure we will run:
    # mlx_lm.lora --model <model> --train --data <data> --iters 100
    
    cmd = f"""
    mlx_lm.lora \
        --model {MODEL_NAME} \
        --data ./ \
        --train \
        --iters 200 \
        --batch-size 1 \
        --learning-rate 1e-5 \
        --adapter-path {ADAPTER_PATH} \
        --save-every 50
    """
    
    print("Starting training with command:")
    print(cmd)
    
    os.system(cmd)

if __name__ == "__main__":
    # Ensure data exists in the format MLX expects
    # MLX expects train.jsonl and valid.jsonl
    # We will just copy our training_data.jsonl to train.jsonl and valid.jsonl for now
    
    if not os.path.exists("train.jsonl"):
        print("Preparing data files...")
        os.system(f"cp {DATA_PATH} train.jsonl")
        os.system(f"cp {DATA_PATH} valid.jsonl") # Using same for valid just to test pipeline
        
    run_training()
