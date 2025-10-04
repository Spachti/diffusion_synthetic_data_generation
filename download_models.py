import os
import torch
from huggingface_hub import snapshot_download

# Define where to save the models
models_dir = "models"
os.makedirs(models_dir, exist_ok=True)
print(f"Models will be saved to: {os.path.abspath(models_dir)}")

# A dictionary to hold all model repositories
hf_models = {
    "Paint-by-Example": "Fantasy-Studio/Paint-by-Example",
    "trocr-base-printed": "microsoft/trocr-base-printed",
    "controlnet-canny-sdxl-1.0": "diffusers/controlnet-canny-sdxl-1.0",
    "sdxl-vae-fp16-fix": "madebyollin/sdxl-vae-fp16-fix",
    "stable-diffusion-xl-base-1.0": "stabilityai/stable-diffusion-xl-base-1.0",
    "sam-vit-huge": "facebook/sam-vit-huge",
}

# Download all Hugging Face models
for name, repo_id in hf_models.items():
    print(f"Downloading {name}...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=os.path.join(models_dir, name),
    )

print("All Hugging Face models downloaded.")

# Download YOLO model weights directly
print("Downloading YOLO model...")
yolo_model_path = os.path.join(models_dir, "yolo11x.pt")
if os.path.isfile(yolo_model_path):
    print("YOLO model already exists, skipping download.")
else:
    torch.hub.download_url_to_file(
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt",
        yolo_model_path
    )
    print("YOLO model downloaded.")

print("\nAll models are downloaded and ready.")