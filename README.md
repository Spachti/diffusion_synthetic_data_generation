# Diffusion-Powered Synthetic Image Augmentation

This project provides a containerized script for augmenting images by inserting objects or text using diffusion models. The script is packaged in a Docker container designed to run on an NVIDIA GPU.

## Prerequisites

1.  **Docker:** You must have Docker installed. [Get Docker](https://docs.docker.com/get-docker/)
2.  **NVIDIA GPU:** A compatible NVIDIA GPU is required.
3.  **NVIDIA Container Toolkit:** This allows Docker to access the host's GPU. [Installation Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
4.  **Python:** A local Python installation is needed to run the model download script.

## Setup

### 1. Prepare Input Data

Create an `input` folder for your images and a `data.json` file that defines the augmentation tasks. All file paths in `data.json` should be relative to this folder.

**Example Folder Structure:**
```
/path/to/project/
├── input/
│   ├── data.json
│   ├── base_images/
│   │   └── scene1.png
│   |── masks/
│   |   └── scene1_mask.png
|   └── object_images/
|       └── scene1_object.png   
└── ... (Dockerfile, src, etc.)
```

### 2. Download Pre-trained Models

Before building the image, you need to download the pre-trained models to a local `models` folder.

First, make sure you have the necessary library installed locally:
```bash
pip install huggingface-hub torch
```

Now, run the provided `download_models.py` script. This will download several gigabytes of data and may take some time.
```bash
python download_models.py
```

WARNING: The TrOCR model from Microsoft seems broken and does not load the weights properly.

### 3. Build the Docker Image

From the project's root directory (where the `Dockerfile` is located), run the following command to build the small, lean Docker image.

```bash
docker build -t image-augmentor .
```

## How to Run

Use the `docker run` command to start the augmentation process. You must mount three volumes: your **input data**, your **output directory**, and your pre-downloaded **models folder**.

#### **Example Command (Linux/macOS):**
```bash
# Create output directory
mkdir -p ./output

# Run the container
docker run --gpus all \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/input:/data/input \
  -v $(pwd)/output:/data/output \
  image-augmentor \
  --input_folder /data/input \
  --output_folder /data/output \
  --use_sam \
  --refine_text \
  --blur_mask
```

The augmented images and an `evaluation_results.json` file will be saved in your specified output directory.
