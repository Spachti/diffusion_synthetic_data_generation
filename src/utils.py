import cv2
import torch
import numpy as np
from PIL import Image
from diffusers import (
    DiffusionPipeline,
    ControlNetModel,
    AutoencoderKL,
    StableDiffusionXLControlNetInpaintPipeline,
)
from ultralytics import YOLO
from transformers import (
    SamModel,
    SamProcessor,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

MODEL_PATH_BASE = "./models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_models_object_insertion() -> dict:
    """Loads and returns the diffusion model pipeline and the object detection model."""

    pipeline = DiffusionPipeline.from_pretrained(
        f"{MODEL_PATH_BASE}/Paint-by-Example/",
        torch_dtype=torch.float16,
    )
    pipeline = pipeline.to(DEVICE)

    detection_model = YOLO(f"{MODEL_PATH_BASE}/yolo11x.pt").to(DEVICE)

    return {"pipeline": pipeline, "detection_model": detection_model}


def load_models_ocr() -> dict:
    """Loads and returns the OCR model and processor."""

    model_path = f"{MODEL_PATH_BASE}/trocr-base-printed/"
    ocr_processor = TrOCRProcessor.from_pretrained(model_path)
    ocr_model = VisionEncoderDecoderModel.from_pretrained(model_path)

    return {"ocr_processor": ocr_processor, "ocr_model": ocr_model}


def load_models_text_insertion() -> dict:
    """Loads and returns the diffusion model pipeline for text insertion."""

    controlnet = ControlNetModel.from_pretrained(
        f"{MODEL_PATH_BASE}/controlnet-canny-sdxl-1.0/",
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    vae = AutoencoderKL.from_pretrained(
        f"{MODEL_PATH_BASE}/sdxl-vae-fp16-fix/",
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipeline = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        f"{MODEL_PATH_BASE}/stable-diffusion-xl-base-1.0/",
        controlnet=controlnet,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipeline = pipeline.to(DEVICE)

    return {"pipeline": pipeline}


def load_sam_model() -> dict:
    """Loads and returns the SAM model and processor."""

    model_path = f"{MODEL_PATH_BASE}/sam-vit-huge/"
    sam_model = SamModel.from_pretrained(model_path).to(DEVICE)
    sam_processor = SamProcessor.from_pretrained(model_path)

    return {"sam_model": sam_model, "sam_processor": sam_processor}


def generate_segmentation_mask(
    model: SamModel,
    processor: SamProcessor,
    cropped_object_img: np.ndarray,
) -> Image.Image:
    """Generates a segmentation mask for the object in the image using SAM."""

    # Get the center point of the bounding box
    cropped_object_img_center = [
        cropped_object_img.shape[0] // 2,
        cropped_object_img.shape[1] // 2,
    ]
    input_points = [[cropped_object_img_center]]

    inputs = processor(
        cropped_object_img, input_points=input_points, return_tensors="pt"
    ).to("cuda")
    with torch.no_grad():
        outputs = model(**inputs)

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )

    # Convert the mask to a binary image and apply outlier removal
    object_mask = np.any(masks[0].numpy().squeeze() > 0, axis=0).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, kernel)
    object_mask = Image.fromarray(object_mask)

    return object_mask


def make_canny_condition(image: Image.Image) -> Image.Image:
    """Generates a Canny edge map from the input image."""

    image = np.array(image)
    image = cv2.Canny(image, 100, 200)
    image = image[:, :, None]
    image = np.concatenate([image, image, image], axis=2)
    image = Image.fromarray(image)

    return image
