import argparse
import json
import os
from PIL import Image, ImageDraw, ImageFont
import cv2
from diffusers import (
    DiffusionPipeline,
    StableDiffusionXLControlNetInpaintPipeline,
)
from ultralytics import YOLO
import yaml
import numpy as np
from transformers import (
    SamModel,
    SamProcessor,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)
from utils import (
    load_models_object_insertion,
    load_models_text_insertion,
    load_models_ocr,
    load_sam_model,
    make_canny_condition,
    generate_segmentation_mask,
)

def insert_object(
    pipeline: DiffusionPipeline,
    detection_model: YOLO,
    base_img: Image.Image,
    mask_img: Image.Image,
    object_info: dict,
    sam_model: SamModel | None = None,
    sam_processor: SamProcessor | None = None,
    blur_mask: bool = True,
) -> tuple[Image.Image, float]:
    """
    Inserts an object into a base image using a diffusion pipeline and verifies its presence.
    Args:
        pipeline (DiffusionPipeline): The diffusion pipeline used for image augmentation.
        detection_model (YOLO): The YOLO model used for object detection.
        base_img (Image.Image): The base image where the object will be inserted.
        mask_img (Image.Image): The mask image specifying the region for object insertion.
        object_info (dict): A dictionary containing information about the object to insert.
            Expected keys:
                - "image" (Image.Image): The image containing the object.
                - "class" (str): The class name of the object.
        sam_model (SamModel | None, optional): The SAM model for generating segmentation masks. Defaults to None.
        sam_processor (SamProcessor | None, optional): The SAM processor for mask generation. Defaults to None.
        blur_mask (bool, optional): Whether to apply Gaussian blur to the mask for smooth transitions. Defaults to True.
    Returns:
        tuple[Image.Image, float]: A tuple containing:
            - The augmented image with the object inserted.
            - The detection confidence of the inserted object in the augmented image.
    Raises:
        ValueError: If the object of the specified class is not found in the object image.
    """
    # Extract object image and class from object_info
    object_img = object_info["image"]
    object_cls = object_info["class"]

    # Map object class name to COCO class ID
    coco_classes = yaml.safe_load(open("src/coco.yaml"))["names"]
    coco_class_id = next(
        filter(lambda key: coco_classes[key] == object_cls, coco_classes)
    )

    try:
        # Detect object in the object image using YOLOv11x
        yolo_bboxes = detection_model(object_info["image"])[0].boxes
        object_bbox = next(
            filter(lambda box: int(box.cls) == coco_class_id, yolo_bboxes)
        )

        # Crop the object from the object image using the bounding box
        object_bbox_xyxy = object_bbox.xyxy[0].cpu().numpy().astype(int)
        object_img_cropped = np.array(object_img)[
            object_bbox_xyxy[1] : object_bbox_xyxy[3],
            object_bbox_xyxy[0] : object_bbox_xyxy[2],
        ]
    except StopIteration:
        raise ValueError(
            f"Object of class {object_cls} not found in the object image. Please provide an image containing the object."
        )

    # Use the cropped object image as the example image or generate a segmentation mask first if SAM is provided
    if sam_model is None or sam_processor is None:
        example_image = object_img_cropped
    else:
        object_mask = generate_segmentation_mask(
            sam_model, sam_processor, object_img_cropped
        )
        example_image = object_img_cropped * (np.array(object_mask) > 0)[:, :, None]
    example_image = Image.fromarray(example_image).resize((512, 512))

    # Apply Gaussian blur to the mask to create a smooth transition if enabled
    if blur_mask:
        mask_img = cv2.GaussianBlur(np.array(mask_img), (51, 51), 0)
        mask_img = Image.fromarray(mask_img).convert("L")

    augmented_img = pipeline(
        image=base_img, mask_image=mask_img, example_image=example_image
    ).images[0]

    try:
        # Verify that the object was inserted by checking for its presence using YOLOv11x
        augmented_img_bboxes = detection_model(augmented_img)[0].boxes
        object_bbox = next(
            filter(lambda box: int(box.cls) == coco_class_id, augmented_img_bboxes)
        )
        detection_confidence = object_bbox.conf.item()
    except StopIteration:
        print(
            f"Warning: Inserted object of class {object_cls} not detected in the augmented image."
        )
        detection_confidence = 0.0

    return augmented_img, detection_confidence


def insert_text(
    base_img: Image.Image,
    mask_img: Image.Image,
    text_to_insert: str,
    ocr_model: VisionEncoderDecoderModel,
    ocr_processor: TrOCRProcessor,
    pipeline: StableDiffusionXLControlNetInpaintPipeline | None = None,
) -> tuple[Image.Image, str]:
    """
    Inserts text onto a base image using perspective transformation and optionally refines
    the result with a diffusion inpainting pipeline.
    This function takes a base image and a mask image, determines the largest contour in the
    mask to identify the area for text insertion, and applies a perspective transformation
    to fit the text into the identified area. Optionally, it uses a Stable Diffusion XL Canny
    ControlNet inpainting pipeline to blend the text naturally into the image.
    Args:
        base_img (Image.Image): The base image onto which the text will be inserted.
        mask_img (Image.Image): The mask image defining the area for text insertion.
        text_to_insert (str): The text to be inserted into the base image.
        ocr_model (VisionEncoderDecoderModel): The OCR model used to verify the inserted text.
        ocr_processor (TrOCRProcessor): The processor for the OCR model.
        pipeline (StableDiffusionXLControlNetInpaintPipeline | None, optional):
            The diffusion inpainting pipeline for blending the text naturally into the image.
            Defaults to None.
    Returns:
        tuple[Image.Image, str]: A tuple containing the augmented image with the inserted text
        and the text recognized by the OCR model.
    Raises:
        ValueError: If no contours are found in the mask image.
    """

    # Find the largest contour in the mask to determine the area for text insertion
    contours, _ = cv2.findContours(
        np.array(mask_img), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Ensure at least one contour was found (the mask should not be empty)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)

        rect = cv2.minAreaRect(largest_contour)
        box_points = cv2.boxPoints(rect)
        box_points = np.intp(box_points)
    else:
        raise ValueError("No contours found in the mask image. Is the mask empty?")

    # Create a text image using PIL
    font = ImageFont.load_default(100)
    dummy_img = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(dummy_img)

    # Calculate text size using textbbox for accurate bounding box
    left, top, right, bottom = draw.textbbox((0, 0), text_to_insert, font=font)
    text_width = right - left
    text_height = bottom - top
    text_image_pil = Image.new("RGB", (text_width, text_height), "black")

    # Center the text in the image
    draw = ImageDraw.Draw(text_image_pil)
    draw.text((-left, -top), text_to_insert, font=font, fill="white")

    # Perform perspective transform to fit the text into the contour area
    text_image_cv = cv2.cvtColor(np.array(text_image_pil), cv2.COLOR_RGB2BGR)
    h, w = text_image_cv.shape[:2]
    src_points = np.float32(
        [
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src_points, box_points.astype(np.float32))
    base_img = np.array(base_img)
    warped_text = cv2.warpPerspective(
        text_image_cv, matrix, (base_img.shape[1], base_img.shape[0])
    )

    # Creates a silhouette of the warped text to use as a mask for blending
    mask = cv2.cvtColor(warped_text, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

    # Invert the mask to get the area of the base image that is not covered by the text and combine the two images
    mask_inv = cv2.bitwise_not(mask)
    primary_bg = cv2.bitwise_and(base_img, base_img, mask=mask_inv)
    text_fg = cv2.bitwise_and(warped_text, warped_text, mask=mask)
    augmented_image = Image.fromarray(cv2.add(primary_bg, text_fg))

    if pipeline is not None:
        # Generate canny edge map for ControlNet conditioning
        control_image = make_canny_condition(augmented_image)

        # Use the diffusion model with ControlNet to blend the text naturally into the image
        augmented_image = pipeline(
            prompt=f"blend the text {text_to_insert} with the surface naturally, photorealistic, detailed, high quality, high resolution",
            negative_prompt="flat, 2D, overlay, sticker, decal, graphic, watermark, floating, disconnected, sharp edges, high contrast, garbled text, digital artifact, pasted on",
            controlnet_conditioning_scale=0.5,
            strength=0.1,
            num_inference_steps=100,
            image=augmented_image,
            mask_image=mask_img,
            control_image=control_image,
        ).images[0]

    pixel_values = ocr_processor(augmented_image, return_tensors="pt").pixel_values
    generated_ids = ocr_model.generate(pixel_values)
    inserted_text = ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[
        0
    ]
    print(f"Inserted text recognized as: {inserted_text}")

    return augmented_image, inserted_text


def main(args):
    """Main function to run synthetic data augmentation."""

    # Load input data
    with open(os.path.join(args.input_folder, "data.json"), "r") as f:
        data = json.load(f)

    if not data:
        raise ValueError("No data found in data.json")

    eval_results = {}
    for insertion in data.keys():
        kwargs = {}
        if insertion == "object":
            print("Inserting synthetic objects...")
            kwargs.update(load_models_object_insertion())
            if args.use_sam:
                kwargs.update(load_sam_model())
            eval_results[insertion] = []
        elif insertion == "text":
            print("Inserting synthetic text...")
            kwargs.update(load_models_ocr())
            if args.refine_text:
                kwargs.update(load_models_text_insertion())
            eval_results[insertion] = []
        else:
            raise ValueError(f"Invalid insertion type {insertion} found in data.json")

        for item in data[insertion]:
            base_img_path = os.path.join(args.input_folder, item["base_image"])
            base_img = Image.open(base_img_path).convert("RGB").resize((512, 512))
            mask_img_path = os.path.join(args.input_folder, item["mask_image"])
            mask_img = Image.open(mask_img_path).convert("L").resize((512, 512))

            # Insert synthetic object
            if insertion == "object":
                object_img_path = os.path.join(args.input_folder, item["object_image"])
                object_info = {
                    "image": Image.open(object_img_path)
                    .convert("RGB")
                    .resize((512, 512)),
                    "class": item["object_class"],
                }
                base_img, yolo_detection_conf = insert_object(
                    base_img=base_img,
                    mask_img=mask_img,
                    object_info=object_info,
                    blur_mask=args.blur_mask,
                    **kwargs,
                )
                output_file = f"augmented_{os.path.basename(item['base_image']).split('.')[0]}_with_{insertion}_{item['object_class']}.png"
                eval_results[insertion].append(
                    {
                        "augmented_image": output_file,
                        "detection_confidence": round(yolo_detection_conf, 2),
                    }
                )
            # Insert synthetic text
            else:
                base_img, ocr_extracted_text = insert_text(
                    base_img=base_img,
                    mask_img=mask_img,
                    text_to_insert=item["text"],
                    **kwargs,
                )
                output_file = f"augmented_{os.path.basename(item['base_image']).split('.')[0]}_with_{insertion}_{item['text']}.png"
                eval_results[insertion].append(
                    {
                        "augmented_image": output_file,
                        "extracted_text": ocr_extracted_text,
                    }
                )

            # Save the augmented image
            output_path = os.path.join(args.output_folder, output_file)
            base_img.save(output_path)
            print(f"Saved augmented image to {output_path}")

    # Save evaluation results to a JSON file
    with open(os.path.join(args.output_folder, "evaluation_results.json"), "w") as f:
        json.dump(eval_results, f, indent=4)
    print(
        f"Saved evaluation results to {os.path.join(args.output_folder, 'evaluation_results.json')}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run synthetic data augmentation.")
    parser.add_argument(
        "--input_folder", type=str, required=True, help="Path to the input data folder."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Path to save the augmented images.",
    )
    parser.add_argument(
        "--blur_mask",
        action="store_true",
        help="Apply Gaussian blur to the mask edges.",
    )
    parser.add_argument(
        "--use_sam",
        action="store_true",
        help="Use SAM to generate segmentation masks for object extraction.",
    )
    parser.add_argument(
        "--refine_text",
        action="store_true",
        help="Use diffusion inpainting with ControlNet to refine text blending.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    main(args)
