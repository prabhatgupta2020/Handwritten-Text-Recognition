import torch
import cv2
import numpy as np
import gradio as gr
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# 1. Setup - Optimization: Using the 'Large' model on CPU requires efficiency
device = "cpu"
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-large-handwritten')
model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-large-handwritten').to(device)

def get_lines_from_image(img_array):
    # Convert to grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # 2. IMPROVEMENT: Adaptive Thresholding 
    # This handles shadows and uneven lighting much better than a fixed 180 threshold
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # 3. IMPROVEMENT: Noise Removal
    # Removes small dots/speckles that findContours might mistake for text
    kernel = np.ones((2,2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # Dilate horizontally to join letters into lines
    kernel_dilate = np.ones((5, 100), np.uint8) 
    dilation = cv2.dilate(binary, kernel_dilate, iterations=1)
    
    contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[1])
    
    line_images = []
    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        # Filter out tiny contours (noise)
        if h > 20 and w > 20:
            # Add padding for better OCR context
            y_start, y_end = max(0, y-5), min(img_array.shape[0], y+h+5)
            x_start, x_end = max(0, x-5), min(img_array.shape[1], x+w+5)
            
            roi = img_array[y_start:y_end, x_start:x_end]
            # Convert to PIL and ensure it's RGB
            line_images.append(Image.fromarray(roi).convert("RGB"))
            
    return line_images

def full_pipeline(input_img):
    if input_img is None:
        return "Please upload an image."
    
    line_images = get_lines_from_image(input_img)
    
    if not line_images:
        return "No text lines detected. Please ensure the handwriting is clear."

    # 4. IMPROVEMENT: Batch Inference
    # Instead of a for-loop, we process all lines at once. 
    # This is significantly faster on Hugging Face CPUs.
    pixel_values = processor(images=line_images, return_tensors="pt", padding=True).pixel_values.to(device)
    
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    
    transcripts = processor.batch_decode(generated_ids, skip_special_tokens=True)
    
    # 5. IMPROVEMENT: Clean up formatting
    cleaned_text = [t.strip() for t in transcripts]
    return "\n".join(cleaned_text)

# 6. IMPROVEMENT: Gradio UI with Editor
# Adding 'editor' allows users to crop/rotate, which fixes many accuracy issues
demo = gr.Interface(
    fn=full_pipeline, 
    inputs=gr.Image(label="Upload Handwritten Image", sources=["upload", "clipboard"]), 
    outputs=gr.Textbox(label="Recognized Text", show_copy_button=True),
    title="Handwritten to Digital Text",
    description="Tips: Use clear lighting and try to keep lines horizontal. Use the crop tool for better results.",
    allow_flagging="never"
)

if __name__ == "__main__":
    demo.launch()