import gradio as gr
import cv2
import numpy as np
from PIL import Image
from transformers import pipeline

# Load the stable small model
print("Loading OCR Pipeline...")
pipe = pipeline("image-to-text", model="microsoft/trocr-small-handwritten")

def get_lines(img_array):
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # 2. IMPROVED: Adaptive Thresholding
    # Instead of a fixed '180', this adjusts to the lighting of the photo
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 21, 10)
    
    # 3. IMPROVED: Stronger Dilation
    # We use a wider kernel to ensure separate words on the same line get joined
    kernel = np.ones((5, 100), np.uint8) 
    dilation = cv2.dilate(binary, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort from top to bottom
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[1])
    
    line_images = []
    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        # Only keep boxes that look like text (width > height and not tiny)
        if w > 30 and h > 10:
            roi = img_array[max(0, y-10):y+h+10, max(0, x-10):x+w+10]
            if roi.size > 0:
                line_images.append(Image.fromarray(roi).convert("RGB"))
                
    return line_images

def process_handwriting(input_img):
    if input_img is None:
        return "Error: No image received."
    
    lines = get_lines(input_img)
    
    # DEBUG FALLBACK: If segmentation fails, try the whole image once
    if not lines:
        print("No lines detected, trying full image...")
        try:
            full_img_pil = Image.fromarray(input_img).convert("RGB")
            prediction = pipe(full_img_pil)
            return f"Note: No lines detected. Full image result: {prediction[0]['generated_text']}"
        except Exception as e:
            return f"Error: Could not process image. Details: {str(e)}"
    
    results = []
    for i, line in enumerate(lines):
        try:
            prediction = pipe(line)
            text = prediction[0]['generated_text']
            if text.strip():
                results.append(text.strip())
        except Exception as e:
            continue
            
    return "\n".join(results) if results else "The model couldn't read any text. Try a clearer image."

demo = gr.Interface(
    fn=process_handwriting,
    inputs=gr.Image(type="numpy"),
    outputs="text",
    title="Handwritten to Typed Text",
    description="If output is empty, try cropping the image closer to the text."
)

if __name__ == "__main__":
    demo.launch()