import gradio as gr
import cv2
import numpy as np
from PIL import Image
from transformers import pipeline
import gc  # Garbage Collection to keep RAM clean

# Use 'small' to ensure the 'Starting' phase doesn't crash the RAM
MODEL_NAME = "microsoft/trocr-small-handwritten"

print(f"Loading {MODEL_NAME}...")
try:
    # Using pipeline is more memory-efficient during startup
    ocr_pipe = pipeline("image-to-text", model=MODEL_NAME)
except Exception as e:
    print(f"Crash during model load: {e}")

def get_lines(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    # Adaptive thresholding is safer for phone-quality photos
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    kernel = np.ones((5, 85), np.uint8)
    dilation = cv2.dilate(binary, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[1])
    
    line_images = []
    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        if h > 15 and w > 15:
            roi = img_array[max(0, y-5):y+h+5, max(0, x-5):x+w+5]
            line_images.append(Image.fromarray(roi).convert("RGB"))
    return line_images

def process_image(input_img):
    if input_img is None:
        return "No image uploaded."
    
    lines = get_lines(input_img)
    if not lines:
        return "No text lines detected. Please ensure the handwriting is clear."
    
    transcriptions = []
    for line in lines:
        try:
            # Inference
            out = ocr_pipe(line)
            transcriptions.append(out[0]['generated_text'])
        except Exception:
            continue
        finally:
            # Force memory cleanup after each line
            gc.collect()
            
    return "\n".join(transcriptions)

demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="numpy", label="Upload Handwriting"),
    outputs=gr.Textbox(label="Result"),
    title="Stable Handwritten OCR",
    description="This version uses a lightweight model to prevent crashes on the free tier."
)

if __name__ == "__main__":
    demo.launch()