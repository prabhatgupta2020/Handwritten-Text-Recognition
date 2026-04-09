import gradio as gr
import cv2
import numpy as np
from PIL import Image
from transformers import pipeline
import gc

# 1. Load the small model for speed/stability
pipe = pipeline("image-to-text", model="microsoft/trocr-small-handwritten")

def process_and_debug(input_img):
    if input_img is None:
        return "Please upload an image.", None
    
    # --- STEP 1: PREPROCESSING ---
    gray = cv2.cvtColor(input_img, cv2.COLOR_RGB2GRAY)
    # Adaptive thresholding to handle lighting
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 21, 10)
    
    # Dilation to connect letters into lines
    kernel = np.ones((5, 60), np.uint8) 
    dilation = cv2.dilate(binary, kernel, iterations=1)
    
    # --- STEP 2: SEGMENTATION ---
    contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[1])
    
    # Create a debug image to show found lines
    debug_view = input_img.copy()
    line_images = []
    
    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        # Filter: Ignore very small dots or thin lines
        if w > 40 and h > 15:
            # Draw green boxes on debug image
            cv2.rectangle(debug_view, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            roi = input_img[max(0, y-5):y+h+5, max(0, x-5):x+w+5]
            if roi.size > 0:
                line_images.append(Image.fromarray(roi).convert("RGB"))
    
    # --- STEP 3: INFERENCE ---
    if not line_images:
        # Fallback: Try the whole image if no lines found
        try:
            res = pipe(Image.fromarray(input_img).convert("RGB"))
            return f"[Single Line Mode]: {res[0]['generated_text']}", debug_view
        except:
            return "No text detected in lines or full image.", debug_view

    final_text = []
    for line in line_images:
        try:
            out = pipe(line)
            final_text.append(out[0]['generated_text'])
        except:
            continue
        finally:
            gc.collect()
            
    return "\n".join(final_text), debug_view

# --- GRADIO UI ---
with gr.Blocks() as demo:
    gr.Markdown("## Handwritten OCR with Debug View")
    with gr.Row():
        input_view = gr.Image(type="numpy", label="Upload Image")
        output_debug = gr.Image(label="What the AI sees (Green Boxes)")
    
    output_text = gr.Textbox(label="Recognized Text")
    submit_btn = gr.Button("Transcribe")
    
    submit_btn.click(fn=process_and_debug, inputs=input_view, outputs=[output_text, output_debug])

if __name__ == "__main__":
    demo.launch()