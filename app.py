import gradio as gr
import cv2
import numpy as np
from PIL import Image
from transformers import pipeline

# Use 'small' instead of 'base' or 'large' for guaranteed stability on free CPU
# 'small' uses significantly less RAM and disk space
print("Initializing pipeline...")
pipe = pipeline("image-to-text", model="microsoft/trocr-small-handwritten")

def get_lines(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    # Use simple thresholding to reduce CPU load
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    
    kernel = np.ones((5, 80), np.uint8)
    dilation = cv2.dilate(thresh, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[1])
    
    line_images = []
    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        if h > 15 and w > 15:
            roi = img_array[max(0, y-5):y+h+5, max(0, x-5):x+w+5]
            line_images.append(Image.fromarray(roi).convert("RGB"))
    return line_images

def process(input_img):
    if input_img is None: return "Upload an image."
    
    lines = get_lines(input_img)
    if not lines: return "No text found."
    
    results = []
    for line in lines:
        try:
            # The pipeline handles resizing and preprocessing internally
            prediction = pipe(line)
            text = prediction[0]['generated_text']
            results.append(text)
        except Exception as e:
            print(f"Line error: {e}")
            continue
            
    return "\n".join(results)

demo = gr.Interface(
    fn=process,
    inputs=gr.Image(type="numpy"),
    outputs="text",
    title="Lightweight OCR"
)

if __name__ == "__main__":
    demo.launch()