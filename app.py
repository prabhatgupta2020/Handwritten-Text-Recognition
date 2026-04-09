def full_pipeline(input_img):
    if input_img is None:
        return "Please upload an image."
            
    lines = get_lines_from_image(input_img)
    if not lines:
        return "No text lines detected. Try a clearer image."
    
    final_transcript = []
    
    # Process one line at a time to avoid CPU/RAM OOM (Out of Memory)
    for line_img in lines:
        try:
            # Resize line to 384px height (standard for TrOCR) to save processing time
            w, h = line_img.size
            new_h = 384
            new_w = int((new_h / h) * w)
            line_img = line_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            pixel_values = processor(images=line_img, return_tensors="pt").pixel_values.to(device)
            
            with torch.no_grad():
                generated_ids = model.generate(pixel_values)
            
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            if text.strip():
                final_transcript.append(text.strip())
                
        except Exception as e:
            print(f"Error processing line: {e}")
            continue

    return " ".join(final_transcript)