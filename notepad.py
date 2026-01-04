import fitz
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import os
import re
from deep_translator import GoogleTranslator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

# Tesseract setup
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

print("heyooo",fitz.__file__)

# Folder paths
input_root = "input_root"  # PDFs root folder
output_folder = "extracted_images"
os.makedirs(output_folder, exist_ok=True)

# Helper functions
def clean_text(text):
    text = re.sub(r"[^\w\s]", "", text)
    text = text.replace("\n", " ")
    return text.strip()

def translate_text(text, source="hebrew", target="english"):
    if text.strip() == "":
        return ""
    try:
        return GoogleTranslator(source=source, target=target).translate(text)
    except:
        return text



# Load pretrained MobileNetV2 model
model = MobileNetV2(weights='imagenet')

def classify_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((224, 224))

    x = np.array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    preds = model.predict(x)
    decoded = decode_predictions(preds, top=5)[0]

    labels = [label.lower() for _, label, _ in decoded]

    # ---- RULE-BASED MAPPING ----

    # Computer Render
    if any(k in labels for k in [
        "website", "monitor", "desktop_computer", "laptop", "screen", "television"
    ]):
        return "Computer Render"

    # Drawing / Plan
    if any(k in labels for k in [
        "book_jacket", "menu", "envelope", "notebook", "rule", "binder"
    ]):
        return "Drawing / Plan"

    # Physical Model
    if any(k in labels for k in [
        "toy", "doll", "scale", "block", "model"
    ]):
        return "Physical Model"

    # Default
    return "Photo / Other"

# Final results dictionary
final_results = {}

# Walk through all PDFs
for root, dirs, files in os.walk(input_root):
    for file in files:
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(root, file)
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                pix = page.get_pixmap(dpi=300)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                # Image preprocessing
                img = img.convert("L")
                img = ImageEnhance.Contrast(img).enhance(2.5)
                img = img.filter(ImageFilter.SHARPEN)
                img = img.resize((img.width*2, img.height*2), Image.LANCZOS)

                # Save image
                rel_path = os.path.relpath(pdf_path, input_root).replace("\\","_").replace(".pdf","")
                img_path = os.path.join(output_folder, f"{rel_path}_page_{page_num+1}.png")
                img.save(img_path)

                # OCR
                text_eng = pytesseract.image_to_string(img, lang="eng")
                text_heb = pytesseract.image_to_string(img, lang="heb")
                text_eng = clean_text(text_eng)
                text_heb = clean_text(text_heb)
                text_heb_translated = translate_text(text_heb)

                # Image classification (placeholder)
                img_type = classify_image(img_path)

                # Store results
                final_results[img_path] = {
                    "english_text": text_eng,
                    "hebrew_text": text_heb,
                    "hebrew_translated": text_heb_translated,
                    "image_type": img_type,
                    "pdf_file": pdf_path,
                    "page_number": page_num + 1
                }

# Print or save results
for img_path, data in final_results.items():
    print(f"\nImage: {img_path}")
    print("English:", data["english_text"])
    print("Hebrew → English:", data["hebrew_translated"])
    print("Image Type:", data["image_type"])
    print("PDF:", data["pdf_file"], "Page:", data["page_number"])

# Save to JSON
import json
with open("portfolio_results.json", "w", encoding="utf-8") as f:
    json.dump(final_results, f, ensure_ascii=False, indent=4)
