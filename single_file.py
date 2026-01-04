import fitz
import time
from deep_translator import GoogleTranslator
from deep_translator.exceptions import RequestError

PDF_PATH = "input_pdfs/209187897.pdf"
OUTPUT_PATH = "output/translated_text.txt"


MAX_CHARS = 2000  # smaller chunks = safer

def split_text(text, max_length):
    chunks = []
    current = ""

    for line in text.split("\n"):
        if len(current) + len(line) < max_length:
            current += line + "\n"
        else:
            chunks.append(current)
            current = line + "\n"

    if current:
        chunks.append(current)

    return chunks


# 1. Extract text
doc = fitz.open(PDF_PATH)
hebrew_text = "".join(page.get_text() for page in doc)

chunks = split_text(hebrew_text, MAX_CHARS)

translator = GoogleTranslator(source="iw", target="en")
translated_chunks = []

for i, chunk in enumerate(chunks):
    success = False
    retries = 3

    while not success and retries > 0:
        try:
            print(f"Translating chunk {i+1}/{len(chunks)}...")
            translated = translator.translate(chunk)
            translated_chunks.append(translated)
            success = True
            time.sleep(2)  # IMPORTANT delay
        except RequestError:
            retries -= 1
            print("⚠️ Temporary error, retrying...")
            time.sleep(5)

    if not success:
        translated_chunks.append("[TRANSLATION FAILED]\n")

english_text = "\n".join(translated_chunks)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    f.write(english_text)

print("✅ Translation completed (with retries).")

#! simple logic of ocr for single img
# from PIL import Image, ImageEnhance, ImageFilter
# import pytesseract
# import os

# # Tesseract paths
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

# # Load image
# img = Image.open("images/gm.jpg")

# # Convert to grayscale
# img = img.convert("L")

# # Increase contrast
# enhancer = ImageEnhance.Contrast(img)
# img = enhancer.enhance(2.5)

# # Optional: sharpen
# img = img.filter(ImageFilter.SHARPEN)

# # Optional: resize to double size
# img = img.resize((img.width*2, img.height*2), Image.LANCZOS)

# # Run OCR
# text = pytesseract.image_to_string(img, lang="eng")
# print("OCR output:")
# print(text)


# import re
# text_clean = re.sub(r"[^\w\s]", "", text)  # removes punctuation like (, )
# text_clean = text_clean.replace("\n", " ")     # replace newlines with space
# text_clean = text_clean.strip()   

# print("Cleaned OCR text:", text_clean)

# now for larger


# translater func