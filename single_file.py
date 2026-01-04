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
