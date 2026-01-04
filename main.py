import os
import fitz
import time
from deep_translator import GoogleTranslator
from deep_translator.exceptions import RequestError

INPUT_ROOT = "input_root"
OUTPUT_ROOT = "output"

MAX_CHARS = 2000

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


def translate_text(hebrew_text):
    translator = GoogleTranslator(source="iw", target="en")
    chunks = split_text(hebrew_text, MAX_CHARS)
    translated_chunks = []

    for chunk in chunks:
        try:
            translated_chunks.append(translator.translate(chunk))
            time.sleep(2)
        except RequestError:
            translated_chunks.append("[TRANSLATION FAILED]")
    return "\n".join(translated_chunks)


def process_pdf(pdf_path, relative_path):
    doc = fitz.open(pdf_path)
    hebrew_text = "".join(page.get_text() for page in doc)
    english_text = translate_text(hebrew_text)

    output_dir = os.path.join(OUTPUT_ROOT, os.path.dirname(relative_path))
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(
        output_dir,
        os.path.splitext(os.path.basename(pdf_path))[0] + "_translated.txt"
    )

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(english_text)

    print(f"✅ Processed: {relative_path}")


# 🚀 MAIN LOOP
for root, _, files in os.walk(INPUT_ROOT):
    for file in files:
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(root, file)
            relative_path = os.path.relpath(pdf_path, INPUT_ROOT)
            process_pdf(pdf_path, relative_path)
