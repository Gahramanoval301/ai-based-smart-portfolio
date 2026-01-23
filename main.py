import os
import fitz
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from tranformers import CLIPProcessor, CLIPModel

# Config
INPUT_ROOT = "input_root"
OUTPUT_ROOT = "output"
MAX_CHARS = 2000

# Translation model (Hebrew -> English)
model_name = "Helsinki-NLP/opus-mt-tc-big-he-en"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# NLP pipelines
# Framework: PyTorch via Hugging Face Transformers
ner_pipeline = pipeline(
    "ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english",
    tokenizer="dbmdz/bert-large-cased-finetuned-conll03-english",
    grouped_entities=True,
    framework="pt",
    device=0 if torch.cuda.is_available() else -1
)

zero_shot_pipeline = pipeline("zero-shot-classification",
                               model="facebook/bart-large-mnli",
                               device=0 if torch.cuda.is_available() else -1)

role_labels = ["student", "advisor", "course"]


# Helper functions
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
    """Translate Hebrew text to English."""
    chunks = split_text(hebrew_text, MAX_CHARS)
    translated_chunks = []

    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512).to(device)
        outputs = model.generate(
            **inputs,
            max_length=512,
            num_beams=5,
            early_stopping=True
        )
        translated_chunks.append(tokenizer.decode(outputs[0], skip_special_tokens=True))

    return "\n".join(translated_chunks)


def extract_metadata(text):
    """Extract student, advisor, course using NER + zero-shot classification."""
    entities = ner_pipeline(text)

    role_mapping = {"student": None, "advisor": None, "course": None}

    # Zero-shot classify each entity to determine its role
    for e in entities:
        candidate = e['word']
        result = zero_shot_pipeline(candidate, candidate_labels=role_labels)
        top_label = result['labels'][0]  # most likely role
        if role_mapping[top_label] is None:
            role_mapping[top_label] = candidate

    return role_mapping


def extract_images_from_page(doc, page, page_number, output_dir):
    image_infos = page.get_images(full=True)
    image_paths = []

    for img_index, img in enumerate(image_infos):
        xref = img[0]
        base_image = doc.extract_image(xref)

        image_bytes = base_image["image"]
        image_ext = base_image["ext"]

        image_name = f"page_{page_number}_img_{img_index}.{image_ext}"
        image_path = os.path.join(output_dir, image_name)

        with open(image_path, "wb") as f:
            f.write(image_bytes)

        image_paths.append(image_name)

    return image_paths


def save_page_result(output_dir, pdf_name, page_number, translated_text, metadata, images):
    page_data = {
        "page": page_number,
        "student": metadata["student"],
        "advisor": metadata["advisor"],
        "course": metadata["course"],
        "images": images,
        "text": translated_text
    }

    json_path = os.path.join(output_dir, f"{pdf_name}_page_{page_number}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(page_data, f, indent=4, ensure_ascii=False)


# Main processing
def process_pdf(pdf_path, relative_path):
    doc = fitz.open(pdf_path)
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]

    output_dir = os.path.join(OUTPUT_ROOT, os.path.dirname(relative_path))
    os.makedirs(output_dir, exist_ok=True)

    full_translated_text = []
    full_hebrew_text = []
    all_images = []

    document_metadata = {"student": None, "advisor": None, "course": None}

    for page_number, page in enumerate(doc):
        page_text_he = page.get_text()
        page_text_en = translate_text(page_text_he)

        full_translated_text.append(page_text_en)
        full_hebrew_text.append(page_text_he)

        # NLP-based metadata extraction
        page_metadata = extract_metadata(page_text_en)
        for key in document_metadata:
            if document_metadata[key] is None and page_metadata[key] is not None:
                document_metadata[key] = page_metadata[key]

        images = extract_images_from_page(doc, page, page_number, output_dir)
        all_images.extend(images)

    # Final JSON
    document_json = {
        "document": os.path.basename(pdf_path),
        "student": document_metadata["student"],
        "advisor": document_metadata["advisor"],
        "course": document_metadata["course"],
        "images": all_images,
        "hebrew_text": "\n\n".join(full_hebrew_text),
        "translated_text": "\n\n".join(full_translated_text)
    }

    json_path = os.path.join(output_dir, f"{pdf_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(document_json, f, indent=4, ensure_ascii=False)

    print(f"✅ Processed: {relative_path}")


# Walk input folder
for root, _, files in os.walk(INPUT_ROOT):
    for file in files:
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(root, file)
            relative_path = os.path.relpath(pdf_path, INPUT_ROOT)
            process_pdf(pdf_path, relative_path)
