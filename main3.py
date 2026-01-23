import os
import fitz
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ==============================
# CONFIG
# ==============================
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
ner_pipeline = pipeline(
    "ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english",
    tokenizer="dbmdz/bert-large-cased-finetuned-conll03-english",
    grouped_entities=True,
    framework="pt",
    device=0 if torch.cuda.is_available() else -1
)

zero_shot_pipeline = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=0 if torch.cuda.is_available() else -1
)

role_labels = ["student", "advisor", "course"]

# ==============================
# HELPERS
# ==============================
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
    """Translate Hebrew text to English using MarianMT."""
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
    """Extract instructors/course info using NER + zero-shot."""
    entities = ner_pipeline(text)
    role_mapping = {"student": None, "advisor": None, "course": None}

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

# ==============================
# PROJECT SEGMENTATION RULES
# ==============================
def segment_projects_by_text(pages_text):
    """
    Simple heuristic: detect years and semesters in Hebrew / English
    Return a nested structure: {year: {semester: [projects]}}
    """
    import re
    data = {}

    year_pattern = re.compile(r"(שנה [א-ב]|Year [A-Z])", re.IGNORECASE)
    semester_pattern = re.compile(r"(סמסטר [א-ב]|Semester [A-Z])", re.IGNORECASE)
    project_pattern = re.compile(r"^.+$", re.MULTILINE)  # everything else is candidate for project name

    current_year = None
    current_semester = None

    for page_num, text in enumerate(pages_text):
        # detect year
        year_match = year_pattern.search(text)
        if year_match:
            current_year = year_match.group(0)
            if current_year not in data:
                data[current_year] = {}

        # detect semester
        semester_match = semester_pattern.search(text)
        if semester_match:
            current_semester = semester_match.group(0)
            if current_semester not in data[current_year]:
                data[current_year][current_semester] = []

        # Detect project names heuristically
        lines = text.split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith("exercise") or line.lower().startswith("project") or len(line.split()) <= 10:
                # candidate project name
                project = {
                    "project_name": line,
                    "instructors": [],
                    "start_page": page_num,
                    "end_page": page_num
                }
                if current_year and current_semester:
                    data[current_year][current_semester].append(project)

    return data

# ==============================
# MAIN PDF PROCESSING
# ==============================
def process_pdf(pdf_path, relative_path):
    doc = fitz.open(pdf_path)
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]

    output_dir = os.path.join(OUTPUT_ROOT, os.path.dirname(relative_path))
    os.makedirs(output_dir, exist_ok=True)

    pages_text = []
    pages_images = []

    for page_number, page in enumerate(doc):
        page_text = page.get_text()
        pages_text.append(page_text)
        images = extract_images_from_page(doc, page, page_number, output_dir)
        pages_images.append(images)

    # Segment projects (local AI / heuristic)
    projects_structure = segment_projects_by_text(pages_text)

    # Aggregate Hebrew text, translate, attach images
    final_json = {"document": pdf_name, "years": []}

    for year, semesters in projects_structure.items():
        year_entry = {"year": year, "semesters": []}
        for semester, projects in semesters.items():
            sem_entry = {"semester": semester, "projects": []}
            for proj in projects:
                start = proj["start_page"]
                end = proj["end_page"]
                hebrew_text = "\n\n".join(pages_text[start:end + 1])
                translated_text = translate_text(hebrew_text)
                images = []
                for p in range(start, end + 1):
                    images.extend(pages_images[p])
                sem_entry["projects"].append({
                    "project_name": proj["project_name"],
                    "instructors": proj["instructors"],  # can add NLP extraction if needed
                    "hebrew_text": hebrew_text,
                    "translated_text": translated_text,
                    "images": images
                })
            year_entry["semesters"].append(sem_entry)
        final_json["years"].append(year_entry)

    # Save JSON
    json_path = os.path.join(output_dir, f"{pdf_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=4, ensure_ascii=False)

    print(f"✅ Processed: {relative_path}")


# ==============================
# WALK INPUT FOLDER
# ==============================
for root, _, files in os.walk(INPUT_ROOT):
    for file in files:
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(root, file)
            relative_path = os.path.relpath(pdf_path, INPUT_ROOT)
            process_pdf(pdf_path, relative_path)
