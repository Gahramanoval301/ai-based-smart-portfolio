import os
import re
import fitz
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ---------------- CONFIG ---------------- #
INPUT_ROOT = "input_root"
OUTPUT_ROOT = "output"
MAX_CHARS = 2000

# Translation model (Hebrew -> English)
model_name = "Helsinki-NLP/opus-mt-tc-big-he-en"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# NLP pipelines (optional for instructor/project name extraction)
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
role_labels = ["instructor", "course"]

# Regex patterns to detect Year/Semester in Hebrew or English
YEAR_REGEX = re.compile(r"(שנה\s*[א-ב]|Year\s*[A-Z])", re.IGNORECASE)
SEMESTER_REGEX = re.compile(r"(סמסטר\s*[א-ב]|Semester\s*[A-Z])", re.IGNORECASE)

# ---------------- HELPERS ---------------- #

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

def extract_metadata(text):
    """Optional: extract instructors or course names using NER + zero-shot."""
    entities = ner_pipeline(text)
    role_mapping = {"instructor": [], "course": None}
    for e in entities:
        candidate = e['word']
        result = zero_shot_pipeline(candidate, candidate_labels=role_labels)
        top_label = result['labels'][0]
        if top_label == "instructor" and candidate not in role_mapping["instructor"]:
            role_mapping["instructor"].append(candidate)
        elif top_label == "course" and role_mapping["course"] is None:
            role_mapping["course"] = candidate
    return role_mapping

# ---------------- CORE PROCESSING ---------------- #

def process_pdf(pdf_path, relative_path):
    doc = fitz.open(pdf_path)
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    output_dir = os.path.join(OUTPUT_ROOT, os.path.dirname(relative_path))
    os.makedirs(output_dir, exist_ok=True)

    years = []
    current_year = None
    current_semester = None
    current_project = None

    for page_number, page in enumerate(doc):
        page_text_he = page.get_text().strip()

        # Check for year/semester in page text
        year_match = YEAR_REGEX.search(page_text_he)
        semester_match = SEMESTER_REGEX.search(page_text_he)

        if year_match:
            year_name = year_match.group()
            # Start new year if it doesn't exist
            if current_year is None or current_year["year"] != year_name:
                current_year = {"year": year_name, "semesters": []}
                years.append(current_year)
                current_semester = None

        if semester_match:
            semester_name = semester_match.group()
            # Start new semester if it doesn't exist
            if current_semester is None or current_semester["semester"] != semester_name:
                current_semester = {"semester": semester_name, "projects": []}
                if current_year is None:
                    # If semester appears before year, create a dummy year
                    current_year = {"year": "Unknown Year", "semesters": []}
                    years.append(current_year)
                current_year["semesters"].append(current_semester)
                current_project = None

        # Heuristic: if page contains a project title/course name, start a new project
        # For now, we can assume first non-year/semester text is a project name
        project_name = None
        instructors = []
        lines = [l.strip() for l in page_text_he.split("\n") if l.strip()]
        if lines:
            # Take first line as project name (can be improved with AI later)
            project_name = lines[0]

        if project_name:
            current_project = {
                "project_name": project_name,
                "instructors": instructors,
                "hebrew_text": page_text_he,
                "translated_text": "",
                "images": extract_images_from_page(doc, page, page_number, output_dir)
            }
            if current_semester is None:
                # If semester hasn't been detected yet
                current_semester = {"semester": "Unknown Semester", "projects": []}
                if current_year is None:
                    current_year = {"year": "Unknown Year", "semesters": []}
                    years.append(current_year)
                current_year["semesters"].append(current_semester)
            current_semester["projects"].append(current_project)
        else:
            # Append text/images to current project if it exists
            if current_project:
                current_project["hebrew_text"] += "\n" + page_text_he
                current_project["images"].extend(
                    extract_images_from_page(doc, page, page_number, output_dir)
                )

    # Translate all project texts
    for year in years:
        for semester in year["semesters"]:
            for project in semester["projects"]:
                project["translated_text"] = translate_text(project["hebrew_text"])
                # Optional: use AI to detect instructors/course names
                metadata = extract_metadata(project["hebrew_text"])
                if metadata["instructor"]:
                    project["instructors"] = metadata["instructor"]
                if metadata["course"]:
                    project["project_name"] = metadata["course"]

    # Build final JSON
    document_json = {
        "document": pdf_name,
        "years": years
    }

    # Save JSON
    json_path = os.path.join(output_dir, f"{pdf_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(document_json, f, indent=4, ensure_ascii=False)

    print(f"✅ Processed: {relative_path}")

# ---------------- WALK INPUT FOLDER ---------------- #
for root, _, files in os.walk(INPUT_ROOT):
    for file in files:
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(root, file)
            relative_path = os.path.relpath(pdf_path, INPUT_ROOT)
            process_pdf(pdf_path, relative_path)
