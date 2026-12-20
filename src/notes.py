"""Preserve verbatim OCR alongside an optional, inferred reading layout."""
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile


def paragraphs(text, boxes=None):
    """Group consecutive lines. Keep their original breaks inside each group."""
    lines = text.split("\n")
    breaks = set()
    if boxes and len(lines) == len(boxes) and len(boxes) >= 3:
        heights = [bottom - top for _, top, _, bottom in boxes]
        centers = [(top + bottom) / 2 for _, top, _, bottom in boxes]
        steps = [b - a for a, b in zip(centers, centers[1:])]
        # Require both extra center spacing and visible whitespace. A tall
        # capital letter alone can move a crop's center substantially.
        typical_step = median(steps)
        typical_height = median(heights)
        for i, step in enumerate(steps, 1):
            gap = boxes[i][1] - boxes[i - 1][3]
            if step > 1.35 * typical_step and gap > 0.35 * typical_height:
                breaks.add(i)

    groups = []
    current = []
    for i, line in enumerate(lines):
        if current and (i in breaks or not line.strip()):
            groups.append("\n".join(current))
            current = []
        if line.strip():
            current.append(line)
    if current:
        groups.append("\n".join(current))
    return groups


def make_note(image, mode, text, boxes=None, analysis=None):
    if not text.strip():
        raise ValueError("No readable text detected.")
    meta = analysis or {}
    return {
        "source_image": image.name,
        "mode": mode,
        "title": meta.get("title"),
        "subject": meta.get("subject"),
        "topics": meta.get("topics", []),
        "keywords": meta.get("keywords", []),
        "language": meta.get("language"),
        "original_text": text,
        "cleaned_text": meta.get("cleaned_text"),
        "paragraphs": paragraphs(text, boxes),
    }


def write_file(path, content):
    f = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    temp = Path(f.name)
    try:
        with f:
            f.write(content)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_note(folder, note):
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(note["source_image"]).stem
    raw = "--- Recognized text ---\n\n" + note["original_text"]
    if note["cleaned_text"]:
        raw = (
            f"Title: {note['title']}\nSubject: {note['subject']}\n"
            f"Keywords: {', '.join(note['keywords'])}\n"
            f"\n--- Cleaned text (Qwen) ---\n\n{note['cleaned_text']}\n\n"
        ) + raw
    write_file(folder / f"{stem}.txt", raw)
    write_file(folder / f"{stem}.json", json.dumps(note, indent=2, ensure_ascii=False) + "\n")
