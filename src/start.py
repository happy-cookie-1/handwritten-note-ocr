import argparse
from pathlib import Path
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from line_splitter import split_lines
from main import MODEL_NAME, recognize_line

def recognize_page(image_path, processor, model):
    line_images = split_lines(image_path)
    print(f"Detected {len(line_images)} lines.")

    if not line_images:
        return None

    recognized_lines = []

    for number, line_image in enumerate(line_images, start=1):
        text = recognize_line(line_image, processor, model)
        recognized_lines.append(text)
        print(f"Line {number}: {text}")

    return "\n".join(recognized_lines)

def main():
    parser = argparse.ArgumentParser(description="Transcribe a handwritten page with TrOCR.")
    parser.add_argument("--hybrid", action="store_true",
                        help="Proofread the transcription and image with Qwen via Ollama.")
    args = parser.parse_args()

    source_folder = Path(__file__).resolve().parent.parent / "Source"

    filename = input(
        "Image filename inside folder Source (e.g. NLS1.png): "
    ).strip()

    image_path = source_folder / filename

    if not image_path.is_file():
        print(f"Image not found: {image_path}")
        return

    print("Loading handwriting recognition model...")
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    model.eval()

    page_text = recognize_page(image_path, processor, model)

    if page_text is None:
        print("No text lines detected.")
        return

    output_folder = source_folder.parent / "Output"
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / f"{image_path.stem}.txt"

    # Save the OCR result before requesting language-model processing.
    raw_output = "--- Recognized text ---\n\n" + page_text
    output_path.write_text(raw_output, encoding="utf-8")

    if not args.hybrid:
        print(f"Recognized text saved to: {output_path}")
        return

    try:
        from note_analyzer import note_analysis

        analysis = note_analysis(page_text, image_path=image_path)
    except Exception as error:
        print(f"Qwen processing failed: {error}")
        print(f"Original recognized text saved to: {output_path}")
        return

    output_text = (
        f"Title: {analysis['title']}\n"
        f"Subject: {analysis['subject']}\n"
        f"Keywords: {', '.join(analysis['keywords'])}\n"
        "\n--- Cleaned text (Qwen) ---\n\n"
        f"{analysis['cleaned_text']}\n\n"
        + raw_output
    )

    # Replace the raw-only file only after the complete output is written.
    temporary_path = output_path.with_suffix(".txt.tmp")
    try:
        temporary_path.write_text(output_text, encoding="utf-8")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Original text, cleaned text and analysis saved to: {output_path}")

if __name__ == "__main__":
    main()