import argparse
from pathlib import Path

from notes import make_note, save_note


def recognize_page(image_path, processor, model, *, boxes=None):
    from line_splitter import split_lines
    from main import recognize_line

    line_images = split_lines(image_path, boxes=boxes)
    print(f"Detected {len(line_images)} lines.")
    if not line_images:
        return None
    recognized_lines = []
    for number, line_image in enumerate(line_images, start=1):
        text = recognize_line(line_image, processor, model)
        recognized_lines.append(text)
        print(f"Line {number}: {text}")
    return "\n".join(recognized_lines)


def run_trocr(image, boxes):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from main import MODEL_NAME

    print("Loading handwriting recognition model...")
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    model.eval()
    return recognize_page(image, processor, model, boxes=boxes)


def transcribe(image, mode, output):
    boxes = []
    if mode == "direct":
        from qwen_ocr import recognize_page_qwen

        text = recognize_page_qwen(image)
        output = output / "direct"
        print(text)
    else:
        text = run_trocr(image, boxes)
    if not text or not text.strip():
        raise ValueError("No readable text detected.")

    # Persist the original before any optional proofreading request.
    note = make_note(image, mode, text, boxes)
    save_note(output, note)
    if mode == "hybrid":
        try:
            from note_analyzer import note_analysis

            analysis = note_analysis(text, image_path=image)
        except Exception as error:
            print(f"Qwen proofreading unavailable. Kept raw OCR. {error}")
        else:
            note = make_note(image, mode, text, boxes, analysis)
            save_note(output, note)
    print(f"Saved {image.stem}.txt and {image.stem}.json in {output}")
    return note


def main(argv=None):
    parser = argparse.ArgumentParser(description="Transcribe a handwritten page.")
    parser.add_argument("filename", nargs="?", help="Image filename in Source/")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mode", choices=("lightweight", "hybrid", "direct"),
                       default="lightweight", help="Default: lightweight (TrOCR)")
    modes.add_argument("--hybrid", dest="mode", action="store_const", const="hybrid",
                       help="Alias for --mode hybrid")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    filename = args.filename or input("Image filename inside Source: ").strip()
    image = root / "Source" / filename
    if not image.is_file():
        parser.error(f"Image not found: {image}")
    try:
        transcribe(image, args.mode, root / "Output")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Transcription failed: {error}\n")


if __name__ == "__main__":
    main()
