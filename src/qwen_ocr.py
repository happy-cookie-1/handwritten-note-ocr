from pathlib import Path
from ollama import chat

OCR_MODEL = "qwen3-vl:4b-instruct"


def recognize_page_qwen(image_path):
    image_path = Path(image_path).resolve()

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    response = chat(
        model=OCR_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Transcribe the handwritten text in the image. "
                    "Preserve the original spelling, grammar, punctuation, "
                    "capitalization and line breaks. "
                    "Ignore crossed-out characters and words. "
                    "Do not correct grammatical or spelling mistakes. "
                    "Do not summarize or add explanations. "
                    "Return only the transcription."
                ),
            },
            {
                "role": "user",
                "content": "Transcribe this handwritten page.",
                "images": [str(image_path)],
            },
        ],
        options={
            "temperature": 0,
            "num_ctx": 8192,
        },
    )

    text = response.message.content.strip()
    if not text or getattr(response, "done_reason", None) == "length":
        raise RuntimeError("Empty or truncated Qwen transcription.")
    return text


def main():
    source_folder = Path(__file__).resolve().parent.parent / "Source"

    filename = input("Image filename: ").strip()
    image_path = source_folder / filename

    recognized_text = recognize_page_qwen(image_path)

    print("\n--- Qwen OCR ---")
    print(recognized_text)


if __name__ == "__main__":
    main()
