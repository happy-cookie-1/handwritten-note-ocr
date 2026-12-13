"""Run beside start.py with the project's Python environment and psutil."""
import argparse
import os
import sys
import time
from pathlib import Path
from statistics import median

import psutil


def peak_ram_mib():
    if os.name == "nt":
        info = psutil.Process().memory_info()
        peak_bytes = getattr(info, "peak_wset", None) or info.peak_rss
    else:
        import resource

        peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak_bytes *= 1024
    return peak_bytes / (1024 ** 2)


def main():
    parser = argparse.ArgumentParser(description="Benchmark CPU TrOCR without Qwen.")
    parser.add_argument("filename", nargs="?", default="full_page_text1.png")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent.parent / "Source"
    image = source / args.filename
    if not image.is_file():
        parser.error(f"Image not found: {image}")

    started = time.perf_counter()
    from line_splitter import split_lines
    from main import MODEL_NAME, recognize_line
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    load_start = time.perf_counter()
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME, local_files_only=True)
    model.eval()
    loaded = time.perf_counter()
    device = next(model.parameters()).device
    if device.type != "cpu":
        raise RuntimeError(f"Expected CPU TrOCR, got {device}")

    results = []
    for run in range(4):
        cpu_start = time.process_time()
        start = time.perf_counter()
        lines = split_lines(image)
        split_end = time.perf_counter()
        if not lines:
            raise SystemExit("No lines detected. No recognition time to report.")
        text = "\n".join(recognize_line(line, processor, model) for line in lines)
        end = time.perf_counter()
        cpu = time.process_time() - cpu_start
        results.append((split_end - start, end - split_end, end - start, cpu))
        if run == 0:
            print("\n--- Raw TrOCR ---")
            print(text)
            first_lines = len(lines)
            first_text = text
        elif len(lines) != first_lines or text != first_text:
            raise SystemExit("Line count or transcription changed between runs.")
        del lines

    split, ocr, total, cpu = map(median, zip(*results[1:]))
    print("\n--- Lightweight benchmark ---")
    print(f"Image: {image.name} | Lines: {first_lines} | Device: {device}")
    print(f"OCR imports: {load_start - started:.2f} s")
    print(f"Cached model loading: {loaded - load_start:.2f} s")
    print(f"First page after loading: {results[0][2]:.2f} s")
    print("Warm medians (3 runs)")
    print(f"  Line splitting incl. preview: {split:.3f} s")
    print(f"  TrOCR recognition: {ocr:.3f} s")
    print(f"  Total per page: {total:.3f} s")
    print(f"  Process CPU time per page: {cpu:.3f} CPU-seconds")
    print(f"Peak process RAM incl. loading: {peak_ram_mib():.1f} MiB")


if __name__ == "__main__":
    main()
