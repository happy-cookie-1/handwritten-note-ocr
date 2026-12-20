"""Run with the project's Python. Add --live for direct Qwen-VL OCR."""
import argparse
import json
import string
from pathlib import Path
from time import perf_counter
from datetime import datetime

def normalize(text):
    return " ".join(text.lower().translate(str.maketrans("", "", string.punctuation)).split())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (x != y)))
    return row[-1]


def saved(path):
    data = path.read_text(encoding="utf-8-sig")
    head, marker, raw = data.partition("--- Recognized text ---")
    if not marker:
        if "--- Cleaned text" in data or data.startswith("Title:"):
            raise ValueError(f"Missing raw section in {path}")
        return {"raw": data.strip()}
    result = {"raw": raw.strip()}
    _, marker, cleaned = head.partition("--- Cleaned text (Qwen) ---")
    if marker:
        result["cleanup"] = cleaned.strip()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    folder = args.root / "Output"
    refs = sorted((args.root / "docs" / "evaluation").glob("*.reference.txt"))
    pairs = [(p.name.removesuffix(".reference.txt"), p) for p in refs]
    pairs = [(name, p) for name, p in pairs
             if any((d / (name + ".txt")).is_file() for d in (folder, folder / "direct"))]
    if not pairs:
        parser.error("Run src/start.py on full_page_text1.png or full_page_text2.png first.")
    report = folder / ("page_cer_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jsonl")
    print("Report:", report.resolve())
    if args.live:
        import qwen_ocr
    with report.open("x", encoding="utf-8") as out:
        for name, path in pairs:
            ref = path.read_text(encoding="utf-8-sig").strip()
            if not normalize(ref):
                raise ValueError(f"Empty normalized reference: {path}")
            raw = folder / (name + ".txt")
            direct = folder / "direct" / (name + ".txt")
            predictions = saved(raw) if raw.is_file() else {}
            if direct.is_file():
                predictions["direct"] = saved(direct)["raw"]
            elapsed = None
            if args.live:
                start = perf_counter()
                predictions[qwen_ocr.OCR_MODEL] = qwen_ocr.recognize_page_qwen(
                    args.root / "Source" / (name + ".png"))
                elapsed = perf_counter() - start
            for mode, pred in predictions.items():
                if not pred:
                    raise ValueError(f"Empty prediction: {name} {mode}")
                strict = distance(ref, pred) / len(ref)
                norm = distance(normalize(ref), normalize(pred)) / len(normalize(ref))
                seconds = elapsed if args.live and mode == qwen_ocr.OCR_MODEL else None
                record = dict(page=name, mode=mode, strict_cer=strict, normalized_cer=norm,
                              seconds=seconds, reference=ref, prediction=pred)
                print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
                timing = f" | {seconds:.3f}s" if seconds is not None else ""
                print(f"{name} {mode} | strict {strict:.2%} | normalized {norm:.2%}{timing}")


if __name__ == "__main__":
    main()
