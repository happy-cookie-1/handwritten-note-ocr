"""Local Ollama OCR benchmark. Run with python benchmark_qwen_pages.py."""
import argparse
from pathlib import Path
import shutil
from statistics import median
import subprocess
import threading
import time

import ollama
import psutil

MODEL = "qwen3-vl:4b-instruct"
PROMPT = (
    "Transcribe the handwritten text in the image. Preserve the original spelling, "
    "grammar, punctuation, capitalization and line breaks. Ignore crossed-out "
    "characters and words. Do not correct grammatical or spelling mistakes. "
    "Do not summarize or add explanations. Return only the transcription."
)
MIB = 1024 ** 2
SMI = shutil.which("nvidia-smi")


def gpu_memory():
    if SMI:
        try:
            result = subprocess.check_output(
                [SMI, "-i", "0", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=3, stderr=subprocess.DEVNULL)
            return int(result.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def ram():
    # RSS can count shared pages multiple times across processes.
    processes = {}
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower().startswith("ollama"):
            processes[p.pid] = p
            try:
                processes.update({c.pid: c for c in p.children(recursive=True)})
            except psutil.Error:
                pass
    total = 0
    for p in processes.values():
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return psutil.Process().memory_info().rss / MIB, total / MIB


def sample(stop, readings):
    while not stop.is_set():
        readings.append((*ram(), gpu_memory()))
        stop.wait(0.2)


def loaded(client, model):
    return next((m for m in client.ps().models if m.model == model), None)


def run(pages, model):
    client = ollama.Client(host="http://127.0.0.1:11434")
    print(f"Pages: {len(pages)} | Model: {model} | Already loaded: {bool(loaded(client, model))}")
    readings = [(*ram(), gpu_memory())]
    stop = threading.Event()
    monitor = threading.Thread(target=sample, args=(stop, readings), daemon=True)
    monitor.start()
    times = {image: [] for image in pages}
    texts = {image: [] for image in pages}
    try:
        for i in range(4):
            for image in pages:
                start = time.perf_counter()
                response = client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": PROMPT},
                        {"role": "user", "content": "Transcribe this handwritten page.",
                         "images": [str(image)]},
                    ],
                    options={"temperature": 0, "num_ctx": 8192},
                )
                elapsed = time.perf_counter() - start
                text = response.message.content.strip()
                if not text or getattr(response, "done_reason", None) == "length":
                    raise RuntimeError("Empty or truncated transcription. Check context size.")
                times[image].append(elapsed)
                texts[image].append(text)
                def seconds(field):
                    value = getattr(response, field, None)
                    return "n/a" if value is None else f"{value / 1e9:.3f}s"
                label = f"Warm {i}" if i else "First"
                print(f"{image.name} | {label}: {elapsed:.3f}s | load {seconds('load_duration')} | "
                      f"prompt {seconds('prompt_eval_duration')} ({response.prompt_eval_count} tokens) | "
                      f"generation {seconds('eval_duration')} ({response.eval_count} tokens) | "
                      f"{len(text.splitlines())} lines", flush=True)
    finally:
        stop.set()
        monitor.join()
    readings.append((*ram(), gpu_memory()))
    for image in pages:
        print(f"\n--- First transcription for {image.name} ---\n" + texts[image][0])
        print(f"First encounter: {times[image][0]:.3f}s | "
              f"Warm median (3 alternating repeats): {median(times[image][1:]):.3f}s")
        print(f"Identical outputs: {len(set(texts[image])) == 1}")
    print("\n--- Memory across all pages and rounds ---")
    for idx, name in enumerate(["Python RSS", "Ollama processes summed RSS", "GPU 0 whole-device VRAM"]):
        base = readings[0][idx]
        values = [r[idx] for r in readings if r[idx] is not None]
        if base is None or not values or max(values) == 0:
            print(f"{name}: unavailable")
        else:
            print(f"{name}: baseline {base:.1f} MiB | sampled peak {max(values):.1f} MiB | "
                  f"increase {max(values)-base:.1f} MiB")
    model_info = loaded(client, model)
    if model_info is not None and model_info.size_vram is not None:
        print(f"Ollama model VRAM after run: {model_info.size_vram / MIB:.1f} MiB")
        print("Quantization:", getattr(model_info.details, "quantization_level", None))
    print("Alternating pages does not guarantee no caching. Inspect prompt times and transcriptions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    # Change these filenames to select your default test pages.
    pages = [
        "full_page_text1.png",
        "full_page_text2.png",
    ]
    parser.add_argument("images", nargs="*", default=pages)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    resolved_pages = []
    for name in args.images:
        paths = [Path(name)] + [d / "Source" / name for d in (Path.cwd(), root.parent, root)]
        path = next((p for p in paths if p.is_file()), None)
        if path is None:
            parser.error(f"Image missing: {name}. Pass the full path in quotes.")
        resolved_pages.append(path.resolve())
    if len(set(resolved_pages)) != len(resolved_pages):
        parser.error("Use distinct image paths.")
    try:
        run(resolved_pages, args.model)
    except (ConnectionError, ollama.ResponseError, RuntimeError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")
