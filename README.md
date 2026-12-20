# Handwritten Note OCR

Turn a photo of handwritten English notes into a text file, one line at a time. The default workflow uses a custom page splitter and Microsoft's pretrained TrOCR handwriting recognizer. I also added optional Qwen3-VL proofreading and a direct full-page transcription mode.

**Why split the page?** When a word at the end of a sloping line dips toward the line below, a horizontal cut can slice through its letters. The splitter estimates a separate track for each line from the centers of ink groups. It searches for a boundary between neighboring tracks that crosses as little ink as possible, then crops the original image for recognition.

![Five example line crops from an earlier handwritten test page](docs/handwritten-line-crops.png)

## Run a handwritten page

The repository includes [a handwritten page](Source/full_page_text1.png) with 15 lines, varying letter sizes and uneven spacing. From the repository root, set up the Python environment. On Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the default CPU workflow without Ollama.

```powershell
.\.venv\Scripts\python.exe src/start.py
```

Enter `full_page_text1.png` at the prompt. TrOCR downloads `microsoft/trocr-base-handwritten` on the first run. The program prints each line and saves the transcription to `Output/full_page_text1.txt`. Put additional images in `Source/`.

### Choose a mode and read the output

You can also pass a filename directly. The last two commands require the optional setup below.

```powershell
.\.venv\Scripts\python.exe src/start.py full_page_text1.png --mode lightweight
.\.venv\Scripts\python.exe src/start.py full_page_text1.png --mode hybrid
.\.venv\Scripts\python.exe src/start.py full_page_text1.png --mode direct
```

| Mode | Recognizer | Output folder |
|---|---|---|
| Lightweight (default) | TrOCR on each line | `Output/` |
| Hybrid (also `--hybrid`) | TrOCR followed by Qwen proofreading | `Output/` |
| Direct | Qwen reads the whole image | `Output/direct/` |

Each run writes a TXT transcription and a UTF-8 JSON note named after the image stem. The JSON keeps `source_image`, `mode`, `original_text` and `paragraphs`. Hybrid mode also requests `title`, `subject`, `topics`, `keywords`, `language` and `cleaned_text`. Missing metadata stays null or an empty list. A hybrid note with a null revision contains only the original OCR result.

I use gaps between detected lines to estimate paragraph breaks on pages with at least three lines. Direct mode uses blank lines returned by Qwen. The paragraph array preserves line breaks within each group. Large handwriting and uneven spacing can mislead the estimate. CER uses the original and proofread strings independently of paragraph grouping.

## Optional AI-assisted proofreading

In hybrid mode, Qwen3-VL checks the TrOCR transcription against the original image. The output file includes a title, subject, keywords, a suggested revision and the original text. Check the revision against the photo, especially spelling and line breaks. If Qwen fails, the original transcription is still saved.

**Recommended hardware (based on my tested configuration)**

- NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB of VRAM
- 32 GB of system RAM

I haven't established minimum requirements. These recommendations apply to the Qwen modes only.

Install and start [Ollama](https://ollama.com/), then run the following commands for hybrid mode.

```powershell
.\.venv\Scripts\python.exe -m pip install ollama
ollama pull qwen3-vl:4b-instruct
.\.venv\Scripts\python.exe src/start.py --hybrid
```

Enter the image filename as before. Running either TrOCR mode again replaces the previous output for that filename.

### Direct full-page transcription

With the same Ollama setup, run `.\.venv\Scripts\python.exe src/qwen_ocr.py` and enter an image filename. This experimental mode sends the whole page to Qwen3-VL, skips line splitting and TrOCR, and prints the transcription to the terminal.

### Benchmark the two recognizers

Install `psutil` and run the default TrOCR workflow once to cache the model. The second benchmark also requires the Qwen setup above.

```powershell
.\.venv\Scripts\python.exe -m pip install psutil
.\.venv\Scripts\python.exe src/benchmark_lightweight.py full_page_text1.png
.\.venv\Scripts\python.exe src/benchmark_qwen_pages.py full_page_text1.png
```

Both scripts report first-run time and the median of three repeats. TrOCR reports model loading separately. The first Qwen request can include model loading, and repeated requests may benefit from caching. Neither script times the combined hybrid workflow.

## Inspect the segmentation

Run `src/line_splitter.py` with the same Python interpreter and enter the image filename. Look in `Output/line_crops/` for a numbered crop from each line. The candidate preview in `Output/` shows the ink groups and highlights possible merges. This entry point only needs Pillow, NumPy and OpenCV.

## Evaluation

Run `src/page_cer.py` after transcribing either included page. It compares available raw, proofread and saved direct outputs against the references in `docs/evaluation/` and saves a timestamped JSONL report in `Output/`. Add `--live` to include a fresh direct Qwen transcription for each matched page.

Run `src/evaluation.py` to compare predictions against reference text. Strict character error rate (CER) divides the number of insertions, deletions and substitutions by the reference length. Normalized CER first lowercases the text, removes ASCII punctuation and collapses whitespace. The script skips missing single-line samples and evaluates the two included handwritten pages separately. The script uses the original reference strings embedded in `src/evaluation.py`. The table below uses the later photo-checked transcriptions in `docs/evaluation/`. Differences such as the capital-letter lines on page 2 affect the scores.

The [development log](docs/development-log.md) records early results and design decisions. Small test samples, close line spacing and punctuation errors remain limitations. The source includes a placeholder for per-line margin trimming.

## Results on development samples

Scores below use the saved predictions from the 23 November local run. The two page references were checked against the photos, using conventional punctuation spacing and preserving capitalization and the original wording. [Reference and prediction files](docs/evaluation/) accompany the scores. These pages were used during development.

| Sample | Lines | Strict CER | Normalized CER |
|---|---:|---:|---:|
| Page 1 | 15 | 4.34% | 1.66% |
| Page 2 | 12 | 15.04% | 0.27% |

The same run reported mean CER across eight single-line samples of 10.86% strict and 3.57% normalized. Seven of eight matched after normalization.

## Local checks

With the base dependencies installed, run `python -m unittest discover -s tests -v` from the repository root. Tests use the two sample photos for segmentation and simulate model responses. No model downloads are required.

## Acknowledgments

I developed this project with help from OpenAI’s ChatGPT in writing and debugging Python code, understanding the image-processing algorithms, and preparing the documentation.
