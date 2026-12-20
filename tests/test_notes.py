import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import page_cer
import notes
import start
from page_cer import saved


class NoteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / "árvíz.png"
        self.image.touch()
        self.folder = self.root / "Output"
        self.raw = "Első sor\n第二行\n\nLast."
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_spacing(self):
        boxes = [(0, y, 80, y + 10) for y in [0, 14, 43, 57]]
        text = "a\nb\nc\nd"
        for scale in [1, 3]:
            scaled = [tuple(x * scale for x in b) for b in boxes]
            self.assertEqual(notes.paragraphs(text, scaled), ["a\nb", "c\nd"])
        self.assertEqual(notes.paragraphs(text, boxes[:2]), [text])
        self.assertEqual(notes.paragraphs(self.raw), ["Első sor\n第二行", "Last."])

    def test_modes(self):
        with patch.object(start, "transcribe") as run:
            for flags, mode in [([], "lightweight"), (["--hybrid"], "hybrid"),
                                (["--mode", "hybrid"], "hybrid"), (["--mode", "direct"], "direct")]:
                start.main([str(self.image)] + flags)
                self.assertEqual(run.call_args.args[1], mode)
            with patch("builtins.input", return_value=str(self.image)):
                start.main([])
                self.assertEqual(run.call_args.args[1], "lightweight")

    def test_no_ollama(self):
        with patch.dict(sys.modules, {"ollama": None, "note_analyzer": None}), \
                patch.object(start, "run_trocr", return_value=self.raw):
            for mode in ("lightweight", "hybrid"):
                note = start.transcribe(self.image, mode, self.folder)
                self.assertEqual(note["original_text"], self.raw)
                self.assertIsNone(note["cleaned_text"])
                self.assertEqual(saved(self.folder / "árvíz.txt"), {"raw": self.raw})

    def test_hybrid_then_direct(self):
        meta = dict(title="Title", subject="English", keywords=["one"], language="English",
                    topics=["Spelling"], cleaned_text="Edited")
        client = Mock()
        client.chat.return_value.message.content = json.dumps(meta)
        client.chat.return_value.done_reason = "stop"
        with patch.dict(sys.modules, {"ollama": client}), \
                patch.object(start, "run_trocr", return_value=self.raw) as trocr:
            start.transcribe(self.image, "hybrid", self.folder)
            client.chat.return_value.message.content = self.raw
            start.transcribe(self.image, "direct", self.folder)
            trocr.assert_called_once()
            client.chat.return_value.done_reason = "length"
            with self.assertRaises(RuntimeError):
                start.transcribe(self.image, "direct", self.folder)
            self.assertEqual(saved(self.folder / "direct/árvíz.txt"), {"raw": self.raw})
            self.assertEqual(saved(self.folder / "árvíz.txt"), {"raw": self.raw, "cleanup": "Edited"})
            note = json.loads((self.folder / "árvíz.json").read_text(encoding="utf-8"))
            self.assertEqual(note["original_text"], self.raw)
            for k, v in meta.items():
                self.assertEqual(note[k], v)

    def test_saved_direct_cer(self):
        refs = self.root / "docs/evaluation"
        refs.mkdir(parents=True)
        (refs / "árvíz.reference.txt").write_text(self.raw, encoding="utf-8")
        note = notes.make_note(self.image, "direct", self.raw + "!")
        notes.save_note(self.folder / "direct", note)
        with patch.object(sys, "argv", ["page_cer.py", "--root", str(self.root)]):
            page_cer.main()
        report = next(self.folder.glob("*.jsonl"))
        result = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(result["mode"], "direct")
        self.assertGreater(result["strict_cer"], 0)
        self.assertEqual(result["normalized_cer"], 0)

    def test_sample_geometry(self):
        from line_splitter import split_lines
        for n, count in [(1, 15), (2, 12)]:
            name = f"full_page_text{n}"
            boxes = []
            crops = split_lines(ROOT / "Source" / (name + ".png"), boxes=boxes)
            self.assertEqual(len(crops), count)
            self.assertEqual(len(boxes), count)
            for crop, (x, y, r, b) in zip(crops, boxes):
                self.assertEqual(crop.size, (r - x, b - y))
            text = (ROOT / "docs/evaluation" / (name + ".prediction.txt")).read_text(encoding="utf-8").strip()
            self.assertEqual("\n".join(notes.paragraphs(text, boxes)), text)
