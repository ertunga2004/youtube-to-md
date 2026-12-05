"""Offline unit and CLI tests using deterministic local fixtures."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from youtube_to_md.cli import main  # noqa: E402

FIXTURE_DIR = ROOT / "tests" / "fixtures"


class TestCliOffline(unittest.TestCase):
    def test_single_video_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            rc = main(
                [
                    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "--fixture-dir",
                    str(FIXTURE_DIR),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            note_file = out_dir / "dQw4w9WgXcQ-python-packaging-and-cli-design.md"
            self.assertTrue(note_file.exists())
            content = note_file.read_text(encoding="utf-8")
            self.assertIn("title: \"Python Packaging and CLI Design\"", content)
            self.assertIn("[01:05](https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=65s)", content)

            cross = out_dir / "cross-video-synthesis.md"
            self.assertTrue(cross.exists())
            cross_text = cross.read_text(encoding="utf-8")
            self.assertIn("processed_count: 1", cross_text)
            self.assertIn("failed_count: 0", cross_text)

    def test_multiple_videos_with_partial_failure_from_url_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            rc = main(
                [
                    "--url-file",
                    str(FIXTURE_DIR / "sample_urls.txt"),
                    "--fixture-dir",
                    str(FIXTURE_DIR),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "dQw4w9WgXcQ-python-packaging-and-cli-design.md").exists())
            self.assertTrue((out_dir / "jNQXAC9IVRw-structured-knowledge-notes-in-markdown.md").exists())

            cross_text = (out_dir / "cross-video-synthesis.md").read_text(encoding="utf-8")
            self.assertIn("processed_count: 2", cross_text)
            self.assertIn("failed_count: 1", cross_text)
            self.assertIn("fail0000001", cross_text)
            self.assertIn("Transcripts are disabled for this video (simulated).", cross_text)

    def test_all_failed_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            rc = main(
                [
                    "https://www.youtube.com/watch?v=fail0000001",
                    "--fixture-dir",
                    str(FIXTURE_DIR),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 1)
            cross_text = (out_dir / "cross-video-synthesis.md").read_text(encoding="utf-8")
            self.assertIn("processed_count: 0", cross_text)
            self.assertIn("failed_count: 1", cross_text)

    def test_transcript_vs_knowledge_mode_difference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fx_dir = tmp_path / "fixtures"
            fx_dir.mkdir()
            (fx_dir / "vidMode0001.json").write_text(
                json.dumps(
                    {
                        "title": "Türkçe Bilgi Notu Testi",
                        "channel": "Test Kanalı",
                        "duration_seconds": 120,
                        "segments": [
                            {"start": 0, "duration": 10, "text": "Merhaba arkadaşlar bugün öğrenme yöntemleri konuşacağız."},
                            {"start": 15, "duration": 10, "text": "Özetleme tekniği öğrenme sürecini hızlandırır."},
                            {"start": 30, "duration": 10, "text": "Ayrıca tekrar yapmak öğrenme kalıcılığını artırır."},
                            {"start": 45, "duration": 10, "text": "Şimdi kısa bir ara verelim ve devam edelim."},
                            {"start": 60, "duration": 10, "text": "Son olarak pratik örnekler üzerinde çalışıyoruz."},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            out_tx = tmp_path / "out_tx"
            out_kn = tmp_path / "out_kn"
            self.assertEqual(
                main(["vidMode0001", "--fixture-dir", str(fx_dir), "--out-dir", str(out_tx), "--mode", "transcript"]),
                0,
            )
            self.assertEqual(
                main(["vidMode0001", "--fixture-dir", str(fx_dir), "--out-dir", str(out_kn), "--mode", "knowledge"]),
                0,
            )

            tx_text = next(out_tx.glob("vidMode0001-*.md")).read_text(encoding="utf-8")
            kn_text = next(out_kn.glob("vidMode0001-*.md")).read_text(encoding="utf-8")

            self.assertIn("## Timestamped Transcript", tx_text)
            self.assertIn("Şimdi kısa bir ara verelim", tx_text)

            self.assertIn("## Knowledge Sections", kn_text)
            self.assertIn("### Topic:", kn_text)
            self.assertNotIn("## Timestamped Transcript", kn_text)
            self.assertNotIn("Şimdi kısa bir ara verelim", kn_text)

    def test_multi_video_cross_source_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fx_dir = tmp_path / "fixtures"
            fx_dir.mkdir()
            (fx_dir / "vidShared01.json").write_text(
                json.dumps(
                    {
                        "title": "Video One",
                        "channel": "Channel A",
                        "duration_seconds": 60,
                        "segments": [
                            {"start": 10, "duration": 5, "text": "Python packaging uses pyproject configuration."},
                            {"start": 20, "duration": 5, "text": "Alpha topic only in video one."},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (fx_dir / "vidShared02.json").write_text(
                json.dumps(
                    {
                        "title": "Video Two",
                        "channel": "Channel B",
                        "duration_seconds": 60,
                        "segments": [
                            {"start": 35, "duration": 5, "text": "Modern python tooling simplifies packaging."},
                            {"start": 50, "duration": 5, "text": "Beta topic only in video two."},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out_dir = tmp_path / "out"
            rc = main(["vidShared01", "vidShared02", "--fixture-dir", str(fx_dir), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)

            cross_text = (out_dir / "cross-video-synthesis.md").read_text(encoding="utf-8")
            self.assertIn("## Shared Topics", cross_text)
            self.assertIn("### `python`", cross_text)
            self.assertIn("[00:10](https://www.youtube.com/watch?v=vidShared01&t=10s)", cross_text)
            self.assertIn("[00:35](https://www.youtube.com/watch?v=vidShared02&t=35s)", cross_text)
            self.assertIn("## Individual Topics", cross_text)

    def test_no_false_shared_topics_and_limited_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fx_dir = tmp_path / "fixtures"
            fx_dir.mkdir()
            (fx_dir / "vidDisj0001.json").write_text(
                json.dumps(
                    {
                        "title": "Disjoint One",
                        "channel": "Channel A",
                        "duration_seconds": 40,
                        "segments": [{"start": 5, "duration": 5, "text": "Astronomy telescopes observe galaxies."}],
                    }
                ),
                encoding="utf-8",
            )
            (fx_dir / "vidDisj0002.json").write_text(
                json.dumps(
                    {
                        "title": "Disjoint Two",
                        "channel": "Channel B",
                        "duration_seconds": 40,
                        "segments": [{"start": 12, "duration": 5, "text": "Culinary sourdough baking requires fermentation."}],
                    }
                ),
                encoding="utf-8",
            )

            out_disjoint = tmp_path / "out_disjoint"
            self.assertEqual(
                main(["vidDisj0001", "vidDisj0002", "--fixture-dir", str(fx_dir), "--out-dir", str(out_disjoint)]),
                0,
            )
            disjoint_cross = (out_disjoint / "cross-video-synthesis.md").read_text(encoding="utf-8")
            self.assertIn("Insufficient evidence: no shared topic appeared in at least two distinct videos.", disjoint_cross)
            self.assertIn("## Individual Topics", disjoint_cross)

            out_single = tmp_path / "out_single"
            self.assertEqual(
                main(["vidDisj0001", "--fixture-dir", str(fx_dir), "--out-dir", str(out_single)]),
                0,
            )
            single_cross = (out_single / "cross-video-synthesis.md").read_text(encoding="utf-8")
            self.assertIn("Limited coverage: only 1 video succeeded", single_cross)


if __name__ == "__main__":
    unittest.main()
