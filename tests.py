#!/usr/bin/env python3
"""Run:  python tests.py     (needs FFmpeg; builds a synthetic video automatically)"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import local_video_clipper as g  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="clipper_tests_"))
VIDEO = TMP / "test_gameplay.mp4"


def dims(p: Path) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout
    w, h = out.strip().split(",")
    return int(w), int(h)


def setUpModule():
    cached = HERE / "test_input" / "test_gameplay.mp4"  # skip the slow audio synthesis if already built
    if cached.exists():
        shutil.copy(cached, VIDEO)
    else:
        subprocess.run([sys.executable, str(HERE / "make_test_video.py"), "--output", str(VIDEO)],
                       check=True, capture_output=True)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class Helpers(unittest.TestCase):
    def test_strip_emoji(self):
        self.assertEqual(g.strip_emoji("Wait for it 👀"), "Wait for it")
        self.assertEqual(g.strip_emoji("That explosion 💥 in VC"), "That explosion in VC")

    def test_wrap_title_no_orphans(self):
        lines = g.wrap_title("THAT EXPLOSION IN VICE CITY", 22)
        self.assertEqual(lines, ["THAT EXPLOSION", "IN VICE CITY"])
        self.assertTrue(all(len(x) <= 22 for x in lines))

    def test_ass_time(self):
        self.assertEqual(g.ass_t(3725.5), "1:02:05.50")

    def test_settings_coercion_and_v1_keys(self):
        s = g.Settings.from_dict({"num_clips": "7", "vertical": "false", "lead_in": "3", "whisper": True, "bogus": 1})
        self.assertEqual((s.num_clips, s.vertical, s.lead_in, s.srt), (7, False, 3.0, True))

    def test_deterministic_titles(self):
        st = g.Settings()
        moment = {"start": 12, "category": "Quick cuts"}
        a = g.make_titles("Science experiments", moment, st, [])
        self.assertEqual(a, g.make_titles("Science experiments", moment, st, []))
        self.assertEqual(a[0], "Science experiments · 00:12")
        self.assertEqual(g.default_hashtags(st), "#Shorts #Clips")

    def test_llm_failure_falls_back(self):
        st = g.Settings(llm_model="nope", llm_url="http://127.0.0.1:9")
        title, _ = g.make_titles("Interview", {"start": 0}, st, [(0.3, 2.0, "The curriculum is changing.")])
        self.assertEqual(title, "“The curriculum is changing.”")

    def test_dashboard_cannot_share_an_occupied_port(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as existing:
            with self.assertRaises(OSError):
                g.DashboardServer(existing.server_address, BaseHTTPRequestHandler).server_close()


class YouTube(unittest.TestCase):
    VIDEO_ID = "aBc_DE-fG12"

    def test_single_video_only(self):
        for url in (f"https://www.youtube.com/watch?v={self.VIDEO_ID}&list=PL123",
                    f"youtu.be/{self.VIDEO_ID}?si=share", f"https://m.youtube.com/shorts/{self.VIDEO_ID}"):
            self.assertEqual(g.youtube_video_id(url), self.VIDEO_ID)
        for url in ("https://youtube.com/playlist?list=PL123", "https://youtube.com.example/watch?v=" + self.VIDEO_ID,
                    "https://youtube.com@127.0.0.1/watch?v=" + self.VIDEO_ID):
            with self.assertRaises(ValueError):
                g.youtube_video_id(url)

    def test_download_is_committed_only_after_success(self):
        out = TMP / "youtube"
        real_run = subprocess.run

        def fake_download(cmd, **kwargs):
            if cmd[0] == "ffprobe":
                return real_run(cmd, **kwargs)
            self.assertEqual(cmd[-1], g.youtube_watch_url(self.VIDEO_ID))
            self.assertIn("--no-playlist", cmd)
            shutil.copy(VIDEO, Path(kwargs["cwd"]) / "source.mp4")
            return subprocess.CompletedProcess(cmd, 1 if fail else 0, "", "test download failed" if fail else "")

        with patch.object(g.importlib.util, "find_spec", return_value=True), patch.object(g.subprocess, "run", side_effect=fake_download):
            fail = True
            with self.assertRaisesRegex(RuntimeError, "test download failed"):
                g.fetch_youtube(self.VIDEO_ID, out)
            self.assertFalse(list((out / ".cache" / "youtube").glob("*.mp4")))
            fail = False
            src = g.fetch_youtube(self.VIDEO_ID, out)
            self.assertTrue(src.is_file())
            fail = True
            self.assertEqual(g.fetch_youtube(self.VIDEO_ID, out), src)


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = g.probe_video(VIDEO)
        cls.energy = g.audio_energy_series(VIDEO)
        cls.cands = g.score_windows(cls.info["duration"], cls.energy, [], clip_len=20, lead_in=5)

    def test_energy_is_half_second_slices(self):
        self.assertAlmostEqual(self.energy[1][0] - self.energy[0][0], 0.5, places=1)
        self.assertTrue(all(0 <= v <= 1 for _, v in self.energy))

    def test_finds_the_three_bursts(self):
        picked = g.pick_top(self.cands, 3)
        peaks = sorted(c["peak_time"] for c in picked)
        for got, want in zip(peaks, (20, 50, 75)):
            self.assertAlmostEqual(got, want, delta=3)

    def test_lead_in_is_respected(self):  # v1 ignored --lead-in
        for lead in (2.0, 8.0):
            cs = g.score_windows(self.info["duration"], self.energy, [], clip_len=20, lead_in=lead)
            c = next(x for x in cs if 40 < x["peak_time"] < 60)  # mid-video: start isn't clamped by the edges
            self.assertAlmostEqual(c["peak_time"] - c["start"], lead, delta=0.6)

    def test_no_overlap(self):
        picked = g.pick_top(self.cands, 5)
        for a in picked:
            for b in picked:
                if a is not b:
                    self.assertTrue(a["end"] <= b["start"] + 2 or a["start"] >= b["end"] - 2)

    def test_adaptive_bounds(self):
        c = dict(g.pick_top(self.cands, 1)[0])
        g.adapt_bounds(c, self.energy, self.info["duration"], 5.0, 10.0, 45.0)
        self.assertTrue(10 <= c["end"] - c["start"] <= 45)

    def test_scene_only_scoring_without_audio(self):
        c = g.score_windows(60, [], [10, 11, 12, 13, 14, 15], clip_len=20)
        self.assertTrue(c and c[0]["scenes"] >= 5)

    def test_classify(self):
        self.assertEqual(g.classify({"scene_rate": 3, "mean_energy": .6}), "Quick cuts")
        self.assertEqual(g.classify({"surge": .9, "mean_energy": .2}), "Audio peak")
        self.assertEqual(g.classify({"mean_energy": .8}), "High energy")
        self.assertEqual(g.classify({}), "Highlight")

    def test_speech_beats_loud_transitions_and_titles_follow_the_excerpt(self):
        sentence = "Schools will introduce a new national curriculum for students starting next year."
        words = [(35.0 + i * 0.42, 35.39 + i * 0.42, word) for i, word in enumerate(sentence.split())]
        st = g.Settings(clip_length=8)
        with patch.object(g, "analyze_media", return_value=(self.energy, [18, 19, 20, 21])), \
                patch.object(g, "analyze_speech", return_value=words):
            an = g.analyze_file(VIDEO, st, TMP)
        moment, = g.pick_moments(an, st, 3)
        self.assertAlmostEqual(moment["start"], 34.8)
        self.assertLess(moment["end"], 41)
        self.assertEqual(moment["category"], "Dialogue")
        self.assertIn("Schools will introduce a new national curriculum", moment["title"])

    def test_scan_reports_speech_progress_before_ranking(self):
        duration = self.info["duration"]
        updates = []

        def recognize(src, start, length, model, *, on_progress):
            self.assertIsNone(updates[-1][0])  # Model setup has no known percentage.
            on_progress(0.0)
            on_progress(length / 3)
            reached = updates[-1]
            on_progress(length / 4)
            self.assertEqual(updates[-1], reached)
            on_progress(length * .8)
            return []

        with patch.object(g.REP, "prog_fn", side_effect=lambda fraction, detail: updates.append((fraction, detail))), \
                patch.object(g, "analyze_media", return_value=(self.energy, [])), \
                patch.object(g, "transcribe_words", side_effect=recognize):
            g.analyze_file(VIDEO, g.Settings(), TMP / "speech-progress")
        self.assertIn(f"{g.fmt_time(duration / 3)} of {g.fmt_time(duration)}", updates[-3][1])
        self.assertLess(updates[-3][0], updates[-2][0])
        self.assertEqual(updates[-1], (.90, "Ranking highlights…"))

    def test_local_dedup_skips_repeated_text_at_different_timestamps(self):
        repeat = "This battery lasts twice as long as the previous one."
        other = "The screen is bright enough to read in direct sunlight."
        words = [(start + i * .4, start + i * .4 + .36, text)
                 for start, sentence in ((0, repeat), (20, repeat), (40, other))
                 for i, text in enumerate(sentence.split())]
        candidates = [{"start": start, "end": start + 5, "peak_time": start + 1} for start in (0, 20, 40)]
        self.assertEqual([m["start"] for m in g.pick_top(candidates, 3, transcript=words)], [0, 40])
        self.assertEqual(len(g.pick_top(candidates, 3)), 3)

    def test_context_penalty_distinguishes_a_model_chunk_from_a_sentence_boundary(self):
        words = [(i * .32, i * .32 + .27, "word") for i in range(52)]
        context = g.speech_candidates(19, words, g.Settings(clip_length=6))
        neutral = g.speech_candidates(19, words, g.Settings(clip_length=6, prefer_context=False))
        start, middle = sorted(context, key=lambda clip: clip["start"])
        self.assertTrue(start["starts_with_context"])
        self.assertFalse(start["ends_on_phrase"])
        self.assertFalse(middle["starts_with_context"])
        self.assertLess(middle["score"], next(c["score"] for c in neutral if c["start"] == middle["start"]))

    def test_complete_thought_mode_prefers_the_earlier_sentence_end(self):
        topic = ("The pilot program lets students borrow tablets during lessons and measures whether that "
                 "changes their reading results over the course of a full school year.")
        words = [(start + i * step, start + i * step + step * .9, word)
                 for start, step, text in [(0, .4, "Absolutely right."), (1, .8, topic), (23.5, .4, "next " * 30)]
                 for i, word in enumerate(text.split())]
        preferred = min(g.speech_candidates(40, words, g.Settings(clip_length=30)), key=lambda clip: clip["start"])
        neutral = min(g.speech_candidates(40, words, g.Settings(clip_length=30, prefer_context=False)),
                      key=lambda clip: clip["start"])
        self.assertFalse(preferred["starts_with_context"])
        self.assertTrue(preferred["ends_on_phrase"])
        self.assertLess(preferred["end"], 23.5)
        self.assertGreater(neutral["end"], 28)


class HighlightRanking(unittest.TestCase):
    def setUp(self):
        self.analysis = {
            "src": VIDEO, "source_title": "Interview", "source_url": "", "info": {"duration": 60},
            "cands": [
                {"start": 2.0, "end": 12.0, "peak_time": 7.0, "score": .95},
                {"start": 30.0, "end": 40.0, "peak_time": 35.0, "score": .20},
            ],
            "energy": [(7.0, .95), (35.0, .20)], "scenes": [33.0],
            "words": [(3.0, 4.0, "Welcome."), (32.0, 33.0, "Résumé."), (45.0, 46.0, "Outside.")],
        }

    def test_gemini_prioritizes_cited_windows_without_inventing_times(self):
        parts = [{"text": "private reasoning", "thought": True},
                 {"text": '{"ranked_ids":[2,2,99,true,"1"]}'}]
        reply = {"candidates": [{"content": {"parts": parts}}]}
        st = g.Settings(ranking_provider="gemini")
        with patch.object(g.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as send:
            ranked, note = g.rerank_highlights(self.analysis, st, "gemini-test-key")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent")
        self.assertEqual(request.get_header("X-goog-api-key"), "gemini-test-key")
        payload = json.loads(request.data)
        candidate = json.loads(payload["contents"][0]["parts"][0]["text"])["candidates"][1]
        self.assertEqual((candidate["transcript"], candidate["peak_audio_energy"], candidate["scene_cuts"]),
                         ("Résumé.", .20, 1))
        for value in ("Outside.", "gemini-test-key", "Interview", VIDEO.name):
            self.assertNotIn(value, request.data.decode("utf-8"))
        self.assertEqual(note, "Ranked by Gemini.")
        chosen, = g.pick_moments({**self.analysis, "cands": ranked}, st, 1)
        self.assertEqual((chosen["start"], chosen["end"], chosen["ai_rank"]), (30.0, 40.0, 1))
        self.assertNotIn("ai_rank", self.analysis["cands"][1])

    def test_openrouter_uses_free_router_and_accepts_fenced_json(self):
        reply = {"choices": [{"message": {"content": '```json\n{"ranked_ids":[2,1]}\n```'}}]}
        st = g.Settings(ranking_provider="openrouter")
        with patch.dict(g.os.environ, {"OPENROUTER_API_KEY": "router-test-key"}), \
                patch.object(g.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as send:
            ranked, note = g.rerank_highlights(self.analysis, st, "")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer router-test-key")
        self.assertEqual(json.loads(request.data)["model"], "openrouter/free")
        self.assertEqual([c["start"] for c in ranked], [30.0, 2.0])
        self.assertEqual(note, "Ranked by OpenRouter Free.")

    def test_paid_openrouter_models_and_missing_keys_use_local_ranking(self):
        st = g.Settings(ranking_provider="openrouter", ranking_model="provider/paid-model")
        with patch.object(g.urllib.request, "urlopen") as send:
            ranked, note = g.rerank_highlights(self.analysis, st, "test-key")
            self.assertIs(ranked, self.analysis["cands"])
            self.assertIn(":free", note)
            with patch.dict(g.os.environ, {"OPENROUTER_API_KEY": ""}):
                ranked, note = g.rerank_highlights(self.analysis, st, "")
            self.assertIs(ranked, self.analysis["cands"])
            self.assertIn("needs an API key", note)
            send.assert_not_called()

    def test_quota_and_invalid_ranking_use_local_order(self):
        st = g.Settings(ranking_provider="openrouter")
        quota = HTTPError("https://openrouter.ai", 429, "private provider details", {}, io.BytesIO())
        bad_reply = {"choices": [{"message": {"content": '{"ranked_ids":[0,3,"2"]}'}}]}
        with patch.object(g.urllib.request, "urlopen", side_effect=[quota, io.BytesIO(json.dumps(bad_reply).encode())]):
            ranked, note = g.rerank_highlights(self.analysis, st, "test-key")
            self.assertIs(ranked, self.analysis["cands"])
            self.assertIn("quota limit", note)
            self.assertNotIn("private provider details", note)
            ranked, note = g.rerank_highlights(self.analysis, st, "test-key")
            self.assertIs(ranked, self.analysis["cands"])
            self.assertIn("did not return a usable ranking", note)

    def test_provider_repeat_flags_exclude_weaker_picks_from_local_fill(self):
        answer = {"ranked_ids": [2], "duplicate_ids": [1, 2, 99],
                  "reasons": [{"id": 2, "reason": "Clear conclusion from the excerpt."}]}
        reply = {"choices": [{"message": {"content": json.dumps(answer)}}]}
        st = g.Settings(ranking_provider="openrouter")
        with patch.object(g.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
            ranked, _ = g.rerank_highlights(self.analysis, st, "test-key")
        pick, = ranked
        self.assertEqual(pick["start"], 30)
        self.assertEqual(pick["ai_reason"], "Clear conclusion from the excerpt.")

    def test_cloud_shortlist_covers_the_end_even_if_earlier_clips_score_higher(self):
        analysis = dict(self.analysis, info={"duration": 1000}, cands=[
            {"start": start, "end": start + 6, "peak_time": start + 2, "score": 1 - start / 2000}
            for start in range(0, 995, 10)])
        request = patch.object(g, "request_highlight_order", return_value=([1], {}, set()))
        with request as order:
            g.rerank_highlights(analysis, g.Settings(ranking_provider="gemini"), "test-key")
        windows = order.call_args.args[3]
        self.assertLessEqual(len(windows), 36)
        self.assertEqual(max(window["start"] for window in windows), 940)


class PublishingCopy(unittest.TestCase):
    COPY = {"youtube_title": "Why schools are testing tablets",
            "youtube_description": "A classroom pilot compares reading results.\n\nThe clip explains the setup.",
            "social_caption": "How would you test a tablet policy?\n#Schools"}

    def setUp(self):
        self.moment = {"source": str(VIDEO), "source_title": "Interview", "title": "Keep this hook",
                       "start": 10.0, "end": 14.0, "score": .7, "category": "Dialogue", "caption_cues": []}
        render = patch.object(g, "make_clip", side_effect=lambda src, clip, out, *_: out.write_bytes(b"rendered"))
        render.start()
        self.addCleanup(render.stop)

    def test_gemini_receives_the_final_clip_text_and_generates_all_three_fields(self):
        out = TMP / "publishing_gemini"
        words = [(1, 2, "Before."), (10, 11, "Uncorrected."), (14.5, 15, "After.")]
        clip = dict(self.moment, source_url="https://www.youtube.com/watch?v=aBcDE-fG12",
                    caption_cues=g.clip_caption_cues(words, 10, 14, {"10000-11000": "Corrected\nwording."}))
        reply = {"candidates": [{"content": {"parts": [{"text": json.dumps(self.COPY)}]}}]}
        st = g.Settings(ranking_provider="gemini", ranking_model="models/gemini-flash", encoder="cpu", thumbs=False)
        with patch.object(g.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as send:
            result, = g.export_moments([clip], st, out, metadata_key="test-key")
        request = send.call_args.args[0]
        self.assertIn("/models/gemini-flash:generateContent", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        context = json.loads(json.loads(request.data)["contents"][0]["parts"][0]["text"])
        self.assertEqual(context["transcript"], "Corrected wording.")
        self.assertNotIn(str(VIDEO), request.data.decode())
        self.assertEqual(result["title"], "Keep this hook")
        self.assertEqual(result["metadata_provider"], "Gemini")
        self.assertEqual(result["caption"], self.COPY["social_caption"])
        self.assertTrue(result["youtube_description"].startswith(self.COPY["youtube_description"]))
        self.assertIn(clip["source_url"], result["youtube_description"])
        text = (out / result["caption_file"]).read_text(encoding="utf-8")
        vault = (out / "index.html").read_text(encoding="utf-8")
        for field, label in g.PUBLISHING_FIELDS.items():
            self.assertIn(f"{label}:\n{result[field]}", text)
            self.assertIn(f"COPY {label.upper()}", vault)

    def test_publishing_without_cached_speech_uses_corrected_parts_in_export_order(self):
        out = TMP / "publishing_parts"
        clip = dict(self.moment, start=10.0, end=22.0, ranges=[{"start": 20.0, "end": 22.0},
                    {"start": 10.0, "end": 12.0}], caption_edits={"10000-11000": "Corrected\nwording."})
        del clip["caption_cues"]
        st = g.Settings(metadata_provider="openrouter", encoder="cpu", thumbs=False)
        rendered = out / "test_gameplay_clip01_00-20.mp4"

        def transcribe(src, start, length, model):
            self.assertTrue(rendered.is_file())
            self.assertEqual(src, VIDEO)
            self.assertEqual(length, 2.0)
            text = {10.0: "Uncorrected.", 20.0: "Later."}[start]
            return [(0.0, 1.0, text)]

        with patch.object(g, "transcribe_words", side_effect=transcribe) as listen, \
                patch.object(g, "request_publishing_copy", return_value=self.COPY) as write:
            result, = g.export_moments([clip], st, out, metadata_key="test-key")
        self.assertEqual(listen.call_count, 2)
        self.assertEqual(write.call_args.args[3]["transcript"], "Later. Corrected wording.")
        self.assertEqual(result["length"], 4.0)

    def test_openrouter_quota_keeps_mp4_and_supplies_local_copy_for_remaining_clips(self):
        out = TMP / "publishing_openrouter"
        st = g.Settings(metadata_provider="openrouter", metadata_model="example/model:free", jobs=1,
                        encoder="cpu", thumbs=False)
        quota = HTTPError("https://openrouter.ai", 429, "private provider details", {}, io.BytesIO())
        with patch.dict(g.os.environ, {"OPENROUTER_API_KEY": "router-test-key"}), \
                patch.object(g.urllib.request, "urlopen", side_effect=quota) as send:
            results = g.export_moments([self.moment, dict(self.moment, start=20, end=24)], st, out)
        send.assert_called_once()
        request = send.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer router-test-key")
        self.assertEqual(json.loads(request.data)["model"], "example/model:free")
        for result in results:
            self.assertTrue(Path(result["path"]).is_file())
            self.assertEqual(result["metadata_provider"], "Local")
            self.assertIn("quota limit", result["metadata_note"])
            self.assertNotIn("private provider details", result["metadata_note"])
            self.assertTrue((out / result["caption_file"]).is_file())


class Captions(unittest.TestCase):
    WORDS = [(0.2, 0.6, "Oh"), (0.6, 0.9, "no"), (0.9, 1.4, "run!"), (2.0, 2.4, "dead"), (2.4, 2.8, "bro")]

    def test_ass_has_all_layers(self):
        ass = g.build_ass(1080, 1920, 20, "Big title", "HYPE 90 // IMPACT", "@me", self.WORDS, True)
        for style in ("Title,", "Badge,", "WM,", "Bar,", "Cap,"):
            self.assertIn(style, ass.split("[Events]")[1])
        events = [line for line in ass.splitlines() if line.startswith("Dialogue: 2,")]
        self.assertEqual(len(events), len(self.WORDS))
        self.assertIn(r"\pos(540,1421)", events[0])
        self.assertIn(r"\t(0,150,\fscx100\fscy100)", events[0])
        self.assertIn("}Oh{", events[0])
        self.assertIn("}no{", events[1])

    def test_word_grouping_and_srt(self):
        chunks = g.group_words(self.WORDS)
        self.assertEqual([len(c) for c in chunks], [3, 2])
        self.assertIn("00:00:02,000 --> 00:00:02,800", g.words_to_srt(self.WORDS))

    def test_braces_are_escaped(self):
        self.assertNotIn("{evil}", g.build_ass(1080, 1920, 5, "x {evil}", "", "", None, False))

    def test_edited_cue_keeps_its_id_across_trims_and_uses_the_same_lines_in_both_formats(self):
        first = g.clip_caption_cues(self.WORDS, 0, 3, {})[0]
        text = "Stop {here}\nGo left"
        cues = g.clip_caption_cues(self.WORDS, .35, 2.2, {first["id"]: text})
        self.assertEqual((cues[0]["id"], cues[0]["start"], cues[0]["text"]), (first["id"], 0, text))
        self.assertIn("00:00:00,000 --> 00:00:01,050\n" + text, g.cues_to_srt(cues))
        ass = g.build_ass(1080, 1920, 1.85, caption_style="static", caption_cues=cues)
        self.assertIn(r"Stop \{here\}\NGo left", ass)
        ass_pop = g.build_ass(1080, 1920, 1.85, caption_cues=cues)
        self.assertIn(r"\NGo", ass_pop)

    def test_saved_correction_preserves_neighbors_if_a_new_model_regroups_the_words(self):
        words = [(1.8, 1.92, "Before"), (2.1, 2.25, "umm"), (2.4, 2.62, "wrong"), (2.92, 3.18, "After.")]
        cues = g.clip_caption_cues(words, 0, 4, {"2000-2850": "Corrected"})
        self.assertEqual([cue["text"] for cue in cues], ["Before", "Corrected", "After."])
        self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(cues, cues[1:])))


class StudioClips(unittest.TestCase):
    def test_prompt_finds_a_sparse_passage_outside_the_original_scan(self):
        words = [(index * .45, index * .45 + .36, "Opening") for index in range(16)]
        words += [(78.2, 78.6, "Launch"), (78.65, 79.15, "delays.")]
        st = g.Settings(clip_length=10, num_clips=1)
        self.assertTrue(all(pick["end"] < 78 for pick in g.speech_candidates(90, words, st)))
        match, *_ = g.prompt_windows(90, words, st, "Find clips about the launch delay")
        self.assertLessEqual(match["start"], 78.2)
        self.assertGreaterEqual(match["end"], 79.15)
        self.assertIn("Launch delays.", match["prompt_excerpt"])
        self.assertGreater(match["prompt_score"], 0)

    def test_prompt_finds_words_past_the_clip_length_in_unbroken_speech(self):
        words = [(i * .75, i * .75 + .4, "Cassini" if i == 25 else "Word") for i in range(35)]
        match = g.prompt_windows(30, words, g.Settings(clip_length=10), "Cassini")[0]
        self.assertLessEqual(match["start"], words[25][0])
        self.assertGreaterEqual(match["end"], words[25][1])
        self.assertIn("Cassini", match["prompt_excerpt"])

    def test_project_ranges_preserve_order_and_remap_corrections(self):
        raw = {"ranges": [{"start": 6, "end": 7.3}, {"start": .6, "end": 1.7}],
               "title": "Edited title", "selected": False, "caption_edits": {"6200-6700": "Corrected"}}
        moment = g.editor_clip(raw, {"id": "0-9000"}, 9)
        self.assertEqual((moment["start"], moment["end"], moment["length"]), (.6, 7.3, 2.4))
        self.assertFalse(moment["selected"])
        project = {"id": "01", "format": 1, "analysis": {"moments": [moment]}}
        g.save_project(TMP / "studio_projects", project)
        saved, = g.read_project(TMP / "studio_projects" / "01.json")["analysis"]["moments"]
        self.assertEqual(saved["ranges"], raw["ranges"])
        words = [(.8, 1.2, "Earlier."), (2.9, 3.4, "Removed."), (6.2, 6.7, "Later.")]
        cues = g.caption_cues_for_clip(words, saved)
        self.assertEqual([(cue["start"], cue["text"]) for cue in cues], [(.2, "Corrected"), (1.5, "Earlier.")])
        self.assertNotIn("Removed", g.cues_to_srt(cues))
        with self.assertRaisesRegex(ValueError, "overlap"):
            g.editor_clip({"ranges": [{"start": 4, "end": 6}, {"start": 3, "end": 5}]}, moment, 9)
        legacy = g.editor_clip({"start": 0, "end": 3}, moment, 9)
        self.assertNotIn("ranges", legacy)

    def test_saved_caption_is_trimmed_on_both_sides_of_a_removed_passage(self):
        moment = {"ranges": [{"start": 0, "end": .5}, {"start": 1.5, "end": 2}],
                  "caption_edits": {"0-2000": "First cut this last"}}
        cues = g.caption_cues_for_clip([], moment)
        self.assertEqual([(cue["start"], cue["end"], cue["text"]) for cue in cues],
                         [(0, .5, "First"), (.5, 1.0, "last")])

    def test_speaker_selection_changes_after_sustained_mouth_motion(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional OpenCV dependency is unavailable")
        still = np.zeros((40, 40), dtype=np.float32)
        talking = still.copy()
        talking[23:35, 10:30] = 100
        samples = [(i * .125, False, [((.10, .2, .20, .20), still),
                                     ((.70, .2, .20, .20), talking if i % 2 else still)]) for i in range(6)]
        centers = [center for _, center, _ in g.speaker_positions(samples)]
        self.assertAlmostEqual(centers[1], .20)
        self.assertAlmostEqual(centers[-1], .80)


class EndToEnd(unittest.TestCase):
    def _moment(self, st: g.Settings, out: Path):
        an = g.analyze_file(VIDEO, st, out)
        return g.pick_moments(an, st, 1)

    def test_layouts_and_dimensions(self):
        for layout, vertical, want in (("blur", True, (1080, 1920)), ("crop", True, (1080, 1920)),
                                       ("fit", True, (1080, 1920)), ("blur", False, (1920, 1080))):
            with self.subTest(layout=layout, vertical=vertical):
                out = TMP / f"out_{layout}_{vertical}"
                st = g.Settings(clip_length=8, layout=layout, vertical=vertical, jobs=1, speech_analysis=False)
                res = g.export_moments(self._moment(st, out), st, out)
                self.assertEqual(len(res), 1)
                self.assertEqual(dims(Path(res[0]["path"])), want)
                self.assertTrue((out / res[0]["caption_file"]).exists())
                self.assertTrue((out / "index.html").exists())
                self.assertTrue(res[0]["thumb"] and (out / res[0]["thumb"]).exists())

    def test_auto_frame_renders_single_subject_crops_and_full_width_in_one_clip(self):
        src, preview = TMP / "two_colors.mp4", TMP / "auto_preview.mp4"
        colors = "color=red:s=160x180:r=15:d=3[a];color=blue:s=160x180:r=15:d=3[b];[a][b]hstack"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", colors, "-c:v", "libx264", str(src)], check=True)
        st = g.Settings(layout="auto", fades=False, progress_bar=False, loudnorm=False)
        with patch.object(g, "auto_frame_crops", return_value=[(0, 1, 0), (2, 3, 220)]):
            g.make_clip(src, {"start": 0, "end": 3}, preview, st, "libx264", preview=True)
        self.assertEqual(dims(preview), (540, 960))
        for at, expected in ((.5, (0, 0)), (1.5, (0, 2)), (2.5, (2, 2))):
            frame = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(preview),
                                             "-frames:v", "1", "-pix_fmt", "rgb24", "-c:v", "rawvideo", "-threads", "1",
                                             "-f", "rawvideo", "-"])
            pixels = [frame[i:i + 3] for i in ((480 * 540 + x) * 3 for x in (80, 460))]
            self.assertTrue(all(pixel[channel] > 200 and pixel[2 - channel] < 50
                                for pixel, channel in zip(pixels, expected)), (at, pixels))

    def test_follow_speaker_renders_a_smoothed_pan(self):
        src, preview = TMP / "speaker_colors.mp4", TMP / "speaker_preview.mp4"
        colors = "color=red:s=160x180:r=30:d=3[a];color=blue:s=160x180:r=30:d=3[b];[a][b]hstack"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", colors, "-c:v", "libx264", str(src)], check=True)
        st = g.Settings(layout="follow", titles=False, fades=False, progress_bar=False, loudnorm=False)
        track = ((0, .16, False), (1, .16, False), (2, .84, False))
        with patch.object(g, "speaker_track", return_value=track):
            g.make_clip(src, {"start": 0, "end": 3}, preview, st, "libx264", preview=True)
        for at, expected in ((.5, (0, 0)), (1.5, (0, 2)), (2.5, (2, 2))):
            frame = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(preview),
                                             "-frames:v", "1", "-pix_fmt", "rgb24", "-c:v", "rawvideo", "-threads", "1",
                                             "-f", "rawvideo", "-"])
            pixels = [frame[i:i + 3] for i in ((480 * 540 + x) * 3 for x in (80, 460))]
            self.assertTrue(all(pixel[channel] > 200 and pixel[2 - channel] < 50
                                for pixel, channel in zip(pixels, expected)), (at, pixels))

    def test_reordered_ranges_join_matching_video_audio_and_subtitles(self):
        src, preview, out = TMP / "ordered.mp4", TMP / "ordered_preview.mp4", TMP / "ordered_output"
        video = ("color=red:s=320x180:r=30:d=2[r];color=green:s=320x180:r=30:d=2[g];"
                 "color=blue:s=320x180:r=30:d=2[b];[r][g][b]concat=n=3:v=1:a=0")
        audio = ("sine=frequency=440:duration=2[r];sine=frequency=550:duration=2[g];"
                 "sine=frequency=660:duration=2[b];[r][g][b]concat=n=3:v=0:a=1")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", video, "-f", "lavfi", "-i", audio,
                        "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
        raw = {"ranges": [{"start": 4.1, "end": 5.318}, {"start": .16, "end": 1.642}]}
        moment = g.editor_clip(raw, {"source": str(src), "score": 1}, 6)
        words = [(.36, .7, "Red."), (2.2, 3.3, "Green."), (4.2, 4.6, "Blue.")]
        moment["caption_cues"] = g.caption_cues_for_clip(words, moment)
        st = g.Settings(encoder="cpu", layout="crop", titles=False, fades=False, progress_bar=False,
                        loudnorm=False, thumbs=False, srt=True)
        g.make_clip(src, moment, preview, st, "libx264", preview=True)
        result, = g.export_moments([moment], st, out)
        for path in (preview, Path(result["path"])):
            self.assertAlmostEqual(g.probe_video(path)["duration"], 2.7, delta=.034)
            for at, channel, expected_tone in ((.3, 2, 660), (1.4, 0, 440)):
                frame = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(path),
                                                 "-frames:v", "1", "-vf", "scale=2:2", "-pix_fmt", "rgb24",
                                                 "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "-"])
                self.assertGreater(frame[channel], 200)
                self.assertLess(frame[2 - channel], 50)
                audio = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(path),
                                                 "-t", "0.15", "-vn", "-ar", "8000", "-f", "s16le", "-"])
                samples = memoryview(audio).cast("h")
                crossings = sum(a <= 0 < b for a, b in zip(samples, samples[1:]))
                self.assertAlmostEqual(crossings / (len(samples) / 8000), expected_tone, delta=15)
        srt = (out / result["srt_file"]).read_text()
        self.assertIn("00:00:00,100 --> 00:00:00,500\nBlue.", srt)
        self.assertIn("00:00:01,418 --> 00:00:01,758\nRed.", srt)
        self.assertNotIn("Green", srt)

    def test_short_parts_keep_the_frame_held_at_each_cut(self):
        src = TMP / "sparse_frames.mp4"
        video = "color=red:s=320x180:r=1:d=2[r];color=blue:s=320x180:r=1:d=2[b];[r][b]concat=n=2:v=1:a=0"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", video, "-c:v", "libx264", str(src)], check=True)
        st = g.Settings(layout="crop", titles=False, fades=False, progress_bar=False)
        parts = [{"start": 3.6, "end": 3.8}, {"start": 1.7, "end": 1.86}]
        for ranges, channels in ((parts[:1], [2] * 6), (parts, [2] * 6 + [0] * 5)):
            with self.subTest(parts=ranges):
                preview = TMP / f"sparse_preview_{len(ranges)}.mp4"
                g.make_clip(src, {"ranges": ranges}, preview, st, "libx264", preview=True)
                frames = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(preview), "-vf", "scale=2:2",
                                                  "-pix_fmt", "rgb24", "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "-"])
                pixels = [frames[i:i + 3] for i in range(0, len(frames), 12)]
                self.assertEqual(len(pixels), len(channels))
                for pixel, channel in zip(pixels, channels):
                    self.assertGreater(pixel[channel], 200)
                    self.assertLess(pixel[2 - channel], 50)

    def test_resume_skips_existing(self):
        out = TMP / "out_resume"
        st = g.Settings(clip_length=8, jobs=1, resume=True, speech_analysis=False)
        ms = self._moment(st, out)
        r1 = g.export_moments([dict(m) for m in ms], st, out)
        mtime = Path(r1[0]["path"]).stat().st_mtime_ns
        r2 = g.export_moments([dict(m) for m in ms], st, out)
        self.assertEqual(mtime, Path(r2[0]["path"]).stat().st_mtime_ns)

    def test_cache_reuse(self):
        out = TMP / "out_cache"
        st = g.Settings(clip_length=8, speech_analysis=False)
        g.analyze_file(VIDEO, st, out)
        self.assertTrue(list((out / ".cache").glob("*.json")))
        logs = []
        old = g.REP.msg_fn
        g.REP.msg_fn = logs.append
        try:
            g.analyze_file(VIDEO, st, out)
        finally:
            g.REP.msg_fn = old
        self.assertTrue(any("cached" in x for x in logs))

    def test_global_top_across_folder(self):
        folder = TMP / "folder"
        folder.mkdir()
        shutil.copy(VIDEO, folder / "a.mp4")
        shutil.copy(VIDEO, folder / "b.mp4")
        out = TMP / "out_global"
        st = g.Settings(clip_length=8, global_top=2, jobs=2, speech_analysis=False)
        res = g.run_pipeline(folder, st, out)
        self.assertEqual(len(res), 2)

    def test_cli_flag_overrides_config(self):
        cfg = TMP / "cfg.json"
        cfg.write_text(json.dumps({"num_clips": 3, "clip_length": 20, "whisper": False, "speech_analysis": False}))
        lines = []
        old = g.REP.msg_fn
        g.REP.msg_fn = lines.append
        try:
            g.main([str(VIDEO), "--dry-run", "--config", str(cfg), "--num-clips", "1", "-o", str(TMP / "o_cfg")])
            n_cli = sum("score" in x for x in lines)
            lines.clear()
            g.main([str(VIDEO), "--dry-run", "--config", str(cfg), "-o", str(TMP / "o_cfg")])
            n_cfg = sum("score" in x for x in lines)
        finally:
            g.REP.msg_fn = old
        self.assertEqual((n_cli, n_cfg), (1, 3))

    def test_title_with_emoji_and_quotes_does_not_break_ffmpeg(self):
        out = TMP / "out_weird"
        st = g.Settings(clip_length=8, jobs=1, speech_analysis=False, captions=True, srt=True)
        ms = self._moment(st, out)
        ms[0]["title"] = "It's 100% \"insane\": wait 👀 [now]"
        start = ms[0]["start"]
        timed_words = [(start + a, start + b, text) for a, b, text in Captions.WORDS]
        g.speech_cache_path(VIDEO, out / ".cache", st.whisper_model).write_text(json.dumps(timed_words), encoding="utf-8")
        with patch.object(g, "transcribe_words") as transcribe:
            res = g.export_moments(ms, st, out)
            transcribe.assert_not_called()
        self.assertEqual(len(res), 1)
        self.assertIn("00:00:00,200 --> 00:00:01,400", (out / res[0]["srt_file"]).read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
