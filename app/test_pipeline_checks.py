"""Unit tests (no server, no models) for script validation, book structure,
review batching and evidence, persona inputs, chunk identity, render
bookkeeping and export blocking.

Run from app/: python -m unittest test_pipeline_checks
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

import character_guide
import generate_personas
import generate_script
import project
import review_script
import ru_stress
import tts
from book_structure import HEADING, SCENE_BREAK, split_book, structure_entry
from script_check import carry_field, coverage_problems, entry_problems, locate_passage


class FakeClient:
    """OpenAI-like client; reply(messages) returns (content, finish_reason)."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        content, finish = self.reply(kw["messages"])
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content=content), finish_reason=finish)
        return types.SimpleNamespace(choices=[choice], usage=None)


def _entries(*texts):
    return [{"speaker": "NARRATOR", "text": t, "instruct": "n"} for t in texts]


def _source(messages):
    return messages[-1]["content"].split("SOURCE TEXT:", 1)[1].strip()


class ScriptCheckTests(unittest.TestCase):
    SRC = "The first sentence is here. The second sentence is there."

    def test_faithful_split_is_accepted(self):
        self.assertEqual(coverage_problems(self.SRC, _entries("The first sentence is here.",
                                                              "The second sentence is there.")), [])

    def test_lost_sentence_is_rejected(self):
        self.assertTrue(coverage_problems(self.SRC, _entries("The first sentence is here.")))

    def test_same_length_different_words_are_rejected(self):
        self.assertTrue(coverage_problems(self.SRC, _entries("Some other words stand here now. And more of them appear.")))

    def test_repeated_entry_is_rejected(self):
        self.assertTrue(coverage_problems(self.SRC, _entries("The first sentence is here.", "The first sentence is here.",
                                                             "The second sentence is there.")))

    def test_locate_passage_finds_the_source_range(self):
        source = "Before text. The first sentence is here. After text."
        start, end = locate_passage(source, _entries("The first sentence is here."))
        self.assertEqual(source[start:end], "The first sentence is here")
        self.assertIsNone(locate_passage(source, _entries("Nothing like the source at all.")))

    def test_carry_field_follows_the_words(self):
        original = [dict(e, src=i) for i, e in enumerate(_entries("Alpha beta gamma.", "Delta epsilon."))]
        new = carry_field(original, _entries("Alpha beta", "gamma. Delta", "epsilon."), "src")
        self.assertEqual([e["src"] for e in new], [0, 0, 1])

    def test_missing_field_is_reported(self):
        self.assertTrue(entry_problems([{"speaker": "NARRATOR", "instruct": "n"}]))
        self.assertEqual(entry_problems(_entries("x")), [])


class BookStructureTests(unittest.TestCase):
    def test_scene_breaks_and_headings(self):
        book = "Chapter 1\n\nText one.\n\n* * *\n\nText two.\n\nIV\n\nPart of the crowd left."
        self.assertEqual(split_book(book), [(HEADING, "Chapter 1"), ("text", "Text one."), (SCENE_BREAK, None),
                                            ("text", "Text two."), (HEADING, "IV"), ("text", "Part of the crowd left.")])

    def test_dialogue_line_is_not_a_heading(self):
        self.assertEqual([k for k, _ in split_book("– Chapter one, he said")], ["text"])


class ScriptGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        # Raw replies are logged to ../logs next to the module file.
        patcher = mock.patch.object(generate_script, "__file__",
                                    os.path.join(self.tmp, "app", "generate_script.py"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cut_off_reply_is_never_accepted(self):
        client = FakeClient(lambda m: ('[{"speaker": "NARRATOR", "text": "One.", "instruct": "n"}, {"sp', "length"))
        with self.assertRaises(generate_script.ChunkRejected):
            generate_script.process_chunk(client, "m", "One. Two.", 1, 1, max_retries=1)
        self.assertEqual(client.calls, 2)

    def test_previous_source_text_is_in_the_prompt(self):
        prompts = []

        def reply(messages):
            prompts.append(messages[-1]["content"])
            return json.dumps(_entries(_source(messages))), "stop"
        generate_script.process_chunk(FakeClient(reply), "m", "Next part.", 2, 3,
                                      previous_source="Earlier dialogue line.")
        self.assertIn("SOURCE TEXT JUST BEFORE THIS PART", prompts[0])
        self.assertIn("Earlier dialogue line.", prompts[0].split("SOURCE TEXT:")[0])

    def test_rejected_chunk_is_retried_in_halves(self):
        chunk = "\n\n".join(f"Paragraph {i} has several words in it." for i in range(4))

        def reply(messages):
            paras = _source(messages).split("\n\n")
            if len(paras) > 2:  # the whole chunk: one paragraph goes missing
                paras = paras[:-1]
            return json.dumps(_entries(*paras)), "stop"
        out = generate_script.generate_chunk_entries(FakeClient(reply), "m", chunk, 1, 1, max_retries=0)
        self.assertEqual(" ".join(e["text"] for e in out).split(), chunk.split())


class CharacterGuideTests(unittest.TestCase):
    def test_failed_section_is_not_marked_done(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "character_guide.json")
        book = "Some text. " * 20
        args = (book, generate_script.split_into_chunks, generate_script.clean_json_string)
        with mock.patch.object(character_guide, "GUIDE_PATH", path):
            with self.assertRaises(character_guide.GuideSectionFailed):
                character_guide.build_character_guide(FakeClient(lambda m: ("not json", "stop")), "m", *args)
            self.assertFalse(os.path.exists(path))
            good = FakeClient(lambda m: ('[{"label": "ANNA", "gender": "female"}]', "stop"))
            guide = character_guide.build_character_guide(good, "m", *args)
        self.assertEqual((good.calls, [g["label"] for g in guide]), (1, ["ANNA"]))


class ReviewTests(unittest.TestCase):
    def test_batches_stop_at_structure_records(self):
        entries = _entries("a", "b", "c") + [structure_entry(SCENE_BREAK)] + _entries("d")
        self.assertEqual(review_script.plan_review_batches(entries, 2), [(0, 2), (2, 3), (4, 5)])

    def test_review_evidence_has_passage_preceding_text_and_cast(self):
        sources = ["Old chunk text.", "Earlier words here. – Привал! – "
                   "сказал Кеннету "
                   "десятник."]
        batch = [{"speaker": "NARRATOR", "text": "сказал "
                  "Кеннету десятник.",
                  "instruct": "n", "src": 1}]
        guide = [{"label": "КЕННЕТ", "gender": "male", "also_called": []},
                 {"label": "ANNA", "gender": "female", "also_called": []}]
        evidence = review_script.source_evidence(batch, sources, guide)
        self.assertIn("SOURCE PASSAGE OF THIS BATCH", evidence)
        self.assertIn("Earlier words here.", evidence.split("SOURCE PASSAGE")[0])
        self.assertIn("КЕННЕТ", evidence)
        self.assertNotIn("ANNA", evidence)
        self.assertEqual(review_script.source_evidence([dict(batch[0], src=0)], sources, guide), "")

    def test_reply_with_other_words_is_rejected(self):
        original = _entries("Kenneth looked at the valley and smiled.")
        self.assertTrue(review_script.review_problems(original, _entries("Quite other words are standing here.")))
        self.assertEqual(review_script.review_problems(
            original, [{"speaker": "NARRATOR", "text": "Kenneth looked at the valley", "instruct": "n"},
                       {"speaker": "NARRATOR", "text": "and smiled.", "instruct": "n"}]), [])


class PersonaTests(unittest.TestCase):
    def test_guide_names_are_flagged_not_merged(self):
        guide = {"KENNETH": {"label": "KENNETH", "also_called": ["lieutenant"]},
                 "VEL": {"label": "VEL", "also_called": ["sergeant", "lieutenant"]}}
        found = generate_personas.same_person_candidates(["LIEUTENANT", "SERGEANT", "KENNETH", "NARRATOR"], guide)
        self.assertEqual(found, {"LIEUTENANT": ["KENNETH", "VEL"], "SERGEANT": ["VEL"]})

    def test_guide_facts_reach_the_compile_prompt(self):
        prompt = generate_personas._compile_character_prompt(
            {"name": "ANNA", "sample_lines": ["Hello there."]}, None, {"gender": "female", "about": "innkeeper"})
        self.assertIn("innkeeper", prompt)
        self.assertIn("voice_traits", prompt)

    def test_only_stable_traits_become_the_character_style(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        take = os.path.join(root, "take.wav")
        sf.write(take, np.full(2400, 1000, dtype=np.int16), 24000)
        voice_config = {}
        with mock.patch.object(generate_personas, "_design_reference", lambda *a, **k: (take, "Hello there.")):
            ok = generate_personas._save_generated_preview(
                root, None, voice_config, "ANNA", "Female, 30, warm. Usually anxious and fearful.",
                "Hello there.", voice_traits="Female, about 30, warm mid pitch.")
        self.assertTrue(ok)
        self.assertEqual(voice_config["ANNA"]["character_style"], "Female, about 30, warm mid pitch.")
        self.assertIn("fearful", voice_config["ANNA"]["description"])


class RuStressTests(unittest.TestCase):
    """ru_stress.prepare with a fake RUAccent (marks "+" before the stressed vowel)."""

    def setUp(self):
        self.seen = []

    def fake(self, mapping):
        def accentize(text):
            self.seen.append(text)
            for plain, marked in mapping.items():
                text = text.replace(plain, marked)
            return text.replace("…", "")   # RUAccent drops some characters
        return accentize

    def test_plus_becomes_acute_after_vowel_and_yo_is_restored(self):
        out = ru_stress.prepare("Еще немного… Замок.", overrides={},
                                accentize=self.fake({"еще": "ещё", "немного": "немн+ого", "замок": "з+амок"}))
        self.assertEqual(out, "Ещё немно́го… За́мок.")
        self.assertEqual(self.seen, ["еще немного… замок."])   # Title-case words lowercased first

    def test_author_stress_and_approved_names_win(self):
        out = ru_stress.prepare("Ма́стер и Кеннет.", overrides={"кеннет": "К+еннет"},
                                accentize=self.fake({"мастер": "маст+ер", "кеннет": "кенн+ет"}))
        self.assertEqual(out, "Ма́стер и Ке́ннет.")

    def test_bad_override_is_ignored(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "pronunciations.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"Кеннет": "Ке+ннет", "Анна": "А́нна", "Лидия": "Лида"}, f, ensure_ascii=False)
        with contextlib.redirect_stdout(io.StringIO()) as log:   # warnings name the bad entries
            self.assertEqual(ru_stress.load_overrides(path), {"анна": "А́нна"})
        self.assertIn("Ке+ннет", log.getvalue())

    def test_text_without_russian_words_is_unchanged(self):
        self.assertEqual(ru_stress.prepare("OK, 42!", overrides={}, accentize=self.fake({})), "OK, 42!")


class EpubTextTests(unittest.TestCase):
    def test_document_title_is_not_book_text(self):
        import app as app_module
        extractor = app_module._HTMLTextExtractor()
        extractor.feed("<html><head><title>Unknown</title></head><body><p>Глава.</p><p>Текст.</p></body></html>")
        self.assertEqual(extractor.get_text().split(), ["Глава.", "Текст."])


class TTSSettingsTests(unittest.TestCase):
    def _engine(self, **tts_cfg):
        return tts.TTSEngine({"tts": dict({"mode": "local", "language": "Russian",
                                           "russian_clone_engine": "qwen"}, **tts_cfg)})

    def test_clone_instruct_modes(self):
        voice = {"character_style": "Male, low."}
        self.assertEqual(self._engine()._clone_instructs(["Angry."], voice), (["Angry."], "Male, low."))
        self.assertEqual(self._engine(clone_instruct_mode="line_only")._clone_instructs(["Angry."], voice),
                         (["Angry."], ""))
        self.assertEqual(self._engine(clone_instruct_mode="reference_only")._clone_instructs(["Angry."], voice),
                         ([""], ""))

    def test_stress_engine_reads_a_marked_copy(self):
        engine = self._engine(russian_clone_engine="qwen_stress")
        with mock.patch.object(ru_stress, "prepare", lambda text: text + "́"):
            self.assertEqual(engine._clone_tts_text("Да"), "Да́")
        self.assertEqual(self._engine()._clone_tts_text("Да"), "Да")
        self.assertEqual(tts.clone_engine_name({"mode": "local", "language": "Russian"}), "qwen_stress")

    def _lora_batch(self, batch_seed):
        """Run _local_batch_lora on a fake model; returns [(seed, texts, instructs)] per generate call."""
        adapter = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, adapter)
        sf.write(os.path.join(adapter, "ref_sample.wav"), np.zeros(2400, dtype=np.float32), 24000)
        with open(os.path.join(adapter, "training_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"ref_sample_text": "x"}, f)
        voices = {"A": {"adapter_path": adapter, "character_style": "Calm.", "seed": 3},
                  "B": {"adapter_path": adapter, "character_style": "Gruff.", "seed": 3},
                  "C": {"adapter_path": adapter, "character_style": "", "seed": 9}}
        chunks = [{"index": 0, "speaker": "A", "text": "aa", "instruct": "Soft."},
                  {"index": 1, "speaker": "B", "text": "bbb", "instruct": ""},
                  {"index": 2, "speaker": "C", "text": "c", "instruct": "Loud."}]
        calls, seeds = [], []
        model = types.SimpleNamespace(
            _tokenize_texts=lambda texts: [t.replace("<|im_start|>user\n", "").replace("<|im_end|>\n", "")
                                           for t in texts],
            generate_voice_clone=lambda **kw: calls.append(
                (seeds[-1] if seeds else -1, kw["text"], kw.get("instruct_ids"))))
        engine = self._engine()
        engine._lora_prompt_cache[adapter] = [types.SimpleNamespace(ref_code=None, ref_text="")]
        engine._warmup_needed = False

        def run_sub_batch(generate, indices, output_dir, results):
            generate(list(range(len(indices))))
            return 0.0

        import torch
        with (mock.patch.object(engine, "_init_local_lora", lambda path: model),
              mock.patch.object(engine, "_estimate_max_batch_size", lambda *a: 10),
              mock.patch.object(engine, "_run_sub_batch", run_sub_batch),
              mock.patch.object(torch, "manual_seed", seeds.append),
              contextlib.redirect_stdout(io.StringIO())):
            engine._local_batch_lora(chunks, voices, adapter, batch_seed)
        return sorted(calls)

    def test_lora_batch_uses_each_speakers_style_and_seed(self):
        self.assertEqual(self._lora_batch(-1), [
            (3, ["aa", "bbb"], ["Soft. Calm.", "Gruff."]),   # A and B share the adapter and seed
            (9, ["c"], ["Loud."]),
        ])
        self.assertEqual(self._lora_batch(5), [(5, ["c", "aa", "bbb"], ["Loud.", "Soft. Calm.", "Gruff."])])

    def test_clip_at_the_token_ceiling_fails(self):
        engine = self._engine(max_new_tokens=256)   # ~20 s of audio
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out)
        results = {"completed": [], "failed": []}
        engine._save_batch_wav(np.zeros(24000 * 21, dtype=np.float32), 24000, 0, out, results)
        engine._save_batch_wav(np.zeros(24000 * 5, dtype=np.float32), 24000, 1, out, results)
        self.assertEqual((results["completed"], [i for i, _ in results["failed"]]), ([1], [0]))


class GroupingTests(unittest.TestCase):
    def test_scene_break_ends_chunk_and_heading_stands_alone(self):
        entries = ([structure_entry(HEADING, "Chapter 1")] + _entries("End of scene.")
                   + [structure_entry(SCENE_BREAK)] + _entries("Start of scene."))
        chunks = project.group_into_chunks(entries)
        self.assertEqual([(c["text"], c.get("heading"), c.get("scene_break_after")) for c in chunks],
                         [("Chapter 1", True, None), ("End of scene.", None, True), ("Start of scene.", None, None)])

    def test_long_entry_is_split_below_the_limit(self):
        chunks = project.group_into_chunks(_entries("This is a sentence of medium length. " * 30))
        self.assertTrue(all(len(c["text"]) <= project.MAX_CHUNK_CHARS for c in chunks))
        self.assertEqual(" ".join(c["text"] for c in chunks).split(),
                         ("This is a sentence of medium length. " * 30).split())


class _Engine:
    """Writes a short tone for every request; drop_last leaves the last batch item unreported."""
    mode = "local"

    def __init__(self, drop_last=False):
        self.drop_last = drop_last

    def generate_voice(self, text, instruct, speaker, voice_config, output_path):
        sf.write(output_path, np.full(2400, 1000, dtype=np.int16), 24000)
        return True

    def generate_batch(self, chunks, voice_config, output_dir, batch_seed=-1):
        done = chunks[:-1] if self.drop_last else chunks
        for c in done:
            self.generate_voice(c["text"], "", c["speaker"], voice_config,
                                os.path.join(output_dir, f"temp_batch_{c['index']}.wav"))
        return {"completed": [c["index"] for c in done], "failed": []}


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        cfg = os.path.join(self.root, "config.json")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump({"tts": {"mode": "local"}}, f)
        env = mock.patch.dict(os.environ, {"ALEXANDRIA_CONFIG_PATH": cfg})
        env.start()
        self.addCleanup(env.stop)
        with open(os.path.join(self.root, "annotated_script.json"), "w", encoding="utf-8") as f:
            # Different instructs keep the three entries in three chunks.
            json.dump([{"speaker": "NARRATOR", "text": "One.", "instruct": "calm"},
                       {"speaker": "NARRATOR", "text": "Two.", "instruct": "tense"},
                       {"speaker": "A", "text": "Three!", "instruct": ""}], f)
        self.pm = project.ProjectManager(self.root)
        self.pm.engine = _Engine()

    def test_insert_does_not_share_audio_files(self):
        self.pm.load_chunks()
        self.pm.update_chunk(1, {"speaker": "A"})
        for i in range(3):
            self.pm.generate_chunk_audio(i)
        self.pm.insert_chunk(0)
        self.pm.update_chunk(1, {"text": "New.", "speaker": "NARRATOR"})
        self.pm.generate_chunk_audio(1)
        paths = [c["audio_path"] for c in self.pm.load_chunks()]
        self.assertEqual(len(set(paths)), 4)

    def test_max_chunk_chars_comes_from_config(self):
        with open(os.environ["ALEXANDRIA_CONFIG_PATH"], "w", encoding="utf-8") as f:
            json.dump({"tts": {"mode": "local", "max_chunk_chars": 60}}, f)
        with open(self.pm.script_path, "w", encoding="utf-8") as f:
            json.dump(_entries("A sentence of some length here. " * 6), f)
        self.assertTrue(all(len(c["text"]) <= 60 for c in self.pm.load_chunks()))

    def test_render_reports_measured_speed(self):
        self.pm.load_chunks()
        result = self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
        self.assertAlmostEqual(result["audio_seconds"], 0.3, places=2)
        self.assertIn("x real-time", project.throughput_text(result))

    def test_approved_pronunciation_change_makes_only_its_lines_stale(self):
        with open(os.environ["ALEXANDRIA_CONFIG_PATH"], "w", encoding="utf-8") as f:
            json.dump({"tts": {"mode": "local", "language": "Russian", "russian_clone_engine": "qwen_stress"}}, f)
        voices = {"NARRATOR": {"type": "clone", "ref_audio": "x.wav"}, "A": {"type": "clone", "ref_audio": "x.wav"}}
        chunk_a = {"speaker": "A", "text": "Кеннет пришёл.", "instruct": ""}
        chunk_b = {"speaker": "NARRATOR", "text": "Дождь.", "instruct": ""}
        tts_cfg = self.pm._load_tts_config()
        with mock.patch.object(ru_stress, "load_overrides", lambda: {}):
            before = [self.pm.render_signature(c, voices, tts_cfg) for c in (chunk_a, chunk_b)]
        with mock.patch.object(ru_stress, "load_overrides", lambda: {"кеннет": "Ке́ннет"}):
            after = [self.pm.render_signature(c, voices, tts_cfg) for c in (chunk_a, chunk_b)]
        self.assertNotEqual(before[0], after[0])
        self.assertEqual(before[1], after[1])

    def test_unreported_batch_item_is_a_failure_not_a_cancel(self):
        self.pm.load_chunks()
        self.pm.engine = _Engine(drop_last=True)
        result = self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
        self.assertEqual((len(result["completed"]), len(result["failed"]), result["cancelled"]), (2, 1, 0))

    def test_export_is_blocked_by_missing_or_stale_audio(self):
        self.pm.load_chunks()
        self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
        self.assertEqual(self.pm.export_plan()[1], [])
        self.pm.update_chunk(2, {"text": "Changed!"})
        with open(os.path.join(self.root, "voice_config.json"), "w", encoding="utf-8") as f:
            json.dump({"NARRATOR": {"type": "custom", "voice": "Other"}}, f)
        problems = self.pm.export_plan()[1]
        self.assertEqual(sorted(c["id"] for c, _ in problems), [0, 1, 2])
        ok, message = self.pm.merge_audio()
        self.assertFalse(ok)
        self.assertIn("3 of 3 lines", message)


if __name__ == "__main__":
    unittest.main()
