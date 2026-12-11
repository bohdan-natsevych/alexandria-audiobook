"""Unit tests (no server, no models) for script validation, book structure,
review batching and evidence, persona inputs, chunk identity, render
bookkeeping and export blocking.

Run from app/: python -m unittest test_pipeline_checks
"""
import contextlib
import http.server
import io
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import httpx
import numpy as np
import openai
import soundfile as sf

import character_guide
import clip_check
import audiocpp_design
import drama3_tts
import generate_personas
import generate_script
import project
import ref_check
import review_script
import ru_stress
import speaker_checks
import tts
import utils
from book_structure import HEADING, SCENE_BREAK, split_book, structure_entry
import script_check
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
    return messages[1]["content"].split("SOURCE TEXT:", 1)[1].strip()


def _log_next_to(test, module):
    """Point `module`'s raw reply log (../logs next to its file) into a temp dir."""
    tmp = tempfile.mkdtemp()
    test.addCleanup(shutil.rmtree, tmp)
    patcher = mock.patch.object(module, "__file__", os.path.join(tmp, "app", os.path.basename(module.__file__)))
    patcher.start()
    test.addCleanup(patcher.stop)


class ScriptCheckTests(unittest.TestCase):
    SRC = "The first sentence is here. The second sentence is there."

    def test_faithful_split_is_accepted(self):
        self.assertEqual(coverage_problems(self.SRC, _entries("The first sentence is here.",
                                                              "The second sentence is there.")), [])

    def test_lost_sentence_is_rejected(self):
        self.assertTrue(coverage_problems(self.SRC, _entries("The first sentence is here.")))

    def test_same_length_different_words_are_rejected(self):
        self.assertTrue(coverage_problems(self.SRC, _entries("Some other words stand here now. And more of them appear.")))

    # Real lines of a RuLit .txt book: escaped angle brackets, a mistyped entity and an image marker.
    MARKUP_SRC = ("&lt;Дом,&gt;произнёс голос. &lt;Дом,&ggt;произнёс голос.\n"
                  "[Картинка: _4.jpg] \n Керия и Вароника Сюлат разговаривают на языке жестов.")

    def test_html_entities_and_image_markers_are_not_words(self):
        # The LLM writes the decoded text and leaves the marker out; that is a faithful reply.
        self.assertEqual(coverage_problems(self.MARKUP_SRC, _entries(
            "«Дом», произнёс голос.", "«Дом», произнёс голос.",
            "Керия и Вароника Сюлат разговаривают на языке жестов.")), [])
        self.assertEqual(script_check.words("caf&eacute; &#1044;ом"), ["café", "дом"])
        spans = script_check.word_spans(self.MARKUP_SRC)
        self.assertEqual([self.MARKUP_SRC[a:b] for a, b in spans[:4]], ["Дом", "произнёс", "голос", "Дом"])
        self.assertEqual(len(spans), len(script_check.words(self.MARKUP_SRC)))
        self.assertEqual(self.MARKUP_SRC[spans[6][0]:spans[6][1]], "Керия")

    def test_words_glued_across_scripts_or_digits_are_split(self):
        # Real line of a RuLit .txt book: italics were dropped with the spaces around them.
        src = "Главный посылWarhammer 40,000всегда заключался в том, что человечество уничтожало само себя."
        self.assertEqual(coverage_problems(src, _entries(
            "Главный посыл Warhammer 40,000 всегда заключался в том, что человечество уничтожало само себя.")), [])
        self.assertEqual(script_check.words("посылWarhammer 40,000всегда"),
                         ["посыл", "warhammer", "40", "000", "всегда"])
        self.assertEqual([src[a:b] for a, b in script_check.word_spans(src)][1:6],
                         ["посыл", "Warhammer", "40", "000", "всегда"])

    def test_strip_markup_cleans_an_uploaded_text(self):
        self.assertEqual(script_check.strip_markup(self.MARKUP_SRC),
                         "<Дом,>произнёс голос. <Дом, произнёс голос.\n \n Керия и Вароника Сюлат разговаривают на языке жестов.")
        self.assertEqual(script_check.strip_markup("Plain text & more."), "Plain text & more.")

    def test_repeated_entry_is_rejected(self):
        self.assertTrue(coverage_problems(self.SRC, _entries("The first sentence is here.", "The first sentence is here.",
                                                             "The second sentence is there.")))

    # Real passages of a RuLit .txt book. The script kept each speech in the narrator entry
    # and read it again as a short character entry; entries under MIN_PART_WORDS words are
    # only counted in the totals, and 3 extra words of ~80 stay under MAX_EXTRA_SHARE.
    REPEAT_SRC = ("Он вспомнил, как Император провёл рукой в перчатке по развеваемым ветром волосам, убирая их "
                  "со Своего смуглого лица. Ветер теребил гребни на шлемах Громовых Воинов.\n"
                  "– Сагиттар, – произнёс Император голосом, который перекрыл гул брони. Сагиттар, чей шлем "
                  "украшал расправивший крылья орёл, повернулся к своему сеньору:\n"
                  "– Да, да, – Лэнд махнул рукой Кровавому Ангелу замолчать. – Шахты – опасные места, где часто "
                  "происходят утечки природного газа. Даже устойчивые сервиторы могут пострадать.")

    def test_speech_read_twice_as_a_short_entry_is_rejected(self):
        problems = coverage_problems(self.REPEAT_SRC, [
            {"speaker": "NARRATOR", "text": "Он вспомнил, как Император провёл рукой в перчатке по развеваемым "
                                            "ветром волосам, убирая их со Своего смуглого лица. Ветер теребил "
                                            "гребни на шлемах Громовых Воинов. – Сагиттар, – произнёс Император "
                                            "голосом, который перекрыл гул брони."},
            {"speaker": "ИМПЕРАТОР", "text": "Сагиттар,"},
            {"speaker": "NARRATOR", "text": "Сагиттар, чей шлем украшал расправивший крылья орёл, повернулся "
                                            "к своему сеньору:"},
            {"speaker": "NARRATOR", "text": "Да, да, – Лэнд махнул рукой Кровавому Ангелу замолчать."},
            {"speaker": "ЛЭНД", "text": "Да, да,"},
            {"speaker": "ЛЭНД", "text": "Шахты – опасные места, где часто происходят утечки природного газа. "
                                        "Даже устойчивые сервиторы могут пострадать."}])
        self.assertEqual(problems, ["words read twice (the source has them once): 'Сагиттар,'",
                                    "words read twice (the source has them once): 'Да, да,'"])

    def test_repetition_the_source_has_and_changed_short_entries_pass(self):
        src = ("– Дом! Дом! – Ему было много лет, и он помнил каждый из этих долгих лет службы на Марсе. "
               "– 40! – крикнул он.")
        self.assertEqual(coverage_problems(src, [
            {"speaker": "ЖРЕЦ", "text": "Дом!"}, {"speaker": "ЖРЕЦ", "text": "Дом!"},
            {"speaker": "NARRATOR", "text": "Ему было много лет, и он помнил каждый из этих долгих лет "
                                            "службы на Марсе."},
            {"speaker": "ЖРЕЦ", "text": "Сорок!"}, {"speaker": "NARRATOR", "text": "крикнул он."}]), [])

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


def _lines(*pairs):
    return [{"speaker": speaker, "text": text} for speaker, text in pairs]


def _flags(lines, book, guide=None, aliases=None):
    return [(f["index"], f["kind"]) for f in speaker_checks.check_lines(lines, book, guide, aliases)]


class SpeakerCheckTests(unittest.TestCase):
    # Passages of a RuLit .txt book (paragraphs start with spaces, dialogue with "–").
    SAGITTAR = ("   – Сагиттар, – произнёс Император голосом, который перекрыл гул брони. Сагиттар, чей шлем "
                "украшал расправивший крылья орёл, повернулся к своему сеньору:\n   – Мой король?\n")
    GUIDE = [{"label": "ИМПЕРАТОР", "also_called": ["Император"], "gender": "male"},
             {"label": "САГИТТАР", "also_called": [], "gender": "male"},
             {"label": "ЛЭНД", "also_called": ["Лэнд", "Архан Лэнд"], "gender": "male"},
             {"label": "ЗЕФОН", "also_called": [], "gender": "male"},
             {"label": "ИЕРОНИМА", "also_called": ["жрица"], "gender": "female"},
             {"label": "СКОЙЯ", "also_called": [], "gender": "female"}]

    def test_correct_lines_are_not_flagged(self):
        lines = _lines(("ИМПЕРАТОР", "Сагиттар,"),
                       ("NARRATOR", "– произнёс Император голосом, который перекрыл гул брони. Сагиттар, чей "
                                    "шлем украшал расправивший крылья орёл, повернулся к своему сеньору:"),
                       ("САГИТТАР", "Мой король?"))
        self.assertEqual(_flags(lines, self.SAGITTAR, self.GUIDE), [])

    def test_narration_under_a_character_is_flagged(self):
        lines = _lines(("ИМПЕРАТОР", "Сагиттар,"),
                       ("NARRATOR", "– произнёс Император голосом, который перекрыл гул брони."),
                       ("ОРЁЛ", "Сагиттар, чей шлем украшал расправивший крылья орёл, повернулся к "
                                       "своему сеньору:"),
                       ("САГИТТАР", "Мой король?"))
        flags = speaker_checks.check_lines(lines, self.SAGITTAR, self.GUIDE)
        self.assertEqual([(f["index"], f["kind"], f["speaker"]) for f in flags],
                         [(2, "narration_as_character", "NARRATOR")])

    def test_mixed_line_gets_a_split_at_the_attribution(self):
        book = ("   – Когда-то жил писатель, – начал Он, – сочинитель детских рассказов, написавший историю "
                "о деревянной марионетке.\n")
        flags = speaker_checks.check_lines(_lines(("ИМПЕРАТОР", book.strip()[2:])), book, self.GUIDE)
        self.assertEqual([f["kind"] for f in flags], ["mixed_line"])
        self.assertEqual(flags[0]["parts"], [
            {"speaker": "ИМПЕРАТОР", "text": "Когда-то жил писатель,"},
            {"speaker": "NARRATOR", "text": "– начал Он,"},
            {"speaker": "ИМПЕРАТОР", "text": "– сочинитель детских рассказов, написавший историю о деревянной "
                                             "марионетке."}])

    def test_speech_inside_a_narrator_line_is_flagged_with_a_split(self):
        book = "   Она рассмеялась. Один из её придворных находился в камере поблизости. – Севик?\n"
        flags = speaker_checks.check_lines(_lines(("NARRATOR", book.strip())), book, self.GUIDE)
        self.assertEqual([f["kind"] for f in flags], ["speech_in_narration"])
        self.assertEqual(flags[0]["parts"], [
            {"speaker": "NARRATOR", "text": "Она рассмеялась. Один из её придворных находился в камере поблизости."},
            {"speaker": None, "text": "– Севик?"}])

    def test_quoted_names_in_narration_and_quoted_speech_of_a_character_pass(self):
        book = ("   Деврам Севик назвал своего рыцаря “Аквила из Пепла”.\n"
                "   «Пора», – раздался голос архимандрита.\n")
        lines = _lines(("NARRATOR", "Деврам Севик назвал своего рыцаря “Аквила из Пепла”."),
                       ("АРХИМАНДРИТ", "«Пора»"), ("NARRATOR", "– раздался голос архимандрита."))
        self.assertEqual(_flags(lines, book, self.GUIDE), [])

    def test_attribution_that_names_another_character_is_flagged(self):
        book = "   – Да, да, – Лэнд махнул рукой Кровавому Ангелу замолчать.\n"
        lines = _lines(("ЗЕФОН", "Да, да,"), ("NARRATOR", "– Лэнд махнул рукой Кровавому Ангелу замолчать."))
        flags = speaker_checks.check_lines(lines, book, self.GUIDE)
        self.assertEqual([(f["index"], f["kind"], f["speaker"]) for f in flags], [(0, "attribution", "ЛЭНД")])
        # Another form of the guide name is the same character.
        self.assertEqual(_flags(_lines(("АРХАН ЛЭНД", "Да, да,"),
                                       ("NARRATOR", "– Лэнд махнул рукой Кровавому Ангелу замолчать.")),
                                book, self.GUIDE), [])
        # An alias that resolves to the named character is right.
        self.assertEqual(_flags(_lines(("АРХАН", "Да, да,"),
                                       ("NARRATOR", "– Лэнд махнул рукой Кровавому Ангелу замолчать.")),
                                book, self.GUIDE, {"АРХАН": "ЛЭНД"}), [])

    def test_telepathic_speech_between_plus_signs_is_speech(self):
        book = "   +Скоро, Ра. Оно приближается. +\n"
        self.assertEqual(_flags(_lines(("ИМПЕРАТОР", "Скоро, Ра. Оно приближается.")), book, self.GUIDE), [])

    def test_roles_and_names_that_are_not_the_speaker_are_no_attribution(self):
        guide = self.GUIDE + [{"label": "МАРЕЯ ЮЛ", "also_called": ["Марея"], "gender": "female"},
                              {"label": "ОТЕЦ СКОЙИ", "also_called": ["отец"], "gender": "male"},
                              {"label": "СЫН", "also_called": ["Кровавый Ангел"], "gender": "male"}]
        book = ("   – Беги, Скойя, – сказал отец, глядя ей в глаза.\n"
                "   – Сестра, – громче повторил он. Марея прижала палец к губам.\n"
                "   – Почему? – Когда Кровавый Ангел не ответил, Лэнд продолжил.\n")
        lines = _lines(("ПОЖИЛОЙ", "Беги, Скойя,"), ("NARRATOR", "– сказал отец, глядя ей в глаза."),
                       ("ПИЛОТ", "Сестра,"), ("NARRATOR", "– громче повторил он. Марея прижала палец к губам."),
                       ("ЛЭНД", "Почему?"), ("NARRATOR", "– Когда Кровавый Ангел не ответил, Лэнд продолжил."))
        self.assertEqual([f for f in speaker_checks.check_lines(lines, book, guide) if f["kind"] == "attribution"],
                         [])

    def test_gender_that_contradicts_the_guide_is_flagged(self):
        book = ("   – Дом, – произнёс он.\n"
                "   – Я установила точки когнитивного контроля, – сказала Иеронима.\n")
        lines = _lines(("ИЕРОНИМА", "Дом,"), ("NARRATOR", "– произнёс он."),
                       ("ИМПЕРАТОР", "Я установила точки когнитивного контроля,"), ("NARRATOR", "– сказала Иеронима."))
        self.assertEqual(_flags(lines, book, self.GUIDE), [(0, "gender"), (2, "attribution"), (2, "gender")])

    def test_quoted_thoughts_are_narration_and_do_not_shift_the_dialogue_after_them(self):
        book = ("   “Сомневаюсь,– подумал Лэнд. –Вы не видели операцию”.\n"
                "   “Восемь,– считал он. –Девять. Десять. Одиннадцать”. Затем появился Микориан.\n"
                "   “Гордыня… – Ра не смог избавиться от предательской мысли, что увидел амбиции своего "
                "повелителя. –Чистейшая и непревзойдённая гордыня”.\n"
                "   “Вы знаете,– подумал Зефон. –Вы знаете, что Кадай погиб”. – Ра занят в битве, – ответил "
                "кустодий. – Я представляю его здесь.\n")
        lines = _lines(("NARRATOR", "Сомневаюсь, подумал Лэнд. Вы не видели операцию."),
                       ("NARRATOR", "Восемь, считал он. Девять. Десять. Одиннадцать. Затем появился Микориан."),
                       ("NARRATOR", "Гордыня… – Ра не смог избавиться от предательской мысли, что увидел амбиции "
                                    "своего повелителя. –Чистейшая и непревзойдённая гордыня"),
                       ("NARRATOR", "Вы знаете, подумал Зефон. Вы знаете, что Кадай погиб."),
                       ("ЗЕФОН", "Ра занят в битве,"), ("NARRATOR", "– ответил кустодий."),
                       ("ЗЕФОН", "– Я представляю его здесь."))
        self.assertEqual(_flags(lines, book, self.GUIDE), [])

    def test_speech_under_narrator_names_the_other_speakers_of_its_paragraph(self):
        guide = self.GUIDE + [{"label": "ДИОКЛЕТИАН", "also_called": ["Диоклетиан"], "gender": "male"}]
        book = ("   –Боги,– сказал Диоклетиан. –Я изучал их предания. Это не просто статуи героев. "
                "Многие из них изображают ложных богов.\n   Зефон кивнул.\n")
        lines = _lines(("ДИОКЛЕТИАН", "Боги,"), ("NARRATOR", "– сказал Диоклетиан."),
                       ("ДИОКЛЕТИАН", "Я изучал их предания."), ("NARRATOR", "Это не просто статуи героев."),
                       ("ДИОКЛЕТИАН", "Многие из них изображают ложных богов."), ("NARRATOR", "Зефон кивнул."))
        flags = speaker_checks.check_lines(lines, book, guide)
        self.assertEqual([(f["index"], f["kind"], f["paragraph_speakers"]) for f in flags],
                         [(3, "speech_in_narration", ["ДИОКЛЕТИАН"])])

    def test_quoted_dialogue_with_a_said_attribution_stays_speech(self):
        book = "   «Привет, – сказал Зефон. – Как дела?»\n"
        lines = _lines(("ЗЕФОН", "Привет,"), ("NARRATOR", "– сказал Зефон."), ("NARRATOR", "– Как дела?"))
        self.assertEqual(_flags(lines, book, self.GUIDE), [(2, "speech_in_narration")])

    def test_code_word_inside_a_sentence_is_a_mention_not_speech(self):
        book = ("   Он повиновался призывам архимандрита&lt;Дом,&gt;&lt;Дом,&gt;со всем поведением насекомого.\n"
                "   Всё время&lt;Пора&gt;отзывалось в его чувствах.\n"
                "   &lt;Пора,&gt;взывала она.\n")
        lines = _lines(("NARRATOR", "Он повиновался призывам архимандрита<Дом><Дом>со всем поведением насекомого."),
                       ("NARRATOR", "Всё время<Пора>отзывалось в его чувствах."),
                       ("ИЕРОНИМА", "Пора,"), ("NARRATOR", "взывала она."))
        self.assertEqual(_flags(lines, book, self.GUIDE), [])

    def test_attribution_without_its_dash_ends_the_speech(self):
        guide = self.GUIDE + [{"label": "КЕЙН", "also_called": ["Кейн"], "gender": "male"}]
        book = "   – Да, ответил Кейн, чувствуя покалывание подозрения. – Это – всё что я требую. Пока что.\n"
        lines = _lines(("КЕЙН", "Да,"), ("NARRATOR", "ответил Кейн, чувствуя покалывание подозрения."),
                       ("КЕЙН", "– Это – всё что я требую. Пока что."))
        self.assertEqual(_flags(lines, book, guide), [])

    def test_labels_the_book_never_uses_are_flagged_with_the_closest_guide_name(self):
        # "нравится" shares the first letters of НРАВОТ but is not a form of it; "нового" is a
        # form of "новый", "Скойе" of "Скойя".
        book = ("   Скойя кивнула. Ярик и Ярин молчали. Это нравится нового голосу Скойе. "
                "Новый голос раздался в воксе.\n")
        lines = _lines(("СКВОЯ", "Скойя кивнула."), ("НРАВОТ", "Ярик и Ярин молчали."),
                       ("НОВЫЙ ГОЛОС", "Новый голос раздался в воксе."))
        flags = [f for f in speaker_checks.check_lines(lines, book, self.GUIDE) if f["kind"] == "unknown_label"]
        self.assertEqual([(f["index"], f["speaker"]) for f in flags], [(0, "СКОЙЯ"), (1, None)])
        self.assertTrue(speaker_checks._known_in_book("НОВОГО", sorted(script_check.words("новый"))))
        # Two real characters with similar names are both in the book.
        lines = _lines(("ЯРИК", "Ярик и Ярин молчали."), ("ЯРИН", "Ярик и Ярин молчали."))
        self.assertEqual([f for f in speaker_checks.check_lines(lines, book + book, self.GUIDE)
                          if f["kind"] == "unknown_label"], [])

    def test_inputs_come_from_the_project_files(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        self.assertEqual(speaker_checks.load_inputs(root), ("", [], {}))
        book = os.path.join(root, "book.txt")
        files = {"book.txt": self.SAGITTAR, "state.json": {"input_file_path": book},
                 "character_guide.json": {"guide": [{"label": "ВАЛЬДОР", "also_called": []},
                                                    {"label": "КОНСТАНТИН ВАЛЬДОР", "also_called": ["Вальдор"]}]},
                 "voice_config.json": {"СТРАЖ": {"type": "clone", "alias_of": "ВАЛЬДОР"},
                                       "ВАЛЬДОР": {"type": "clone"}}}
        for name, data in files.items():
            with open(os.path.join(root, name), "w", encoding="utf-8") as f:
                f.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))
        book_text, guide, aliases = speaker_checks.load_inputs(root)
        self.assertEqual(book_text, self.SAGITTAR)
        self.assertEqual([e["label"] for e in guide], ["КОНСТАНТИН ВАЛЬДОР"])  # name forms merged
        self.assertEqual(aliases, {"СТРАЖ": "ВАЛЬДОР"})


class BookStructureTests(unittest.TestCase):
    def test_scene_breaks_and_headings(self):
        book = "Chapter 1\n\nText one.\n\n* * *\n\nText two.\n\nIV\n\nPart of the crowd left."
        self.assertEqual(split_book(book), [(HEADING, "Chapter 1"), ("text", "Text one."), (SCENE_BREAK, None),
                                            ("text", "Text two."), (HEADING, "IV"), ("text", "Part of the crowd left.")])

    def test_dialogue_line_is_not_a_heading(self):
        self.assertEqual([k for k, _ in split_book("– Chapter one, he said")], ["text"])


class ScriptGenerationTests(unittest.TestCase):
    def setUp(self):
        _log_next_to(self, generate_script)

    def test_cut_off_reply_is_never_accepted(self):
        client = FakeClient(lambda m: ('[{"speaker": "NARRATOR", "text": "One.", "instruct": "n"}, {"sp', "length"))
        with self.assertRaises(generate_script.ChunkRejected):
            generate_script.process_chunk(client, "m", "One. Two.", 1, 1, max_retries=1)
        self.assertEqual(client.calls, 2)

    def test_retry_gets_the_rejected_reply_and_its_problems(self):
        seen = []

        def reply(messages):
            seen.append(messages)
            texts = ["First sentence is here."] if len(seen) == 1 else ["First sentence is here.",
                                                                       "Second sentence is there."]
            return json.dumps(_entries(*texts)), "stop"
        generate_script.process_chunk(FakeClient(reply), "m", "First sentence is here. Second sentence is there.",
                                      1, 1, max_retries=1)
        self.assertEqual(len(seen[0]), 2)
        self.assertEqual([m["role"] for m in seen[1]], ["system", "user", "assistant", "user"])
        self.assertIn("First sentence is here.", seen[1][2]["content"])
        self.assertIn("Second sentence is there.", seen[1][3]["content"])

    def test_retry_after_an_api_error_sends_the_plain_prompt(self):
        sizes = []

        def reply(messages):
            sizes.append(len(messages))
            if len(messages) > 2:   # the rejected reply made the prompt too long for the server
                raise RuntimeError("the request exceeds the available context size")
            texts = ["First sentence is here."] if len(sizes) == 1 else ["First sentence is here.",
                                                                        "Second sentence is there."]
            return json.dumps(_entries(*texts)), "stop"
        with contextlib.redirect_stdout(io.StringIO()):
            out = generate_script.process_chunk(FakeClient(reply), "m",
                                                "First sentence is here. Second sentence is there.", 1, 1,
                                                max_retries=2)
        self.assertEqual(sizes, [2, 4, 2])
        self.assertEqual(len(out), 2)

    def test_short_attributions_the_reply_left_out_are_restored_as_narration(self):
        # Real losses in example1.txt: the attribution after a speech was dropped, and a sentence
        # of fewer than 4 words is only counted in the 95% total.
        narration = ("ответил он и отвернулся к окну, за которым догорал город. Никто не сказал больше ни слова. "
                     + "Ветер гнал по улицам пепел и обрывки знамён, а над крышами медленно поднимался дым. " * 4).strip()
        source = "– Где Ясарик? – сразу спросил Вальдор.\n\n– Погиб. Кадай погиб, – " + narration
        reply = [{"speaker": "ВАЛЬДОР", "text": "Где Ясарик?", "instruct": "Urgent."},
                 {"speaker": "ЗЕФОН", "text": "Погиб. Кадай погиб,", "instruct": "Grim."},
                 {"speaker": "NARRATOR", "text": narration, "instruct": "Somber narration."}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            entries = generate_script.process_chunk(
                FakeClient(lambda messages: (json.dumps(reply, ensure_ascii=False), "stop")), "m", source, 1, 1)
        self.assertEqual(entries[1], {"speaker": "NARRATOR", "text": "сразу спросил Вальдор.",
                                      "instruct": "Somber narration."})
        self.assertEqual([e["speaker"] for e in entries], ["ВАЛЬДОР", "NARRATOR", "ЗЕФОН", "NARRATOR"])
        self.assertIn("Restored 1 short passage", out.getvalue())
        # Words the reply changed inside an entry, or moved, are not added again.
        moved = [dict(reply[0], text="Где Ясарик? сразу спросил Вальдор."), reply[1],
                 dict(reply[2], text=reply[2]["text"].replace("догорал", "горел"))]
        self.assertEqual(script_check.restore_missing_text(source, moved), (moved, []))

    def test_previous_source_text_is_in_the_prompt(self):
        prompts = []

        def reply(messages):
            prompts.append(messages[-1]["content"])
            return json.dumps(_entries(_source(messages))), "stop"
        generate_script.process_chunk(FakeClient(reply), "m", "Next part.", 2, 3,
                                      previous_source="Earlier dialogue line.")
        self.assertIn("SOURCE TEXT JUST BEFORE THIS PART", prompts[0])
        self.assertIn("Earlier dialogue line.", prompts[0].split("SOURCE TEXT:")[0])

    def test_prompts_of_all_chunks_start_with_the_same_guide(self):
        # The LLM server reuses the work on the start that a prompt shares with the previous one.
        guide = [{"label": "КЕННЕТ", "gender": "male", "also_called": ["Кеннет"], "about": "captain"}]
        prompts = [generate_script._build_user_prompt(generate_script.DEFAULT_USER_PROMPT, f"Text {n}.", n, 3,
                                                      _entries("Before."), guide) for n in (1, 2, 3)]
        self.assertIn("- КЕННЕТ (male); also called: Кеннет — captain", os.path.commonprefix(prompts))

    def test_rejected_chunk_is_retried_in_halves(self):
        chunk = "\n\n".join(f"Paragraph {i} has several words in it." for i in range(4))

        def reply(messages):
            paras = _source(messages).split("\n\n")
            if len(paras) > 2:  # the whole chunk: one paragraph goes missing
                paras = paras[:-1]
            return json.dumps(_entries(*paras)), "stop"
        out = generate_script.generate_chunk_entries(FakeClient(reply), "m", chunk, 1, 1, max_retries=0)
        self.assertEqual(" ".join(e["text"] for e in out).split(), chunk.split())

    def test_rejected_chunk_does_not_stop_the_script_and_is_retried_alone(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        items = [("text", "Alpha one goes here."), ("text", "Beta two goes here.\nGamma line three."),
                 ("text", "Delta four goes here.")]
        failing = {"Beta"}

        def reply(messages):
            source = _source(messages)
            if any(word in source for word in failing):
                return json.dumps(_entries("Wrong text entirely.")), "stop"
            return json.dumps(_entries(*source.split("\n"))), "stop"

        sampling = {"max_tokens": 100, "temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0,
                    "presence_penalty": 0, "banned_tokens": []}

        def run(client):
            with mock.patch.object(generate_script, "SCRIPT_PROGRESS_PATH", os.path.join(tmp, "progress.json")), \
                    contextlib.redirect_stdout(io.StringIO()):
                return generate_script.script_items(
                    client, "m", items, "fingerprint", None, generate_script.DEFAULT_SYSTEM_PROMPT,
                    generate_script.DEFAULT_USER_PROMPT, sampling)

        entries = run(FakeClient(reply))
        self.assertEqual([(e["text"], e["speaker"], e["src"], bool(e.get("_script_failed"))) for e in entries],
                         [("Alpha one goes here.", "NARRATOR", 0, False), ("Beta two goes here.", "NARRATOR", 1, True),
                          ("Gamma line three.", "NARRATOR", 1, True), ("Delta four goes here.", "NARRATOR", 2, False)])

        failing.clear()
        client = FakeClient(reply)
        entries = run(client)
        self.assertEqual(client.calls, 1)   # only the chunk that failed
        self.assertEqual([e["text"] for e in entries], ["Alpha one goes here.", "Beta two goes here.",
                                                        "Gamma line three.", "Delta four goes here."])
        self.assertFalse(any(e.get("_script_failed") for e in entries))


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

    def test_other_forms_of_a_guide_name_get_the_guide_label(self):
        guide = [{"label": "КОНСТАНТИН ВАЛЬДОР", "also_called": ["Вальдор", "капитан-генерал", "кустодий"]},
                 {"label": "ЛЭНД", "also_called": ["Архан Лэнд"]},
                 {"label": "РА ЭНДИМИОН", "also_called": ["кустодий"]}]
        entries = [{"speaker": s} for s in ("ВАЛЬДОР", "АРХАН ЛЭНД", "КАПИТАН-ГЕНЕРАЛ", "КУСТОДИЙ",
                                            "ЗАГРЕЙ", "NARRATOR", "ВАЛЬДОР")]
        fixed = character_guide.guide_label_fixes(entries, guide)
        self.assertEqual(fixed, {"ВАЛЬДОР": "КОНСТАНТИН ВАЛЬДОР", "АРХАН ЛЭНД": "ЛЭНД"})
        # A title, an ambiguous name and a name not in the guide are left to the LLM.
        self.assertEqual([e["speaker"] for e in entries],
                         ["КОНСТАНТИН ВАЛЬДОР", "ЛЭНД", "КАПИТАН-ГЕНЕРАЛ", "КУСТОДИЙ", "ЗАГРЕЙ",
                          "NARRATOR", "КОНСТАНТИН ВАЛЬДОР"])

    def test_full_name_label_becomes_the_name_the_book_uses_more(self):
        book = ("Константин Вальдор вошёл. " + "Вальдор кивнул. Вальдору ответили. " * 2
                + "Ра Эндимион молчал. Ра ждал. Ра смотрел. "
                + "Архан Лэнд пришёл. Лэнд сел. Лэнда звали. Севик пел. Севик пел. Деврам Севик ушёл. ")
        guide = [{"label": "КОНСТАНТИН ВАЛЬДОР", "also_called": ["Вальдор", "кустодий"], "about": "Guard."},
                 {"label": "РА ЭНДИМИОН", "also_called": ["Ра"], "about": "Serves КОНСТАНТИН ВАЛЬДОР."},
                 {"label": "АРХАН ЛЭНД", "also_called": ["Лэнд"], "about": ""},
                 {"label": "ДЕВРАМ СЕВИК", "also_called": ["Севик"], "about": ""},
                 {"label": "СЕВИК", "also_called": ["герольд"], "about": ""}]
        renamed = character_guide.prefer_common_names(guide, book)
        # "Ра" is too short to count reliably; СЕВИК is another character's label.
        self.assertEqual(renamed, {"КОНСТАНТИН ВАЛЬДОР": "ВАЛЬДОР", "АРХАН ЛЭНД": "ЛЭНД"})
        self.assertEqual(guide[0]["also_called"], ["кустодий", "Константин Вальдор"])
        self.assertEqual(guide[1]["about"], "Serves ВАЛЬДОР.")
        self.assertEqual(character_guide.prefer_common_names(guide, book), {})

    def test_renamed_labels_are_saved_with_the_guide(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "character_guide.json")
        book = "Архан Лэнд пришёл. Лэнд сел. Лэнд встал. "
        reply = '[{"label": "АРХАН ЛЭНД", "also_called": ["Лэнд"], "gender": "male"}]'
        with mock.patch.object(character_guide, "GUIDE_PATH", path), contextlib.redirect_stdout(io.StringIO()):
            guide = character_guide.build_character_guide(
                FakeClient(lambda m: (reply, "stop")), "m", book,
                generate_script.split_into_chunks, generate_script.clean_json_string)
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual([g["label"] for g in guide], ["ЛЭНД"])
        self.assertEqual(saved["guide"], guide)

    def test_entry_listed_among_another_entrys_names_is_merged_into_it(self):
        guide = [{"label": "ДЕВРАМ СЕВИК", "also_called": ["Севик", "рыцарь"], "gender": "male",
                  "about": "Knight of House Viridion."},
                 {"label": "СЕВИК", "also_called": ["придворный"], "gender": "unknown",
                  "about": "Courtier of ДЖАЯ."},
                 {"label": "ДЖАЯ", "also_called": ["баронесса"], "gender": "female", "about": ""}]
        merged = character_guide.merge_name_forms(guide)
        self.assertEqual(merged, {"СЕВИК": "ДЕВРАМ СЕВИК"})
        self.assertEqual([g["label"] for g in guide], ["ДЕВРАМ СЕВИК", "ДЖАЯ"])
        self.assertEqual(guide[0]["also_called"], ["Севик", "рыцарь", "придворный"])
        self.assertEqual(guide[0]["about"], "Knight of House Viridion. Courtier of ДЖАЯ.")
        self.assertEqual(character_guide.merge_name_forms(guide), {})

    def test_similar_names_roles_and_descriptions_are_not_merged(self):
        guide = [{"label": "ЯРИК", "also_called": ["Ярик Остиан"]},
                 {"label": "ЯРИН", "also_called": ["сержант"]},
                 {"label": "КОНСТАНТИН ВАЛЬДОР", "also_called": ["кустодий"]},
                 {"label": "РА ЭНДИМИОН", "also_called": ["кустодий"]},
                 {"label": "КУСТОДИЙ", "also_called": []},
                 {"label": "МЕЕХАЛА", "also_called": ["девочка"]},
                 {"label": "ДЕВОЧКА", "also_called": []}]
        # КУСТОДИЙ is a role two characters share; ДЕВОЧКА is a description, not a form of the name.
        self.assertEqual(character_guide.merge_name_forms(guide), {})
        self.assertEqual(len(guide), 7)

    def test_role_words_in_also_called_are_candidates_not_aliases(self):
        guide = [{"label": "ИЕРОНИМА", "also_called": ["архимандрит", "жрица"]},
                 {"label": "ДАРК", "also_called": ["мальчик"]},
                 {"label": "ЛЕКС", "also_called": ["мальчик"]},
                 {"label": "КОНСТАНТИН ВАЛЬДОР", "also_called": ["Вальдор"]}]
        self.assertEqual(character_guide.guide_role_candidates("АРХИМАНДРИТ", guide), ["ИЕРОНИМА"])
        self.assertEqual(character_guide.guide_role_candidates("МАЛЬЧИК", guide), ["ДАРК", "ЛЕКС"])
        self.assertEqual(character_guide.guide_role_candidates("ВАЛЬДОР", guide), [])   # a name form
        self.assertEqual(character_guide.guide_role_candidates("ИЕРОНИМА", guide), [])
        self.assertEqual(character_guide.guide_role_candidates("NARRATOR", guide), [])

    def test_two_entries_for_one_person_in_one_reply_become_one(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "character_guide.json")
        reply = ('[{"label": "ДЕВРАМ СЕВИК", "also_called": ["Севик"], "gender": "male", "about": "Knight."},'
                 ' {"label": "СЕВИК", "also_called": ["придворный"], "gender": "male", "about": "Courtier."}]')
        with mock.patch.object(character_guide, "GUIDE_PATH", path), contextlib.redirect_stdout(io.StringIO()):
            guide = character_guide.build_character_guide(
                FakeClient(lambda m: (reply, "stop")), "m", "Деврам Севик пришёл.",
                generate_script.split_into_chunks, generate_script.clean_json_string)
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual([g["label"] for g in guide], ["ДЕВРАМ СЕВИК"])
        self.assertEqual(saved["guide"], guide)

    def test_saved_guide_with_two_entries_for_one_person_is_merged_when_used(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "character_guide.json")
        book = "Деврам Севик пришёл."
        guide = [{"label": "ДЕВРАМ СЕВИК", "also_called": ["Севик"], "gender": "male", "about": "Knight."},
                 {"label": "СЕВИК", "also_called": [], "gender": "male", "about": "Courtier."}]
        sections = generate_script.split_into_chunks(book, max_size=len(book) + 2000)
        with mock.patch.object(character_guide, "GUIDE_PATH", path), contextlib.redirect_stdout(io.StringIO()):
            character_guide._save_progress(character_guide._fingerprint(book, 110000, "m", 8192),
                                           len(sections), len(sections), guide)
            built = character_guide.build_character_guide(
                FakeClient(lambda m: self.fail("a saved guide needs no LLM call")), "m", book,
                generate_script.split_into_chunks, generate_script.clean_json_string)
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual([g["label"] for g in built], ["ДЕВРАМ СЕВИК"])
        self.assertEqual(saved["guide"], built)


class ReviewTests(unittest.TestCase):
    def test_batches_stop_at_structure_records(self):
        entries = _entries("a", "b", "c") + [structure_entry(SCENE_BREAK)] + _entries("d")
        self.assertEqual(review_script.plan_review_batches(entries, 2), [(0, 2), (2, 3), (4, 5)])

    def test_entries_the_review_left_out_go_back_with_their_speaker(self):
        narration = ("Ветер гнал по улицам пепел и обрывки знамён, а над крышами медленно поднимался дым. " * 6).strip()
        batch = [{"speaker": "ВАЛЬДОР", "text": "– Где Ясарик?", "instruct": "Urgent."},
                 {"speaker": "NARRATOR", "text": "– сразу спросил Вальдор. " + narration, "instruct": "Somber."},
                 {"speaker": "ЗЕФОН", "text": "– Погиб.", "instruct": "Grim."}]
        reply = [dict(batch[1], text="сразу спросил Вальдор. " + narration)]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            entries = review_script.review_batch(
                FakeClient(lambda messages: (json.dumps(reply, ensure_ascii=False), "stop")), "m", batch, 1, 1)
        self.assertEqual([(e["speaker"], e["text"], e["instruct"]) for e in entries], [
            ("ВАЛЬДОР", "Где Ясарик?", "Urgent."), ("NARRATOR", reply[0]["text"], "Somber."),
            ("ЗЕФОН", "Погиб.", "Grim.")])
        self.assertIn("restored 2 passage(s)", out.getvalue())
        # A run that spans two entries is cut where the first one ends.
        source = [{"speaker": "А", "text": "Да.", "instruct": "a"}, {"speaker": "Б", "text": "Нет.", "instruct": "b"},
                  batch[1]]
        restored, _ = script_check.restore_missing_text(" ".join(e["text"] for e in source), reply,
                                                        source_entries=source)
        self.assertEqual([(e["speaker"], e["text"]) for e in restored[:2]], [("А", "Да."), ("Б", "Нет.")])

    def test_parallel_batches_are_spliced_in_order(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        os.makedirs(os.path.join(root, "app"))
        script_path = os.path.join(root, "annotated_script.json")
        with open(script_path, "w", encoding="utf-8") as f:
            json.dump([{"speaker": "NARRATOR", "text": f"Строка номер {i}.", "instruct": "n"} for i in range(6)], f)
        config_path = os.path.join(root, "app", "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump({"generation": {"review_batch_size": 2, "review_parallel": 2}}, f)
        second_replied, lock, in_flight = threading.Event(), threading.Lock(), [0, 0]

        def create(**kwargs):
            batch = int(re.search(r"Batch (\d+) of", kwargs["messages"][1]["content"]).group(1))
            with lock:
                in_flight[0] += 1
                in_flight[1] = max(in_flight)
            if batch == 1:
                second_replied.wait(5)  # batch 1 answers after batch 2
            with lock:
                in_flight[0] -= 1
            if batch == 2:
                second_replied.set()
            reply = [{"speaker": f"S{batch}", "text": f"Строка номер {i}.", "instruct": "n"}
                     for i in (2 * batch - 2, 2 * batch - 1)]
            return types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
                finish_reason="stop", message=types.SimpleNamespace(content=json.dumps(reply)))])

        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        paths = {name: os.path.join(root, os.path.basename(getattr(review_script, name)))
                 for name in ("REVIEW_PROGRESS_PATH", "REVIEW_FAILED_PATH", "SCRIPT_SOURCES_PATH", "GUIDE_PATH")}
        with contextlib.ExitStack() as stack:
            for name, value in paths.items():
                stack.enter_context(mock.patch.object(review_script, name, value))
            stack.enter_context(mock.patch.object(review_script, "__file__", os.path.join(root, "app", "x.py")))
            stack.enter_context(mock.patch.object(review_script, "OpenAI", return_value=client))
            stack.enter_context(mock.patch.dict(os.environ, {"ALEXANDRIA_CONFIG_PATH": config_path}))
            stack.enter_context(mock.patch.object(sys, "argv", ["review_script.py", "--context-window", "1"]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            review_script.main()
        with open(script_path, encoding="utf-8") as f:
            self.assertEqual([e["speaker"] for e in json.load(f)], ["S1", "S1", "S2", "S2", "S3", "S3"])
        self.assertEqual(in_flight[1], 2)
        self.assertFalse(os.path.exists(paths["REVIEW_PROGRESS_PATH"]))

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

    def test_batch_hints_list_speaker_checks_and_role_labels(self):
        book = ("   –Я изучал их предания. Это не просто статуи героев. Многие из них изображают ложных "
                "богов,– сказал Диоклетиан.\n   – Дом, – произнёс архимандрит.\n")
        guide = [{"label": "ДИОКЛЕТИАН", "also_called": ["Диоклетиан"], "gender": "male"},
                 {"label": "ИЕРОНИМА", "also_called": ["архимандрит"], "gender": "female"}]
        entries = [structure_entry(SCENE_BREAK)] + [
            {"speaker": s, "text": t, "instruct": "n"} for s, t in (
                ("ДИОКЛЕТИАН", "Я изучал их предания."), ("NARRATOR", "Это не просто статуи героев."),
                ("ДИОКЛЕТИАН", "Многие из них изображают ложных богов,"), ("NARRATOR", "– сказал Диоклетиан."),
                ("АРХИМАНДРИТ", "Дом,"), ("NARRATOR", "– произнёс архимандрит."))]
        flags = review_script.speaker_flags(entries, book, guide, {})
        self.assertEqual(sorted(flags), [2])
        # Single-speaker mode labels every line with one name, "Narrator" by default.
        one_voice = [structure_entry(SCENE_BREAK)] + [dict(e, speaker="Narrator") for e in entries[1:]]
        self.assertEqual(review_script.speaker_flags(one_voice, book, guide, {}), {})
        self.assertEqual(review_script.speaker_flags(entries, "", guide, {}), {})
        hints = review_script.batch_hints(entries, 1, len(entries), flags, guide)
        self.assertIn("SPEAKER CHECKS", hints)
        self.assertIn('entry 2 (NARRATOR) "Это не просто статуи героев."', hints)
        self.assertIn("ДИОКЛЕТИАН", hints.split("entry 2")[1].splitlines()[0])
        roles = hints.split("ROLE LABELS")[1]
        self.assertIn("АРХИМАНДРИТ", roles)
        self.assertIn("ИЕРОНИМА", roles)
        self.assertEqual(review_script.batch_hints(entries, 1, 2, flags, guide), "")

    def test_saved_guide_entries_for_one_person_are_merged_for_the_review(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "character_guide.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"guide": [{"label": "ДЕВРАМ СЕВИК", "also_called": ["Севик"]},
                                 {"label": "СЕВИК", "also_called": []}]}, f, ensure_ascii=False)
        with mock.patch.object(review_script, "GUIDE_PATH", path), \
                mock.patch.object(review_script, "SCRIPT_SOURCES_PATH", os.path.join(tmp, "none.json")), \
                contextlib.redirect_stdout(io.StringIO()):
            _, guide = review_script._load_review_sources()
        self.assertEqual([g["label"] for g in guide], ["ДЕВРАМ СЕВИК"])

    def test_reply_with_other_words_is_rejected(self):
        original = _entries("Kenneth looked at the valley and smiled.")
        self.assertTrue(review_script.review_problems(original, _entries("Quite other words are standing here.")))
        self.assertEqual(review_script.review_problems(
            original, [{"speaker": "NARRATOR", "text": "Kenneth looked at the valley", "instruct": "n"},
                       {"speaker": "NARRATOR", "text": "and smiled.", "instruct": "n"}]), [])

    def test_retry_gets_the_rejected_reply_and_its_problems(self):
        _log_next_to(self, review_script)
        batch = _entries("Люди отвечали: «Ничего, кроме падающих с неба коз».")
        repeated = batch + [{"speaker": "КЕННЕТ", "text": "Ничего, кроме падающих с неба коз.", "instruct": "n"}]
        seen = []

        def reply(messages):
            seen.append(messages)
            return json.dumps(repeated if len(seen) == 1 else batch, ensure_ascii=False), "stop"
        with contextlib.redirect_stdout(io.StringIO()):
            out = review_script.review_batch(FakeClient(reply), "m", batch, 1, 1, max_retries=1)
        self.assertEqual(out, batch)
        self.assertEqual([m["role"] for m in seen[1]], ["system", "user", "assistant", "user"])
        self.assertIn("КЕННЕТ", seen[1][2]["content"])
        self.assertIn("repeated, moved or invented", seen[1][3]["content"])

    def test_retry_after_an_api_error_sends_the_plain_prompt(self):
        _log_next_to(self, review_script)
        batch = _entries("Люди отвечали: «Ничего, кроме падающих с неба коз».")
        repeated = batch + [{"speaker": "КЕННЕТ", "text": "Ничего, кроме падающих с неба коз.", "instruct": "n"}]
        sizes = []

        def reply(messages):
            sizes.append(len(messages))
            if len(messages) > 2:   # the rejected reply made the prompt too long for the server
                raise openai.APIError("the request exceeds the available context size",
                                      httpx.Request("POST", "http://llm"), body=None)
            return json.dumps(repeated if len(sizes) == 1 else batch, ensure_ascii=False), "stop"
        with contextlib.redirect_stdout(io.StringIO()):
            out = review_script.review_batch(FakeClient(reply), "m", batch, 1, 1, max_retries=2)
        self.assertEqual(sizes, [2, 4, 2])
        self.assertEqual(out, batch)


class SpeakerLinesTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)

    def _write(self, name, data):
        with open(os.path.join(self.root, name), "w", encoding="utf-8") as f:
            f.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))

    def test_editor_lines_win_over_the_generated_script(self):
        self._write("annotated_script.json", [{"speaker": "NARRATOR", "text": "Он сказал.", "src": 0},
                                              {"speaker": "NARRATOR", "text": "– Пора.", "src": 0}])
        self._write("chunks.json", [{"speaker": "NARRATOR", "text": "Он сказал.", "uid": "a", "id": 0,
                                     "status": "done", "audio_path": "voicelines/a.wav"},
                                    {"speaker": "ВАЛЬДОР", "text": "– Пора.", "uid": "b", "id": 1,
                                     "status": "pending", "audio_path": None}])
        self.assertEqual(utils.load_speaker_lines(self.root),
                         [{"speaker": "NARRATOR", "text": "Он сказал."}, {"speaker": "ВАЛЬДОР", "text": "– Пора."}])

    def test_generated_script_is_used_until_the_editor_has_lines(self):
        self._write("annotated_script.json", [{"type": "NARRATOR", "text": "Он сказал.", "structure": "heading"}])
        for chunks in (None, "[]", "{broken"):
            with self.subTest(chunks=chunks):
                path = os.path.join(self.root, "chunks.json")
                if os.path.exists(path):
                    os.remove(path)
                if chunks is not None:
                    self._write("chunks.json", chunks)
                self.assertEqual(utils.load_speaker_lines(self.root), [{"speaker": "NARRATOR", "text": "Он сказал."}])

    def test_no_script_gives_no_lines(self):
        self.assertEqual(utils.load_speaker_lines(self.root), [])


class AtomicCopyTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.target = os.path.join(self.dir, "voice_config.json")
        with open(self.target, "w", encoding="utf-8") as f:
            f.write('{"OLD": {}}')

    def test_copy_replaces_the_target(self):
        src = os.path.join(self.dir, "saved.json")
        with open(src, "w", encoding="utf-8") as f:
            f.write('{"NEW": {}}')
        utils.atomic_copy(src, self.target)
        with open(self.target, encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"NEW": {}}')
        self.assertEqual(sorted(os.listdir(self.dir)), ["saved.json", "voice_config.json"])

    def test_failed_copy_leaves_the_target_and_no_temp_file(self):
        with self.assertRaises(OSError):
            utils.atomic_copy(os.path.join(self.dir, "missing.json"), self.target)
        with open(self.target, encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"OLD": {}}')
        self.assertEqual(os.listdir(self.dir), ["voice_config.json"])


class ConfigSaveTests(unittest.TestCase):
    def test_settings_the_page_does_not_send_keep_their_saved_value(self):
        saved = {"tts": {"language": "Russian", "drama3_model": "drama-3", "check_threads": 0},
                 "generation": None}
        sent = {"tts": {"language": "Russian"}}
        existing = {"tts": {"language": "English", "drama3_model": "my-model"},
                    "generation": {"temperature": 0.3}}
        self.assertEqual(utils.keep_unsent(saved, sent, existing),
                         {"tts": {"language": "Russian", "drama3_model": "my-model", "check_threads": 0},
                          "generation": {"temperature": 0.3}})


class PersonaTests(unittest.TestCase):
    def test_guide_names_are_flagged_not_merged(self):
        guide = {"KENNETH": {"label": "KENNETH", "also_called": ["lieutenant"]},
                 "VEL": {"label": "VEL", "also_called": ["sergeant", "lieutenant"]}}
        found = generate_personas.same_person_candidates(["LIEUTENANT", "SERGEANT", "KENNETH", "NARRATOR"], guide)
        self.assertEqual(found, {"LIEUTENANT": ["KENNETH", "VEL"], "SERGEANT": ["VEL"]})

    def test_short_form_of_a_speaking_full_label_becomes_an_alias(self):
        guide = {"КОНСТАНТИН ВАЛЬДОР": {"label": "КОНСТАНТИН ВАЛЬДОР", "also_called": ["Вальдор", "кустодий"]},
                 "РА ЭНДИМИОН": {"label": "РА ЭНДИМИОН", "also_called": ["кустодий"]},
                 "ИЕРОНИМА": {"label": "ИЕРОНИМА", "also_called": ["архимандрит"]},
                 "KRRJ-1211": {"label": "KRRJ-1211", "also_called": ["KRRJ-1211 (F)"]},
                 "ИЛЬМАРИЙ НОВ": {"label": "ИЛЬМАРИЙ НОВ", "also_called": ["Нов"]}}
        script_speakers = {"КОНСТАНТИН ВАЛЬДОР": [], "ВАЛЬДОР": [], "КУСТОДИЙ": [], "ИЕРОНИМА": [],
                           "АРХИМАНДРИТ": [], "KRRJ-1211 (F)": [], "НОВ": []}
        aliases = generate_personas.guide_aliases(list(script_speakers), script_speakers, guide)
        # A role word, an ambiguous name and a non-speaking target stay separate.
        self.assertEqual(aliases, {"ВАЛЬДОР": "КОНСТАНТИН ВАЛЬДОР"})

    def test_only_labels_spelled_the_same_are_aliased_and_similar_names_are_reported(self):
        names = ["ДЖАЯ Д'АРК", "MR. HOLMES", "КОНСТАНТИН ВАЛЬДОР", "ДЖАЯ Д’АРК", "ДАРК", "MRS. HOLMES", "ВАЛЬДОР"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            aliases = generate_personas.same_spelling_aliases(names[3:], names)
        # ДАРК is a boy, not the baroness; MRS. HOLMES is not MR. HOLMES.
        self.assertEqual(aliases, {"ДЖАЯ Д’АРК": "ДЖАЯ Д'АРК"})
        for speaker, other in (("ДАРК", "ДЖАЯ Д'АРК"), ("MRS. HOLMES", "MR. HOLMES"),
                               ("ВАЛЬДОР", "КОНСТАНТИН ВАЛЬДОР")):
            self.assertIn(f"Check: speaker {speaker} may be {other}", out.getvalue())

    def test_two_spellings_of_one_label_do_not_alias_each_other(self):
        with contextlib.redirect_stdout(io.StringIO()):
            aliases = generate_personas.same_spelling_aliases(["ДЖАЯ Д'АРК", "ДЖАЯ Д’АРК"],
                                                              ["ДЖАЯ Д'АРК", "ДЖАЯ Д’АРК"])
        self.assertEqual(aliases, {"ДЖАЯ Д'АРК": "ДЖАЯ Д’АРК"})

    def test_similar_names_are_reported_once_and_not_when_already_aliased(self):
        voice_config = {"ВАЛЬДОР": {"alias_of": "КОНСТАНТИН ВАЛЬДОР"}, "КОНСТАНТИН ВАЛЬДОР": {},
                        "ДЖАЯ Д'АРК": {}, "ДАРК": {}}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            generate_personas.apply_same_spelling_aliases(
                ["КОНСТАНТИН ВАЛЬДОР", "ДЖАЯ Д'АРК", "ДАРК"], list(voice_config), voice_config)
        self.assertEqual(out.getvalue().count("Check:"), 1)
        self.assertIn("ДАРК", out.getvalue())

    def test_saving_keeps_voices_tab_edits_made_during_the_run(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "voice_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"ANNA": {"type": "custom"}, "BOB": {"type": "custom"}}, f)
        saver = generate_personas.VoiceConfigSaver(path)
        voice_config = saver.load()
        voice_config["ANNA"] = {"type": "clone", "ref_audio": "a.wav"}
        # The user edits BOB and adds CAROL in the Voices tab while the run works on ANNA.
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"ANNA": {"type": "custom"}, "BOB": {"type": "design"}, "CAROL": {}}, f)
        saver.save(voice_config)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"ANNA": {"type": "clone", "ref_audio": "a.wav"},
                                            "BOB": {"type": "design"}, "CAROL": {}})
        # A later save writes only what changed since this one.
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"ANNA": {"type": "clone", "ref_audio": "a.wav", "alias_of": "BOB"}}, f)
        saver.save(voice_config)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["ANNA"]["alias_of"], "BOB")

    def _saver_with_changed_anna(self):
        """(path, saver, voice_config): ANNA and BOB on disk, ANNA changed by the run."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "voice_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"ANNA": {"type": "custom"}, "BOB": {"type": "custom"}}, f)
        saver = generate_personas.VoiceConfigSaver(path)
        voice_config = saver.load()
        voice_config["ANNA"] = {"type": "clone"}
        return path, saver, voice_config

    def test_save_stops_when_the_file_cannot_be_read(self):
        path, saver, voice_config = self._saver_with_changed_anna()
        # Another process is half-way through copying a saved config over the file.
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"BOB": {"ty')
        with self.assertRaisesRegex(RuntimeError, "cannot be read"):
            saver.save(voice_config)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"BOB": {"ty')

    def test_save_waits_for_a_file_that_is_being_replaced(self):
        path, saver, voice_config = self._saver_with_changed_anna()
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"BOB": {"ty')

        def finish_copy():
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"BOB": {"type": "design"}}, f)
        timer = threading.Timer(0.1, finish_copy)
        timer.start()
        self.addCleanup(timer.cancel)
        saver.save(voice_config)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"ANNA": {"type": "clone"}, "BOB": {"type": "design"}})

    def test_first_save_creates_the_file(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "voice_config.json")
        saver = generate_personas.VoiceConfigSaver(path)
        voice_config = saver.load()
        voice_config["ANNA"] = {"type": "clone"}
        saver.save(voice_config)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"ANNA": {"type": "clone"}})

    def test_spelling_alias_cleared_in_the_voices_tab_stays_cleared(self):
        voice_config = {"ДЖАЯ Д'АРК": {}, "ДЖАЯ Д’АРК": {"type": "clone", "alias_source": "spelling"},
                        "ЛЭНД.": {}}
        with contextlib.redirect_stdout(io.StringIO()):
            remaining, aliased = generate_personas.apply_same_spelling_aliases(
                ["ДЖАЯ Д’АРК", "ЛЭНД"], list(voice_config) + ["ЛЭНД"], voice_config)
        self.assertEqual((remaining, aliased), (["ДЖАЯ Д’АРК"], {"ЛЭНД": "ЛЭНД."}))
        self.assertEqual(voice_config["ЛЭНД"], {"alias_of": "ЛЭНД.", "alias_source": "spelling"})

    def test_saved_guide_entries_for_one_person_are_merged_and_the_short_label_aliased(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with open(os.path.join(tmp, "character_guide.json"), "w", encoding="utf-8") as f:
            json.dump({"guide": [{"label": "ДЕВРАМ СЕВИК", "also_called": ["Севик"]},
                                 {"label": "СЕВИК", "also_called": ["придворный"]}]}, f, ensure_ascii=False)
        with contextlib.redirect_stdout(io.StringIO()):
            guide = generate_personas.load_character_guide(tmp)
        self.assertEqual(list(guide), ["ДЕВРАМ СЕВИК"])
        speakers = {"ДЕВРАМ СЕВИК": [], "СЕВИК": []}
        self.assertEqual(generate_personas.guide_aliases(list(speakers), speakers, guide),
                         {"СЕВИК": "ДЕВРАМ СЕВИК"})

    def test_guide_alias_cleared_in_the_voices_tab_stays_cleared(self):
        guide = {"АРХАН ЛЭНД": {"label": "АРХАН ЛЭНД", "also_called": ["Лэнд"]},
                 "КЕРИЯ КАСРИН": {"label": "КЕРИЯ КАСРИН", "also_called": ["Керия"]},
                 "КОНСТАНТИН ВАЛЬДОР": {"label": "КОНСТАНТИН ВАЛЬДОР", "also_called": ["Вальдор"]}}
        speakers = ["АРХАН ЛЭНД", "ЛЭНД", "КЕРИЯ КАСРИН", "КЕРИЯ", "КОНСТАНТИН ВАЛЬДОР", "ВАЛЬДОР"]
        voice_config = {"КЕРИЯ": {"type": "clone", "alias_source": "guide"},
                        "ВАЛЬДОР": {"alias_of": "КЕРИЯ КАСРИН", "alias_source": "guide"}}
        with contextlib.redirect_stdout(io.StringIO()):
            remaining, aliased = generate_personas.apply_guide_aliases(
                list(speakers), {s: [] for s in speakers}, voice_config, guide)
        self.assertEqual(aliased, {"ЛЭНД": "АРХАН ЛЭНД"})
        self.assertEqual(voice_config["ЛЭНД"], {"alias_of": "АРХАН ЛЭНД", "alias_source": "guide"})
        # КЕРИЯ's alias was cleared: it gets a persona. ВАЛЬДОР's was changed: it is kept.
        self.assertEqual(remaining, ["АРХАН ЛЭНД", "КЕРИЯ КАСРИН", "КЕРИЯ", "КОНСТАНТИН ВАЛЬДОР"])
        self.assertEqual(voice_config["ВАЛЬДОР"]["alias_of"], "КЕРИЯ КАСРИН")

    def test_guide_names_of_characters_who_never_speak_are_not_reported(self):
        guide = {"ИЕРОНИМА": {"label": "ИЕРОНИМА", "also_called": ["архимандрит"]},
                 "ИЛЬМАРИЙ НОВ": {"label": "ИЛЬМАРИЙ НОВ", "also_called": ["Пёс войны"]}}
        script_speakers = {"ИЕРОНИМА": [], "АРХИМАНДРИТ": [], "ПЁС ВОЙНЫ": []}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            generate_personas.report_same_person_candidates(list(script_speakers), script_speakers, guide)
        self.assertIn("АРХИМАНДРИТ", out.getvalue())
        self.assertNotIn("ПЁС ВОЙНЫ", out.getvalue())

    def test_discovery_and_compilation_can_each_run_alone(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        prompts = []

        def create(**kwargs):
            prompt = kwargs["messages"][-1]["content"]
            prompts.append(prompt)
            content = ('{"description": "A calm man.", "ref_text": "Hello there.", "voice_traits": "calm"}'
                       if "compiling an audiobook character reference" in prompt
                       else '{"characters": [{"name": "A", "gender": "male"}]}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content=content))])

        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        script = [{"speaker": "A", "text": "Hello there."}, {"speaker": "NARRATOR", "text": "He said."}]
        progress = {"discovery_batches_done": 0, "speakers_done": []}

        def run(stop_after):
            return generate_personas.run_advanced_persona_generation(
                script, ["A"], {"A": ["Hello there."]}, {}, client, "m", None, root,
                types.SimpleNamespace(batch_size=40), progress, lambda: None, 100,
                stop_after=stop_after)

        with mock.patch.object(generate_personas, "_save_generated_preview", return_value=True) as save, \
                mock.patch.object(generate_personas.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run("discovery"), 0)
            self.assertEqual((len(prompts), save.call_count, progress["discovery_batches_done"]), (1, 0, 1))
            self.assertEqual(run("compile"), 0)
            # The second run only compiles: discovery is not repeated, no voice is designed.
            self.assertEqual((len(prompts), save.call_count), (2, 0))
            self.assertIn("compiling an audiobook character reference", prompts[1])
            self.assertEqual(progress["compiled"]["A"]["description"], "A calm man.")
            self.assertTrue(progress["compile_finished"])
            self.assertEqual(run(None), 0)
        # The third run designs the voice from the compiled persona, without the LLM.
        self.assertEqual(len(prompts), 2)
        self.assertEqual(save.call_args.args[4], "A calm man.")
        self.assertEqual(progress["speakers_done"], ["A"])

    def test_discovery_quotes_are_copied_from_the_numbered_entries(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        reply = ('{"A": {"features": ["tall"], "evidence": [41, {"entry_index": 42}, "41", 7, "a made-up quote"],'
                 ' "sample_lines": [42, "Come in", "Words A never said."]}}')
        prompts = []

        def create(**kwargs):
            prompts.append(kwargs["messages"][-1]["content"])
            content = reply if len(prompts) == 2 else '{"NARRATOR": {"features": ["calm"]}}'
            return types.SimpleNamespace(choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content=content))])

        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        script = [{"speaker": "NARRATOR", "text": f"Line {i}."} for i in range(40)] + [
            {"speaker": "NARRATOR", "text": "Filler."},
            {"speaker": "A", "text": "Hello there."},
            {"speaker": "NARRATOR", "text": "He said quietly."},
            {"speaker": "A", "text": "Come in."}]
        progress = {"discovery_batches_done": 0, "speakers_done": []}
        with contextlib.redirect_stdout(io.StringIO()):
            generate_personas.run_advanced_persona_generation(
                script, ["A", "NARRATOR"], {}, {}, client, "m", None, root,
                types.SimpleNamespace(batch_size=40), progress, lambda: None, 100, stop_after="discovery")
        self.assertIn("[41] A: Hello there.", prompts[1])
        ref = generate_personas._load_character_ref(os.path.join(root, "persona_refs"), "A")
        # Numbers outside the second batch (7) and quotes the batch does not have are dropped; a quote
        # the batch has stands for its entry. Entry 42 is evidence but no sample line: the narrator says it.
        self.assertEqual(ref["sample_lines"], ["Come in."])
        self.assertEqual(ref["observations"][0]["evidence"], [
            {"entry_index": 41, "quote": "Hello there."}, {"entry_index": 42, "quote": "He said quietly."}])
        self.assertEqual(ref["features"], ["tall"])

    def test_guide_facts_reach_the_compile_prompt(self):
        prompt = generate_personas._compile_character_prompt(
            {"name": "ANNA", "sample_lines": ["Hello there."]}, None, {"gender": "female", "about": "innkeeper"})
        self.assertIn("innkeeper", prompt)
        self.assertIn("voice_traits", prompt)
        prompt = generate_personas._compile_character_prompt(
            {"name": "ANNA"}, generate_personas.PERSONA_ADVANCED_PROMPT, None, "1. A calm passage.")
        self.assertIn("ref_choice", prompt)
        self.assertIn("1. A calm passage.", prompt)

    def test_only_stable_traits_become_the_character_style(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        take = os.path.join(root, "take.wav")
        sf.write(take, np.full(2400, 1000, dtype=np.int16), 24000)
        voice_config = {}
        with mock.patch.object(generate_personas, "_design_reference", lambda *a, **k: (take, "Hello there.", None)):
            ok = generate_personas._save_generated_preview(
                root, None, voice_config, "ANNA", "Female, 30, warm. Usually anxious and fearful.",
                "Hello there.", voice_traits="Female, about 30, warm mid pitch.")
        self.assertTrue(ok)
        self.assertEqual(voice_config["ANNA"]["character_style"], "Female, about 30, warm mid pitch.")
        self.assertIn("fearful", voice_config["ANNA"]["description"])

    def _design(self, heard_texts, max_seconds=30.0, ref_text="Зъясьте, мама! Укъяю козю."):
        """Run _design_reference with fake 1 s takes that Whisper hears as heard_texts, one per take,
        for an engine whose reference limit is max_seconds. Returns ((wav_path, ref_text, check),
        paths of the takes made); self.design_texts gets the text of each take."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        made = []
        self.design_texts = []
        test = self

        class Engine:
            def max_clone_ref_seconds(self):
                return max_seconds

            def generate_voice_design(self, description, sample_text):
                test.design_texts.append(sample_text)
                path = os.path.join(root, f"take{len(made)}.wav")
                sf.write(path, np.full(24000, 1000, dtype=np.int16), 24000)
                made.append(path)
                return path, 24000

        heard = iter(heard_texts)
        with mock.patch.object(ref_check, "transcribe", lambda path, language: next(heard)), \
                mock.patch.object(ref_check, "trim_silent_edges", lambda path: None), \
                contextlib.redirect_stdout(io.StringIO()):
            return generate_personas._design_reference(Engine(), "Girl, 6.", ref_text,
                                                       takes=len(heard_texts), language="ru"), made

    SENTENCE = "Мы пойдём туда завтра утром, когда рассветёт."   # 45 characters, about 4 s

    def test_espeech_first_take_text_fits_its_12_second_limit(self):
        text = " ".join([self.SENTENCE] * 7)   # 321 characters, about 27 s
        two = " ".join([self.SENTENCE] * 2)
        (_, ref_text, _), _ = self._design([two], max_seconds=12.0, ref_text=text)
        self.assertEqual((self.design_texts, ref_text), ([two], two))

    def test_drama3_first_take_keeps_the_usual_reference_length(self):
        text = " ".join([self.SENTENCE] * 7)
        self._design([text], max_seconds=30.0, ref_text=text)
        self.assertEqual(self.design_texts, [text])

    def test_a_take_below_the_match_bar_is_used_and_all_takes_are_kept(self):
        (wav_path, ref_text, check), made = self._design(["Ну мама.", "Здрасте, мама! Хочу козу."])
        self.assertEqual(wav_path, made[1])   # the better match
        self.assertEqual(ref_text, "Зъясьте, мама! Укъяю козю.")
        self.assertEqual([t["path"] for t in check["takes"]], [made[1], made[0]])
        self.assertEqual(check["takes"][0]["heard"], "Здрасте, мама! Хочу козу.")
        self.assertEqual(check["takes"][0]["text"], "Зъясьте, мама! Укъяю козю.")
        self.assertGreater(check["takes"][0]["match"], check["takes"][1]["match"])
        self.assertTrue(all(os.path.exists(p) for p in made))

    def test_a_take_that_matches_needs_no_check(self):
        (wav_path, ref_text, check), made = self._design(["Зъясьте, мама! Укъяю козю."])
        self.assertEqual((ref_text, check), ("Зъясьте, мама! Укъяю козю.", None))

    def test_takes_without_speech_fail(self):
        with self.assertRaisesRegex(RuntimeError, "no speech"):
            self._design(["", " "])

    def test_a_take_without_speech_is_not_offered(self):
        (wav_path, ref_text, check), made = self._design(["", "Здрасте, мама!"])
        self.assertEqual([t["path"] for t in check["takes"]], [made[1]])
        self.assertFalse(os.path.exists(made[0]))

    def _saved_low_match_voice(self):
        """A voice saved by _save_generated_preview from two takes that both missed the match bar.
        Returns (root, voice_config)."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        takes = []
        for n, level in enumerate((1000, 2000)):
            path = os.path.join(root, f"t{n}.wav")
            sf.write(path, np.full(2400, level, dtype=np.int16), 24000)
            takes.append(path)
        check = {"takes": [{"path": takes[0], "match": 0.78, "heard": "Здрасте, мама!", "text": "Зъясьте, мама!"},
                           {"path": takes[1], "match": 0.7, "heard": "Здесь мама!", "text": "Зъясьте, мама!"}]}
        voice_config = {}
        with mock.patch.object(generate_personas, "_design_reference",
                               lambda *a, **k: (takes[0], "Зъясьте, мама!", check)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(generate_personas._save_generated_preview(
                root, None, voice_config, "МЕЕХАЛА", "Girl, 6.", "Зъясьте, мама!"))
        return root, voice_config

    def test_a_low_match_voice_keeps_its_takes_for_the_fix_window(self):
        root, voice_config = self._saved_low_match_voice()
        entry = voice_config["МЕЕХАЛА"]
        self.assertEqual(entry["ref_text"], "Зъясьте, мама!")
        self.assertEqual(entry["ref_check"]["ref_audio"], entry["ref_audio"])
        self.assertEqual([t["match"] for t in entry["ref_check"]["takes"]], [0.78, 0.7])
        for take in entry["ref_check"]["takes"]:
            self.assertTrue(take["audio"].startswith("designed_voices/takes/"))
            self.assertTrue(os.path.exists(os.path.join(root, take["audio"])))

    def test_a_matching_new_clip_clears_an_open_check(self):
        root, voice_config = self._saved_low_match_voice()
        old_takes = [os.path.join(root, t["audio"]) for t in voice_config["МЕЕХАЛА"]["ref_check"]["takes"]]
        good = os.path.join(root, "good.wav")
        sf.write(good, np.full(2400, 500, dtype=np.int16), 24000)
        with mock.patch.object(generate_personas, "_design_reference", lambda *a, **k: (good, "Зъясьте!", None)), \
                contextlib.redirect_stdout(io.StringIO()):
            generate_personas._save_generated_preview(root, None, voice_config, "МЕЕХАЛА", "Girl, 6.", "Зъясьте!")
        self.assertNotIn("ref_check", voice_config["МЕЕХАЛА"])
        self.assertFalse(any(os.path.exists(p) for p in old_takes))

    def test_fix_uses_the_chosen_take_and_text(self):
        root, voice_config = self._saved_low_match_voice()
        entry = voice_config["МЕЕХАЛА"]
        take_files = [os.path.join(root, t["audio"]) for t in entry["ref_check"]["takes"]]
        second = sf.read(take_files[1], dtype="int16")[0]
        generate_personas.resolve_ref_check(root, voice_config, "МЕЕХАЛА", take=1, use="heard")
        self.assertEqual(entry["ref_text"], "Здесь мама!")
        self.assertNotIn("ref_check", entry)
        self.assertTrue(np.array_equal(sf.read(os.path.join(root, entry["ref_audio"]), dtype="int16")[0], second))
        self.assertFalse(any(os.path.exists(p) for p in take_files))
        with open(os.path.join(root, "designed_voices", "manifest.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)[0]["sample_text"], "Здесь мама!")

    def test_fix_with_the_script_text(self):
        root, voice_config = self._saved_low_match_voice()
        generate_personas.resolve_ref_check(root, voice_config, "МЕЕХАЛА", take=0, use="script")
        self.assertEqual(voice_config["МЕЕХАЛА"]["ref_text"], "Зъясьте, мама!")

    def test_fix_with_the_clip_in_use_leaves_the_clip_file_alone(self):
        # Its modification time is part of every rendered line's render signature.
        root, voice_config = self._saved_low_match_voice()
        entry = voice_config["МЕЕХАЛА"]
        ref = os.path.join(root, entry["ref_audio"])
        os.utime(ref, ns=(1_000_000_000, 1_000_000_000))
        generate_personas.resolve_ref_check(root, voice_config, "МЕЕХАЛА", take=0, use="script")
        self.assertEqual(os.stat(ref).st_mtime_ns, 1_000_000_000)
        self.assertNotIn("ref_check", entry)

    def test_fix_is_refused_without_an_open_check_or_after_the_clip_changed(self):
        root, voice_config = self._saved_low_match_voice()
        with self.assertRaisesRegex(ValueError, "take"):
            generate_personas.resolve_ref_check(root, voice_config, "МЕЕХАЛА", take=5, use="script")
        voice_config["МЕЕХАЛА"]["ref_audio"] = "clone_voices/other.wav"
        with self.assertRaisesRegex(ValueError, "another clip"):
            generate_personas.resolve_ref_check(root, voice_config, "МЕЕХАЛА", take=0, use="script")
        with self.assertRaisesRegex(ValueError, "no text check"):
            generate_personas.resolve_ref_check(root, {"A": {"type": "clone"}}, "A", take=0, use="script")


    def test_pick_ref_text_prefers_one_long_line(self):
        long_line = "з" * generate_personas.REF_TEXT_MIN_CHARS
        self.assertEqual(generate_personas.pick_ref_text(["Да.", "ж" * 50, long_line]), long_line)

    def test_pick_ref_text_skips_lines_far_under_30_seconds(self):
        # About 12 characters per second: 150 is ~12 s, 300 is ~25 s.
        self.assertEqual(generate_personas.pick_ref_text(["ж" * 150, "з" * 300]), "з" * 300)

    def test_pick_ref_text_joins_neighbouring_lines(self):
        half = generate_personas.REF_TEXT_MIN_CHARS // 2 + 1
        lines = ["а" * half, "б" * half, "в" * half]
        self.assertEqual(generate_personas.pick_ref_text(lines), lines[0] + " " + lines[1])

    def test_pick_ref_text_uses_all_a_quiet_speaker_has(self):
        lines = ["А если снова начнется?", "Мы пойдем туда завтра утром.", "Нет."]
        self.assertEqual(generate_personas.pick_ref_text(lines), " ".join(lines))

    def test_pick_ref_text_of_only_overlong_lines_is_the_first(self):
        too_long = generate_personas.REF_TEXT_MAX_CHARS
        self.assertEqual(generate_personas.pick_ref_text(["д" * (too_long + 80), "е" * (too_long + 30)]),
                         "д" * (too_long + 80))
        self.assertEqual(generate_personas.pick_ref_text([]), "")

    def test_persona_context_starts_with_the_narration_right_after_each_line(self):
        script = [{"speaker": "NARRATOR", "text": f"Before {i}."} for i in range(4)] + [
            {"speaker": "ОФИЦЕР", "text": "«Местонахождение: мир-корабль!»"},
            {"speaker": "NARRATOR", "text": "произнесла в тревоге одна из младших офицеров."},
            {"speaker": "NARRATOR", "text": "У неё не было доступа к карте."}]
        context = generate_personas._collect_narrator_context(script, "ОФИЦЕР", 4)
        self.assertEqual(context[:2], ["произнесла в тревоге одна из младших офицеров.", "Before 3."])
        self.assertEqual(len(context), 4)

    def test_reference_passages_come_from_the_book_and_the_llm_chooses_by_number(self):
        third = generate_personas.REF_TEXT_MIN_CHARS // 3 + 1
        lines = [f"{n} " + "ж" * (third - 2) for n in "абвгде"]
        candidates, from_narration = generate_personas.ref_candidates(lines, [], "A")
        # Neighbouring lines joined into passages that share no line.
        self.assertFalse(from_narration)
        self.assertEqual(len(candidates), 2)
        self.assertTrue(candidates[0].startswith("а ") and candidates[1].startswith("г "))
        self.assertTrue(all(generate_personas.REF_TEXT_MIN_CHARS <= len(c) <= generate_personas.REF_TEXT_MAX_CHARS
                            for c in candidates))
        self.assertIn("2. г ", generate_personas.format_ref_candidates(candidates, from_narration))
        self.assertEqual(generate_personas.chosen_ref_text({"ref_choice": "2"}, candidates, lines), candidates[1])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(generate_personas.chosen_ref_text({"ref_choice": 7}, candidates, lines), candidates[0])
            self.assertEqual(generate_personas.chosen_ref_text(None, candidates, lines), candidates[0])
        # A prompt that still asks for the text itself: a copied text is kept.
        self.assertEqual(generate_personas.chosen_ref_text({"ref_text": candidates[1]}, candidates, lines),
                         candidates[1])

    def test_reference_passages_with_codes_or_digits_are_offered_last(self):
        fill = "ж" * (generate_personas.REF_TEXT_MIN_CHARS - 5)
        lines = [f"Код KRRJ-1211 {fill}", f"Первый {fill}", f"Глава 23 {fill}", f"Второй {fill}"]
        candidates, _ = generate_personas.ref_candidates(lines, [], "A")
        self.assertEqual([c.split()[0] for c in candidates], ["Первый", "Второй", "Код", "Глава"])
        # Latin letters alone are a Latin book's text, not a code.
        self.assertFalse(generate_personas._hard_to_hear("The name of the maker, no doubt."))
        self.assertTrue(generate_personas._hard_to_hear("Пакс империалис, pax imperialis."))
        # Only as many as the limit, the easy ones kept.
        candidates, _ = generate_personas.ref_candidates(lines, [], "A", limit=3)
        self.assertEqual([c.split()[0] for c in candidates], ["Первый", "Второй", "Код"])

    def test_a_speaker_of_few_words_gets_narration_passages_from_their_scenes(self):
        narration = ["Юный голос, услышав который она закрыла глаза. " * 3, "Тени танцевали во мгле. " * 6]
        script = ([{"speaker": "NARRATOR", "text": "Она не могла разжать их."},
                   {"speaker": "ПРИЗРАК", "text": "– Джая,"}]
                  + [{"speaker": "NARRATOR", "text": t} for t in narration]
                  + [{"speaker": "ДЖАЯ", "text": "Нет."}, {"speaker": "NARRATOR", "text": "Конец сцены. " * 30}])
        candidates, from_narration = generate_personas.ref_candidates(["– Джая,"], script, "ПРИЗРАК")
        self.assertTrue(from_narration)
        # The nearest narration first: the run right after the line, then the one after the next speaker.
        self.assertEqual(candidates, [" ".join(" ".join(t.split()) for t in narration),
                                      generate_personas.shorten_ref_text("Конец сцены. " * 30, 340)])
        self.assertIn("narration passages", generate_personas.format_ref_candidates(candidates, True))
        self.assertEqual(generate_personas.ref_candidates(["Да."], [{"speaker": "A", "text": "Да."}], "A"), ([], True))
        self.assertIn("answer 0", generate_personas.format_ref_candidates([], True))

    def test_ref_text_may_span_two_lines(self):
        half = generate_personas.REF_TEXT_MIN_CHARS // 2
        a, b = "а" * half + ".", "б" * half + "."
        self.assertEqual(generate_personas._checked_ref_text(a + " " + b, [a, b, "Нет."]), a + " " + b)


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


class TaskLogTests(unittest.TestCase):
    def test_task_output_is_saved_to_a_log_file(self):
        import sys
        import app as app_module
        logs_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, logs_dir)
        state = {"running": False, "logs": []}
        with mock.patch.object(app_module, "TASK_LOGS_DIR", logs_dir), \
                mock.patch.dict(app_module.process_state, {"_test_task": state}):
            app_module.run_process([sys.executable, "-c", "print('Глава 1'); print(); print('rejected (attempt 1)')"],
                                   "_test_task")
        [name] = os.listdir(logs_dir)
        self.assertTrue(name.startswith("_test_task_") and name.endswith(".log"))
        with open(os.path.join(logs_dir, name), encoding="utf-8") as f:
            lines = [line.split(" ", 1)[1] for line in f.read().splitlines()]
        self.assertTrue(lines[0].startswith("$ "))
        self.assertEqual(lines[1:], ["Глава 1", "rejected (attempt 1)", "Task _test_task completed successfully."])
        self.assertEqual(state["logs"], lines[1:])
        self.assertFalse(state["running"])


class EpubTextTests(unittest.TestCase):
    def test_document_title_is_not_book_text(self):
        import app as app_module
        extractor = app_module._HTMLTextExtractor()
        extractor.feed("<html><head><title>Unknown</title></head><body><p>Глава.</p><p>Текст.</p></body></html>")
        self.assertEqual(extractor.get_text().split(), ["Глава.", "Текст."])


class _FakeDrama3Server:
    """Local HTTP server that answers /v1/audio/speech like audio.cpp and counts concurrent requests."""

    def __init__(self):
        self.bodies, self.active, self.max_active = [], 0, 0
        self.status, self.reply = 200, None
        self._lock = threading.Lock()
        buf = io.BytesIO()
        sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, format="WAV")
        self.wav = buf.getvalue()
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):   # /health
                self.send_response(200 if self.path == "/health" else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                with fake._lock:
                    fake.bodies.append(body)
                    fake.active += 1
                    fake.max_active = max(fake.max_active, fake.active)
                time.sleep(0.2)
                with fake._lock:
                    fake.active -= 1
                data = fake.wav if fake.reply is None else fake.reply
                try:
                    self.send_response(fake.status)
                    self.send_header("Content-Type", "audio/wav" if fake.status == 200 else "text/plain")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except ConnectionError:
                    pass   # the client gave up (timeout test)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Drama3ClientTests(unittest.TestCase):
    def setUp(self):
        self.server = _FakeDrama3Server()
        self.addCleanup(self.server.close)
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.ref = os.path.join(self.dir, "ангав.wav")
        sf.write(self.ref, np.zeros(2400, dtype=np.float32), 24000)
        self.client = drama3_tts.Drama3Client(self.server.url)

    def _out(self, name="out.wav"):
        return os.path.join(self.dir, name)

    def test_compose_input_puts_the_direction_in_brackets(self):
        self.assertEqual(drama3_tts.compose_input("Что?", "Brief, inquiring tone."), "[brief, inquiring tone] Что?")

    def test_compose_input_without_direction_is_the_text(self):
        self.assertEqual(drama3_tts.compose_input("Что?", "  "), "Что?")

    def test_compose_input_strips_brackets_and_adds_traits(self):
        self.assertEqual(drama3_tts.compose_input("Да.", "Sad [quiet].", "Male, low."), "[sad quiet; male, low] Да.")

    def test_brackets_in_the_text_become_parentheses(self):
        # Only the leading [direction] is a note to the model; text in parentheses is read.
        self.assertEqual(drama3_tts.compose_input("Глава 14 [Картинка: _3.jpg]", "Calm."),
                         "[calm] Глава 14 (Картинка: _3.jpg)")
        self.assertEqual(drama3_tts.compose_input("Сноска [1].", ""), "Сноска (1).")

    def test_request_carries_text_reference_and_seed(self):
        out = self._out()
        self.client.synthesize("[sad] Да.", self.ref, "Текст.", 7, out)
        self.assertEqual(self.server.bodies[-1], {"model": "drama-3", "input": "[sad] Да.", "voice_ref": self.ref,
                                                  "reference_text": "Текст.", "seed": 7})
        self.assertGreater(sf.info(out).frames, 0)

    def test_server_error_is_reported(self):
        self.server.status, self.server.reply = 500, b"boom"
        with self.assertRaisesRegex(drama3_tts.Drama3Error, "HTTP 500.*boom"):
            self.client.synthesize("Да.", self.ref, "Текст.", 1, self._out())

    def test_unreachable_server_says_how_to_start_it(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        client = drama3_tts.Drama3Client(f"http://127.0.0.1:{port}")
        with self.assertRaisesRegex(drama3_tts.Drama3Error, "not reachable.*Step 11"):
            client.synthesize("Да.", self.ref, "Текст.", 1, self._out())

    def test_slow_server_is_a_drama3_error(self):
        client = drama3_tts.Drama3Client(self.server.url, timeout=0.05)   # the fake answers after 0.2 s
        with self.assertRaisesRegex(drama3_tts.Drama3Error, "did not answer"):
            client.synthesize("Да.", self.ref, "Текст.", 1, self._out())

    def test_reply_that_is_not_audio_is_an_error(self):
        self.server.reply = b'{"error": "no"}'
        with self.assertRaisesRegex(drama3_tts.Drama3Error, "Drama 3 server did not return WAV"):
            self.client.synthesize("Да.", self.ref, "Текст.", 1, self._out())
        self.assertFalse(os.path.exists(self._out()))

    def test_requests_are_sent_one_at_a_time(self):
        clients = [self.client, drama3_tts.Drama3Client(self.server.url)]
        threads = [threading.Thread(target=clients[i % 2].synthesize,
                                    args=("Да.", self.ref, "Текст.", i, self._out(f"o{i}.wav")))
                   for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.server.bodies), 3)
        self.assertEqual(self.server.max_active, 1)

    def test_resolve_seed(self):
        self.assertEqual(drama3_tts.resolve_seed(5), 5)
        self.assertTrue(0 <= drama3_tts.resolve_seed(-1) < 2 ** 31)


class VoiceDesignClientTests(unittest.TestCase):
    def setUp(self):
        self.server = _FakeDrama3Server()
        self.addCleanup(self.server.close)
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.out = os.path.join(self.dir, "preview.wav")
        self.client = audiocpp_design.DesignClient(self.server.url)

    def test_request_carries_description_text_language_and_seed(self):
        self.client.design("Male, low.", "Текст.", "Russian", 7, self.out)
        self.assertEqual(self.server.bodies[-1], {"model": "qwen3-tts-voicedesign", "input": "Текст.", "seed": 7,
                                                  "options": {"instruct": "Male, low.", "language": "Russian"}})
        self.assertGreater(sf.info(self.out).frames, 0)

    def test_random_seed_is_left_to_the_server(self):
        self.client.design("Male, low.", "Текст.", "Russian", -1, self.out)
        self.assertNotIn("seed", self.server.bodies[-1])

    def test_server_error_is_reported(self):
        self.server.status, self.server.reply = 500, b"boom"
        with self.assertRaisesRegex(audiocpp_design.DesignError, "HTTP 500.*boom"):
            self.client.design("Male.", "Текст.", "Russian", 1, self.out)

    def test_unreachable_server_says_how_to_start_it(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        client = audiocpp_design.DesignClient(f"http://127.0.0.1:{port}")
        with self.assertRaisesRegex(audiocpp_design.DesignError, "not reachable.*Step 8"):
            client.design("Male.", "Текст.", "Russian", 1, self.out)

    def test_check_passes_when_the_server_answers(self):
        self.client.check()

    def test_check_says_how_to_start_a_missing_server(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with self.assertRaisesRegex(audiocpp_design.DesignError, "not reachable.*Step 8"):
            audiocpp_design.DesignClient(f"http://127.0.0.1:{port}").check()

    def test_reply_that_is_not_audio_is_an_error(self):
        self.server.reply = b'{"error": "no"}'
        with self.assertRaisesRegex(audiocpp_design.DesignError, "did not return WAV"):
            self.client.design("Male.", "Текст.", "Russian", 1, self.out)

    def test_slow_server_is_a_design_error(self):
        client = audiocpp_design.DesignClient(self.server.url, timeout=0.05)   # the fake answers after 0.2 s
        with self.assertRaisesRegex(audiocpp_design.DesignError, "Voice design server did not answer"):
            client.design("Male.", "Текст.", "Russian", 1, self.out)

    def test_requests_are_sent_one_at_a_time(self):
        threads = [threading.Thread(target=audiocpp_design.DesignClient(self.server.url).design,
                                    args=("Male.", "Текст.", "Russian", i, self.out + f"{i}.wav"))
                   for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.server.bodies), 3)
        self.assertEqual(self.server.max_active, 1)


class TTSSettingsTests(unittest.TestCase):
    def _engine(self, **tts_cfg):
        return tts.TTSEngine({"tts": dict({"mode": "local", "language": "Russian",
                                           "russian_clone_engine": "qwen"}, **tts_cfg)})

    def test_clone_instruct_modes(self):
        voice = {"character_style": "Male, low."}
        self.assertEqual(self._engine(clone_instruct_mode="line_and_traits")._clone_instructs(["Angry."], voice),
                         (["Angry."], "Male, low."))
        self.assertEqual(self._engine()._clone_instructs(["Angry."], voice), (["Angry."], ""))
        self.assertEqual(self._engine(clone_instruct_mode="reference_only")._clone_instructs(["Angry."], voice),
                         ([""], ""))

    def test_stress_engine_reads_a_marked_copy(self):
        engine = self._engine(russian_clone_engine="qwen_stress")
        with mock.patch.object(ru_stress, "prepare", lambda text: text + "́"):
            self.assertEqual(engine._clone_tts_text("Да"), "Да́")
        self.assertEqual(self._engine()._clone_tts_text("Да"), "Да")
        self.assertEqual(tts.clone_engine_name({"mode": "local", "language": "Russian",
                                                "russian_clone_engine": "qwen_stress"}), "qwen_stress")

    def test_drama3_is_the_default_russian_clone_engine(self):
        self.assertEqual(tts.clone_engine_name({"mode": "local", "language": "Russian"}), "drama3")
        self.assertEqual(tts.clone_engine_name({"mode": "external", "language": "Russian"}), "drama3")
        self.assertEqual(tts.clone_engine_name({"mode": "local", "language": "English"}), "qwen")

    def _drama3_engine(self, fail_on=None, **tts_cfg):
        """Drama 3 engine with a fake client; returns (engine, fake, voices, ref path, output dir)."""
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out)
        ref = os.path.join(out, "ref.wav")
        sf.write(ref, np.zeros(2400, dtype=np.float32), 24000)
        voices = {"A": {"type": "clone", "ref_audio": ref, "ref_text": "Ref.",
                        "character_style": "Male, low.", "seed": 3}}

        class FakeClient:
            calls = []

            def synthesize(self, tts_input, ref_audio_path, ref_text, seed, output_path):
                if fail_on is not None and tts_input.endswith(fail_on):
                    raise drama3_tts.Drama3Error("Drama 3 server returned HTTP 500: boom")
                if tts_input.endswith("Сбой."):
                    raise OSError("disk full")
                self.calls.append((tts_input, ref_audio_path, ref_text, seed))
                sf.write(output_path, np.zeros(2400, dtype=np.float32), 24000)

        engine = self._engine(russian_clone_engine="drama3", **tts_cfg)
        engine._drama3 = FakeClient()
        return engine, engine._drama3, voices, ref, out

    def test_drama3_clone_line_gets_its_direction(self):
        engine, fake, voices, ref, out = self._drama3_engine()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(engine.generate_voice("Да.", "Sad.", "A", voices, os.path.join(out, "a.wav")))
        self.assertEqual(fake.calls[-1], ("[sad] Да.", ref, "Ref.", 3))

    def test_drama3_instruct_modes(self):
        for mode, expected in (("line_and_traits", "[sad; male, low] Да."), ("reference_only", "Да.")):
            engine, fake, voices, ref, out = self._drama3_engine(clone_instruct_mode=mode)
            with contextlib.redirect_stdout(io.StringIO()):
                engine.generate_voice("Да.", "Sad.", "A", voices, os.path.join(out, "a.wav"))
            self.assertEqual(fake.calls[-1][0], expected)

    def test_drama3_batch_reports_every_chunk(self):
        engine, fake, voices, ref, out = self._drama3_engine(fail_on="Два.")
        chunks = [{"index": i, "speaker": "A", "text": t, "instruct": ""} for i, t in enumerate(["Раз.", "Два.", "Три."])]
        with contextlib.redirect_stdout(io.StringIO()):
            result = engine.generate_batch(chunks, voices, out, batch_seed=-1)
        self.assertEqual(result["completed"], [0, 2])
        self.assertEqual([i for i, _ in result["failed"]], [1])
        self.assertTrue(os.path.exists(os.path.join(out, "temp_batch_2.wav")))
        self.assertEqual([seed for *_, seed in fake.calls], [3, 3])   # the voice's own seed

    def test_drama3_batch_reports_a_line_that_fails_unexpectedly(self):
        engine, fake, voices, ref, out = self._drama3_engine()
        chunks = [{"index": i, "speaker": "A", "text": t, "instruct": ""} for i, t in enumerate(["Раз.", "Сбой.", "Три."])]
        with contextlib.redirect_stdout(io.StringIO()):
            result = engine.generate_batch(chunks, voices, out, batch_seed=-1)
        self.assertEqual(result["completed"], [0, 2])
        self.assertEqual([i for i, _ in result["failed"]], [1])

    def test_drama3_reference_limit(self):
        self.assertEqual(self._engine(russian_clone_engine="drama3").max_clone_ref_seconds(), 30.0)

    def _design(self, engine):
        """Run generate_voice_design; returns (wav_path, sample_rate) and deletes the preview afterwards."""
        with contextlib.redirect_stdout(io.StringIO()):
            wav_path, sr = engine.generate_voice_design("Male, low.", "Текст.", seed=5)
        self.addCleanup(os.remove, wav_path)
        return wav_path, sr

    def test_voice_design_uses_the_audiocpp_server_by_default(self):
        engine = self._engine()
        calls = []

        class FakeDesignClient:
            def design(self, description, text, language, seed, output_path):
                calls.append((description, text, language, seed))
                sf.write(output_path, np.zeros(2400, dtype=np.float32), 24000)

        engine._design_client = FakeDesignClient()
        with mock.patch.object(engine, "_init_local_design", side_effect=AssertionError("PyTorch model loaded")):
            wav_path, sr = self._design(engine)
        self.assertEqual(calls, [("Male, low.", "Текст.", "Russian", 5)])
        self.assertEqual(sr, 24000)
        self.assertGreater(sf.info(wav_path).frames, 0)

    def test_voice_design_pytorch_engine_loads_the_model(self):
        engine = self._engine(voice_design_engine="pytorch")
        model = types.SimpleNamespace(
            generate_voice_design=lambda **kw: ([np.zeros(2400, dtype=np.float32)], 24000))
        with mock.patch.object(engine, "_init_local_design", return_value=model):
            wav_path, sr = self._design(engine)
        self.assertEqual(sr, 24000)

    def test_voice_design_check_needs_no_server_with_pytorch(self):
        engine = self._engine(voice_design_engine="pytorch", voice_design_url="http://127.0.0.1:1")
        engine.check_voice_design()

    def test_voice_design_check_asks_the_audiocpp_server(self):
        engine = self._engine()
        engine._design_client = mock.Mock()
        engine.check_voice_design()
        engine._design_client.check.assert_called_once_with()

    def test_unknown_voice_design_engine_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "voice_design_engine"):
            self._engine(voice_design_engine="gpu")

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

    def test_only_the_stress_model_gets_the_streaming_layout(self):
        self.assertFalse(self._engine(russian_clone_engine="qwen_stress")._clone_non_streaming())
        self.assertTrue(self._engine()._clone_non_streaming())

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

    def test_split_in_two_prefers_the_sentence_end_nearest_the_middle(self):
        self.assertEqual(project.split_in_two("One two three. Four five six. Seven eight nine."),
                         ["One two three. Four five six.", "Seven eight nine."])
        self.assertEqual(project.split_in_two("alpha bravo charlie delta"), ["alpha bravo", "charlie delta"])
        self.assertEqual(project.split_in_two("word"), ["word"])

    def test_split_in_two_keeps_short_words_with_the_next_half(self):
        # Real line (chunk 161 of example1.txt): a half ending in "и" made Drama 3 add a junk word after it.
        self.assertEqual(project.split_in_two("Офицер легко улыбнулся и перешел к интересующей его теме:"),
                         ["Офицер легко улыбнулся и перешел", "к интересующей его теме:"])
        self.assertEqual(project.split_in_two("a b c d"), ["a b", "c d"])   # only short words: any space


class ClipCheckTests(unittest.TestCase):
    LINE = ("Между некоторыми до сих пор существует вражда, потому не дайте себя втянуть в любой спор. "
            "Если дойдет до драки, хватайте всех и волоките к бургомистру. Вопросы?")

    def test_cut_line_fails(self):
        # Real transcripts of renders of one line (chunk 23 of example1.txt).
        self.assertFalse(clip_check.ending_heard(
            self.LINE, "Между некоторыми до сих пор существует вражда. Потому не дайте себя втянуть в любой спор."))
        self.assertFalse(clip_check.ending_heard(
            self.LINE, "Если дойдет до драки, хватайте всех и волоките к бургомистру."))   # lost "Вопросы?"
        self.assertFalse(clip_check.ending_heard(self.LINE, "...втянуть в любой спор. Если дойдет,"))

    def test_complete_line_passes(self):
        self.assertTrue(clip_check.ending_heard(
            self.LINE, "втянуть в любой спор, если дойдет до драки. Хватайте всех и волоките к бургомистру. Вопросы?"))
        self.assertTrue(clip_check.ending_heard(
            self.LINE, "спор если дойдет до драки хватайте всех и волоките бургомистру вопросы"))
        self.assertTrue(clip_check.ending_heard("Это около трёх миль от Терандиха.", "это около трех миль от Тирандиха"))
        self.assertTrue(clip_check.ending_heard("Хорошо́, э́то Тринадцатый полк.", "Хорошо, это Тринадцатый полк. Спасибо."))

    def test_apostrophe_inside_a_word_does_not_split_it(self):
        # Real render of chunk 13 of example1.txt: an invented name written with a stress apostrophe.
        self.assertTrue(clip_check.ending_heard(
            "охранять дорогу от атаки… ну скажем, Винде'канна.",
            "охранять дорогу от атаки, ну скажем, виндеканно.", "russian"))

    def test_short_lines_are_not_checked(self):
        self.assertFalse(clip_check.needs_check("Да, господин."))
        self.assertTrue(clip_check.needs_check("Да, господин лейтенант."))

    def test_review_marks_each_word(self):
        line, heard = clip_check.compare_words(
            self.LINE, "т. Если дойдет до драки, хватайте всех и волакити к бургомистру.", "russian")
        states = dict(zip([w for w, _ in line], [s for _, s in line]))
        self.assertEqual(states["спор."], "before")          # before the part the transcript covers
        self.assertEqual(states["драки,"], "same")
        self.assertEqual(states["волоките"], "similar")      # misheard
        self.assertEqual(states["Вопросы?"], "missing")      # the cut ending
        self.assertEqual(heard[0], ["т.", "before"])
        line, heard = clip_check.compare_words("Их было 5-ти.", "их было пяти и всё", "russian")
        self.assertEqual(line, [["Их", "same"], ["было", "same"], ["5-ти.", "similar"]])
        self.assertEqual([s for _, s in heard], ["same", "same", "similar", "extra", "extra"])

    def test_number_tokens_are_suppressed(self):
        # Whisper writes "в 426-й раз" for a line that spells the number out.
        class Tokenizer:
            vocab = {"Ġ426": 1, "-": 2, "й": 3, "Ġраз": 4, "7": 5}

            def get_vocab(self):
                return self.vocab

            def convert_tokens_to_string(self, tokens):
                return "".join(tokens).replace("Ġ", " ")

        self.assertEqual(ref_check.digit_token_ids(Tokenizer()), [1, 5])

    def test_digits_in_the_line_match_spelled_numbers(self):
        # Whisper spells numbers out, so a line written with digits must still pass.
        self.assertTrue(clip_check.ending_heard(
            "В этом году луна будет светить в 426-й раз.",
            "В этом году Луна будет светить в четыреста двадцать шестой раз.", "russian"))
        self.assertTrue(clip_check.ending_heard(
            "Их было не больше 5-ти, а потом пришли ещё 12.",
            "их было не больше пяти а потом пришли еще двенадцать", "russian"))
        self.assertTrue(clip_check.ending_heard(
            "The parade passed by on the 21st", "the parade passed by on the twenty-first", "english"))
        self.assertFalse(clip_check.ending_heard(
            "В этом году луна будет светить в 426-й раз.", "В этом году Луна будет светить", "russian"))
        self.assertGreater(ref_check.text_match("Мне 30 лет.", "Мне тридцать лет.", "russian"), 0.95)
        self.assertEqual(ref_check.spell_numbers("в 426-й раз", None), "в 426-й раз")   # Auto: unchanged
        # Letters glued to a number beyond an ending are a word; such a number is read as an ordinal.
        self.assertEqual(ref_check._normalize("Глава 23РАССВЕТ", "russian"), "глава двадцать третий рассвет")
        # Digit groups are one number; leading zeros and the letters of a code are read one by one.
        self.assertEqual(ref_check._normalize("Warhammer 40,000 и 200 000", "russian"),
                         "вархаммер сорок тысяч и двести тысяч")
        self.assertEqual(ref_check._normalize("AL-141-0-CVI-55-(0023)", "russian"),
                         "ал сто сорок один ноль кви пятьдесят пять ноль ноль двадцать три")

    def test_latin_words_match_their_cyrillic_transcript(self):
        # Real accepted renders of example1.txt: Whisper writes Latin words in Cyrillic.
        problem = clip_check.whole_line_problem
        self.assertEqual(problem("Император покорил всех и Pax Imperialis поднялся из руин.",
                                 "Император покорил всех, и Пакс Империалис поднялся из руин.", 5.0, "russian"), "")
        self.assertEqual(problem("В богохульных текстах, погребённых в Гексархионских хранилищах, оно называлосьcruciamen.",
                                 "В богохульных текстах, погребенных в гексархионских хранилищах, оно называлось «круциамен».",
                                 7.0, "russian"), "")
        self.assertEqual(problem("Warhammer 40,000 всегда был о том, что всё рушится на части.",
                                 "Вор Хаммерд Сорок Тысяч всегда был о том, что все рушится на части.", 6.0, "russian"), "")
        self.assertEqual(problem("Император покорил всех и Pax Imperialis поднялся из руин.",
                                 "Император покорил всех, и Пакс Империалис Чарли поднялся из руин.", 5.0, "russian"),
                         "extra words")

    def test_lines_with_codes_are_heard_with_digits(self):
        self.assertEqual([clip_check.has_code(t) for t in (
            "KRRJ-1211 (F) приказал", "Альфа-Ро-25 видел", "о проходе HG-245-12-12?", "в 426-й раз",
            "Глава 24СМЕРТЬ МЕЧТЫ", "не больше 5-ти", "Warhammer 40,000")],
            [True, True, True, False, False, False, False])
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out)
        path = os.path.join(out, "clip.wav")
        sf.write(path, np.zeros(16000 * 5, dtype=np.float32), 16000)
        line = "KRRJ-1211 (F) приказал остановиться."
        with mock.patch.object(ref_check, "transcribe", return_value="KRRJ-1211 (F) приказал остановиться") as hear:
            self.assertTrue(clip_check.check_clip(path, line, "russian", whole=True)[0])
            clip_check.check_clip(path, "Он приказал всем остановиться.", "russian")
        self.assertEqual([c.kwargs["digits"] for c in hear.call_args_list], [True, False])
        # Real renders of example1.txt: Whisper groups a code's digits its own way, so the digits of a
        # line with a code are left out on both sides; the clip may still be as long as the whole line.
        problem = clip_check.whole_line_problem
        self.assertEqual(problem("– произнесла AL-141-0-CVI-55-(0023).", "Произнесла АЛ-10410CVI-55-0023.",
                                 7.5, "russian"), "")
        self.assertEqual(problem("Эхо-Эхо-71 задумался.", "Эхо-эхо 71 задумался.", 2.5, "russian"), "")
        self.assertEqual(problem("существо. AL-141-0-CVI-55-(0023)запустила в своих замедленных мозговых процессах",
                                 "существо. AL-1410CVI-55-0023 запустила в своих замедленных мозговых процессах",
                                 6.0, "russian"), "")
        self.assertEqual(problem("существо. AL-141-0-CVI-55-(0023)запустила в своих замедленных мозговых процессах",
                                 "существо. AL-1410CVI-55-0023 запустила мозговых процессах", 6.0, "russian"),
                         "misses words")

    def test_text_match_scores_a_long_reference_text_by_its_differences(self):
        # A child's lisp spelled out in the book; Whisper writes the words it hears in normal spelling.
        expected = ("Зъясьте, мама! Укъяю козю, И ты? Ага… а баяська? Сьо такое взюсенний? Сьо, спьясиваю! Хм! "
                    "Яя спит. Мама сисяс пьиет. Я озьна бить тут. Селий ень спи. Я тозе спая и не укьяя козек. "
                    "Они убизяли. Йозовие. Хацю козю, Яя боеет? Я… я хацю укьясть козю сицяс! "
                    "Пасиму у ниво язисованае лисо?")
        heard = ("Здрасте, мама! Укьяй, указуй ты! Ага, обаясь-ка! Все такое взященний! Все, спиасиваю? Ммм, "
                 "Яя спит! Мама сейчас спит! Я знабить тут, все ли ень спи! Я тоже спая и не укьяй, а козек! "
                 "Они убежали, Ёзовье! Хачу козю, яя обаят! Я, я хочу китос козю сейчас! Пасиму, у него "
                 "язисована Иллиса!")
        self.assertGreater(ref_check.text_match(expected, heard, "russian"), 0.7)


    def test_speech_windows_cut_at_a_quiet_point(self):
        rng = np.random.default_rng(0)
        audio = rng.uniform(-0.5, 0.5, 16000 * 40).astype(np.float32)
        audio[16000 * 22:16000 * 22 + 8000] = 0.0
        windows = ref_check.speech_windows(audio, 16000)
        self.assertEqual(len(windows), 2)
        self.assertTrue(22.0 <= windows[0][1] / 16000 <= 22.5)
        self.assertEqual((windows[0][0], windows[1][0], windows[1][1]), (0, windows[0][1], len(audio)))
        self.assertEqual(ref_check.speech_windows(audio[:160000], 16000), [(0, 160000)])

    def test_whole_line_problem_reasons(self):
        first, middle, last = ("Между некоторыми до сих пор существует вражда, потому не дайте себя втянуть в любой спор.",
                               "Если дойдет до драки, хватайте всех и волоките к бургомистру.", "Вопросы?")
        self.assertEqual(" ".join((first, middle, last)), self.LINE)
        problem = clip_check.whole_line_problem
        self.assertEqual(problem(self.LINE, self.LINE, 14.0, "russian"), "")
        self.assertEqual(problem(self.LINE, middle + " " + last, 10.0, "russian"), "misses words")
        self.assertEqual(problem(self.LINE, self.LINE + " " + self.LINE, 28.0, "russian"), "repeats words")
        self.assertEqual(problem(self.LINE, self.LINE, 60.0, "russian"), "too long")
        self.assertEqual(problem(self.LINE, first + " " + middle, 13.0, "russian"), "ends early")

    # Real Drama 3 renders of example1.txt (chunks 2, 4, 23) with their whole-clip transcripts.
    REPEAT_LINE = 'Долина Маверс открывалась перед ними постепенно, как цветок распускает лепестки на рассвете. Это было лучшим сравнением, которое пришло Кеннету в голову. Они двигались по дороге над долиной, направляясь в сторону ближайшего спуска, и по мере того, как уходила утренняя мгла, видели все больше и больше. Сначала крыши домов лежащего у подножия горы городка, потом панораму полей и лугов, затем серую ленту реки, окруженной блестящими стеклышками рыбных прудов.'
    REPEAT_HEARD = 'Долина Маверс открывалась перед ними постепенно, как цветок распускает лепестки на рассвете. Цветок распускает лепестки на рассвете. Это было лучшим сравнением, которое пришло к Кеннету в голову. Они двигались по дороге над долиной, направляясь в сторону ближайшего спуска, и по мере того, как уходила утренняя мгла, видели все больше и больше. Сначала крыши домов, лежащего у подножия горы городка, потом панораму полей и лугов, затем серую ленту реки, окруженной блестящими стеклышками рыбных прудов.'
    JUNK_LINE = 'Между двумя городками насчитал несколько селений, и не каких–то деревушек, а полноценных богатых сел, по несколько десятков домов в каждой.'
    JUNK_HEARD = 'Между двумя городками насчитал несколько селений, и не продились каких-то деревушек, а полноценных богатых сел, по несколько десятков домов в каждой.'
    LOOP_LINE = 'Хорошо, это около трех миль от Терандиха. Если нужно отлучиться, обращаетесь ко мне или своему десятнику. Центр долины под охраной парней из Тринадцатого и Восьмого полков, дальний конец долины выпал Четвертому, значит это не наши проблемы. За городом будет торг, на который соберутся люди со всей долины, все местные рода. Между некоторыми до сих пор существует вражда, потому не дайте себя втянуть в любой спор. Если дойдет до драки, хватайте всех и волоките к бургомистру. Вопросы?'
    LOOP_HEARD = 'Хорошо. Это около трех миль от Муша. Тирандиха. Если нужно отлучиться, обращайтесь ко мне или своему десятнику. Центр долины под охраной парней из тринадцатого и восьмого полков. Дальний конец долины выпал четвертому. Значит, Это не наши. Хорошо. Это около трех миль от Мше. За городом будет торг, на который соберутся люди со всей долины. Все местные рода. Между некоторыми до сих пор существует вражда. Потому не дайте себя втянуть в любой спор. Если дойдет до драки, хватайте всех и волоките к бургомистру. Вопросы?'

    def test_repeated_phrase_in_a_long_line_fails(self):
        self.assertEqual(clip_check.whole_line_problem(self.REPEAT_LINE, self.REPEAT_HEARD, 39.5, "russian"),
                         "repeats words")
        self.assertEqual(clip_check.whole_line_problem(self.LOOP_LINE, self.LOOP_HEARD, 42.1, "russian"),
                         "repeats words")

    def test_inserted_junk_word_fails(self):
        self.assertEqual(clip_check.whole_line_problem(self.JUNK_LINE, self.JUNK_HEARD, 11.9, "russian"),
                         "extra words")

    def test_small_transcript_differences_pass(self):
        problem = clip_check.whole_line_problem
        # Whisper adds a preposition, hears a child's lisp as other words, or appends a sign-off.
        self.assertEqual(problem("Это было лучшим сравнением, которое пришло Кеннету в голову.",
                                 "Это было лучшим сравнением, которое пришло к Кеннету в голову.", 5.0, "russian"), "")
        self.assertEqual(problem("Яя спит. Мама сисяс пьиет. Я озьна бить тут.",
                                 "Яя спит, мама сися спит, Я ось набить тут.", 7.1, "russian"), "")
        self.assertEqual(problem(self.LINE, self.LINE + " Спасибо.", 14.0, "russian"), "")

    # Real Drama 3 render of chunk 911 of example1.txt, cut by the server after "мягким": the clip
    # reads the first sentence twice, Whisper writes it once, so only the two dropped words show.
    DROP_LINE = 'Черноволосый мужчина, представленный как Баленн-дит-Варес, отозвался мягким тихим голосом. Но улыбка была как у злого пса.'
    DROP_HEARD = 'Черноволосый мужчина, представленный как Бален Дит Варес, отозвался мягким. Но улыбка была как у злого пса.'

    def test_dropped_phrase_inside_the_line_fails(self):
        self.assertEqual(clip_check.whole_line_problem(self.DROP_LINE, self.DROP_HEARD, 15.0, "russian"),
                         "misses words")

    def test_unwritten_laughter_and_joined_name_pass(self):
        # Real passing renders (chunks 784 and 489): Whisper writes no laughter and hears a
        # hyphenated invented name as one word.
        problem = clip_check.whole_line_problem
        self.assertEqual(problem(
            'Местные быстро смекнули, прямо с неба падает добро, которое не исчезнет, вот так то. Много животных было… ха–ха–ха… присвоено. Это была настоящая гонка – кто окажется быстрее: мы или ближайший горожанин.',
            'Местные быстро смекнули. Прямо с неба падает добро, которое не исчезнет. Вот так-то. Много животных было присвоено. Это была настоящая гонка. Кто окажется быстрее? Мы или ближайший горожанин?',
            15.0, "russian"), "")
        self.assertEqual(problem(
            'Берения–кас–Онелль преждевременно рожает. Должна быть двойня, трудные роды. Когда умерла старая Вельда, я стала акушеркой в этом городе, от племянницы чародея другого и не ждали.',
            'Берения Касанель преждевременно рожает. Должна быть двойня. Трудные роды. Когда умерла старая Вельда, я стала акушеркой в этом городе. От племянницы-чародея другого и не ждали.',
            14.0, "russian"), "")

    def test_other_word_boundaries_pass_but_junk_spoken_into_them_fails(self):
        # Real complete renders of example1.txt that failed before: a word glued in the book,
        # "не правда" heard as one word, an invented name heard as two, a heading that lost its line break.
        problem = clip_check.whole_line_problem
        self.assertEqual(problem("Он наполовинуподнял руку с оружием, прежде чем Диоклетиан встал перед ним:",
                                 "Он наполовину поднял руку с оружием, прежде чем Диоклетиан встал перед ним.",
                                 6.0, "russian"), "")
        self.assertEqual(problem("Не правда. Ты плакал ночью, когда умерла твоя мать. Ты просто не помнишь.",
                                 "Неправда. Ты плакал ночью, когда умерла твоя мать. Ты просто не помнишь.",
                                 6.0, "russian"), "")
        self.assertEqual(problem("Чжаньмадао покачал головой:", "Джань Мадао покачал головой.", 3.0, "russian"), "")
        self.assertEqual(problem(
            "Глава 23РАССВЕТ. ПРИЧИНА ПРОСВЕЩЕНИЯ. КОГДА ОСТАНУТСЯ ТОЛЬКО ПЕПЕЛ И ПЫЛЬ",
            "Глава двадцать третья. Рассвет. Причина просвещения. Когда останутся только пепел и пыль.",
            8.0, "russian"), "")
        self.assertEqual(problem("Чжаньмадао покачал головой и отвернулся к окну.",
                                 "Кхем Джань Мадао покачал головой и отвернулся к окну.", 4.0, "russian"),
                         "extra words")
        self.assertEqual(problem("Он наполовинуподнял руку с оружием, прежде чем Диоклетиан встал перед ним:",
                                 "Он наполовину ааам поднял руку с оружием, прежде чем Диоклетиан встал перед ним.",
                                 6.0, "russian"), "extra words")

    def test_whole_check_hears_the_whole_clip(self):
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out)
        path = os.path.join(out, "clip.wav")
        sf.write(path, np.zeros(16000 * 14, dtype=np.float32), 16000)
        with mock.patch.object(ref_check, "transcribe", return_value=self.LINE) as transcribe:
            self.assertEqual(clip_check.check_clip(path, self.LINE, "russian", whole=True), (True, self.LINE, ""))
        self.assertEqual(transcribe.call_count, 1)
        self.assertIsNone(transcribe.call_args.kwargs.get("last_seconds"))

    def test_tail_check_reports_its_reason(self):
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out)
        path = os.path.join(out, "clip.wav")
        sf.write(path, np.zeros(16000 * 14, dtype=np.float32), 16000)
        with mock.patch.object(ref_check, "transcribe", return_value="Между некоторыми до сих пор"):
            self.assertEqual(clip_check.check_clip(path, self.LINE, "russian"),
                             (False, "Между некоторыми до сих пор", "ends early"))


class _Engine:
    """Writes a short tone for every request; drop_last leaves the last batch item unreported.
    line_by_line reports each batch item through on_item, then calls after_item, as Drama 3 does."""
    mode = "local"

    def __init__(self, drop_last=False):
        self.drop_last = drop_last
        self.line_by_line = False
        self.after_item = lambda index: None

    def generate_voice(self, text, instruct, speaker, voice_config, output_path):
        sf.write(output_path, np.full(2400, 1000, dtype=np.int16), 24000)
        return True

    def generate_batch(self, chunks, voice_config, output_dir, batch_seed=-1, on_item=None):
        done = chunks[:-1] if self.drop_last else chunks
        for c in done:
            self.generate_voice(c["text"], "", c["speaker"], voice_config,
                                os.path.join(output_dir, f"temp_batch_{c['index']}.wav"))
            if self.line_by_line and on_item:
                on_item(c["index"])
                self.after_item(c["index"])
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

    def test_drama3_lines_are_built_to_fit_one_generation_pass(self):
        sentence = "Это довольно длинное предложение для проверки. "
        with open(os.environ["ALEXANDRIA_CONFIG_PATH"], "w", encoding="utf-8") as f:
            json.dump({"tts": {"mode": "local", "language": "Russian", "russian_clone_engine": "drama3",
                               "clone_instruct_mode": "line_and_traits", "drama3_max_input_chars": 200}}, f)
        with open(os.path.join(self.root, "voice_config.json"), "w", encoding="utf-8") as f:
            json.dump({"A": {"type": "clone", "character_style": "Male, about 40, low-pitched."},
                       "Q": {"type": "custom"}}, f)
        with open(self.pm.script_path, "w", encoding="utf-8") as f:
            json.dump([{"speaker": "A", "text": sentence * 8, "instruct": "Calm, tired."},
                       {"speaker": "A", "text": sentence, "instruct": "Calm, tired."},
                       {"speaker": "Q", "text": sentence * 8, "instruct": "Calm."}], f)
        chunks = self.pm.load_chunks()
        voices = self.pm._load_voice_config()
        a_chunks = [c for c in chunks if c["speaker"] == "A"]
        self.assertGreater(len(a_chunks), 2)
        for c in a_chunks:
            sent = drama3_tts.compose_input(c["text"], c["instruct"], voices["A"]["character_style"])
            self.assertLessEqual(len(sent), 200)
        # Voices Drama 3 does not render keep the general limit (max_chunk_chars, 500).
        self.assertEqual([c["text"] for c in chunks if c["speaker"] == "Q"], [(sentence * 8).strip()])
        self.assertEqual(" ".join(c["text"] for c in a_chunks), (sentence * 9).strip())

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

    def test_drama3_settings_change_the_render_signature(self):
        voices = {"A": {"type": "clone", "ref_audio": "x.wav", "ref_text": "Ref."}}
        chunk = {"speaker": "A", "text": "Да.", "instruct": "Sad."}
        base = {"mode": "local", "language": "Russian", "russian_clone_engine": "drama3"}
        signature = self.pm.render_signature(chunk, voices, base)
        self.assertNotEqual(signature, self.pm.render_signature(
            chunk, voices, dict(base, clone_instruct_mode="reference_only")))
        self.assertNotEqual(signature, self.pm.render_signature(chunk, voices, dict(base, drama3_model="other")))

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

    def test_undone_edit_gives_the_line_its_clip_status_back(self):
        self.pm.load_chunks()
        self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
        self.pm.update_chunk(0, {"text": "Changed."})
        self.assertEqual(self.pm.load_chunks()[0]["status"], "pending")
        self.pm.update_chunk(0, {"text": "One.", "instruct": "calm", "speaker": "NARRATOR"})
        self.assertEqual(self.pm.load_chunks()[0]["status"], "done")
        # A failed, unaccepted clip check belongs to the clip and comes back with it.
        uid = self.pm.load_chunks()[1]["uid"]
        self.pm._update_chunks_by_uid({uid: {"status": "error", "check": {"ok": False, "reason": "ends early"}}})
        self.pm.update_chunk(1, {"instruct": "calm"})
        self.assertEqual(self.pm.load_chunks()[1]["status"], "pending")
        self.pm.update_chunk(1, {"instruct": "tense"})
        self.assertEqual(self.pm.load_chunks()[1]["status"], "error")
        # Saving unchanged fields (the Editor saves a row before rendering it) keeps the status.
        self.pm.update_chunk(2, {"text": "Three!", "instruct": "", "speaker": "A"})
        self.assertEqual(self.pm.load_chunks()[2]["status"], "done")

    def test_speaker_checks_skip_lines_marked_fine_until_speaker_or_text_changes(self):
        book = os.path.join(self.root, "book.txt")
        with open(book, "w", encoding="utf-8") as f:
            f.write("   – Сагиттар, – произнёс Император голосом.\n   – Мой король?\n")
        with open(os.path.join(self.root, "state.json"), "w", encoding="utf-8") as f:
            json.dump({"input_file_path": book}, f)
        with open(self.pm.script_path, "w", encoding="utf-8") as f:
            json.dump([{"speaker": "ИМПЕРАТОР", "text": "Сагиттар,", "instruct": "a"},
                       {"speaker": "NARRATOR", "text": "– произнёс Император голосом.", "instruct": "b"},
                       {"speaker": "NARRATOR", "text": "Мой король?", "instruct": "c"}], f)
        uid = self.pm.load_chunks()[2]["uid"]
        flags = self.pm.speaker_checks()
        self.assertEqual([(f["uid"], f["id"], f["kind"]) for f in flags], [(uid, 2, "speech_in_narration")])

        self.assertIsNone(self.pm.set_speaker_ok(2, True)[1])
        self.assertEqual(self.pm.speaker_checks(), [])
        self.pm.update_chunk(2, {"instruct": "d", "speaker": "NARRATOR", "text": "Мой король?"})
        self.assertEqual(self.pm.speaker_checks(), [])  # nothing the check reads changed
        self.pm.update_chunk(2, {"speaker": "ИМПЕРАТОР"})
        self.pm.update_chunk(2, {"speaker": "NARRATOR"})
        self.assertEqual(len(self.pm.speaker_checks()), 1)

        self.pm.set_speaker_ok(2, True)
        self.pm.set_speaker_ok(2, False)
        self.assertEqual(len(self.pm.speaker_checks()), 1)
        self.assertEqual(self.pm.set_speaker_ok(9, True), (None, "Invalid chunk index"))

    def test_relabel_renames_every_line_of_a_speaker(self):
        self.pm.load_chunks()
        self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
        self.pm.set_speaker_ok(0, True)
        self.pm._update_chunks_by_uid({self.pm.load_chunks()[1]["uid"]: {"status": "error"}})
        with open(os.path.join(self.root, "voice_config.json"), "w", encoding="utf-8") as f:
            json.dump({"A2": {"type": "custom", "alias_of": "A"}}, f)

        self.assertEqual(self.pm.relabel_speaker("NARRATOR", "B"), 2)
        self.assertEqual(self.pm.relabel_speaker("A", "A2"), 1)
        chunks = self.pm.refresh_stale()
        self.assertEqual([c["speaker"] for c in chunks], ["B", "B", "A2"])
        self.assertNotIn("speaker_ok", chunks[0])
        # A new voice needs a new clip; another label of the same voice keeps it.
        self.assertEqual([c["status"] for c in chunks], ["pending", "pending", "done"])
        for old, new in (("B", " "), ("B", "B")):
            with self.assertRaises(ValueError):
                self.pm.relabel_speaker(old, new)

    def test_chunks_tag_changes_with_each_input_of_the_chunk_list(self):
        ref = os.path.join(self.root, "ref.wav")
        with open(ref, "wb") as f:
            f.write(b"x")
        voices_path = os.path.join(self.root, "voice_config.json")
        with open(voices_path, "w", encoding="utf-8") as f:
            json.dump({"NARRATOR": {"type": "clone", "ref_audio": "ref.wav"},
                       "A": {"type": "clone", "ref_audio": "ref.wav"}}, f)
        self.pm.load_chunks()
        self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
        # A refresh reads a reference file's stat once, however many lines use it.
        with mock.patch("os.stat", wraps=os.stat) as stat:
            self.assertEqual([c["status"] for c in self.pm.refresh_stale()], ["done"] * 3)
        self.assertEqual(sum(call.args[0] == ref for call in stat.call_args_list), 1)

        tags = [self.pm.chunks_tag()]
        self.assertEqual(self.pm.chunks_tag(), tags[0])

        def write(path, data):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)

        for change in (lambda: self.pm.update_chunk(0, {"text": "Changed."}),
                       lambda: os.utime(ref, ns=(10 ** 18, 10 ** 18)),
                       lambda: write(voices_path, {"A": {"type": "clone", "ref_audio": "ref.wav", "seed": 1}}),
                       lambda: write(os.environ["ALEXANDRIA_CONFIG_PATH"],
                                     {"tts": {"mode": "local", "language": "Russian"}})):
            change()
            tags.append(self.pm.chunks_tag())
        self.assertEqual(len(set(tags)), len(tags))

    def test_single_speaker_script_gets_no_speaker_checks(self):
        book = os.path.join(self.root, "book.txt")
        with open(book, "w", encoding="utf-8") as f:
            f.write("   – Сагиттар, – произнёс Император голосом.\n   – Мой король?\n")
        with open(os.path.join(self.root, "state.json"), "w", encoding="utf-8") as f:
            json.dump({"input_file_path": book}, f)
        # Single-speaker mode labels every line with one name, "Narrator" by default.
        with open(self.pm.script_path, "w", encoding="utf-8") as f:
            json.dump([{"speaker": "Narrator", "text": "– Сагиттар, – произнёс Император голосом.", "instruct": ""},
                       {"speaker": "Narrator", "text": "– Мой король?", "instruct": ""}], f)
        self.pm.load_chunks()
        self.assertEqual(self.pm.speaker_checks(), [])

    def test_speaker_checks_need_the_book(self):
        self.pm.load_chunks()
        self.assertIsNone(self.pm.speaker_checks())


class _RecordingEngine(_Engine):
    """_Engine that records the texts and seed of every batch call."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def generate_batch(self, chunks, voice_config, output_dir, batch_seed=-1, on_item=None):
        self.calls.append(([c["text"] for c in chunks], batch_seed))
        return super().generate_batch(chunks, voice_config, output_dir, batch_seed, on_item)


class ClipCheckRenderTests(unittest.TestCase):
    """Render bookkeeping of clip checks, with a fake speech recognizer."""
    LINES = ["The first line is fine.", "Second line ends early. It loses this sentence.",
             "The third line is fine."]

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.cfg = os.path.join(self.root, "config.json")
        self._config(check_clips=True)
        env = mock.patch.dict(os.environ, {"ALEXANDRIA_CONFIG_PATH": self.cfg})
        env.start()
        self.addCleanup(env.stop)
        with open(os.path.join(self.root, "annotated_script.json"), "w", encoding="utf-8") as f:
            json.dump([{"speaker": s, "text": t, "instruct": ""} for s, t in zip("ABC", self.LINES)], f)
        self.pm = project.ProjectManager(self.root)
        self.pm.engine = _RecordingEngine()
        self.bad_checks_left = 0   # checks of line 2 that fail before it passes
        self.same_heard = False    # every failed check of line 2 hears the same words
        self.wholes = []           # the `whole` flag of every check
        self.pm.clip_checker = clip_check.ClipChecker(self.pm._apply_check_result, check_fn=self._check)
        self.pm.load_chunks()

    def _config(self, **tts):
        with open(self.cfg, "w", encoding="utf-8") as f:
            json.dump({"tts": dict({"mode": "local"}, **tts)}, f)

    def _check(self, path, text, language, whole):
        self.wholes.append(whole)
        if text == self.LINES[1] and self.bad_checks_left:
            self.bad_checks_left -= 1
            # Each take of a line is heard differently, unless same_heard is set.
            heard = "Second line ends early." if self.same_heard else f"Second line ends {'early ' * len(self.wholes)}"
            return False, heard, "ends early"
        return True, text, ""

    def _render(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.pm.render_with_checks(
                [0, 1, 2], lambda idx: self.pm.generate_chunks_batch(idx, -1, 3), 3, log=lambda msg: None)

    def test_line_by_line_engine_gets_each_line_checked_while_its_batch_renders(self):
        checked_before_next = []

        def after_item(index):
            deadline = time.time() + 2
            while len(self.wholes) <= len(checked_before_next) and time.time() < deadline:
                time.sleep(0.01)
            checked_before_next.append(len(self.wholes))
        self.pm.engine.line_by_line = True
        self.pm.engine.after_item = after_item
        self.bad_checks_left = 1
        result = self._render()
        self.assertEqual(checked_before_next[:3], [1, 2, 3])
        self.assertEqual(result["check_failed"], [])
        chunks = self.pm.load_chunks()
        self.assertEqual([(c["status"], c["check"]["ok"]) for c in chunks], [("done", True)] * 3)
        self.assertEqual(self.pm._unsaved_clips, {})

    def test_line_that_ends_early_is_rendered_again_after_the_others(self):
        self.bad_checks_left = 2
        result = self._render()
        self.assertEqual(result["check_failed"], [])
        self.assertEqual([texts for texts, _ in self.pm.engine.calls],
                         [self.LINES, [self.LINES[1]], [self.LINES[1]]])
        self.assertTrue(all(seed > 0 for _, seed in self.pm.engine.calls[1:]))   # a new seed each retry
        chunks = self.pm.load_chunks()
        self.assertEqual([c["status"] for c in chunks], ["done"] * 3)
        self.assertEqual(len({c["clip_version"] for c in chunks}), 3)

    def test_check_results_reach_readers_at_once_and_the_file_in_one_write(self):
        release = threading.Event()

        def check(path, text, language, whole):
            release.wait(5)
            return True, text, ""

        self.pm.clip_checker = clip_check.ClipChecker(self.pm._apply_check_result, check_fn=check)
        with contextlib.redirect_stdout(io.StringIO()):
            self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
            tag = self.pm.chunks_tag()
            with mock.patch.object(project, "atomic_json_write", wraps=project.atomic_json_write) as write:
                release.set()
                self.pm.clip_checker.wait()
            self.assertEqual(write.call_count, 0)
            # Not in the file yet, but in every read and in the Editor's tag.
            with open(self.pm.chunks_path, encoding="utf-8") as f:
                self.assertEqual([c["status"] for c in json.load(f)], ["checking"] * 3)
            self.assertEqual([c["status"] for c in self.pm.load_chunks()], ["done"] * 3)
            self.assertNotEqual(self.pm.chunks_tag(), tag)
            with mock.patch.object(project, "atomic_json_write", wraps=project.atomic_json_write) as write:
                self.pm._save_check_results()
            self.assertEqual(write.call_count, 1)
        with open(self.pm.chunks_path, encoding="utf-8") as f:
            self.assertEqual([c["status"] for c in json.load(f)], ["done"] * 3)
        self.assertEqual((self.pm._unsaved_checks, self.pm._check_save_timer), ({}, None))

    def test_checks_run_on_the_configured_cpu_threads(self):
        for threads, expected in ((0, []), (2, [2, 2, 2])):
            self._config(check_clips=True, check_threads=threads)
            self.pm.load_chunks()
            with mock.patch.object(ref_check, "set_cpu_threads") as set_threads:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.pm.generate_chunks_batch([0, 1, 2], -1, 3)
                    self.pm.clip_checker.wait()
            self.assertEqual([c.args[0] for c in set_threads.call_args_list], expected)

    def test_line_heard_the_same_way_twice_is_not_rendered_again(self):
        self.bad_checks_left, self.same_heard = 4, True
        logs = []
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.pm.render_with_checks(
                [0, 1, 2], lambda idx: self.pm.generate_chunks_batch(idx, -1, 3), 3, log=logs.append)
        # The first retry heard what the first take did: no second retry, no halves.
        self.assertEqual([texts for texts, _ in self.pm.engine.calls], [self.LINES, [self.LINES[1]]])
        self.assertEqual(result["check_failed"], [1])
        self.assertTrue(any("failed twice with the same transcript" in line and "rows 1" in line for line in logs))

    def test_retry_follows_the_line_when_a_row_is_deleted_during_the_render(self):
        self.bad_checks_left = 1

        def first_pass(idx):
            result = self.pm.generate_chunks_batch(idx, -1, 3)
            self.pm.delete_chunk(0)   # the Editor deletes a row above while the render runs
            return result

        with contextlib.redirect_stdout(io.StringIO()):
            result = self.pm.render_with_checks([1, 2], first_pass, 3, log=lambda msg: None)
        self.assertEqual([texts for texts, _ in self.pm.engine.calls],
                         [self.LINES[1:], [self.LINES[1]]])
        self.assertEqual(result["check_failed"], [])

    def test_rerendered_clip_gets_a_new_version(self):
        self._render()
        before = self.pm.load_chunks()[0]
        with contextlib.redirect_stdout(io.StringIO()):
            self.pm.generate_chunks_batch([0], -1, 1)
        after = self.pm.load_chunks()[0]
        self.assertEqual(after["audio_path"], before["audio_path"])
        self.assertNotEqual(after["clip_version"], before["clip_version"])

    def test_result_for_a_replaced_clip_is_not_stored_on_the_new_one(self):
        started, release = threading.Event(), threading.Event()
        verdicts = iter([(False, "Second line ends early.", "ends early"), (True, self.LINES[1], "")])

        def check(path, text, language, whole):
            verdict = next(verdicts)
            if not verdict[0]:   # the first clip is still being heard when the line is rendered again
                started.set()
                release.wait(5)
            return verdict

        self.pm.clip_checker = clip_check.ClipChecker(self.pm._apply_check_result, check_fn=check)
        with contextlib.redirect_stdout(io.StringIO()):
            self.pm.generate_chunk_audio(1)
            self.assertTrue(started.wait(5))
            self.pm.generate_chunk_audio(1)   # the Editor renders the line again
            release.set()
            self.pm.clip_checker.wait()
        chunk = self.pm.load_chunks()[1]
        self.assertEqual((chunk["status"], chunk["check"]["ok"]), ("done", True))

    def test_line_that_always_ends_early_blocks_export_until_accepted(self):
        self.bad_checks_left = 99
        result = self._render()
        self.assertEqual(result["check_failed"], [1])
        self.assertEqual(self.pm.engine.calls[-1][0], ["Second line ends early.", "It loses this sentence."])
        self.assertEqual(len(self.pm.engine.calls), 4)   # first pass + 3 retries, the last in halves
        self.assertEqual([why for _, why in self.pm.export_plan()[1]], ["ends early"])
        version = self.pm.load_chunks()[1]["clip_version"]
        review, error = self.pm.clip_review(1)
        self.assertIsNone(error)
        self.assertTrue(review["can_accept"])
        self.assertEqual([s for _, s in review["line"]], ["same"] * 4 + ["missing"] * 4)
        chunk, error = self.pm.accept_clip(1)
        self.assertIsNone(error)
        self.assertEqual((chunk["status"], chunk["check"]["accepted"]), ("done", True))
        self.assertEqual(chunk["clip_version"], version)   # same clip: the Editor keeps its player
        self.assertFalse(self.pm.clip_review(1)[0]["can_accept"])
        self.assertIsNotNone(self.pm.clip_review(99)[1])
        self.assertEqual(self.pm.export_plan()[1], [])
        self.assertIsNotNone(self.pm.accept_clip(0)[1])   # nothing to accept on a line that passed

    def test_drama3_clips_get_the_whole_line_check(self):
        self._config(check_clips=True, language="Russian", russian_clone_engine="drama3")
        self.bad_checks_left = 99
        self._render()
        self.assertTrue(self.wholes)
        self.assertTrue(all(self.wholes))
        self.assertEqual([why for _, why in self.pm.export_plan()[1]], ["ends early"])

    def test_reason_of_a_failed_check_is_kept(self):
        def check(path, text, language, whole):
            return (False, text, "repeats words") if text == self.LINES[1] else (True, text, "")

        self.pm.clip_checker = clip_check.ClipChecker(self.pm._apply_check_result, check_fn=check)
        self._render()
        self.assertEqual(self.pm.load_chunks()[1]["check"]["reason"], "repeats words")
        self.assertEqual([why for _, why in self.pm.export_plan()[1]], ["repeats words"])

    def test_drama3_clips_are_not_checked_when_the_switch_is_off(self):
        self._config(check_clips=False, language="Russian", russian_clone_engine="drama3")
        self._render()
        self.assertEqual(self.wholes, [])
        self.assertTrue(all(c["status"] == "done" for c in self.pm.load_chunks()))

    def test_existing_clips_are_checked_once(self):
        self._config(check_clips=False)
        self._render()
        self.assertEqual([c.get("check") for c in self.pm.load_chunks()], [None] * 3)
        self._config(check_clips=True)
        self.bad_checks_left = 1
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.pm.check_existing_clips(), {"checked": 3, "failed": [1]})
            self.assertEqual(self.pm.check_existing_clips(), {"checked": 0, "failed": []})
        self.assertEqual([c["status"] for c in self.pm.load_chunks()], ["done", "error", "done"])

    def _restart_with_unfinished_checks(self, rows):
        """Leave `rows` "checking" as a stopped app does, then start a new ProjectManager
        (a new app session with an empty check queue) and return it."""
        self._render()
        chunks = self.pm.load_chunks()
        self.pm._update_chunks_by_uid({chunks[i]["uid"]: {"status": "checking", "check": None} for i in rows})
        self.wholes.clear()
        pm = project.ProjectManager(self.root)
        pm.clip_checker = clip_check.ClipChecker(pm._apply_check_result, check_fn=self._check)
        return pm

    def test_checks_left_by_an_earlier_session_are_queued_again(self):
        pm = self._restart_with_unfinished_checks([0, 1])
        self.bad_checks_left = 1
        self.assertEqual(pm.resume_interrupted_checks(), 2)
        pm.clip_checker.wait()
        self.assertEqual([c["status"] for c in pm.load_chunks()], ["done", "error", "done"])
        self.assertEqual(len(self.wholes), 2)

    def test_unfinished_checks_are_dropped_when_checks_are_off(self):
        pm = self._restart_with_unfinished_checks([0])
        self._config(check_clips=False)
        self.assertEqual(pm.resume_interrupted_checks(), 0)
        self.assertEqual([c["status"] for c in pm.load_chunks()], ["done"] * 3)
        self.assertEqual(self.wholes, [])


if __name__ == "__main__":
    unittest.main()
