"""Checks of script speaker labels against the book text (no LLM).

Every line is found in the book, and the book is split into speech and narration
by its dialogue markers. A line is flagged when its label does not fit:
narration under a character, speech under NARRATOR, a line that mixes both, an
attribution ("– сказал Лэнд", "– произнёс он") or a first-person verb
("я установила") that contradicts the label, or a label the book never uses.

The checks only flag, with a suggested fix: unmarked speech (vox lines,
thoughts) and quoted titles look like mistakes but are not.
"""
import bisect
import difflib
import json
import os
import re

from character_guide import guide_label_for, merge_name_forms
from script_check import _plain_chars, word_spans, words

NARRATOR = "NARRATOR"
NARRATION, SPEECH, QUOTE = 0, 1, 2

_DASH = re.compile(r"[–—]|(?<=\s)-(?=\s)|^-(?=\s)", re.M)
_PARAGRAPH = re.compile(r"[^\n]+")
# CLAUDE CODE: «» and “” in narration are speech or titles ("назвал своего рыцаря “Аквила
# из Пепла”"), so they count as speech only for a character line; <> is binaric speech.
_QUOTED = re.compile(r"«[^»\n]*»|“[^”\n]*”|„[^“”\n]*[“”]")
_CODE = re.compile(r"<[^<>\n]*>")
# Telepathic speech between plus signs ("+Скоро, Ра. Оно приближается. +").
_TELEPATHY = re.compile(r"(?:(?<=\s)|^)\+[^+\n]+(?:\+|$)", re.M)
# An attribution clause that starts with one of these is no attribution of the line before
# ("– Когда Кровавый Ангел не ответил, Лэнд продолжил.").
_NOT_ATTRIBUTION = {"когда", "если", "пока", "хотя", "как", "но", "и", "а", "потом", "затем",
                    "when", "while", "as", "but", "and", "then"}
# CLAUDE CODE: The attribution inside a quote that opens in narration tells a thought
# ("“Сомневаюсь,– подумал Лэнд. –Вы не видели операцию”.") from quoted dialogue
# ("«Привет, – сказал Зефон. – Как дела?»"). Thoughts are read by the narrator.
_THOUGHT = re.compile(r"подума|думал|размышля|мысл|считал", re.I)
# An attribution the book wrote without its dash ("– Да, ответил Кейн, чувствуя…").
_UNDASHED = re.compile(
    r",\s+(?=(?:(?:сказал|ответил|спросил|прошептал|крикнул|добавил|продолжил|повторил|пробормотал"
    r"|возразил|заметил|перебил|рявкнул|проговорил|подтвердил|приказал|объявил|выдохнул|прорычал)а?"
    r"|произн[её]с|произнесла|(?:согласил|отозвал|признал)(?:ся|ась))\s)", re.I)
_PUNCT = ",.!?…:;"
_PRONOUN_GENDER = {"он": "male", "она": "female", "he": "male", "she": "female"}
_FIRST_PERSON = re.compile(r"\bя\s+([а-яё]{2,}л(а?))\b", re.I)
_ATTRIBUTION_WORDS = 5
# Lines are aligned with the book in blocks of this many words.
_ALIGN_BLOCK = 400


def speech_codes(text):
    """One code per character of `text`: SPEECH, QUOTE (quoted in narration) or NARRATION.

    A paragraph that starts with a dash is dialogue: speech until a dash after
    punctuation (the attribution), narration until a dash after punctuation
    (speech again). In other paragraphs a dash after a sentence end followed by a
    capital letter starts speech ("Она рассмеялась. – Севик?"). A quote that opens in
    narration is marked on its own (_mark_quote). Binaric <code> and +telepathy+ are
    speech where they start the paragraph or a sentence; inside a sentence they are a
    mention ("Всё время<Пора>отзывалось…")."""
    codes = bytearray(len(text))
    for para in _PARAGRAPH.finditer(text):
        start, end = para.span()
        body = len(text[start:end]) - len(text[start:end].lstrip())
        first = start + body
        if first >= end:
            continue
        dialogue = bool(_DASH.match(text, first))
        quotes = [m.span() for m in _QUOTED.finditer(text, first, end)]
        # (position, end of the marker, is a dash); an undashed attribution only ends speech.
        events = sorted([(d.start(), d.end(), True) for d in _DASH.finditer(text, first + (1 if dialogue else 0), end)]
                        + [(m.end(), m.end(), False) for m in _UNDASHED.finditer(text, first, end)])
        state, since = (SPEECH if dialogue else NARRATION), first
        for at, marker_end, dash in events:
            if state == NARRATION and any(qs < at < qe for qs, qe in quotes):
                continue
            before = text[start:at].rstrip()[-1:]
            after = text[marker_end:end].lstrip()[:1]
            if state == SPEECH and (not dash or (before and before in _PUNCT)):
                new = NARRATION
            elif dash and state == NARRATION and before and (
                    (dialogue and before in _PUNCT) or (before in ".!?…:" and after.isupper())):
                new, dialogue = SPEECH, True
            else:
                continue
            codes[since:at] = bytes([state]) * (at - since)
            state, since = new, at
        codes[since:end] = bytes([state]) * (end - since)
        for qs, qe in quotes:
            if codes[qs] == NARRATION:
                _mark_quote(text, codes, qs, qe)
            else:
                for i in range(qs, qe):
                    if codes[i] == NARRATION:
                        codes[i] = QUOTE
        for pattern in (_CODE, _TELEPATHY):
            spoken = True
            for m in pattern.finditer(text, start, end):
                prefix = text[first:m.start()].rstrip()
                if not prefix or prefix[-1] in ".!?…:–—»”\"":
                    spoken = True
                elif prefix[-1] not in "<>+":   # right after another span: as that one
                    spoken = False
                if spoken:
                    for i in range(m.start(), m.end()):
                        if codes[i] == NARRATION:
                            codes[i] = SPEECH
    return codes


def _mark_quote(text, codes, qs, qe):
    """Codes of the quote text[qs:qe] that opens in narration. A dash after punctuation
    inside it starts its own attribution (narration) and the next one ends it. With a
    thinking verb in an attribution the quote is a thought (QUOTE, read by the narrator),
    with another verb quoted dialogue (SPEECH); without one it stays QUOTE."""
    segments, quoted, since = [], True, qs
    for d in _DASH.finditer(text, qs + 1, qe):
        before = text[qs:d.start()].rstrip()[-1:]
        if before and before in _PUNCT:
            segments.append((since, d.start(), quoted))
            quoted, since = not quoted, d.start()
    segments.append((since, qe, quoted))
    clauses = [text[a:b] for a, b, q in segments if not q]
    spoken = SPEECH if clauses and not any(_THOUGHT.search(c) for c in clauses) else QUOTE
    for a, b, q in segments:
        codes[a:b] = bytes([spoken if q else NARRATION]) * (b - a)


def _align(book_words, line_words):
    """{line word index: book word index}, aligning in order, block by block."""
    mapping, cursor = {}, 0
    for i in range(0, len(line_words), _ALIGN_BLOCK):
        block = line_words[i:i + _ALIGN_BLOCK]
        best = {}
        for reach in (len(block) * 3 // 2 + 200, len(block) * 10 + 2000):
            window = book_words[cursor:cursor + reach]
            found, anchor = {}, None
            for m in difflib.SequenceMatcher(None, window, block, autojunk=False).get_matching_blocks():
                for k in range(m.size):
                    found[m.b + k] = cursor + m.a + k
                if m.size >= 3:
                    anchor = cursor + m.a + m.size
            if len(found) > len(best):
                best, best_anchor = found, anchor
            if len(best) >= len(block) // 2:
                break
        for k, j in best.items():
            mapping[i + k] = j
        if best and best_anchor is not None:
            cursor = best_anchor
    return mapping


def _guide_names(guide):
    """[(name words, label)] of every guide label and "also called" name."""
    return [(words(name), entry["label"]) for entry in guide or []
            for name in [entry["label"]] + list(entry.get("also_called", [])) if words(name)]


def _named(text_words, capitalized, names):
    """The one guide label whose name starts at one of the first three of `text_words`
    with a capital letter in the book, or None. A role written in lower case ("– сказал
    отец") or a name further on ("– повторил он, и Марея…") is not taken as the speaker."""
    labels = {label for name, label in names
              for i in range(min(3, len(text_words) - len(name) + 1))
              if capitalized[i] and text_words[i:i + len(name)] == name}
    return labels.pop() if len(labels) == 1 else None


def _resolve(label, aliases):
    seen = set()
    while label in (aliases or {}) and label not in seen:
        seen.add(label)
        label = aliases[label]
    return label


def _parts(text, spans, kinds, speech_speaker):
    """Split `text` where `kinds` (True = speech per word) change; the cut is at the
    dash between the two words when there is one, else at the next word."""
    parts, cut = [], 0
    for j in range(1, len(kinds)):
        if kinds[j] == kinds[j - 1]:
            continue
        gap_start, gap_end = spans[j - 1][1], spans[j][0]
        dash = _DASH.search(text, gap_start, gap_end)
        at = dash.start() if dash else gap_end
        parts.append((text[cut:at].strip(), kinds[j - 1]))
        cut = at
    parts.append((text[cut:].strip(), kinds[-1]))
    return [{"speaker": speech_speaker if speech else NARRATOR, "text": part} for part, speech in parts if part]


# CLAUDE CODE: Russian case and adjective endings, longest first. A label word matches a
# book word that starts with the label word minus such an ending ("новый" -> "нового",
# "Скойя" -> "Скойе"); dropping fixed letters instead let НРАВОТ match "нравится".
_ENDING = re.compile(r"(?:ами|ями|ого|его|ому|ему|ых|их|ый|ий|ой|ая|яя|ое|ее|ые|ие|ую|юю|ым|им|ом|ем|ам|ям"
                     r"|ах|ях|ов|ев|[аеиоуыэюяйь])$")


def _known_in_book(label, book_word_list):
    """True when every word of `label` occurs in the book, inflected or not."""
    for w in words(label):
        stem = _ENDING.sub("", w) if len(w) >= 4 else w
        stem = stem if len(stem) >= 3 else w
        i = bisect.bisect_left(book_word_list, stem)
        while i < len(book_word_list) and book_word_list[i].startswith(stem):
            if len(book_word_list[i]) <= len(w) + 3:
                break
            i += 1
        else:
            return False
    return True


def single_voice(lines):
    """True when every line of a script has the same label (single-speaker mode,
    "Narrator" or a typed name): one voice reads the book, so no label needs checking."""
    return len({line.get("speaker", "") for line in lines}) <= 1


def check_lines(lines, book_text, guide=None, aliases=None):
    """Flags for script lines ({speaker, text}, in book order).

    Each flag is {index, kind, reason, speaker, parts, paragraph_speakers}: `speaker` is
    the suggested label (None when unknown), `parts` a suggested split ({speaker, text};
    speaker None where the user has to choose), `paragraph_speakers` the labels of the
    other character lines in the book paragraphs of a speech_in_narration line's speech
    (the same speaker, when the line is the middle of a speech). Kinds:
    narration_as_character, speech_in_narration, mixed_line, attribution, gender,
    unknown_label. `aliases` maps a label to the label whose voice it uses."""
    plain = _plain_chars(book_text)[0]
    codes = speech_codes(plain)
    book_words, book_spans = words(plain), word_spans(plain)
    para_starts = [m.start() for m in _PARAGRAPH.finditer(plain)]
    line_paras, speech_paras, para_lines = {}, {}, {}
    line_words, line_spans, owner = [], [], []
    for i, line in enumerate(lines):
        ws = words(line.get("text", ""))
        line_words.extend(ws)
        line_spans.append(word_spans(line.get("text", "")))
        owner.extend([i] * len(ws))
    mapping = _align(book_words, line_words)
    names = _guide_names(guide)
    gender_of = {e["label"]: e.get("gender") for e in guide or []}
    guide_words = {tuple(name) for name, _ in names}
    book_word_list = sorted(set(book_words))

    def code(book_index):
        return codes[book_spans[book_index][0]]

    def paragraph(book_index):
        return bisect.bisect_right(para_starts, book_spans[book_index][0]) - 1

    flags, position = [], 0
    for i, line in enumerate(lines):
        speaker, text = line.get("speaker", ""), line.get("text", "")
        n = len(line_spans[i])
        located = [mapping.get(position + k) for k in range(n)]
        position += n
        if not any(b is not None for b in located):
            continue
        character = speaker != NARRATOR
        kinds, last = [], None
        for b in located:
            if b is not None:
                c = code(b)
                last = c == SPEECH or (character and c == QUOTE)
            kinds.append(last)
        first_known = next(k for k in kinds if k is not None)
        kinds = [first_known if k is None else k for k in kinds]
        line_paras[i] = {paragraph(b) for b in located if b is not None}
        speech_paras[i] = {paragraph(b) for b, k in zip(located, kinds) if b is not None and k}
        for p in line_paras[i]:
            para_lines.setdefault(p, []).append(i)

        def flag(kind, reason, suggested=None, parts=None):
            flags.append({"index": i, "kind": kind, "reason": reason, "speaker": suggested, "parts": parts,
                          "paragraph_speakers": []})

        if character and not any(kinds):
            flag("narration_as_character", "the book has no speech marker here: narration?", NARRATOR)
        elif character and not all(kinds):
            flag("mixed_line", "part of the line is narration in the book",
                 parts=_parts(text, line_spans[i], kinds, speaker))
        elif not character and any(kinds):
            if all(kinds):
                flag("speech_in_narration", "the book marks this as speech: whose?")
            else:
                flag("speech_in_narration", "the book marks part of this line as speech",
                     parts=_parts(text, line_spans[i], kinds, None))

        if character and any(kinds):
            canonical = _resolve(speaker, aliases)
            canonical = guide_label_for(canonical, guide) or canonical
            last_book = max(b for b in located if b is not None)
            # The attribution: narration right after the line, up to the end of its sentence.
            after, capitalized = [], []
            for b in range(last_book + 1, min(len(book_words), last_book + 1 + _ATTRIBUTION_WORDS)):
                gap = plain[book_spans[b - 1][1]:book_spans[b][0]]
                if "\n" in gap or code(b) != NARRATION or (after and re.search(r"[.!?…]", gap)):
                    break
                after.append(book_words[b])
                capitalized.append(plain[book_spans[b][0]].isupper())
            if after and after[0] in _NOT_ATTRIBUTION:
                after = []
            named = _named(after, capitalized, names) if after else None
            if named and _resolve(named, aliases) != canonical:
                flag("attribution", f"the book says {named} speaks here", named)
            said = [_PRONOUN_GENDER[w] for w in after[:3] if w in _PRONOUN_GENDER]
            own = [("female" if m.group(2) else "male") for m in _FIRST_PERSON.finditer(text)]
            expected = gender_of.get(canonical)
            heard = (said or own or [None])[0]
            if expected in ("male", "female") and heard and heard != expected:
                flag("gender", f"the book uses {heard} forms for this speaker; the guide says {expected}")

    for f in flags:
        if f["kind"] == "speech_in_narration":
            f["paragraph_speakers"] = sorted({
                lines[j].get("speaker", "") for p in speech_paras[f["index"]] for j in para_lines.get(p, [])
                if j != f["index"] and lines[j].get("speaker", "") != NARRATOR})

    for label in dict.fromkeys(line.get("speaker", "") for line in lines):
        if (label == NARRATOR or label in (aliases or {}) or tuple(words(label)) in guide_words
                or _known_in_book(label, book_word_list)):
            continue
        close = difflib.get_close_matches(label, [e["label"] for e in guide or []], n=1, cutoff=0.6)
        hint = close[0] if close else None
        reason = "the book never uses this label" + (f": {hint}?" if hint else "")
        for i, line in enumerate(lines):
            if line.get("speaker") == label:
                flags.append({"index": i, "kind": "unknown_label", "reason": reason, "speaker": hint,
                              "parts": None, "paragraph_speakers": []})
    return flags


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, TypeError, ValueError):
        return None


def load_inputs(root_dir):
    """(book text, guide entries, aliases) for check_lines, from the project files in
    root_dir: the uploaded book named in state.json ("" when it is gone), the character
    guide with name forms merged, and {label: alias_of} from voice_config.json."""
    state = _read_json(os.path.join(root_dir, "state.json"))
    book_path = state.get("input_file_path") if isinstance(state, dict) else None
    try:
        with open(book_path, encoding="utf-8") as f:
            book_text = f.read()
    except (OSError, TypeError, ValueError):
        book_text = ""
    guide_file = _read_json(os.path.join(root_dir, "character_guide.json"))
    guide = [e for e in (guide_file.get("guide", []) if isinstance(guide_file, dict) else [])
             if isinstance(e, dict) and e.get("label")]
    merge_name_forms(guide)
    voices = _read_json(os.path.join(root_dir, "voice_config.json"))
    aliases = {name: cfg["alias_of"] for name, cfg in (voices if isinstance(voices, dict) else {}).items()
               if isinstance(cfg, dict) and cfg.get("alias_of")}
    return book_text, guide, aliases
