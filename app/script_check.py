"""Checks that LLM-written script entries are valid and carry exactly the source text.

Script generation and review both ask the LLM to copy the book word for word
into entries. A reply can still lose or repeat sentences, reorder them, or
contain unrelated text, and JSON repair can turn a broken reply into a shorter
valid one. Every reply is therefore compared word by word with the text it was
made from before it is accepted.
"""
import difflib
import html
import re

# CLAUDE CODE: Thresholds for the word alignment. A faithful reply differs from
# its source only by dropped dialogue dashes and quotes (not words) and by the
# TTS spelling rules of the script prompt ("Dr." -> "Doctor", digits -> words),
# which change a few words per chunk. A lost or repeated sentence, or text from
# somewhere else, fails the per-sentence or per-entry check.
MIN_TOTAL_COVERAGE = 0.95     # share of source words found, in order, in the reply
MAX_EXTRA_SHARE = 0.05        # share of reply words that are not in the source
MIN_PART_COVERAGE = 0.75      # same, for each source sentence and each reply entry
MIN_PART_WORDS = 4            # shorter sentences/entries are only counted in the totals

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
# CLAUDE CODE: A word is a run of digits, of Cyrillic letters or of other letters, so a
# word glued to the next one where the alphabet changes (plain-text exports drop the
# spaces around italics: "посылWarhammer 40,000всегда") splits as the LLM writes it.
_WORD = re.compile(r"\d+|[Ѐ-ӿ]+|[^\W\d_Ѐ-ӿ]+")
# CLAUDE CODE: Markup that plain-text book exports (e.g. RuLit .txt) leave in the
# text and that is never spoken: HTML entities ("&lt;Дом,&gt;" for "<Дом,>"; a
# mistyped one such as "&ggt;" counts as a separator) and image markers
# ("[Картинка: _4.jpg]"). The LLM writes the decoded text without the markers, so
# the word comparison sees what the markup stands for.
_MARKUP = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);|\[(?:Картинка|Image)\s*:[^\]\n]*\]")


def _plain_chars(text):
    """`text` with its markup replaced (strip_markup), plus for each character of the
    result the (start, end) range of `text` it comes from."""
    out, ranges, pos = [], [], 0
    for m in _MARKUP.finditer(text):
        out.extend(text[pos:m.start()])
        ranges.extend((i, i + 1) for i in range(pos, m.start()))
        token = m.group()
        decoded = html.unescape(token) if token.startswith("&") else ""
        if decoded == token:
            decoded = " "
        out.extend(decoded)
        ranges.extend([(m.start(), m.end())] * len(decoded))
        pos = m.end()
    out.extend(text[pos:])
    ranges.extend((i, i + 1) for i in range(pos, len(text)))
    return "".join(out), ranges


def strip_markup(text):
    """`text` with HTML entities decoded (a malformed one becomes a space) and image
    markers removed."""
    return _plain_chars(str(text or ""))[0]


def words(text):
    """Lower-case words of `text` (_WORD); punctuation and dashes separate words, ё counts
    as е, markup (strip_markup) is not a word."""
    text = strip_markup(text).lower().replace("ё", "е").replace("_", " ")
    return _WORD.findall(text)


def entry_problems(entries, require_instruct=True):
    """Problems with the shape of script entries (empty list = valid)."""
    if not isinstance(entries, list) or not entries:
        return ["the reply has no entries"]
    problems = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            problems.append(f"entry {i} is not an object")
            continue
        for field in ("speaker", "text") + (("instruct",) if require_instruct else ()):
            value = entry.get(field)
            if not isinstance(value, str) or (field != "instruct" and not value.strip()):
                problems.append(f"entry {i} has no \"{field}\"")
    return problems


def coverage_problems(source_text, entries):
    """Problems with how `entries` reproduce `source_text` (empty list = faithful).

    The source words and the words of all entries are aligned in order. A
    source sentence or an entry that is mostly unaligned means text was lost,
    repeated, moved or invented.
    """
    sentences = [s for s in _SENTENCE_END.split(str(source_text or "").strip()) if s]
    src, src_parts = _concat([words(s) for s in sentences])
    out, out_parts = _concat([words(e.get("text", "")) for e in entries])
    if not src:
        return [] if not out else ["the reply has text but the source has none"]

    matched_src = [False] * len(src)
    matched_out = [False] * len(out)
    out_to_src = {}
    for block in difflib.SequenceMatcher(None, src, out, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            matched_src[block.a + k] = True
            matched_out[block.b + k] = True
            out_to_src[block.b + k] = block.a + k

    problems = []
    total = sum(matched_src) / len(src)
    if total < MIN_TOTAL_COVERAGE:
        problems.append(f"only {total:.0%} of the source words are in the reply")
    extra = (len(out) - sum(matched_out)) / len(out) if out else 0.0
    if extra > MAX_EXTRA_SHARE:
        problems.append(f"{extra:.0%} of the reply words are not in the source")
    for (start, end), sentence in zip(src_parts, sentences):
        if _poorly_matched(matched_src, start, end):
            problems.append(f"source sentence missing or changed: {sentence[:80]!r}")
    for k, ((start, end), entry) in enumerate(zip(out_parts, entries)):
        if _poorly_matched(matched_out, start, end):
            problems.append(f"entry not found in the source (repeated, moved or invented): "
                            f"{str(entry.get('text', ''))[:80]!r}")
        elif _read_twice(src, out, out_to_src, out_parts, k):
            problems.append(f"words read twice (the source has them once): {str(entry.get('text', ''))[:80]!r}")
    return problems


# CLAUDE CODE: How many entries before and after a short entry are compared with it.
REPEAT_NEIGHBOURS = 2


def _count(seq, run):
    return sum(1 for i in range(len(seq) - len(run) + 1) if seq[i:i + len(run)] == run)


def _read_twice(src, out, out_to_src, out_parts, k):
    """True when entry k, shorter than MIN_PART_WORDS, repeats words of a neighbouring entry
    and the neighbourhood has more copies of them than the source passage it came from.

    The LLM can keep a speech in the narrator entry and read it again as its own entry
    ("– Да, да, – Лэнд махнул…" then "Да, да,"). Such entries are too short for the
    per-entry check, and a few repeated words stay under MAX_EXTRA_SHARE. Which copy the
    alignment leaves unmatched is arbitrary, so copies are counted instead."""
    start, end = out_parts[k]
    if not 0 < end - start < MIN_PART_WORDS:
        return False
    run = out[start:end]
    first, last = max(0, k - REPEAT_NEIGHBOURS), min(len(out_parts), k + REPEAT_NEIGHBOURS + 1) - 1
    if not any(_count(out[a:b], run) for j, (a, b) in enumerate(out_parts[first:last + 1], first) if j != k):
        return False
    lo, hi = out_parts[first][0], out_parts[last][1]
    aligned = [out_to_src[i] for i in range(lo, hi) if i in out_to_src]
    if not aligned:
        return False
    return _count(out[lo:hi], run) > _count(src[min(aligned):max(aligned) + 1], run)


MAX_FEEDBACK_PROBLEMS = 10


def attempt_messages(system_prompt, user_prompt, rejected_reply=None, problems=None):
    """Chat messages for one LLM attempt.

    After a rejected reply the model also gets that reply and the reasons it
    was rejected; resending the same prompt makes it repeat the same mistake.
    Only the last rejected reply is included, so the prompt does not grow
    with every attempt.
    """
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]
    if rejected_reply and problems:
        listed = "\n".join(f"- {p}" for p in problems[:MAX_FEEDBACK_PROBLEMS])
        messages += [
            {"role": "assistant", "content": rejected_reply},
            {"role": "user", "content":
                "Your reply was rejected by the automatic check that compares it word for word with the source:\n"
                f"{listed}\n"
                "Fix these problems and return the complete JSON array again (all entries, not only the fixed "
                "ones). Every word of the source must appear exactly once, in its original order, and nothing "
                "may be added."},
        ]
    return messages


def word_spans(text):
    """(start, end) character offsets in `text` of each word returned by words(text)."""
    plain, ranges = _plain_chars(str(text or ""))
    lowered = plain.lower().replace("ё", "е").replace("_", " ")
    return [(ranges[m.start()][0], ranges[m.end() - 1][1]) for m in _WORD.finditer(lowered)]


def align_words(a, b):
    """Index map from words of list b to aligned words of list a (only aligned words)."""
    mapping = {}
    for block in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            mapping[block.b + k] = block.a + k
    return mapping


def locate_passage(source_text, entries, min_share=0.8):
    """(start, end) character range of `source_text` that `entries` were made from,
    or None when less than min_share of the entries' words align with it."""
    out = [w for e in entries for w in words(e.get("text", ""))]
    spans = word_spans(source_text)
    src = words(source_text)
    if not out or not src:
        return None
    mapping = align_words(src, out)
    if len(mapping) < min_share * len(out):
        return None
    hits = sorted(mapping.values())
    return spans[hits[0]][0], spans[hits[-1]][1]


# CLAUDE CODE: Dialogue dashes and quotation marks at the edges of restored text.
_EDGE_MARKS = "–—-«»„“”\"' "
# Punctuation that ends a restored run with its last word.
_CLOSING_PUNCTUATION = ".,!?…:;»“”\"')>]+"
NARRATOR_INSTRUCT = "Professional audiobook narration, neutral and even."


def restore_missing_text(source_text, entries, narrator="NARRATOR", source_entries=None):
    """(entries, restored texts): `entries` with a narrator entry added for each run of
    source words that no entry has and that falls between two entries (or before the first
    or after the last).

    CLAUDE CODE: The LLM drops short attributions ("– Где Ясарик? – сразу спросил Вальдор."
    lost "сразу спросил Вальдор"): a sentence of fewer than MIN_PART_WORDS words is only
    counted in the totals of coverage_problems. Such a run is usually the author's words, so
    it is given to the narrator, with the instruct of the nearest narrator entry. A run whose
    words the reply has elsewhere (moved, not lost) is left alone.

    With `source_entries` (the review, whose source_text is their texts joined by spaces)
    a run goes back with the speaker and instruct of the entry it came from, cut where
    that entry ends: the review drops whole short entries too, not only narration.
    """
    src, spans = words(source_text), word_spans(source_text)
    src_owner = None
    if source_entries is not None:
        src_owner = [k for k, e in enumerate(source_entries) for _ in words(e.get("text", ""))]
        if len(src_owner) != len(src):
            src_owner = None
    lists = [words(e.get("text", "")) for e in entries]
    out = [w for ws in lists for w in ws]
    owner = [k for k, ws in enumerate(lists) for _ in ws]
    ops = difflib.SequenceMatcher(None, src, out, autojunk=False).get_opcodes()
    added = " " + " | ".join(" ".join(out[j1:j2]) for op, _, _, j1, j2 in ops if op in ("insert", "replace")) + " "
    narrators = [k for k, e in enumerate(entries) if e.get("speaker") == narrator]
    before = {}
    for op, i1, i2, j1, j2 in ops:
        if op != "delete" or (0 < j1 < len(out) and owner[j1 - 1] == owner[j1]):
            continue
        if f" {' '.join(src[i1:i2])} " in added:
            continue
        position = owner[j1] if j1 < len(out) else len(entries)
        cuts = [i1] + [i for i in range(i1 + 1, i2) if src_owner and src_owner[i] != src_owner[i - 1]] + [i2]
        for a, b in zip(cuts, cuts[1:]):
            end = spans[b - 1][1]
            while end < len(source_text) and source_text[end] in _CLOSING_PUNCTUATION:
                end += 1
            text = " ".join(strip_markup(source_text[spans[a][0]:end]).split()).strip(_EDGE_MARKS)
            if src_owner:
                original = source_entries[src_owner[a]]
                speaker, instruct = original.get("speaker", narrator), original.get("instruct", NARRATOR_INSTRUCT)
            else:
                nearest = min(narrators, key=lambda k: (abs(k - position + 0.5), k), default=None)
                speaker = narrator
                instruct = entries[nearest].get("instruct") if nearest is not None else NARRATOR_INSTRUCT
            before.setdefault(position, []).append({"speaker": speaker, "text": text, "instruct": instruct})
    if not before:
        return entries, []
    result = []
    for k in range(len(entries) + 1):
        result += before.get(k, [])
        if k < len(entries):
            result.append(entries[k])
    return result, [e["text"] for k in sorted(before) for e in before[k]]


def carry_field(original_entries, new_entries, field):
    """Copy `field` from original entries to the new entries made from the same words.

    Each new entry takes the value of the original entry its first aligned word
    came from (or the previous new entry's value when none of its words align).
    """
    owner = []
    for i, entry in enumerate(original_entries):
        owner.extend([i] * len(words(entry.get("text", ""))))
    orig_words = [w for e in original_entries for w in words(e.get("text", ""))]
    new_lists = [words(e.get("text", "")) for e in new_entries]
    mapping = align_words(orig_words, [w for ws in new_lists for w in ws])
    position = 0
    value = original_entries[0].get(field) if original_entries else None
    for entry, ws in zip(new_entries, new_lists):
        first = next((mapping[k] for k in range(position, position + len(ws)) if k in mapping), None)
        if first is not None:
            value = original_entries[owner[first]].get(field)
        position += len(ws)
        if value is None:
            entry.pop(field, None)
        else:
            entry[field] = value
    return new_entries


def _concat(word_lists):
    flat, spans = [], []
    for ws in word_lists:
        spans.append((len(flat), len(flat) + len(ws)))
        flat.extend(ws)
    return flat, spans


def _poorly_matched(flags, start, end):
    n = end - start
    return n >= MIN_PART_WORDS and sum(flags[start:end]) / n < MIN_PART_COVERAGE
