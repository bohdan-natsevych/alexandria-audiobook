"""Checks that LLM-written script entries are valid and carry exactly the source text.

Script generation and review both ask the LLM to copy the book word for word
into entries. A reply can still lose or repeat sentences, reorder them, or
contain unrelated text, and JSON repair can turn a broken reply into a shorter
valid one. Every reply is therefore compared word by word with the text it was
made from before it is accepted.
"""
import difflib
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
_NON_WORD = re.compile(r"[^\w]+")


def words(text):
    """Lower-case words of `text`; punctuation and dashes separate words, ё counts as е."""
    text = str(text or "").lower().replace("ё", "е").replace("_", " ")
    return [w for w in _NON_WORD.split(text) if w]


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
    for block in difflib.SequenceMatcher(None, src, out, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            matched_src[block.a + k] = True
            matched_out[block.b + k] = True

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
    for (start, end), entry in zip(out_parts, entries):
        if _poorly_matched(matched_out, start, end):
            problems.append(f"entry not found in the source (repeated, moved or invented): "
                            f"{str(entry.get('text', ''))[:80]!r}")
    return problems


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
    text = str(text or "")
    lowered = text.lower().replace("ё", "е").replace("_", " ")
    spans = []
    pos = 0
    for word in _NON_WORD.split(lowered):
        if not word:
            continue
        start = lowered.index(word, pos)
        pos = start + len(word)
        spans.append((start, pos))
    return spans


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
