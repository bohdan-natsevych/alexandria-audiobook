import os
import sys
import json
import re
import argparse
import hashlib
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import openai
from openai import OpenAI
from review_prompts import REVIEW_SYSTEM_PROMPT, REVIEW_USER_PROMPT
from book_structure import is_structure
from generate_script import parse_script_reply
from script_check import (attempt_messages, carry_field, coverage_problems, entry_problems, locate_passage,
                          restore_missing_text, words)
from utils import atomic_json_write, fix_mixed_script_speakers, is_gemini_model
from character_guide import guide_label_fixes, guide_role_candidates, merge_name_forms
from speaker_checks import check_lines, load_inputs, single_voice

REVIEW_PROGRESS_PATH = os.path.join(os.path.dirname(__file__), "..", "review_progress.json")
# Ranges of the script that the last review could not review, for a retry.
REVIEW_FAILED_PATH = os.path.join(os.path.dirname(__file__), "..", "review_failed.json")
REVIEW_FORMAT_VERSION = "review-v5"
SCRIPT_SOURCES_PATH = os.path.join(os.path.dirname(__file__), "..", "script_sources.json")
GUIDE_PATH = os.path.join(os.path.dirname(__file__), "..", "character_guide.json")
# CLAUDE CODE: Source text before the batch's own passage that the reviewer
# sees, so the turns of a dialogue that started earlier can be followed.
PRECEDING_SOURCE_CHARS = 600
_FAILED_MARK = "_review_failed"
# CLAUDE CODE: Batches reviewed in parallel (review_parallel) print and log whole messages
# under this lock, so their lines do not mix.
_OUTPUT_LOCK = threading.Lock()


def _say(text):
    with _OUTPUT_LOCK:
        print(text, flush=True)


class LLMUnavailableError(Exception):
    """The LLM API kept failing (network, quota, server error), as opposed to a bad answer."""


def _is_section_break(text):
    """Check if text looks like a chapter heading or section title."""
    stripped = text.strip()
    # "CHAPTER ONE", "CHAPTER II", "Chapter Three", etc.
    if re.match(r'(?i)^chapter\b', stripped):
        return True
    # All-caps short text = likely a title ("A SCANDAL IN BOHEMIA", "THE RED-HEADED LEAGUE")
    if stripped == stripped.upper() and len(stripped) < 80 and stripped.isascii():
        return True
    return False


def merge_consecutive_narrators(entries, max_merged_length=800):
    """Merge consecutive NARRATOR entries that share the same instruct value.

    Skips merging across section/chapter breaks. Caps merged text at
    max_merged_length characters to avoid creating overly long TTS entries.
    """
    if not entries:
        return entries, 0

    merged = []
    merges = 0
    i = 0
    while i < len(entries):
        entry = entries[i]

        if (entry.get("speaker") != "NARRATOR" or is_structure(entry)
                or _is_section_break(entry.get("text", ""))):
            merged.append(entry)
            i += 1
            continue

        # Start a narrator run — accumulate consecutive NARRATORs with same instruct
        combined_text = entry["text"]
        instruct = entry.get("instruct", "")
        run_count = 1
        j = i + 1

        while j < len(entries):
            next_entry = entries[j]
            if next_entry.get("speaker") != "NARRATOR" or is_structure(next_entry):
                break
            if next_entry.get("instruct", "") != instruct:
                break
            if _is_section_break(next_entry.get("text", "")):
                break
            candidate = combined_text + " " + next_entry["text"]
            if len(candidate) > max_merged_length:
                break
            combined_text = candidate
            run_count += 1
            j += 1

        merged_entry = {
            "speaker": "NARRATOR",
            "text": combined_text,
            "instruct": instruct
        }
        if "src" in entry:
            merged_entry["src"] = entry["src"]
        if any(e.get(_FAILED_MARK) for e in entries[i:j]):
            merged_entry[_FAILED_MARK] = True
        merged.append(merged_entry)
        if run_count > 1:
            merges += run_count - 1
        i = j

    return merged, merges


def review_batch(client, model_name, batch_entries, batch_num, total_batches,
                 previous_tail=None, source_context=None, max_retries=2,
                 system_prompt=None, user_prompt_template=None,
                 max_tokens=8000, temperature=0.4, top_p=0.8, top_k=0,
                 min_p=0, presence_penalty=0.0, banned_tokens=None):
    """Send a batch of script entries through the LLM for review and correction.

    Returns the corrected entries, or None when every reply was cut off,
    unreadable, missing a field or did not carry exactly the batch's words
    (see review_problems). Raises LLMUnavailableError when the API keeps failing.
    """
    sys_prompt = system_prompt or REVIEW_SYSTEM_PROMPT
    usr_template = user_prompt_template or REVIEW_USER_PROMPT

    # Build context
    context_parts = []
    context_parts.append(f"Batch {batch_num} of {total_batches}.")

    if previous_tail:
        context_parts.append("\nPrevious batch ended with:")
        for entry in previous_tail:
            context_parts.append(json.dumps(_llm_view(entry), ensure_ascii=False))

    # Optional extra context (e.g. source snippet or surrounding entries)
    if source_context:
        context_parts.append(f"\nADDITIONAL REVIEW CONTEXT:\n{source_context}")

    context = "\n".join(context_parts)
    batch_json = json.dumps([_llm_view(e) for e in batch_entries], indent=2, ensure_ascii=False)
    user_prompt = usr_template.format(context=context, batch=batch_json)

    rejected_reply, problems = None, None
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=attempt_messages(sys_prompt, user_prompt, rejected_reply, problems),
                temperature=temperature,
                top_p=top_p,
                presence_penalty=presence_penalty,
                max_tokens=max_tokens,
                extra_body={} if is_gemini_model(model_name) else {
                    k: v for k, v in {
                        "top_k": top_k if top_k else None,
                        "min_p": min_p if min_p else None,
                        "banned_tokens": banned_tokens if banned_tokens else None,
                    }.items() if v is not None
                }
            )
        except openai.APIError as e:
            _say(f"  Batch {batch_num}: error calling LLM API (attempt {attempt + 1}): {e}")
            # CLAUDE CODE: The rejected reply may have made the prompt too long for
            # the server's context; the next attempt sends the plain prompt.
            rejected_reply = None
            if attempt < max_retries:
                continue
            raise LLMUnavailableError(str(e)) from e

        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        finish_reason = choice.finish_reason
        usage = getattr(response, 'usage', None)

        # Log raw response
        log_dir = os.path.join(os.path.dirname(__file__), "..", "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "review_responses.log")
        tokens = (f" | tokens: prompt={getattr(usage, 'prompt_tokens', '?')} "
                  f"completion={getattr(usage, 'completion_tokens', '?')}") if usage else ""
        with _OUTPUT_LOCK, open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n{'=' * 80}\n"
                     f"BATCH {batch_num}/{total_batches} | attempt {attempt + 1} | finish_reason={finish_reason}\n"
                     + (f"{tokens.lstrip(' |')}\n" if usage else "")
                     + f"{'-' * 80}\n{text}\n{'=' * 80}\n")
        _say(f"  Batch {batch_num}: finish_reason={finish_reason}{tokens}")

        # CLAUDE CODE: A cut-off reply is not sent back: the retry starts over.
        if finish_reason == "length":
            problems = [f"reply cut off at max_tokens={max_tokens}; consider a smaller review batch size"]
            rejected_reply = None
        else:
            entries = parse_script_reply(text)
            problems = review_problems(batch_entries, entries)
            if not problems:
                if attempt > 0:
                    _say(f"  Batch {batch_num}: succeeded on retry {attempt + 1}")
                # CLAUDE CODE: The check lets a reply lose up to 5% of the words, e.g. a short
                # entry or attribution; it goes back as it was in the script.
                entries, restored = restore_missing_text(" ".join(e.get("text", "") for e in batch_entries),
                                                         entries, source_entries=batch_entries)
                if restored:
                    _say(f"  Batch {batch_num}: restored {len(restored)} passage(s) the reply left out: "
                         + "; ".join(repr(t[:60]) for t in restored))
                return entries
            rejected_reply = text

        _say("\n".join([f"  Reply for batch {batch_num} rejected (attempt {attempt + 1} of {max_retries + 1}):"]
                        + [f"    - {problem}" for problem in problems[:5]]
                        + (["  Retrying..."] if attempt < max_retries else [])))
    return None


def _llm_view(entry):
    return {k: entry.get(k) for k in ("speaker", "text", "instruct")}


def source_evidence(batch, source_chunks, guide):
    """Prompt text with the book passage `batch` was made from, the text just
    before it, and the character guide entries for the people involved.
    Returns "" when the batch has no source ids or its words do not match the
    saved source (e.g. a script loaded from elsewhere)."""
    ids = sorted({e["src"] for e in batch if isinstance(e.get("src"), int)})
    if not ids or not source_chunks or ids[-1] >= len(source_chunks) or ids[0] < 0:
        return ""
    source = "\n\n".join(source_chunks[ids[0]:ids[-1] + 1])
    located = locate_passage(source, batch)
    if not located:
        return ""
    start, end = located
    before = source[:start]
    if len(before) < PRECEDING_SOURCE_CHARS and ids[0] > 0:
        before = source_chunks[ids[0] - 1] + "\n\n" + before
    before = before[-PRECEDING_SOURCE_CHARS:]
    passage = source[start:end]

    parts = []
    if before.strip():
        parts.append("SOURCE TEXT BEFORE THE BATCH (context only):\n" + before.strip())
    parts.append("SOURCE PASSAGE OF THIS BATCH (the book text these entries were made from):\n" + passage)
    cast = _relevant_cast(batch, before + " " + passage, guide)
    if cast:
        from character_guide import format_guide_for_chunk
        parts.append("CHARACTER GUIDE (people in or near this passage; use these labels as \"speaker\"):\n"
                     + format_guide_for_chunk(cast))
    return "\n\n".join(parts)


def _relevant_cast(batch, text, guide):
    """Guide entries for the batch's speakers and for characters named in `text`."""
    speakers = {e.get("speaker") for e in batch}
    text_words = set(words(text))

    def named(name):
        # Russian names are inflected ("Кеннет" -> "Кеннету"), so a name word
        # matches any text word that starts with it minus its last two letters.
        name_words = words(name)
        return bool(name_words) and all(
            any(t.startswith(w if len(w) <= 4 else w[:max(4, len(w) - 2)]) for t in text_words)
            for w in name_words)

    return [entry for entry in guide or []
            if entry.get("label") in speakers
            or any(named(n) for n in [entry.get("label", "")] + list(entry.get("also_called", [])))]


SPEAKER_CHECKS_HEADER = (
    "SPEAKER CHECKS (code compared these entries with the dialogue marks of the book: dashes, quotes, "
    "<code>, +telepathy+; entries are counted from 1 in SCRIPT ENTRIES TO REVIEW). A check can be wrong: "
    "the SOURCE PASSAGE decides. Where it is right, give the speech to the person who says it, narration "
    "to NARRATOR, and split an entry that mixes both:")
ROLE_LABELS_HEADER = ("ROLE LABELS (a role or description can mean a guide character in one scene and "
                      "someone else in another):")


def speaker_flags(entries, book_text, guide, aliases):
    """{entry index: [speaker_checks flag]} for the script lines (structure records left
    out), checked against `book_text`; {} without it. The saved source chunks cannot
    stand in for the book: they lose most paragraph breaks, which mark the dialogue."""
    if not book_text:
        return {}
    index = [i for i, e in enumerate(entries) if not is_structure(e)]
    lines = [entries[i] for i in index]
    if single_voice(lines):
        return {}
    flags = {}
    for f in check_lines(lines, book_text, guide, aliases):
        flags.setdefault(index[f["index"]], []).append(f)
    return flags


def _clip(text, limit=70):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def batch_hints(entries, start, end, flags, guide):
    """Prompt text for the review of entries[start:end]: the speaker checks of its entries
    and the guide characters its role labels may mean. "" when there is nothing to say."""
    checks = []
    for i in range(start, end):
        entry = entries[i]
        for f in flags.get(i, []):
            hint = f'- entry {i - start + 1} ({entry.get("speaker")}) "{_clip(entry.get("text", ""))}": {f["reason"]}'
            if f.get("speaker"):
                hint += f"; suggested speaker: {f['speaker']}"
            if f.get("paragraph_speakers"):
                hint += "; other speech in this book paragraph is labelled " + ", ".join(f["paragraph_speakers"])
            if f.get("parts"):
                hint += "; parts: " + " | ".join(
                    f'{p["speaker"] or "whose?"}: "{_clip(p["text"], 50)}"' for p in f["parts"])
            checks.append(hint)
    roles = []
    for label in dict.fromkeys(entries[i].get("speaker") for i in range(start, end) if not is_structure(entries[i])):
        candidates = guide_role_candidates(label or "", guide)
        if candidates:
            roles.append(f"- {label}: the guide lists '{label.lower()}' among the names of {', '.join(candidates)}. "
                         f"Use that label where this passage means that person; keep {label} for anyone else.")
    parts = []
    if checks:
        parts.append(SPEAKER_CHECKS_HEADER + "\n" + "\n".join(checks))
    if roles:
        parts.append(ROLE_LABELS_HEADER + "\n" + "\n".join(roles))
    return "\n\n".join(parts)


def _load_review_sources():
    """(source chunks saved by generate_script, character guide) - either may be empty."""
    sources = _load_json(SCRIPT_SOURCES_PATH) or {}
    guide = list((_load_json(GUIDE_PATH) or {}).get("guide", []))
    # CLAUDE CODE: A guide saved before merge_name_forms existed can still list one person twice.
    for old, new in merge_name_forms(guide).items():
        print(f"Character guide: {old} is {new} (another form of the same name)")
    return list(sources.get("chunks", [])), guide


def review_problems(original_entries, corrected_entries):
    """Why a review reply cannot replace `original_entries` (empty list = accept).

    The reply may move, split and merge text and change speakers and
    instructs, but must keep exactly the original words in order.
    """
    if not corrected_entries:
        return ["no JSON array in the reply"]
    problems = entry_problems(corrected_entries)
    if problems:
        return problems
    source = " ".join(e.get("text", "") for e in original_entries)
    return coverage_problems(source, corrected_entries)


def diff_entries(original, corrected):
    """Compare original and corrected entries, return a summary dict."""
    stats = {
        "text_changed": 0,
        "speaker_changed": 0,
        "instruct_changed": 0,
        "entries_original": len(original),
        "entries_corrected": len(corrected),
    }

    # Compare entry-by-entry up to the shorter length
    compare_len = min(len(original), len(corrected))
    for i in range(compare_len):
        orig = original[i]
        corr = corrected[i]
        if orig.get("text") != corr.get("text"):
            stats["text_changed"] += 1
        if orig.get("speaker") != corr.get("speaker"):
            stats["speaker_changed"] += 1
        if orig.get("instruct") != corr.get("instruct"):
            stats["instruct_changed"] += 1

    return stats


def plan_review_batches(entries, batch_size, spans=None):
    """(start, end) index ranges of entries to review, at most batch_size entries each.

    Structure records (scene breaks, headings) are never sent to the LLM and a
    batch never spans one, so the LLM cannot merge text across it. `spans`
    limits the plan to those ranges (used to retry failed batches).
    """
    batch_size = max(1, int(batch_size))
    batches = []
    for span_start, span_end in spans or [(0, len(entries))]:
        start = None
        for i in range(span_start, span_end + 1):
            boundary = i == span_end or is_structure(entries[i])
            if start is not None and (boundary or i - start == batch_size):
                batches.append((start, i))
                start = None
            if start is None and not boundary:
                start = i
    return batches


def _sha(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, ValueError, OSError) as e:
        print(f"Warning: ignoring unreadable {os.path.basename(path)} ({e})")
        return None


def _stop_for_unavailable_llm(batch_num, total_batches, error):
    print(f"\nError: LLM API unavailable at batch {batch_num}/{total_batches}: {error}")
    print("Progress is saved; run the review again to resume from this batch.")
    sys.exit(1)


def _failed_ranges(entries):
    """Contiguous runs of entries marked as left unreviewed, as (start, end) ranges."""
    ranges = []
    for i, entry in enumerate(entries):
        if entry.get(_FAILED_MARK):
            if ranges and ranges[-1][1] == i:
                ranges[-1][1] = i + 1
            else:
                ranges.append([i, i + 1])
    return ranges


def main():
    parser = argparse.ArgumentParser(description="Review and fix annotated audiobook script")
    parser.add_argument("--source", help="Path to original source text for comparison (mode 2, not yet implemented)")
    parser.add_argument("--context-window", type=int, default=0,
                        help="If > 0, review each entry with +/- N neighboring entries for better segmentation and speaker fixes")
    args = parser.parse_args()

    # Locate annotated_script.json
    script_path = os.path.join(os.path.dirname(__file__), "..", "annotated_script.json")
    if not os.path.exists(script_path):
        print("Error: annotated_script.json not found. Generate a script first.")
        sys.exit(1)

    with open(script_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    print(f"Loaded {len(entries)} script entries for review")

    # Load config
    config_path = os.environ.get("ALEXANDRIA_CONFIG_PATH", os.path.join(os.path.dirname(__file__), "config.json"))
    config = {}
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load config.json: {e}")
    else:
        print("Warning: config.json not found. Using defaults.")

    llm_config = config.get("llm", {})
    base_url = llm_config.get("base_url", "http://127.0.0.1:8080/v1")
    api_key = llm_config.get("api_key", "local")
    model_name = llm_config.get("model_name", "qwen3.6-35b-a3b")

    # Load custom review prompts or use defaults from review_prompts.txt
    prompts_config = config.get("prompts", {})
    review_sys = prompts_config.get("review_system_prompt") or REVIEW_SYSTEM_PROMPT
    review_usr = prompts_config.get("review_user_prompt") or REVIEW_USER_PROMPT

    generation_config = config.get("generation", {})
    batch_size = max(1, int(generation_config.get("review_batch_size", 25)))
    sampling = {
        "max_tokens": generation_config.get("max_tokens", 8192),
        "temperature": generation_config.get("temperature", 0.4),
        "top_p": generation_config.get("top_p", 0.8),
        "top_k": generation_config.get("top_k", 20),
        "min_p": generation_config.get("min_p", 0),
        "presence_penalty": generation_config.get("presence_penalty", 0.0),
        "banned_tokens": generation_config.get("banned_tokens", []),
    }
    merge_narrators_enabled = generation_config.get("merge_narrators", False)
    # CLAUDE CODE: How many batches go to the LLM at once (llama-server needs as many slots, -np).
    # Not part of the fingerprint: the batches and their prompts are the same either way.
    parallel = max(1, int(generation_config.get("review_parallel", 1) or 1))

    print(f"Connecting to: {base_url}")
    print(f"Using model: {model_name}")
    print(f"Batch size: {batch_size} entries, Max tokens: {sampling['max_tokens']}")
    if sampling["banned_tokens"]:
        print(f"Banned tokens: {sampling['banned_tokens']}")

    client = OpenAI(base_url=base_url, api_key=api_key)

    window = max(1, args.context_window) if args.context_window and args.context_window > 0 else 0
    settings = {
        "format": REVIEW_FORMAT_VERSION, "model": model_name, "system_prompt": review_sys,
        "user_prompt": review_usr, "sampling": sampling, "batch_size": batch_size,
        "context_window": window, "merge_narrators": merge_narrators_enabled,
    }
    settings_sha = _sha(settings)

    # CLAUDE CODE: A previous partial review leaves a record of the batches it
    # could not review. If the script is still exactly what that review wrote
    # (and the settings are the same), only those ranges are reviewed again.
    retry = _load_json(REVIEW_FAILED_PATH)
    spans = None
    if retry and retry.get("script_sha") == _sha(entries) and retry.get("settings_sha") == settings_sha:
        spans = [tuple(r) for r in retry.get("ranges", [])]
        print(f"Retrying the {len(spans)} part(s) a previous review could not review: "
              + ", ".join(f"entries {s + 1}-{e}" for s, e in spans))

    batches = plan_review_batches(entries, batch_size, spans)
    total_batches = len(batches)
    if window:
        print(f"Contextual review mode enabled: batching ~{batch_size} entries per LLM call with +/-{window} neighbors")
    if parallel > 1 and not window:
        # Without the window each batch's prompt holds the previous batch's reviewed tail.
        print("review_parallel needs the contextual review (a context window); reviewing one batch at a time.")
        parallel = 1
    elif parallel > 1:
        print(f"Reviewing up to {parallel} batches at a time")
    print(f"Split into {total_batches} batches of up to {batch_size} entries")

    source_chunks, guide = _load_review_sources()
    if source_chunks:
        print(f"Using the book passages of {len(source_chunks)} script chunks and a character guide of "
              f"{len(guide)} characters as review evidence")
    else:
        print("No saved source passages (script_sources.json); reviewing from the script entries alone")
    # CLAUDE CODE: Speaker checks against the book point each batch at the entries whose
    # label does not fit the dialogue marks; the review alone left most of these.
    book_text, _, aliases = load_inputs(os.path.join(os.path.dirname(__file__), ".."))
    flags = speaker_flags(entries, book_text, guide, aliases)
    if book_text:
        print(f"Speaker checks: {sum(len(f) for f in flags.values())} hint(s) on {len(flags)} entries")
    else:
        print("Book file not found (state.json); reviewing without speaker checks")

    fingerprint = _sha({"settings": settings, "entries": entries, "batches": batches,
                        "sources": source_chunks, "guide": guide, "speaker_flags": flags})
    progress = _load_json(REVIEW_PROGRESS_PATH)
    results = []
    if progress and progress.get("fingerprint") == fingerprint:
        results = list(progress.get("results", []))
        print(f"Resuming from checkpoint: {len(results)} batch(es) already reviewed")
    elif progress:
        print("Ignoring review checkpoint made from a different script, model, prompt or settings.")

    def save_progress():
        atomic_json_write({"fingerprint": fingerprint, "results": results}, REVIEW_PROGRESS_PATH)

    def review_one(batch_index):
        start, end = batches[batch_index - 1]
        batch = entries[start:end]
        _say(f"\nReviewing batch {batch_index}/{total_batches} (entries {start + 1}-{end})...")

        if window:
            before = [e for e in entries[max(0, start - window):start] if not is_structure(e)]
            after = [e for e in entries[end:end + window] if not is_structure(e)]
            contextual_lines = [
                "Contextual batch review mode.",
                "The 'SCRIPT ENTRIES TO REVIEW' below is your TARGET BATCH.",
                "Use the following PREVIOUS and NEXT entries for context, but DO NOT include them in your output. Only return the corrected TARGET BATCH.",
            ]
            if before:
                contextual_lines.append("\n--- PREVIOUS ENTRIES (Context Only) ---")
                contextual_lines.extend(json.dumps(_llm_view(e), ensure_ascii=False) for e in before)
            if after:
                contextual_lines.append("\n--- NEXT ENTRIES (Context Only) ---")
                contextual_lines.extend(json.dumps(_llm_view(e), ensure_ascii=False) for e in after)
            previous_tail, source_context = None, "\n".join(contextual_lines)
        else:
            # The previous batch's reviewed entries when it directly precedes this one
            # (batches then run one at a time, so its result is in).
            if batch_index > 1 and batches[batch_index - 2][1] == start and results[-1]:
                previous_tail = results[-1][-2:]
            else:
                previous_tail = [e for e in entries[max(0, start - 2):start] if not is_structure(e)]
            source_context = None
        evidence = source_evidence(batch, source_chunks, guide)
        hints = batch_hints(entries, start, end, flags, guide)
        for extra in (evidence, hints):
            if extra:
                source_context = f"{source_context}\n\n{extra}" if source_context else extra

        corrected = review_batch(
            client, model_name, batch, batch_index, total_batches,
            previous_tail=previous_tail,
            source_context=source_context,
            system_prompt=review_sys,
            user_prompt_template=review_usr,
            max_tokens=sampling["max_tokens"],
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            top_k=sampling["top_k"],
            min_p=sampling["min_p"],
            presence_penalty=sampling["presence_penalty"],
            banned_tokens=sampling["banned_tokens"],
        )
        if corrected is None:
            _say(f"  FAILED: batch {batch_index} (entries {start + 1}-{end}) is kept unreviewed")
        else:
            carry_field(batch, corrected, "src")
            stats = diff_entries(batch, corrected)
            changes = stats["text_changed"] + stats["speaker_changed"] + stats["instruct_changed"]
            entry_diff = len(corrected) - len(batch)
            if changes or entry_diff:
                _say(f"  Batch {batch_index}: {stats['text_changed']} text, {stats['speaker_changed']} speaker, "
                     f"{stats['instruct_changed']} instruct changes, {entry_diff:+d} entries")
            else:
                _say(f"  Batch {batch_index}: no changes")
        return corrected

    # The checkpoint holds the reviewed batches in order: a batch finished ahead of an
    # earlier one waits in `finished` until the earlier one is in.
    save_progress()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        running, finished, next_index = {}, {}, len(results) + 1
        while len(results) < total_batches:
            while next_index <= total_batches and len(running) < parallel:
                running[pool.submit(review_one, next_index)] = next_index
                next_index += 1
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                batch_index = running.pop(future)
                try:
                    finished[batch_index] = future.result()
                except LLMUnavailableError as e:
                    _stop_for_unavailable_llm(batch_index, total_batches, e)
            while len(results) + 1 in finished:
                results.append(finished.pop(len(results) + 1))
                save_progress()

    # Splice reviewed batches into the script; a failed batch keeps its
    # original entries, marked so its range can be recorded for a retry.
    output = []
    total_stats = {"text_changed": 0, "speaker_changed": 0, "instruct_changed": 0,
                   "entries_added": 0, "entries_removed": 0}
    failed_batches = []
    cursor = 0
    for batch_index, ((start, end), corrected) in enumerate(zip(batches, results), 1):
        output.extend(entries[cursor:start])
        batch = entries[start:end]
        if corrected is None:
            failed_batches.append((batch_index, start, end))
            output.extend(dict(e, **{_FAILED_MARK: True}) for e in batch)
        else:
            stats = diff_entries(batch, corrected)
            for key in ("text_changed", "speaker_changed", "instruct_changed"):
                total_stats[key] += stats[key]
            diff = len(corrected) - len(batch)
            total_stats["entries_added" if diff > 0 else "entries_removed"] += abs(diff)
            output.extend(corrected)
        cursor = end
    output.extend(entries[cursor:])

    # CLAUDE CODE: The review LLM can introduce mixed-alphabet labels too, and
    # this also repairs scripts generated before generate_script fixed them.
    # Runs before narrator merging, which only merges entries labelled NARRATOR.
    for old, new in fix_mixed_script_speakers(output).items():
        print(f"Fixed mixed-alphabet speaker label: {old!r} -> {new!r}")
    # CLAUDE CODE: The review can bring back another form of a guide name, and
    # this also repairs scripts generated before generate_script fixed them.
    for old, new in guide_label_fixes(output, guide).items():
        print(f"Speaker label {old} -> {new} (character guide)")

    # Post-processing: merge consecutive NARRATOR entries with same instruct
    narrator_merges = 0
    if merge_narrators_enabled:
        pre_merge_count = len(output)
        output, narrator_merges = merge_consecutive_narrators(output, max_merged_length=800)
        if narrator_merges > 0:
            print(f"\nPost-processing: merged {narrator_merges} consecutive narrator entries "
                  f"({pre_merge_count} -> {len(output)} entries)")
    else:
        print("\nNarrator merging: disabled (enable in Setup > Advanced)")

    failed_ranges = _failed_ranges(output)
    for entry in output:
        entry.pop(_FAILED_MARK, None)

    # Write the script before clearing the checkpoint, so a crash in between
    # can only cause the review to be redone.
    atomic_json_write(output, script_path)
    if failed_ranges:
        atomic_json_write({"script_sha": _sha(output), "settings_sha": settings_sha,
                           "ranges": failed_ranges}, REVIEW_FAILED_PATH)
    elif os.path.exists(REVIEW_FAILED_PATH):
        os.remove(REVIEW_FAILED_PATH)
    if os.path.exists(REVIEW_PROGRESS_PATH):
        os.remove(REVIEW_PROGRESS_PATH)

    # Delete chunks.json so editor regenerates
    chunks_path = os.path.join(os.path.dirname(__file__), "..", "chunks.json")
    if os.path.exists(chunks_path):
        os.remove(chunks_path)
        print("Cleared old chunks.json")

    total_changes = (total_stats["text_changed"] + total_stats["speaker_changed"] +
                     total_stats["instruct_changed"] + total_stats["entries_added"] +
                     total_stats["entries_removed"] + narrator_merges)

    print(f"\n{'=' * 60}")
    print(f"Review {'PARTIAL' if failed_batches else 'complete'}: {len(entries)} -> {len(output)} entries")
    print(f"  Batches reviewed: {total_batches - len(failed_batches)} of {total_batches}")
    print(f"  Text changed:    {total_stats['text_changed']}")
    print(f"  Speaker changed: {total_stats['speaker_changed']}")
    print(f"  Instruct changed:{total_stats['instruct_changed']}")
    print(f"  Entries added:   {total_stats['entries_added']}")
    print(f"  Entries removed: {total_stats['entries_removed']}")
    print(f"  Narrators merged:{narrator_merges}")
    print(f"  Total changes:   {total_changes}")
    print(f"{'=' * 60}")
    print(f"Output saved to: {script_path}")

    if failed_batches:
        print(f"\nPARTIAL REVIEW: {len(failed_batches)} of {total_batches} batches could not be reviewed "
              f"and were kept unchanged:")
        for batch_index, start, end in failed_batches:
            print(f"  batch {batch_index}: input entries {start + 1}-{end}")
        print("Run the review again (same settings) to retry only these entries. See logs/review_responses.log "
              "for the rejected replies.")
        sys.exit(1)
    if total_changes == 0:
        print("No changes were needed in the reviewed batches.")
    else:
        print(f"Applied {total_changes} changes across {total_batches} batches.")


if __name__ == "__main__":
    main()
