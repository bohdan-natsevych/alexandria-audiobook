import os
import sys
import json
import re
import argparse
import hashlib
from openai import OpenAI
from default_prompts import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT
from book_structure import HEADING, SCENE_BREAK, is_structure, split_book, structure_entry
from character_guide import guide_label_fixes
from utils import atomic_json_write, fix_mixed_script_speakers, is_gemini_model

# Cap for single-speaker mode: entries at this size pass through
# group_into_chunks (MAX_CHUNK_CHARS=500) as-is without further splitting.
SINGLE_SPEAKER_MAX_CHARS = 500

def clean_json_string(text):
    """Clean and extract valid JSON array from LLM response."""
    # Remove thinking tags (various formats used by different models)
    # GLM, DeepSeek, Qwen, etc. use different thinking tag formats
    text = re.sub(r'<think>[\s\S]*?</think>', '', text)
    text = re.sub(r'<thinking>[\s\S]*?</thinking>', '', text)
    text = re.sub(r'<reflection>[\s\S]*?</reflection>', '', text)
    text = re.sub(r'<reasoning>[\s\S]*?</reasoning>', '', text)
    # Handle unclosed thinking tags (model started thinking but didn't close)
    text = re.sub(r'<think>[\s\S]*$', '', text)
    text = re.sub(r'<thinking>[\s\S]*$', '', text)

    # Remove markdown code blocks
    if "```" in text:
        # Find content between ```json and ``` or just ``` and ```
        match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
        if match:
            text = match.group(1).strip()

    # CLAUDE CODE: Models sometimes return the entries without the surrounding
    # [ ]. Wrap them; repair_json_array adds any missing commas between objects.
    stripped = text.strip()
    if stripped.startswith('{'):
        text = '[' + stripped + ']'

    # Find the JSON array - match from first [ to its closing ]
    # Use a bracket counter to find the correct closing bracket
    start = text.find('[')
    if start == -1:
        return None

    bracket_count = 0
    end = -1
    in_string = False
    escape_next = False

    for i, char in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == '[':
            bracket_count += 1
        elif char == ']':
            bracket_count -= 1
            if bracket_count == 0:
                end = i + 1
                break

    if end == -1:
        # No closing bracket found, try to salvage
        last_complete = text.rfind('},')
        if last_complete > start:
            return text[start:last_complete+1] + ']'
        return None

    json_text = text[start:end]

    # Clean control characters inside strings (common LLM issue)
    # Replace literal newlines/tabs inside JSON strings with escaped versions
    def fix_control_chars(match):
        s = match.group(0)
        # Replace unescaped control characters
        s = s.replace('\n', '\\n')
        s = s.replace('\r', '\\r')
        s = s.replace('\t', '\\t')
        return s

    # Fix control characters inside string values
    json_text = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', fix_control_chars, json_text)

    return json_text


def repair_json_array(json_text):
    """Attempt to repair common JSON array issues from LLM output."""
    if not json_text:
        return None

    def _filter_entries(lst):
        """Keep only dict entries; LLMs sometimes emit bare strings in the array."""
        filtered = [e for e in lst if isinstance(e, dict)]
        if len(filtered) < len(lst):
            print(f"  Warning: Dropped {len(lst) - len(filtered)} non-object entries from LLM JSON array")
        return filtered if filtered else None

    # Try parsing as-is first
    try:
        result = json.loads(json_text)
        if isinstance(result, list):
            return _filter_entries(result)
    except json.JSONDecodeError:
        pass

    # Fix 1: Add missing commas between objects (}\s*{" -> },\n{")
    fixed = re.sub(r'\}\s*\{', '},\n{', json_text)
    try:
        result = json.loads(fixed)
        if isinstance(result, list):
            return _filter_entries(result)
    except json.JSONDecodeError:
        pass

    # Fix 2: Remove trailing commas before ]
    fixed = re.sub(r',\s*\]', ']', fixed)
    try:
        result = json.loads(fixed)
        if isinstance(result, list):
            return _filter_entries(result)
    except json.JSONDecodeError:
        pass

    # Fix 3: Try to extract individual entries and rebuild
    entries = []
    # Match individual JSON objects
    pattern = r'\{\s*"speaker"\s*:\s*"[^"]*"\s*,\s*"text"\s*:\s*"(?:[^"\\]|\\.)*"\s*,\s*"instruct"\s*:\s*"(?:[^"\\]|\\.)*"\s*\}'
    matches = re.findall(pattern, json_text, re.DOTALL)

    for match in matches:
        try:
            entry = json.loads(match)
            entries.append(entry)
        except json.JSONDecodeError:
            continue

    if entries:
        return entries

    # Fix 4: Last resort - find last complete entry and truncate
    last_complete = json_text.rfind('},')
    if last_complete > 0:
        try:
            truncated = json_text[:last_complete+1] + ']'
            # Ensure it starts with [
            if not truncated.strip().startswith('['):
                truncated = '[' + truncated
            result = json.loads(truncated)
            if isinstance(result, list):
                return _filter_entries(result)
        except json.JSONDecodeError:
            pass

    return None

def salvage_json_entries(json_text):
    """Last resort: extract individual valid entries with regex."""
    entries = []
    # Match individual JSON objects with speaker, text, instruct fields
    pattern = r'\{\s*"speaker"\s*:\s*"([^"]*)"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"instruct"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}'
    matches = re.finditer(pattern, json_text, re.DOTALL)

    for match in matches:
        try:
            entry = {
                "speaker": match.group(1),
                "text": match.group(2).replace('\\"', '"').replace('\\n', '\n'),
                "instruct": match.group(3).replace('\\"', '"').replace('\\n', '\n')
            }
            entries.append(entry)
        except Exception:
            continue

    return entries if entries else None


def fix_mojibake(text):
    """Fix common mojibake characters resulting from CP1252-as-UTF8."""
    replacements = {
        'â€™': ''',  # Right single quote
        'â€˜': ''',  # Left single quote
        'â€œ': '"',  # Left double quote
        'â€\x9d': '"', # Right double quote
        'â€?': '"', # Sometimes ? if undefined
        'â€"': '—',  # Em dash
        'â€"': '–',  # En dash
        'â€¦': '…',  # Ellipsis
    }

    for bad, good in replacements.items():
        text = text.replace(bad, good)

    return text

def split_into_chunks(text, max_size=3000):
    """Split text into chunks at paragraph/sentence boundaries."""
    paragraphs = re.split(r'\n\s*\n', text)

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) + 2 > max_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            if len(para) > max_size:
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) + 1 > max_size:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence
                    else:
                        current_chunk += " " + sentence if current_chunk else sentence
            else:
                current_chunk = para
        else:
            current_chunk += "\n\n" + para if current_chunk else para

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


class LLMCallError(Exception):
    """The LLM API call itself kept failing (network, quota, server error)."""


class ChunkRejected(Exception):
    """Every reply for a chunk was cut off, unreadable or did not match the chunk text."""


# CLAUDE CODE: A chunk whose replies are all rejected is retried as two halves,
# down to this many levels (at most 2**3 = 8 parts per chunk).
MAX_SPLIT_DEPTH = 3
SCRIPT_FORMAT_VERSION = "script-v5"
# CLAUDE CODE: Source text before a chunk that the LLM sees as context, so a
# dialogue that crosses the chunk boundary keeps its speakers.
PREVIOUS_SOURCE_CHARS = 800
SCRIPT_SOURCES_PATH = os.path.join("..", "script_sources.json")


def _source_tail(text, max_chars=PREVIOUS_SOURCE_CHARS):
    """The last paragraphs of `text` within max_chars (the last one is cut at a sentence start if needed)."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    tail = text[-max_chars:]
    for sep in ("\n\n", "\n", ". ", " "):
        cut = tail.find(sep)
        if cut != -1:
            return tail[cut + len(sep):].strip()
    return tail


def _build_user_prompt(usr_template, chunk, chunk_num, total_chunks, previous_entries, character_guide,
                       previous_source=None):
    context_parts = []

    # CLAUDE CODE: The guide is built from the whole book before the first chunk,
    # so this chunk knows who unnamed references ("девочка") really are. It comes
    # first because it is the same for every chunk: the LLM server reuses the work
    # on a prompt's start that the previous request had (llama.cpp prompt cache).
    if character_guide:
        from character_guide import format_guide_for_chunk
        guide_text = format_guide_for_chunk(character_guide)
        if guide_text:
            context_parts.append(
                "CHARACTER GUIDE (built from the whole book). Use these labels as \"speaker\"; "
                "\"also called\" lists other ways the text refers to that person:\n" + guide_text
            )

    if chunk_num == 1:
        context_parts.append("(Beginning of text)")
    elif chunk_num == total_chunks:
        context_parts.append("(End of text)")
    else:
        context_parts.append(f"(Part {chunk_num} of {total_chunks})")

    if previous_entries:
        # Build character roster for name consistency across chunks
        characters_seen = sorted(set(
            entry.get("speaker", "") for entry in previous_entries
            if entry.get("speaker", "") and entry.get("speaker", "") != "NARRATOR"
        ))
        if characters_seen:
            context_parts.append(f"Characters in this book: {', '.join(characters_seen)}")

        # Include last few entries so the model can maintain style and tone continuity
        tail = previous_entries[-3:]
        context_parts.append("\nPrevious section ended with:")
        for entry in tail:
            context_parts.append(json.dumps(
                {k: entry.get(k) for k in ("speaker", "text", "instruct")}, ensure_ascii=False))

    if previous_source:
        context_parts.append(
            "\nSOURCE TEXT JUST BEFORE THIS PART (already converted; context only, never include it in "
            "your output). Use it to tell who is speaking when dialogue continues into this part:\n"
            + _source_tail(previous_source))

    return usr_template.format(context="\n".join(context_parts), chunk=chunk)


def parse_script_reply(text):
    """Entries from an LLM reply, or None if no JSON array can be read from it."""
    json_text = clean_json_string(text or "")
    if not json_text:
        return None
    return repair_json_array(json_text) or salvage_json_entries(json_text)


def process_chunk(client, model_name, chunk, chunk_num, total_chunks, previous_entries=None, max_retries=2,
                  system_prompt=None, user_prompt_template=None, max_tokens=4096, temperature=0.6, top_p=0.8,
                  top_k=0, min_p=0, presence_penalty=0.0, banned_tokens=None, character_guide=None, label=None,
                  previous_source=None):
    """Return script entries for `chunk` that were checked against its text.

    Raises LLMCallError when the API keeps failing and ChunkRejected when every
    reply was cut off, unreadable, missing a field or not a word-for-word copy
    of the chunk.
    """
    from script_check import attempt_messages, coverage_problems, entry_problems, restore_missing_text

    sys_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
    usr_template = user_prompt_template or DEFAULT_USER_PROMPT
    user_prompt = _build_user_prompt(usr_template, chunk, chunk_num, total_chunks, previous_entries, character_guide,
                                     previous_source)
    label = label or f"{chunk_num}/{total_chunks}"

    last_problems = []
    rejected_reply = None
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=attempt_messages(sys_prompt, user_prompt, rejected_reply, last_problems),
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
        except Exception as e:
            print(f"Error calling LLM API (attempt {attempt + 1}): {e}")
            # CLAUDE CODE: The rejected reply may have made the prompt too long for
            # the server's context; the next attempt sends the plain prompt.
            rejected_reply = None
            if attempt < max_retries:
                continue
            raise LLMCallError(str(e)) from e

        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        finish_reason = choice.finish_reason
        usage = getattr(response, 'usage', None)

        # Log raw response for debugging
        log_dir = os.path.join(os.path.dirname(__file__), "..", "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "llm_responses.log")
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n{'=' * 80}\n")
            lf.write(f"CHUNK {label} | attempt {attempt + 1} | finish_reason={finish_reason}\n")
            if usage:
                lf.write(f"tokens: prompt={getattr(usage, 'prompt_tokens', '?')} completion={getattr(usage, 'completion_tokens', '?')}\n")
            lf.write(f"{'-' * 80}\n")
            lf.write(text)
            lf.write(f"\n{'=' * 80}\n")

        print(f"  finish_reason={finish_reason}", end="")
        if usage:
            print(f" | tokens: prompt={getattr(usage, 'prompt_tokens', '?')} completion={getattr(usage, 'completion_tokens', '?')}", end="")
        print()

        # CLAUDE CODE: A cut-off reply is never used, not even its complete
        # entries: the rest of the chunk would be missing from the book.
        if finish_reason == "length":
            last_problems = [f"reply cut off at max_tokens={max_tokens}"]
            rejected_reply = None
        else:
            entries = parse_script_reply(text)
            last_problems = entry_problems(entries) if entries else ["no JSON array in the reply"]
            if not last_problems:
                last_problems = coverage_problems(chunk, entries)
            if not last_problems:
                if attempt > 0:
                    print(f"  Succeeded on retry {attempt + 1}")
                entries, restored = restore_missing_text(chunk, entries)
                if restored:
                    print(f"  Restored {len(restored)} short passage(s) the reply left out, as narration: "
                          + "; ".join(repr(t[:60]) for t in restored))
                return entries
            rejected_reply = text

        print(f"  Reply for chunk {label} rejected (attempt {attempt + 1} of {max_retries + 1}):")
        for problem in last_problems[:5]:
            print(f"    - {problem}")
        if attempt < max_retries:
            print("  Retrying...")
    raise ChunkRejected("; ".join(last_problems[:3]))


def split_in_half(text):
    """Two parts of `text` of about equal size, split between paragraphs or else
    between sentences; None if it is a single sentence."""
    for pattern, joiner in ((r'\n\s*\n', "\n\n"), (r'(?<=[.!?…])\s+', " ")):
        pieces = [p.strip() for p in re.split(pattern, text.strip()) if p.strip()]
        if len(pieces) < 2:
            continue
        total = sum(len(p) for p in pieces)
        running, best, best_diff = 0, 1, None
        for k in range(1, len(pieces)):
            running += len(pieces[k - 1])
            diff = abs(total - 2 * running)
            if best_diff is None or diff < best_diff:
                best, best_diff = k, diff
        return joiner.join(pieces[:best]), joiner.join(pieces[best:])
    return None


def generate_chunk_entries(client, model_name, chunk, chunk_num, total_chunks, previous_entries=None,
                           depth=0, label=None, previous_source=None, **kwargs):
    """process_chunk, retrying a rejected chunk as two smaller halves (recursively)."""
    label = label or f"{chunk_num}/{total_chunks}"
    try:
        return process_chunk(client, model_name, chunk, chunk_num, total_chunks,
                             previous_entries=previous_entries, label=label,
                             previous_source=previous_source, **kwargs)
    except ChunkRejected as e:
        halves = split_in_half(chunk) if depth < MAX_SPLIT_DEPTH else None
        if not halves:
            raise
        print(f"  Chunk {label} was rejected ({e}); retrying it as two smaller parts.")
        first = generate_chunk_entries(client, model_name, halves[0], chunk_num, total_chunks,
                                       previous_entries=previous_entries, depth=depth + 1,
                                       label=f"{label}.1", previous_source=previous_source, **kwargs)
        second = generate_chunk_entries(client, model_name, halves[1], chunk_num, total_chunks,
                                        previous_entries=(previous_entries or []) + first, depth=depth + 1,
                                        label=f"{label}.2", previous_source=halves[0], **kwargs)
        return first + second


def book_items(book_content, chunk_size):
    """The book as LLM text chunks and structure records, in reading order.

    Returns a list of ("text", chunk) and (kind, heading_or_None) tuples, where
    kind is book_structure.SCENE_BREAK or HEADING. Text chunks never span a
    scene break or heading.
    """
    items = []
    for kind, value in split_book(book_content):
        if kind == "text":
            items.extend(("text", chunk) for chunk in split_into_chunks(value, max_size=chunk_size))
        else:
            items.append((kind, value))
    return items


SCRIPT_PROGRESS_PATH = os.path.join("..", "script_progress.json")


def _script_fingerprint(book_content, chunk_size, model_name, system_prompt, user_prompt_template,
                        sampling, character_guide):
    """Identify everything a script checkpoint depends on: the book, its chunking,
    the model, prompts, sampling settings, output format and character guide."""
    payload = json.dumps({
        "format": SCRIPT_FORMAT_VERSION,
        "chunk_size": chunk_size,
        "model": model_name,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt_template,
        "sampling": sampling,
        "guide": character_guide or [],
        "book": book_content,
    }, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_script_progress(fingerprint):
    """Return (completed_items, entries) from a matching checkpoint, else (0, [])."""
    if not os.path.exists(SCRIPT_PROGRESS_PATH):
        return 0, []
    try:
        with open(SCRIPT_PROGRESS_PATH, "r", encoding="utf-8") as f:
            progress = json.load(f)
    except (json.JSONDecodeError, ValueError, OSError) as e:
        print(f"Warning: ignoring unreadable script checkpoint ({e})")
        return 0, []
    if progress.get("fingerprint") != fingerprint:
        print("Ignoring script checkpoint made from a different book, model, prompt or settings.")
        return 0, []
    return int(progress.get("completed_items", 0)), list(progress.get("entries", []))


def _write_script_output(all_entries, source_chunks=None):
    """Write annotated_script.json (and the source chunks its entries' "src"
    refers to, for the review) and clear stale chunks.json."""
    output_path = os.path.join("..", "annotated_script.json")
    if source_chunks:
        atomic_json_write({"chunks": source_chunks}, SCRIPT_SOURCES_PATH)
    elif os.path.exists(SCRIPT_SOURCES_PATH):
        os.remove(SCRIPT_SOURCES_PATH)
    atomic_json_write(all_entries, output_path)

    chunks_path = os.path.join("..", "chunks.json")
    if os.path.exists(chunks_path):
        os.remove(chunks_path)
        print("Cleared old chunks.json")

    spoken = [e for e in all_entries if e.get("structure") != SCENE_BREAK]
    speakers = set(entry.get("speaker") or entry.get("type") or "UNKNOWN" for entry in spoken)
    breaks = sum(1 for e in all_entries if e.get("structure") == SCENE_BREAK)
    headings = sum(1 for e in all_entries if e.get("structure") == HEADING)
    print(f"\nGenerated {len(all_entries)} script entries ({headings} headings, {breaks} scene breaks)")
    print(f"Speakers found: {', '.join(sorted(speakers))}")
    print(f"Output saved to: {output_path}")


# CLAUDE CODE: Marks, in the checkpoint, the entries of a chunk the LLM could not
# script; written to the script without the mark.
_FAILED_MARK = "_script_failed"


def _unscripted_entries(text):
    """A chunk's text as NARRATOR entries, one per paragraph, so none of it is lost."""
    return [{"speaker": "NARRATOR", "text": p.strip(), "instruct": "", _FAILED_MARK: True}
            for p in text.split("\n") if p.strip()]


def script_items(client, model_name, items, fingerprint, character_guide, system_prompt,
                 user_prompt_template, sampling):
    """Script the book's items (book_items) in reading order and return all entries,
    resuming from a matching checkpoint and saving it after every item.

    A chunk rejected even in smaller parts does not stop the run: its text becomes
    NARRATOR entries marked _FAILED_MARK, and a later run with the same checkpoint
    retries only those chunks. An LLM API error ends the run (exit 1), progress saved.
    """
    total_chunks = sum(1 for kind, _ in items if kind == "text")
    completed_items, all_entries = _load_script_progress(fingerprint)
    retry = {e["src"] + 1 for e in all_entries if e.get(_FAILED_MARK)}
    if completed_items:
        print(f"Resuming from checkpoint: {completed_items}/{len(items)} parts already done "
              f"({len(all_entries)} entries)")
    if retry:
        print(f"Retrying the {len(retry)} chunk(s) a previous run could not script: "
              + ", ".join(map(str, sorted(retry))))

    chunk_num = 0
    previous_source = None
    for i, (kind, value) in enumerate(items, 1):
        if kind == "text":
            chunk_num += 1
        retrying = kind == "text" and chunk_num in retry
        if i <= completed_items and not retrying:
            if kind == "text":
                previous_source = value
            continue

        if kind != "text":
            entries = [structure_entry(kind, value)]
        else:
            print(f"Processing chunk {chunk_num}/{total_chunks} ({len(value)} chars)...")
            # CLAUDE CODE: Each entry's "src" is the index of its text chunk in
            # script_sources.json, so the review can show the LLM the source passage.
            # Unscripted text would show the LLM its dialogue as narration.
            spoken = [e for e in all_entries if not is_structure(e) and not e.get(_FAILED_MARK)
                      and e.get("src", -1) < chunk_num - 1]
            try:
                entries = generate_chunk_entries(
                    client, model_name, value, chunk_num, total_chunks,
                    previous_entries=spoken or None,
                    system_prompt=system_prompt,
                    user_prompt_template=user_prompt_template,
                    max_tokens=sampling["max_tokens"],
                    temperature=sampling["temperature"],
                    top_p=sampling["top_p"],
                    top_k=sampling["top_k"],
                    min_p=sampling["min_p"],
                    presence_penalty=sampling["presence_penalty"],
                    banned_tokens=sampling["banned_tokens"],
                    character_guide=character_guide,
                    previous_source=previous_source,
                )
            except LLMCallError as e:
                print(f"Error: the LLM API failed on chunk {chunk_num}/{total_chunks}: {e}. "
                      f"Progress is saved; run Generate Script again to resume from this chunk.")
                sys.exit(1)
            except ChunkRejected as e:
                print(f"Error: chunk {chunk_num}/{total_chunks} could not be turned into a script that "
                      f"matches its text, even in smaller parts ({e}). Its text goes into the script as "
                      f"NARRATOR lines; the run goes on.")
                entries = _unscripted_entries(value)
            else:
                # CLAUDE CODE: Fixed per chunk so a misspelled label is not passed on to
                # later chunks through the "Characters in this book" roster.
                known_labels = {e.get("speaker") for e in all_entries if e.get("speaker")}
                known_labels.update(g["label"] for g in character_guide or [])
                for old, new in fix_mixed_script_speakers(entries, known_labels).items():
                    print(f"  Fixed mixed-alphabet speaker label: {old!r} -> {new!r}")
                for old, new in guide_label_fixes(entries, character_guide).items():
                    print(f"  Speaker label {old} -> {new} (character guide)")
                print(f"  Got {len(entries)} entries")
            for entry in entries:
                entry["src"] = chunk_num - 1
            previous_source = value

        if retrying:
            positions = [k for k, e in enumerate(all_entries)
                         if e.get(_FAILED_MARK) and e.get("src") == chunk_num - 1]
            all_entries[positions[0]:positions[-1] + 1] = entries
        else:
            all_entries.extend(entries)
        completed_items = max(completed_items, i)
        atomic_json_write({
            "fingerprint": fingerprint,
            "total_items": len(items),
            "completed_items": completed_items,
            "entries": all_entries,
        }, SCRIPT_PROGRESS_PATH)
    return all_entries


def run_single_speaker(book_content, speaker_name, instruct):
    """Bypass the LLM and emit one entry per text segment, all attributed
    to a single speaker. Used for first-person memoirs, non-fiction, etc.,
    where character detection is unnecessary."""
    entries = []
    for kind, value in split_book(book_content):
        if kind == "text":
            entries.extend({"speaker": speaker_name, "text": segment, "instruct": instruct}
                           for segment in split_into_chunks(value, max_size=SINGLE_SPEAKER_MAX_CHARS))
        else:
            entries.append(structure_entry(kind, value, speaker=speaker_name))
    print(f"Split into {sum(1 for e in entries if not is_structure(e))} narration segments "
          f"at paragraph/sentence boundaries")

    if not any(e.get("text") for e in entries):
        print("Error: No script entries generated (input text is empty?)")
        sys.exit(1)

    _write_script_output(entries)
    if os.path.exists(SCRIPT_PROGRESS_PATH):
        os.remove(SCRIPT_PROGRESS_PATH)


def main():
    parser = argparse.ArgumentParser(description="Generate annotated audiobook script.")
    parser.add_argument("input_file_path", help="Path to the input text/markdown/EPUB text file.")
    parser.add_argument("--single-speaker", action="store_true",
                        help="Skip LLM and attribute the whole text to one speaker.")
    parser.add_argument("--speaker-name", default="Narrator",
                        help="Speaker name used in single-speaker mode (default: Narrator).")
    parser.add_argument("--instruct", default="Neutral narration.",
                        help="Voice direction used in single-speaker mode.")
    args = parser.parse_args()

    input_file_path = args.input_file_path
    print(f"Processing book from: {input_file_path}")

    if not os.path.exists(input_file_path):
        print(f"Error: Input file not found: {input_file_path}")
        sys.exit(1)

    with open(input_file_path, 'r', encoding='utf-8') as f:
        book_content = f.read()

    # Fix encoding artifacts
    book_content = fix_mojibake(book_content)

    print(f"Read {len(book_content)} characters")

    if args.single_speaker:
        print(f"Single-speaker mode: attributing all narration to '{args.speaker_name}'")
        run_single_speaker(book_content, args.speaker_name, args.instruct)
        return

    # Load LLM config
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

    # Load custom prompts or use defaults
    prompts_config = config.get("prompts", {})
    system_prompt = prompts_config.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    user_prompt_template = prompts_config.get("user_prompt") or DEFAULT_USER_PROMPT

    # Load generation settings
    generation_config = config.get("generation", {})
    chunk_size = generation_config.get("chunk_size", 3000)
    sampling = {
        "max_tokens": generation_config.get("max_tokens", 8192),
        "temperature": generation_config.get("temperature", 0.6),
        "top_p": generation_config.get("top_p", 0.8),
        "top_k": generation_config.get("top_k", 20),
        "min_p": generation_config.get("min_p", 0),
        "presence_penalty": generation_config.get("presence_penalty", 0.0),
        "banned_tokens": generation_config.get("banned_tokens", []),
    }

    print(f"Connecting to: {base_url}")
    print(f"Using model: {model_name}")
    print(f"Chunk size: {chunk_size} chars, Max tokens: {sampling['max_tokens']}")
    if sampling["banned_tokens"]:
        print(f"Banned tokens: {sampling['banned_tokens']}")

    # Create OpenAI client with custom base URL
    client = OpenAI(
        base_url=base_url,
        api_key=api_key
    )

    # Split into chunks at natural boundaries; scene breaks and headings become
    # structure records that are not sent to the LLM.
    items = book_items(book_content, chunk_size)
    total_chunks = sum(1 for kind, _ in items if kind == "text")
    print(f"Split into {total_chunks} chunks at paragraph/sentence boundaries "
          f"and {len(items) - total_chunks} scene breaks/headings")

    character_guide = None
    guide_section_chars = int(generation_config.get("character_guide_section_chars", 110000) or 0)
    if guide_section_chars > 0:
        from character_guide import GuideSectionFailed, build_character_guide
        try:
            character_guide = build_character_guide(
                client, model_name, book_content, split_into_chunks, clean_json_string,
                section_chars=guide_section_chars,
            )
        except GuideSectionFailed as e:
            print(f"Error: {e}")
            sys.exit(1)
    else:
        print("Character guide is off (character_guide_section_chars = 0).")

    fingerprint = _script_fingerprint(book_content, chunk_size, model_name, system_prompt,
                                      user_prompt_template, sampling, character_guide)
    all_entries = script_items(client, model_name, items, fingerprint, character_guide,
                               system_prompt, user_prompt_template, sampling)

    if not any(not is_structure(e) for e in all_entries):
        print("Error: No script entries generated")
        sys.exit(1)

    failed = sorted({e["src"] + 1 for e in all_entries if e.get(_FAILED_MARK)})
    _write_script_output([{k: v for k, v in e.items() if k != _FAILED_MARK} for e in all_entries],
                         [value for kind, value in items if kind == "text"])
    if failed:
        # The checkpoint stays, with the failed chunks marked, so the next run retries only them.
        print(f"\nPARTIAL SCRIPT: {len(failed)} of {total_chunks} chunks could not be turned into a script that "
              f"matches their text, even in smaller parts: chunk(s) {', '.join(map(str, failed))}. Their text "
              f"is in the script as NARRATOR lines.")
        print("Run Generate Script again (same settings) to retry only these chunks. See logs/llm_responses.log "
              "for the rejected replies.")
        sys.exit(1)
    os.remove(SCRIPT_PROGRESS_PATH)


if __name__ == '__main__':
    main()
