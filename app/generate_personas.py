import os
import sys
import json
import time
import re
import argparse
import copy
import filecmp
import shutil
import tempfile
import hashlib
import unicodedata
import openai
from openai import OpenAI
import soundfile as sf

from tts import TTSEngine, sanitize_filename
from utils import atomic_json_write as _atomic_json_write, load_speaker_lines
from script_check import words as _text_words
from persona_prompts import PERSONA_SYSTEM_PROMPT, PERSONA_USER_PROMPT, PERSONA_ADVANCED_PROMPT

PERSONA_PROGRESS_FILE = "persona_progress.json"


class LLMUnavailableError(Exception):
    """The LLM API kept failing (network, quota, server error), as opposed to a bad answer."""


def _chat(client, max_retries=2, **kwargs):
    """chat.completions.create with retries; raises LLMUnavailableError when the API keeps failing."""
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except openai.APIError as e:
            print(f"Error calling LLM API (attempt {attempt + 1}): {e}")
            if attempt == max_retries:
                raise LLMUnavailableError(str(e)) from e


def _load_persona_progress(path, fingerprint):
    """Return saved progress for this exact script and settings, or a fresh state."""
    fresh = {"fingerprint": fingerprint, "discovery_batches_done": 0, "speakers_done": [], "aliases": None}
    if not os.path.exists(path):
        return fresh
    try:
        with open(path, "r", encoding="utf-8") as f:
            progress = json.load(f)
    except (json.JSONDecodeError, ValueError, OSError) as e:
        print(f"Warning: ignoring unreadable persona checkpoint ({e})")
        return fresh
    if progress.get("fingerprint") != fingerprint:
        print("Ignoring persona checkpoint from a different script or persona settings.")
        return fresh
    return progress


def extract_json_object(text):
    # Find first JSON object in text
    start = text.find('{')
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    end = None
    for i, ch in enumerate(text[start:], start):
        if esc:
            esc = False
            continue
        if ch == '\\':
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        return None
    obj_text = text[start:end]
    try:
        return json.loads(obj_text)
    except Exception:
        return None


def normalize_speaker_name(name):
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFC", name.strip().lower())
    # Remove common honorifics and punctuation for alias heuristics
    s = re.sub(r'^(mr|mrs|ms|miss|dr|prof|sir|lady|lord)\.?\s+', '', s)
    # CLAUDE CODE: Keeps letters of every alphabet; with a-z only, Cyrillic
    # labels normalized to "" and never matched.
    s = "".join(ch for ch in s if ch.isalnum() or ch.isspace())
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def _token_jaccard(a: str, b: str) -> float:
    """Jaccard similarity on normalized name tokens."""
    norm_a = normalize_speaker_name(a)
    norm_b = normalize_speaker_name(b)
    if not norm_a or not norm_b:
        return 0.0
    tokens_a = set(norm_a.split())
    tokens_b = set(norm_b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a.intersection(tokens_b)
    union = tokens_a.union(tokens_b)
    return len(intersection) / len(union)


def _resolve_to_canonical(raw_name: str, allowed: list, threshold=0.4) -> str | None:
    """Map a raw name to the closest canonical label, or None.

    Tries:
    1. Exact match after normalization.
    2. Whole-name match within a longer label.
    3. Token Jaccard similarity.
    """
    if not raw_name:
        return None

    norm_raw = normalize_speaker_name(raw_name)
    if not norm_raw:
        return None

    # Step 1: Exact match after normalization
    for name in allowed:
        if normalize_speaker_name(name) == norm_raw:
            return name

    raw_label = f" {norm_raw} "
    for name in allowed:
        norm_name = normalize_speaker_name(name)
        label = f" {norm_name} "
        if norm_name and (label in raw_label or raw_label in label):
            return name

    # Step 3: Token Jaccard similarity
    best_name = None
    best_score = 0.0
    for name in allowed:
        score = _token_jaccard(raw_name, name)
        if score > best_score:
            best_score = score
            best_name = name

    if best_score >= threshold:
        return best_name

    return None


_NARRATOR_LABELS = frozenset({"NARRATOR", "NARRATION", "NARRATIVE"})


def _collect_narrator_context(script, speaker, window=4):
    """Up to `window` unique narrator lines (any label in _NARRATOR_LABELS) within
    `window` entries of the speaker's lines, nearest first: the line right after each
    of the speaker's lines, then the one right before, then two entries away, and so on.

    CLAUDE CODE: The line right after a speech is usually its attribution ("произнесла
    одна из младших офицеров"), which tells the speaker's gender and voice.
    """
    context_lines = []
    window = max(1, int(window or 4))
    speaker_indices = [i for i, entry in enumerate(script) if _entry_speaker(entry) == speaker]
    for distance in range(1, window + 1):
        for idx in speaker_indices:
            for j in (idx + distance, idx - distance):
                if not 0 <= j < len(script):
                    continue
                entry_text = _entry_text(script[j])
                if (_entry_speaker(script[j]).upper() in _NARRATOR_LABELS and entry_text
                        and entry_text not in context_lines):
                    context_lines.append(entry_text)
                    if len(context_lines) >= window:
                        return context_lines
    return context_lines


def _resolve_aliases_batch(client, model_name, speakers_info, existing_names):
    """Resolve aliases for all speakers in a single one-shot LLM call.

    speakers_info is a dict:
    {
      "SPEAKER_NAME": {
         "sample_lines": [...],
         "narrator_context": [...]
      }
    }

    Returns a dict mapping each raw speaker label to its canonical group leader name.
    """
    if not speakers_info:
        return {}

    prompt_items = []
    for speaker, info in speakers_info.items():
        samples = "\n".join(f"  - {line}" for line in info["sample_lines"][:3])
        context = "\n".join(f"  - {line}" for line in info["narrator_context"][:2])
        prompt_items.append(
            f"Speaker label: '{speaker}'\n"
            f"Nearby narrator context:\n{context or '  (None)'}\n"
            f"Sample spoken lines:\n{samples or '  (None)'}"
        )

    formatted_speakers = "\n\n---\n\n".join(prompt_items)
    candidates = "\n".join(f"- {name}" for name in existing_names) if existing_names else "(none)"

    prompt = (
        "You are an expert audiobook production assistant specializing in character identification.\n"
        "Below is a list of speaker labels found in a script, along with their sample lines and surrounding narrator context.\n\n"
        "Your task is to analyze these speakers globally and identify which labels represent the same character (aliases/variants) "
        "and which are truly distinct characters. Group them under a single canonical name (preferably the most complete or common name).\n\n"
        "Rules:\n"
        "1. Identify duplicates, minor spelling variations, honorific variations (e.g., 'Mr. Darcy' and 'Darcy'), and nickname vs full name relationships.\n"
        "2. For each input speaker label, specify its resolved canonical name.\n"
        "3. If a speaker is unique and has no other aliases, its canonical name should just be itself.\n"
        "4. You can also map a speaker label to one of the existing configured characters listed below if it is a match.\n\n"
        f"Existing configured characters:\n{candidates}\n\n"
        "Return ONLY one JSON object where keys are the original input speaker labels, and values are their resolved canonical names.\n"
        "Example shape:\n"
        "{\n"
        "  \"DARCY\": \"MR. DARCY\",\n"
        "  \"ELIZABETH BENNET\": \"ELIZABETH BENNET\",\n"
        "  \"LIZZY\": \"ELIZABETH BENNET\"\n"
        "}\n\n"
        f"Speakers to analyze:\n\n{formatted_speakers}"
    )

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a precise casting director. You output ONLY valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=max(1500, len(speakers_info) * 80),
        )
        result = extract_json_object(response.choices[0].message.content.strip())
        if isinstance(result, dict):
            # Normalize keys and values to match exact input names casing
            resolved = {}
            for k, v in result.items():
                if isinstance(k, str) and isinstance(v, str):
                    resolved[k.strip()] = v.strip()
            return resolved
    except Exception as e:
        print(f"Warning: Batch alias resolution failed: {e}")

    return {}


# CLAUDE CODE: Fish Audio recommends 10-30 s of reference audio for Drama 3, and
# the longer the clip, the more of the voice it carries. VoiceDesign reads
# Russian at about 12 characters per second (9-18 measured), so this aims a
# reference clip at about 22-28 s; a take over Drama 3's 30 s limit is redone
# with a shorter text (_design_reference).
REF_TEXT_MIN_CHARS = 260
REF_TEXT_MAX_CHARS = 340
# CLAUDE CODE: Usual VoiceDesign reading rate, and the share of a reference
# limit a text is sized to, so that a take at the usual rate fits.
REF_CHARS_PER_SECOND = 12
REF_LENGTH_MARGIN = 0.85


def pick_ref_text(lines):
    """Reference text from a speaker's lines, in order of preference: the first
    line of REF_TEXT_MIN_CHARS..REF_TEXT_MAX_CHARS characters; the first run of
    neighbouring lines (joined with spaces) that reaches REF_TEXT_MIN_CHARS
    without passing REF_TEXT_MAX_CHARS; the longest run within REF_TEXT_MAX_CHARS;
    the first line. A longer text is cut down later by _design_reference."""
    cleaned = [" ".join(str(ln).split()) for ln in lines if ln and str(ln).strip()]
    for ln in cleaned:
        if REF_TEXT_MIN_CHARS <= len(ln) <= REF_TEXT_MAX_CHARS:
            return ln
    longest = ""
    for start in range(len(cleaned)):
        run = ""
        for ln in cleaned[start:]:
            joined = f"{run} {ln}".strip()
            if len(joined) > REF_TEXT_MAX_CHARS:
                break
            run = joined
            if len(run) >= REF_TEXT_MIN_CHARS:
                return run
        if len(run) > len(longest):
            longest = run
    return longest or (cleaned[0] if cleaned else "")


# CLAUDE CODE: At most this many reference passages are offered to the LLM.
REF_CANDIDATES_MAX = 12
# How many entries from the speaker's lines narration passages for a reference are looked for.
REF_NARRATION_REACH = 30


def _passages(texts):
    """Passages of REF_TEXT_MIN_CHARS..REF_TEXT_MAX_CHARS characters from `texts` in
    order, each neighbouring texts joined with spaces and none sharing a text; a text
    longer than REF_TEXT_MAX_CHARS gives its leading sentences (shorten_ref_text)."""
    cleaned = [" ".join(str(t).split()) for t in texts if t and str(t).strip()]
    found, start = [], 0
    while start < len(cleaned):
        run, end = "", start
        for k in range(start, len(cleaned)):
            joined = f"{run} {cleaned[k]}".strip()
            if len(joined) > REF_TEXT_MAX_CHARS:
                if not run:
                    run, end = shorten_ref_text(joined, REF_TEXT_MAX_CHARS), k + 1
                break
            run, end = joined, k + 1
            if len(run) >= REF_TEXT_MIN_CHARS:
                break
        if len(run) >= REF_TEXT_MIN_CHARS:
            if run not in found:
                found.append(run)
            start = end
        else:
            start += 1
    return found


# CLAUDE CODE: Whisper mishears digits and codes («KRRJ-1211 (F)», «AL-141-0-CVI-55») and Latin
# words in a non-Latin book, so a reference holding them scores low in the take check
# (ref_check.text_match) although the take is fine. Such passages are offered last.
_DIGIT = re.compile(r"[0-9]")
_LATIN = re.compile(r"[A-Za-z]")
_NON_LATIN_LETTER = re.compile(r"[^\W\d_A-Za-z]")


def _hard_to_hear(passage):
    """True when `passage` holds digits, or Latin letters next to letters of another alphabet."""
    return bool(_DIGIT.search(passage)
                or (_LATIN.search(passage) and _NON_LATIN_LETTER.search(passage)))


def _spread(items, limit):
    """At most `limit` of `items`, evenly spaced, first and last included."""
    if limit <= 0:
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


def ref_candidates(lines, script, speaker, limit=REF_CANDIDATES_MAX):
    """(passages, from_narration): reference texts the LLM chooses from by number.

    The speaker's own lines (_passages), spread over the book; when they are too
    short for any, passages of the runs of narration that start or end within
    REF_NARRATION_REACH entries of the speaker's lines, nearest first (a reference
    of a speaker's few words gives a clip of a second or two). Passages that are
    _hard_to_hear come after the others. Python copies the chosen passage, so the
    reference is the book's own text."""
    own = _passages(lines)
    if own:
        easy = _spread([p for p in own if not _hard_to_hear(p)], limit)
        return easy + _spread([p for p in own if _hard_to_hear(p)], limit - len(easy)), False

    def narration(j):
        return _entry_speaker(script[j]).upper() in _NARRATOR_LABELS

    found = []
    for idx, entry in enumerate(script):
        if _entry_speaker(entry) != speaker:
            continue
        j = max(0, idx - REF_NARRATION_REACH)
        while j <= min(len(script) - 1, idx + REF_NARRATION_REACH):
            if not narration(j):
                j += 1
                continue
            end = j
            while end < len(script) and narration(end):
                end += 1
            distance = min(abs(idx - j), abs(idx - (end - 1)))
            found += [(distance, len(found), p) for p in _passages([_entry_text(e) for e in script[j:end]])]
            j = end
    passages = []
    for _, _, passage in sorted(found):
        if passage not in passages:
            passages.append(passage)
    passages.sort(key=_hard_to_hear)
    return passages[:limit], True


def format_ref_candidates(candidates, from_narration):
    """The numbered passages for the persona prompts."""
    if not candidates:
        return "(none long enough; answer 0)"
    note = ("The character's own lines are too short for a reference, so these are narration passages "
            "from the character's scenes; the clip reads one in the character's voice.\n"
            if from_narration else "")
    return note + "\n".join(f"{n}. {text}" for n, text in enumerate(candidates, 1))


def chosen_ref_text(parsed, candidates, lines):
    """Reference text for a persona: the passage the LLM chose by number
    ("ref_choice"), else the first passage, else _checked_ref_text of the LLM's
    "ref_text" (prompts that still ask for the text itself)."""
    parsed = parsed if isinstance(parsed, dict) else {}
    try:
        choice = int(parsed.get("ref_choice"))
    except (TypeError, ValueError):
        choice = 0
    if candidates:
        if 1 <= choice <= len(candidates):
            return candidates[choice - 1]
        copied = _checked_ref_text(parsed.get("ref_text"), lines, quiet=True)
        if copied:
            return copied
        print(f"The LLM chose no reference passage (ref_choice {parsed.get('ref_choice')!r}); using passage 1.")
        return candidates[0]
    return _checked_ref_text(parsed.get("ref_text", ""), lines)


def _checked_ref_text(ref_text, lines, quiet=False):
    """The LLM's ref_text if it is copied from the speaker's lines and at least
    REF_TEXT_MIN_CHARS long, else pick_ref_text(lines).

    A paraphrased or invented ref_text is still spoken correctly in the clip,
    but it is not how the character talks in the book. With `quiet`, "" instead
    of the fallback.
    """
    from ref_check import contains_text

    ref_text = " ".join(str(ref_text or "").split())
    if len(ref_text) >= REF_TEXT_MIN_CHARS and contains_text(lines, ref_text):
        return ref_text
    if quiet:
        return ""
    if ref_text:
        print("The LLM's ref_text is too short or not copied from the speaker's lines; using a script line instead.")
    return pick_ref_text(lines)


def parse_alias_decision(text):
    parsed = extract_json_object(text)
    if not parsed:
        return {
            "is_alias": False,
            "alias_of": "",
            "description": "",
            "ref_text": "",
            "reason": "unparseable"
        }
    return {
        "is_alias": bool(parsed.get("is_alias", False)),
        "alias_of": str(parsed.get("alias_of", "") or "").strip(),
        "description": str(parsed.get("description", "") or "").strip(),
        "ref_text": str(parsed.get("ref_text", "") or "").strip(),
        "reason": str(parsed.get("reason", "") or "").strip()
    }


def _as_list(value):
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _unique_extend(existing, values, limit=80):
    seen = {str(v).strip().lower() for v in existing if str(v).strip()}
    for value in _as_list(values):
        key = value.lower()
        if key not in seen:
            existing.append(value)
            seen.add(key)
        if len(existing) >= limit:
            break
    return existing


def _entry_speaker(entry):
    return (entry.get("speaker") or entry.get("type") or "").strip()


def _entry_text(entry):
    return (entry.get("text") or "").strip()


def _batch_entries(script, batch_size):
    batch_size = max(1, int(batch_size or 40))
    for start in range(0, len(script), batch_size):
        yield start, script[start:start + batch_size]


# CLAUDE CODE: Size budget for the character reference in the compile prompt.
REFERENCE_PROMPT_MAX_CHARS = 12000
SAMPLE_LINE_MAX_CHARS = 300


def _fit_reference(compact, max_chars=REFERENCE_PROMPT_MAX_CHARS):
    """`compact` as JSON within max_chars, dropping whole list items instead of
    cutting the JSON text.

    Sample lines (the character's own words, which ref_text must be copied
    from) are kept longest: other lists lose their last items first, the
    longest list first; sample lines are trimmed only when nothing else is left.
    """
    data = {k: (list(v) if isinstance(v, list) else v) for k, v in compact.items()}
    data["sample_lines"] = [str(line)[:SAMPLE_LINE_MAX_CHARS] for line in data.get("sample_lines", [])]
    others = [k for k, v in data.items() if isinstance(v, list) and k != "sample_lines"]
    while True:
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if len(text) <= max_chars:
            return text
        candidates = [k for k in others if data[k]] or (["sample_lines"] if len(data["sample_lines"]) > 1 else [])
        if not candidates:
            return text
        key = max(candidates, key=lambda k: len(json.dumps(data[k], ensure_ascii=False)))
        data[key].pop()


def _character_ref_path(ref_dir, speaker):
    safe = sanitize_filename(speaker or "unknown")
    return os.path.join(ref_dir, f"{safe}.json")


def _load_character_ref(ref_dir, speaker):
    path = _character_ref_path(ref_dir, speaker)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "name": speaker,
        "aliases": [],
        "features": [],
        "personality": [],
        "voice_clues": [],
        "relationships": [],
        "sample_lines": [],
        "observations": [],
    }


def _append_character_ref(ref_dir, speaker, batch_number, character_data):
    ref = _load_character_ref(ref_dir, speaker)
    ref["name"] = ref.get("name") or speaker
    ref["aliases"] = _unique_extend(ref.get("aliases", []), character_data.get("aliases", []))
    ref["features"] = _unique_extend(ref.get("features", []), character_data.get("features", []), limit=120)
    ref["personality"] = _unique_extend(ref.get("personality", []), character_data.get("personality", []), limit=120)
    ref["voice_clues"] = _unique_extend(ref.get("voice_clues", []), character_data.get("voice_clues", []), limit=120)
    ref["relationships"] = _unique_extend(ref.get("relationships", []), character_data.get("relationships", []), limit=120)
    ref["sample_lines"] = _unique_extend(ref.get("sample_lines", []), character_data.get("sample_lines", []), limit=50)

    observation = {
        "batch": batch_number,
        "features": _as_list(character_data.get("features", [])),
        "personality": _as_list(character_data.get("personality", [])),
        "voice_clues": _as_list(character_data.get("voice_clues", [])),
        "relationships": _as_list(character_data.get("relationships", [])),
        "evidence": character_data.get("evidence", []),
        "sample_lines": _as_list(character_data.get("sample_lines", [])),
    }
    ref.setdefault("observations", []).append(observation)
    ref["updated_at"] = int(time.time())
    _atomic_json_write(ref, _character_ref_path(ref_dir, speaker))
    return ref


class VoiceConfigSaver:
    """Loads voice_config.json and saves only the speakers this run changed.

    A persona run takes minutes to hours; writing back the whole file it loaded at
    the start would undo Voices-tab edits made meanwhile (a new alias, a picked clip).
    """

    # CLAUDE CODE: Seconds to wait before each new read of a file that exists but
    # cannot be read (another process may be replacing or copying it).
    READ_RETRY_DELAYS = (0.1, 0.2, 0.4, 0.8)

    def __init__(self, path):
        self.path = path
        self._saved = {}

    def _read(self):
        """The file's content, {} when it does not exist yet.

        Raises RuntimeError when it exists but stays unreadable: saving from {}
        would drop every speaker this run did not change."""
        for delay in self.READ_RETRY_DELAYS + (None,):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except FileNotFoundError:
                return {}
            except (OSError, ValueError) as e:
                if delay is None:
                    raise RuntimeError(f"{self.path} cannot be read ({e}); not saving over it") from e
                time.sleep(delay)

    def load(self):
        data = self._read()
        self._saved = copy.deepcopy(data)
        return data

    def save(self, voice_config):
        current = self._read()
        for speaker, entry in voice_config.items():
            if self._saved.get(speaker) != entry:
                current[speaker] = copy.deepcopy(entry)
                self._saved[speaker] = copy.deepcopy(entry)
        _atomic_json_write(current, self.path)


def load_character_guide(root):
    """{label: guide entry} from character_guide.json (built by Generate Script), or {}."""
    path = os.path.join(root, "character_guide.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            entries = json.load(f).get("guide", [])
    except (OSError, ValueError) as e:
        print(f"Warning: ignoring unreadable character guide ({e})")
        return {}
    from character_guide import merge_name_forms
    entries = [e for e in entries if isinstance(e, dict) and e.get("label")]
    # CLAUDE CODE: A guide saved before merge_name_forms existed can still list one person twice.
    for old, new in merge_name_forms(entries).items():
        print(f"Character guide: {old} is {new} (another form of the same name)")
    return {e["label"]: e for e in entries}


def _guide_facts(guide, speaker):
    """What the whole-book character guide says about `speaker`, or None."""
    entry = (guide or {}).get(speaker)
    if not entry:
        return None
    return {k: entry[k] for k in ("gender", "also_called", "about") if entry.get(k)}


def same_person_candidates(speakers, guide):
    """{speaker: [guide labels]} for script speakers that are not guide characters
    but are listed as another name of one or more of them (e.g. a rank such as
    "ЛЕЙТЕНАНТ" listed for КЕННЕТ). Several labels mean the name is ambiguous."""
    from script_check import words
    found = {}
    for speaker in speakers:
        if speaker in guide or speaker.upper() in _NARRATOR_LABELS:
            continue
        key = words(speaker)
        matches = [label for label, entry in guide.items()
                   if key and any(words(name) == key for name in entry.get("also_called", []))]
        if matches:
            found[speaker] = matches
    return found


def guide_aliases(speakers, script_speakers, guide):
    """{speaker: guide label} for speakers that are another form of a guide
    character's name (character_guide.guide_label_for, e.g. ВАЛЬДОР for
    КОНСТАНТИН ВАЛЬДОР) when that label speaks in the script too. Scripts
    written or reviewed since generate_script and review_script apply the
    same rule have none."""
    from character_guide import guide_label_for
    entries = list(guide.values())
    aliases = {}
    for speaker in speakers:
        if speaker.upper() in _NARRATOR_LABELS:
            continue
        label = guide_label_for(speaker, entries)
        if label and label in script_speakers:
            aliases[speaker] = label
    return aliases


def apply_guide_aliases(selected_speakers, script_speakers, voice_config, guide):
    """Set alias_of for selected speakers that are another form of a speaking
    guide character's name (guide_aliases), in voice_config.

    Returns (speakers that still need a persona, {speaker: label} newly aliased).
    alias_source marks such an alias and stays when the Voices tab clears or
    changes alias_of, so later runs keep that choice: no persona while an alias
    is set, a persona once it is cleared."""
    decided = {s for s in selected_speakers if voice_config.get(s, {}).get("alias_source") == "guide"}
    auto_aliases = guide_aliases([s for s in selected_speakers if s not in decided], script_speakers, guide)
    for speaker, label in auto_aliases.items():
        voice_config[speaker] = dict(voice_config.get(speaker, {}), alias_of=label, alias_source="guide")
        print(f"Alias: {speaker} -> {label} (the character guide lists '{speaker.lower()}' "
              f"among {label}'s names).")
    remaining = [s for s in selected_speakers if s not in auto_aliases
                 and not (s in decided and voice_config[s].get("alias_of"))]
    return remaining, auto_aliases


def _spelling_key(name):
    return "".join(ch for ch in unicodedata.normalize("NFC", str(name)).lower() if ch.isalnum())


def same_spelling_aliases(speakers, names):
    """{speaker: name} for speakers that are another name of `names` spelled the same apart
    from case, punctuation and spaces (ДЖАЯ Д’АРК / ДЖАЯ Д'АРК).

    Other similar names are only reported ("Check: ..."): a name inside a longer label
    (ДАРК in ДЖАЯ Д'АРК) or the same name after an honorific (MR. / MRS. HOLMES) can be
    another person, so the user decides in the Voices tab (Alias). Each pair is aliased
    one way only."""
    aliases = {}
    reported = set()
    for speaker in speakers:
        if speaker.upper() in _NARRATOR_LABELS:
            continue
        key = _spelling_key(speaker)
        others = [n for n in names if n != speaker and n not in aliases]
        same = next((n for n in others if key and _spelling_key(n) == key), None)
        if same:
            print(f"Alias: {speaker} -> {same} (the same label spelled differently).")
            aliases[speaker] = same
            continue
        close = _resolve_to_canonical(speaker, others, threshold=0.8)
        if close and frozenset((speaker, close)) not in reported:
            reported.add(frozenset((speaker, close)))
            print(f"Check: speaker {speaker} may be {close} (similar name). If it is, set {speaker}'s "
                  f"Alias to {close} in the Voices tab so both use one voice.")
    return aliases


def apply_same_spelling_aliases(selected_speakers, names, voice_config):
    """Set alias_of for selected speakers that same_spelling_aliases matches, in voice_config.

    Returns (speakers that still need a persona, {speaker: name} newly aliased). Like
    apply_guide_aliases, alias_source marks the alias so a later run keeps the user's
    choice once the Voices tab clears or changes it."""
    decided = [s for s in selected_speakers if voice_config.get(s, {}).get("alias_source") == "spelling"]
    # A speaker that already has an alias uses that voice and is no candidate.
    names = [n for n in names if not voice_config.get(n, {}).get("alias_of")]
    aliases = same_spelling_aliases([s for s in selected_speakers if s not in decided], names)
    for speaker, name in aliases.items():
        voice_config[speaker] = dict(voice_config.get(speaker, {}), alias_of=name, alias_source="spelling")
    remaining = [s for s in selected_speakers if s not in aliases
                 and not (s in decided and voice_config[s].get("alias_of"))]
    return remaining, aliases


def report_same_person_candidates(speakers, script_speakers, guide):
    """Print speakers that may be another speaking character under a second label.

    These are not merged: a rank or role can name different people in different
    scenes, so the user decides in the Voices tab (Alias). Short forms of a
    full name are merged before this (guide_aliases)."""
    for speaker, labels in same_person_candidates(speakers, guide).items():
        if not any(label in script_speakers for label in labels):
            continue
        if len(labels) == 1:
            print(f"Check: speaker {speaker} may be {labels[0]} (the character guide lists "
                  f"'{speaker.lower()}' among {labels[0]}'s names). If it is, set {speaker}'s Alias to "
                  f"{labels[0]} in the Voices tab so both use one voice.")
        else:
            print(f"Check: speaker {speaker} is ambiguous; the character guide uses '{speaker.lower()}' "
                  f"for {', '.join(labels)}. It gets its own voice unless you set an Alias.")


def _build_batch_discovery_prompt(batch_start, batch, allowed_speakers, guide=None):
    lines = []
    for offset, entry in enumerate(batch):
        speaker = _entry_speaker(entry)
        text = _entry_text(entry)
        if not speaker and not text:
            continue
        lines.append(f"[{batch_start + offset}] {speaker}: {text}")

    allowed = "\n".join(f"- {name}" for name in allowed_speakers) if allowed_speakers else "(none)"
    batch_text = "\n".join(lines)
    known = [guide[name] for name in allowed_speakers if name in (guide or {})]
    guide_text = ""
    if known:
        from character_guide import format_guide_for_chunk
        guide_text = ("Character guide built from the whole book (confirmed facts; other names the text uses "
                      "for each label):\n" + format_guide_for_chunk(known) + "\n\n")
    return (
        "You are building character reference files for an audiobook voice generator.\n"
        "Read this batch of script entries and do only two things:\n"
        "1. discover which characters/speakers are present from the allowed labels;\n"
        "2. describe observed character features, personality, and voice-relevant clues.\n\n"
        "The ONLY valid character keys are listed below. Do not invent new names.\n"
        "Return ONLY one JSON object where each key is EXACTLY one of the allowed labels:\n"
        "{\n"
        "  \"SPEAKER_LABEL\": {\n"
        "    \"aliases\": [\"optional alternate names\"],\n"
        "    \"features\": [\"physical/social/role facts supported by this batch\"],\n"
        "    \"personality\": [\"personality traits supported by this batch\"],\n"
        "    \"voice_clues\": [\"age, gender, accent, timbre, pace, tone, delivery clues\"],\n"
        "    \"relationships\": [\"relationships to other characters if explicit\"],\n"
        "    \"evidence\": [12, 15],\n"
        "    \"sample_lines\": [12, 15]\n"
        "  }\n"
        "}\n"
        "evidence: the numbers in [brackets] of the entries that support these facts.\n"
        "sample_lines: the numbers of entries spoken by this character that show their usual voice.\n"
        "Give numbers only, never quoted text: the text is copied from the script.\n\n"
        f"Allowed speaker labels:\n{allowed}\n\n"
        f"{guide_text}"
        f"Script batch:\n{batch_text}"
    )


def _fallback_batch_characters(batch_start, batch):
    by_speaker = {}
    for offset, entry in enumerate(batch):
        speaker = _entry_speaker(entry)
        text = _entry_text(entry)
        if not speaker:
            continue
        data = by_speaker.setdefault(speaker, {
            "name": speaker,
            "aliases": [],
            "features": [],
            "personality": [],
            "voice_clues": [],
            "relationships": [],
            "evidence": [],
            "sample_lines": [],
        })
        if text and len(data["sample_lines"]) < 3:
            data["sample_lines"].append(batch_start + offset)
        if text and len(data["evidence"]) < 3:
            data["evidence"].append(batch_start + offset)
    return list(by_speaker.values())


# CLAUDE CODE: Longest evidence quote kept in a character reference file.
EVIDENCE_QUOTE_MAX_CHARS = 240


def _copy_batch_entries(character, speaker, batch_start, batch, allowed_speakers):
    """Replace the entry numbers in a discovery reply's evidence and sample_lines with
    the text of those entries, so a reference file holds only the book's own words.
    Numbers outside the batch are dropped, and so are sample lines another speaker says.
    A quote instead of a number stands for the first entry that has its words."""
    texts = [" " + " ".join(_text_words(_entry_text(entry))) + " " for entry in batch]

    def quoted_entry(quote):
        needle = " " + " ".join(_text_words(quote)) + " "
        return next((batch_start + k for k, text in enumerate(texts) if needle.strip() and needle in text), None)

    def entries(values):
        found = []
        for value in values if isinstance(values, list) else [values]:
            if isinstance(value, dict):
                value = value.get("entry_index", value.get("quote"))
            if isinstance(value, str):
                value = int(value) if value.strip().isdigit() else quoted_entry(value)
            if (isinstance(value, int) and not isinstance(value, bool)
                    and batch_start <= value < batch_start + len(batch) and value not in found
                    and _entry_text(batch[value - batch_start])):
                found.append(value)
        return [(number, batch[number - batch_start]) for number in found]

    character["evidence"] = [{"entry_index": number, "quote": _entry_text(entry)[:EVIDENCE_QUOTE_MAX_CHARS]}
                             for number, entry in entries(character.get("evidence"))]
    character["sample_lines"] = [_entry_text(entry) for _, entry in entries(character.get("sample_lines"))
                                 if _resolve_to_canonical(_entry_speaker(entry), allowed_speakers) == speaker]


def _compile_character_prompt(character_ref, prompt_template=None, guide_facts=None, ref_passages=""):
    compact = {
        "name": character_ref.get("name", ""),
        "character_guide": guide_facts or {},
        "aliases": character_ref.get("aliases", [])[:20],
        "features": character_ref.get("features", [])[:80],
        "personality": character_ref.get("personality", [])[:80],
        "voice_clues": character_ref.get("voice_clues", [])[:80],
        "relationships": character_ref.get("relationships", [])[:60],
        "sample_lines": character_ref.get("sample_lines", [])[:30],
        "observations": character_ref.get("observations", [])[-30:],
    }
    if prompt_template:
        return prompt_template.format(character_ref=_fit_reference(compact), ref_candidates=ref_passages)
    return (
        "You are compiling an audiobook character reference into a final TTS voice persona.\n"
        "Use only supported observations. The final description should be practical for voice design.\n"
        "Return ONLY one JSON object with keys:\n"
        "- description: 2-4 sentences covering apparent age/gender if inferable, timbre, accent/dialect, pace, emotional baseline, personality, and delivery guidance.\n"
        "- voice_traits: one short sentence with only the stable voice: gender, age, pitch, timbre, accent, pace. No emotions or moods.\n"
        "- ref_choice: the number of the reference passage below in the character's calm, usual tone.\n\n"
        f"Character reference:\n{_fit_reference(compact)}\n\nReference passages:\n{ref_passages}"
    )


def _fallback_compiled_persona(character_ref):
    name = character_ref.get("name", "Character")
    parts = []
    for key in ("voice_clues", "personality", "features"):
        parts.extend(character_ref.get(key, [])[:5])
    description = f"{name} has a clear, natural audiobook voice."
    if parts:
        description = f"{name} should sound like: " + "; ".join(parts[:10]) + "."
    ref_text = pick_ref_text(character_ref.get("sample_lines", []))
    return description, ref_text



def shorten_ref_text(text, max_chars):
    """Whole leading sentences of `text` within max_chars; if the first sentence
    alone is too long, it is cut at the last comma or space before max_chars."""
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    kept = ""
    for sentence in re.split(r"(?<=[.!?\u2026])\s+", text):
        candidate = f"{kept} {sentence}".strip()
        if len(candidate) > max_chars:
            break
        kept = candidate
    if kept:
        return kept
    cut = text[:max_chars]
    for sep in (", ", "; ", " "):
        index = cut.rfind(sep)
        if index >= max_chars // 2:
            return cut[:index]
    return cut


# CLAUDE CODE: A take matching ref_text this well is used without trying more.
REF_MATCH_GOOD = 0.97
# Below this the clip may say something other than ref_text, or Whisper did not
# understand it (an accent or a lisp spelled out in the book). The best take is
# still used, and the Voices tab asks the user to choose take and text (Fix).
REF_MATCH_MIN = 0.8
# Clip length preferred among takes that match their text equally well.
REF_TARGET_SECONDS = 30.0
# Folder (under designed_voices/) for the takes of a voice whose text check is open.
REF_TAKES_DIR = "takes"


def _remove_files(paths):
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _design_reference(engine, description, ref_text, takes=1, language=None):
    """Design up to `takes` reference clips and return (wav_path, ref_text, check) of the best.

    Each take is trimmed of silent edges and must fit the clone reference limit
    (a too-long take shortens the text for the next one). Takes are transcribed;
    one without speech is dropped. The take whose transcript matches its text best
    wins, then the one closest to REF_TARGET_SECONDS.

    check is None when the winner matches at least REF_MATCH_MIN, and the other
    takes are deleted. Otherwise it is {"takes": [{"path", "match", "heard",
    "text"}, ...]} with every take that has speech, best first; their files are
    kept for the Fix window.
    """
    from ref_check import text_match, transcribe, trim_silent_edges
    from utils import audio_duration_seconds

    max_seconds = engine.max_clone_ref_seconds()
    if max_seconds is not None:
        # CLAUDE CODE: A limit too short for the usual reference length (ESpeech's
        # 12 s) gets a text sized to it, so the first take is not over it.
        fits = int(max_seconds * REF_CHARS_PER_SECOND * REF_LENGTH_MARGIN)
        ref_text = shorten_ref_text(ref_text, fits if fits < REF_TEXT_MIN_CHARS else REF_TEXT_MAX_CHARS)
    candidates, rejected, too_long = [], [], 0
    for take in range(1, max(1, int(takes)) + 1):
        wav_path, _ = engine.generate_voice_design(description=description, sample_text=ref_text)
        trim_silent_edges(wav_path)
        seconds = audio_duration_seconds(wav_path)
        if max_seconds is not None and seconds > max_seconds:
            print(f"Take {take}: {seconds:.1f}s, over the {max_seconds:.0f}s limit; the next take uses a shorter text.")
            rejected.append(wav_path)
            too_long += 1
            ref_text = shorten_ref_text(ref_text, int(len(ref_text) * max_seconds / seconds * REF_LENGTH_MARGIN))
            continue
        heard = " ".join(str(transcribe(wav_path, language) or "").split())
        if not heard:
            print(f"Take {take}: {seconds:.1f}s, no speech heard.")
            rejected.append(wav_path)
            continue
        score = text_match(ref_text, heard, language)
        print(f"Take {take}: {seconds:.1f}s, text match {score:.0%}. Heard: {heard}")
        candidates.append({"path": wav_path, "match": score, "heard": heard, "text": ref_text, "seconds": seconds})
        if score >= REF_MATCH_GOOD:
            break
    if not candidates:
        _remove_files(rejected)
        if too_long and too_long == len(rejected):
            raise RuntimeError(f"every take was over the {max_seconds:.0f}s reference limit")
        raise RuntimeError("no speech in any take within the length limit")
    candidates.sort(key=lambda c: (c["match"], -abs(c["seconds"] - REF_TARGET_SECONDS)), reverse=True)
    best = candidates[0]
    check = None
    if best["match"] >= REF_MATCH_MIN:
        rejected += [c["path"] for c in candidates[1:]]
    else:
        check = {"takes": [{k: c[k] for k in ("path", "match", "heard", "text")} for c in candidates]}
        print(f"The best take matches its text only {best['match']:.0%} (Whisper may not understand this voice). "
              "It is used with the script text; listen to the takes and choose with Fix in the Voices tab.")
    _remove_files(rejected)
    return best["path"], best["text"], check


def _clear_ref_check(root, voice_entry):
    """Close the voice's text check and delete the takes it kept."""
    check = voice_entry.pop("ref_check", None) or {}
    _remove_files(os.path.join(root, take["audio"]) for take in check.get("takes") or [] if take.get("audio"))


def _set_designed_voice_text(root, filename, text):
    """Store text as the sample text of the designed voice saved as designed_voices/filename."""
    dest_dir = os.path.join(root, "designed_voices")
    manifest_path = os.path.join(dest_dir, "manifest.json")
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return
    for entry in manifest:
        if entry.get("filename") == filename:
            entry["sample_text"] = text
            meta_path = os.path.join(dest_dir, f"{entry.get('id')}_meta.json")
            try:
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                meta["ref_text"] = text
                _atomic_json_write(meta, meta_path)
            except (OSError, ValueError):
                pass
    _atomic_json_write(manifest, manifest_path)


def resolve_ref_check(root, voice_config, speaker, take, use):
    """Apply the choice made in the Fix window: take (index into the check's takes)
    becomes the speaker's reference clip, with its script text (use="script") or
    what Whisper heard (use="heard") as the reference text. Raises ValueError when
    the speaker has no open check, its clip changed since, or the choice is invalid."""
    entry = voice_config.get(speaker) or {}
    check = entry.get("ref_check")
    if not check:
        raise ValueError(f"{speaker} has no text check to fix")
    if os.path.normpath(entry.get("ref_audio") or "") != os.path.normpath(check.get("ref_audio") or ""):
        raise ValueError(f"{speaker} uses another clip now; its text check no longer applies")
    takes = check.get("takes") or []
    if not 0 <= take < len(takes):
        raise ValueError(f"take {take + 1} does not exist")
    if use not in ("script", "heard"):
        raise ValueError('use must be "script" or "heard"')
    chosen = takes[take]
    text = chosen["text"] if use == "script" else chosen["heard"]
    ref_path = os.path.join(root, entry["ref_audio"])
    take_path = os.path.join(root, chosen["audio"])
    # CLAUDE CODE: The clip's modification time is part of each rendered line's
    # render_sig: copying another take makes those lines pending; the take already
    # in use (the same audio) is not copied, so they stay done.
    if not (os.path.exists(ref_path) and filecmp.cmp(take_path, ref_path, shallow=False)):
        shutil.copyfile(take_path, ref_path)
    entry["ref_text"] = text
    _clear_ref_check(root, entry)
    _set_designed_voice_text(root, os.path.basename(ref_path), text)


def _working_clone_reference(root, voice_entry):
    """True if voice_entry is a clone voice whose reference clip exists and can be read."""
    ref = (voice_entry or {}).get("ref_audio")
    if voice_entry.get("type") != "clone" or not ref:
        return False
    try:
        return sf.info(ref if os.path.isabs(ref) else os.path.join(root, ref)).frames > 0
    except Exception:
        return False


def _save_generated_preview(root, engine, voice_config, speaker, description, ref_text, design_opts=None,
                            voice_traits=""):
    """Design a reference clip for `speaker` and make it the speaker's clone voice.

    The clip is copied to designed_voices/ and checked before the voice,
    manifest or checkpoint change. Returns False when no usable clip was made;
    a previous working clone reference is then kept.

    The full description only designs the clip. character_style, which local
    Qwen clones add to every line's instruct, gets only the stable voice_traits,
    so a mood in the description does not compete with each line's own emotion.
    """
    try:
        wav_path, ref_text, check = _design_reference(engine, description, ref_text, **(design_opts or {}))
        dest_dir = os.path.join(root, "designed_voices")
        os.makedirs(dest_dir, exist_ok=True)
        safe = sanitize_filename(speaker)
        voice_id = f"{safe}_{int(time.time_ns())}"
        dest_filename = f"{voice_id}_preview.wav"
        dest_path = os.path.join(dest_dir, dest_filename)
        shutil.copy2(wav_path, dest_path)
        if sf.info(dest_path).frames == 0:
            os.remove(dest_path)
            raise RuntimeError(f"copied reference clip {dest_path} is empty")

        voice_entry = voice_config.get(speaker, {})
        _clear_ref_check(root, voice_entry)
        voice_entry.update({
            "type": "clone",
            "ref_audio": os.path.relpath(dest_path, root).replace('\\\\', '/'),
            "ref_text": ref_text,
            "description": description,
            "character_style": voice_traits,
            "seed": -1
        })
        if check:
            takes_dir = os.path.join(dest_dir, REF_TAKES_DIR)
            os.makedirs(takes_dir, exist_ok=True)
            kept = []
            for n, take in enumerate(check["takes"], 1):
                take_path = os.path.join(takes_dir, f"{voice_id}_take{n}.wav")
                shutil.move(take["path"], take_path)
                kept.append({"audio": os.path.relpath(take_path, root).replace("\\", "/"),
                             "match": round(take["match"], 3), "heard": take["heard"], "text": take["text"]})
            voice_entry["ref_check"] = {"ref_audio": voice_entry["ref_audio"], "takes": kept}
        voice_config[speaker] = voice_entry

        meta_path = os.path.join(dest_dir, f"{voice_id}_meta.json")
        _atomic_json_write({"description": description, "ref_text": ref_text, "preview": os.path.relpath(dest_path, root)}, meta_path)

        try:
            manifest_path = os.path.join(dest_dir, 'manifest.json')
            manifest = []
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path, 'r', encoding='utf-8') as mf:
                        manifest = json.load(mf)
                except Exception:
                    manifest = []

            stale_entries = [entry for entry in manifest if entry.get("name") == speaker]
            manifest = [entry for entry in manifest if entry.get("name") != speaker]
            for stale in stale_entries:
                stale_filename = stale.get("filename") or ""
                if stale_filename:
                    stale_path = os.path.join(dest_dir, stale_filename)
                    if os.path.exists(stale_path) and os.path.abspath(stale_path) != os.path.abspath(dest_path):
                        try:
                            os.remove(stale_path)
                        except OSError:
                            pass
                stale_meta = stale.get("id")
                if stale_meta:
                    stale_meta_path = os.path.join(dest_dir, f"{stale_meta}_meta.json")
                    if os.path.exists(stale_meta_path):
                        try:
                            os.remove(stale_meta_path)
                        except OSError:
                            pass

            manifest.append({
                "id": voice_id,
                "name": speaker,
                "description": description,
                "sample_text": ref_text,
                "filename": os.path.basename(dest_path)
            })
            _atomic_json_write(manifest, manifest_path)
        except Exception as e:
            print(f"Warning: could not update manifest for {speaker}: {e}")

        print(f"Persona generated and preview saved for {speaker}: {dest_path}")
        return True
    except Exception as e:
        print(f"Error generating voice preview for {speaker}: {e}")
        voice_entry = voice_config.get(speaker, {})
        if _working_clone_reference(root, voice_entry):
            print(f"Keeping the previous reference clip for {speaker}: {voice_entry['ref_audio']}")
        else:
            voice_entry.update({"type": "design", "description": description, "ref_text": ref_text})
            voice_config[speaker] = voice_entry
        return False


def run_advanced_persona_generation(script, selected_speakers, samples, voice_config, client, model_name, engine, root, args, progress, checkpoint, max_tokens, system_prompt=None, advanced_prompt=None, narrator_description="",
                                    design_opts=None, guide=None, stop_after=None):
    """Returns the number of speakers whose voice preview could not be generated.
    stop_after "discovery" stops after the discovery batches (--discovery-only),
    "compile" after compiling the personas, before any voice design (--compile-only).
    CLAUDE CODE: Compiled personas are kept in progress["compiled"], so the run that
    designs their voices, or one resumed after a failed design, makes no LLM call for them."""
    ref_dir = os.path.join(root, "persona_refs")
    os.makedirs(ref_dir, exist_ok=True)

    # CLAUDE CODE: Discovery appends to the reference files batch by batch, so a
    # run that starts from batch 1 must not build on files from an earlier run.
    if progress["discovery_batches_done"] == 0:
        for speaker in selected_speakers:
            stale_ref = _character_ref_path(ref_dir, speaker)
            if os.path.exists(stale_ref):
                os.remove(stale_ref)

    batches = list(_batch_entries(script, args.batch_size))
    print(f"Advanced persona generation enabled.")
    print(f"Writing per-character reference files to: {ref_dir}")
    print(f"Processing {len(script)} script entries in {len(batches)} batches of up to {max(1, int(args.batch_size or 40))}")

    for batch_number, (batch_start, batch) in enumerate(batches, start=1):
        # CLAUDE CODE: Reference files are appended to per batch, so a resumed
        # run must skip finished batches or their observations would be added twice.
        if batch_number <= progress["discovery_batches_done"]:
            continue
        prompt = _build_batch_discovery_prompt(batch_start, batch, selected_speakers, guide)
        print(f"Advanced discovery batch {batch_number}/{len(batches)} ({len(batch)} entries)")
        try:
            response = _chat(
                client,
                model=model_name,
                messages=[
                    {"role": "system", "content": "You produce concise JSON only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=max_tokens,
            )
            raw_content = response.choices[0].message.content.strip()
            parsed = extract_json_object(raw_content)
            characters = []
            if isinstance(parsed, dict):
                if "characters" in parsed and isinstance(parsed["characters"], list):
                    characters = parsed["characters"]
                else:
                    for key, val in parsed.items():
                        if isinstance(val, dict):
                            val["name"] = key
                            characters.append(val)
            if not characters:
                print(f"Warning: discovery batch {batch_number} returned no parseable characters; using speaker fallback.")
                print(f"  LLM response (first 500 chars): {raw_content[:500]}")
                characters = _fallback_batch_characters(batch_start, batch)
        except LLMUnavailableError:
            raise
        except Exception as e:
            print(f"Warning: discovery batch {batch_number} failed: {e}; using speaker fallback.")
            characters = _fallback_batch_characters(batch_start, batch)

        for character in characters:
            if not isinstance(character, dict):
                continue
            speaker = str(character.get("name") or character.get("speaker") or character.get("speaker_label") or "").strip()
            if not speaker:
                continue
            
            # Map raw/fuzzy name to allowed canonical speaker labels
            canonical_speaker = _resolve_to_canonical(speaker, selected_speakers)
            if not canonical_speaker:
                continue
            
            character["name"] = canonical_speaker
            _copy_batch_entries(character, canonical_speaker, batch_start, batch, selected_speakers)
            _append_character_ref(ref_dir, canonical_speaker, batch_number, character)

        progress["discovery_batches_done"] = batch_number
        checkpoint()

    if stop_after == "discovery":
        return 0
    print("Compiling character reference files into final voice personas.")
    failed = 0
    compiled = progress.setdefault("compiled", {})
    for speaker in selected_speakers:
        if speaker in progress["speakers_done"]:
            continue
        if speaker in compiled:
            if stop_after != "compile":
                failed += not _design_compiled_persona(root, engine, voice_config, ref_dir, speaker,
                                                       compiled[speaker], design_opts, progress, checkpoint)
            continue
        ref = _load_character_ref(ref_dir, speaker)
        if not ref.get("sample_lines"):
            ref["sample_lines"] = [line for line in samples.get(speaker, [])[:8] if line]
            _atomic_json_write(ref, _character_ref_path(ref_dir, speaker))

        print(f"Compiling persona for: {speaker}")
        description = ""
        ref_text = ""
        voice_traits = ""
        lines = samples.get(speaker, [])
        candidates, from_narration = ref_candidates(lines, script, speaker)
        parsed = None
        if narrator_description and speaker in _NARRATOR_LABELS:
            print(f"Using generation.narrator_voice_description for {speaker}")
            description = narrator_description
            ref_text = pick_ref_text(samples.get(speaker, []))
        else:
            try:
                response = _chat(
                    client,
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt or "You produce concise JSON only."},
                        {"role": "user", "content": _compile_character_prompt(
                            ref, advanced_prompt, _guide_facts(guide, speaker),
                            format_ref_candidates(candidates, from_narration))}
                    ],
                    temperature=0.25,
                    max_tokens=max_tokens,
                )
                parsed = extract_json_object(response.choices[0].message.content.strip())
                if parsed:
                    description = str(parsed.get("description", "") or "").strip()
                    voice_traits = str(parsed.get("voice_traits", "") or "").strip()
            except LLMUnavailableError:
                raise
            except Exception as e:
                print(f"Warning: compile failed for {speaker}: {e}")

        if not description:
            description, _ = _fallback_compiled_persona(ref)
        if not ref_text:
            ref_text = chosen_ref_text(parsed, candidates, lines)
        if not ref_text:
            ref_text = f"{speaker} speaks in a clear, natural voice."
        if not description:
            print(f"Warning: Empty compiled description for {speaker}, skipping")
            continue

        compiled[speaker] = {"description": description, "ref_text": ref_text, "voice_traits": voice_traits}
        if stop_after == "compile":
            checkpoint()
            continue
        failed += not _design_compiled_persona(root, engine, voice_config, ref_dir, speaker, compiled[speaker],
                                               design_opts, progress, checkpoint)
        time.sleep(0.5)
    if stop_after == "compile":
        # CLAUDE CODE: Tells the notebook that designing the voices needs no LLM.
        progress["compile_finished"] = True
        checkpoint()
    return failed


def _design_compiled_persona(root, engine, voice_config, ref_dir, speaker, persona, design_opts, progress,
                             checkpoint):
    """Design the voice of a compiled persona; True when its voice was saved."""
    voice_entry = voice_config.get(speaker, {})
    voice_entry["persona_ref"] = os.path.relpath(_character_ref_path(ref_dir, speaker), root).replace('\\\\', '/')
    voice_config[speaker] = voice_entry
    saved = _save_generated_preview(root, engine, voice_config, speaker, persona["description"],
                                    persona["ref_text"], design_opts, persona.get("voice_traits", ""))
    if saved:
        progress["speakers_done"].append(speaker)
    checkpoint()
    return saved


# _atomic_json_write imported from utils


def run_basic_persona_generation(selected_speakers, samples, narrator_context, voice_config, client,
                                 model_name, engine, root, args, progress, checkpoint, max_tokens,
                                 persona_system, persona_user, narrator_description="", design_opts=None,
                                 guide=None, script=()):
    """Returns the number of speakers whose persona or voice preview failed."""
    print(f"Processing {len(selected_speakers)} speakers")

    # CLAUDE CODE: Alias decisions compare speakers against voice_config as it
    # was before this run. A resumed run reuses them, because by then
    # voice_config already holds the speakers finished earlier.
    if progress.get("aliases") is None:
        # CLAUDE CODE: Labels spelled the same and guide name forms were aliased in main()
        # for both modes; similar names were only reported, because a name inside a longer
        # label (ДАРК / ДЖАЯ Д'АРК) can be another person.
        resolved_aliases = {}
        remaining_speakers = list(selected_speakers)

        # Step 2: One-shot batch alias resolution for the remaining speakers (if alias-check is enabled)
        if args.alias_check and remaining_speakers:
            print(f"Running one-shot batch alias resolution for {len(remaining_speakers)} candidates...")
        
            # Split remaining speakers into chunks of 25 to prevent context/output token exhaustion
            chunk_size = 25
            batch_mapping = {}
        
            for idx in range(0, len(remaining_speakers), chunk_size):
                chunk = remaining_speakers[idx:idx + chunk_size]
                speakers_info = {}
                for speaker in chunk:
                    speakers_info[speaker] = {
                        "sample_lines": samples.get(speaker, []),
                        "narrator_context": narrator_context.get(speaker, [])
                    }
            
                # Use current configured names plus any previously resolved canonical names as existing references
                existing_configured = list(voice_config.keys()) + list(batch_mapping.values())
            
                print(f"Resolving alias batch {idx//chunk_size + 1} ({len(chunk)} speakers)...")
                chunk_mapping = _resolve_aliases_batch(client, model_name, speakers_info, existing_configured)
                batch_mapping.update(chunk_mapping)

            # Build case-insensitive normalized lookup mapping to survive LLM key casing changes
            normalized_mapping = {}
            for k, v in batch_mapping.items():
                if k and v:
                    normalized_mapping[normalize_speaker_name(k)] = v

            for speaker in remaining_speakers:
                norm_speaker = normalize_speaker_name(speaker)
                resolved_name = normalized_mapping.get(norm_speaker, speaker)
                if resolved_name != speaker:
                    # LLM identified this as an alias!
                    all_possible = list(voice_config.keys()) + remaining_speakers
                    canonical_target = _resolve_to_canonical(resolved_name, all_possible, threshold=0.6)
                    if canonical_target and canonical_target != speaker:
                        print(f"Batch LLM alias detected: {speaker} -> {canonical_target}")
                        resolved_aliases[speaker] = canonical_target
                    else:
                        print(f"Batch LLM mapped '{speaker}' to '{resolved_name}' but couldn't resolve canonical spelling. Treating as new.")

        progress["aliases"] = resolved_aliases
        progress["unique_speakers"] = [s for s in remaining_speakers if s not in resolved_aliases]
        checkpoint()
    resolved_aliases = progress["aliases"]
    unique_speakers = progress["unique_speakers"]

    # Apply all resolved aliases to voice_config
    for speaker, alias_target in resolved_aliases.items():
        voice_entry = voice_config.get(speaker, {})
        voice_entry.update({
            "alias_of": alias_target,
            "seed": voice_entry.get("seed", -1),
        })
        voice_config[speaker] = voice_entry

    # Step 3: Generate personas for remaining truly unique speakers
    print(f"Generating personas for {len(unique_speakers)} unique speakers...")

    failed = 0
    for speaker in unique_speakers:
        if speaker in progress["speakers_done"]:
            continue
        lines = samples.get(speaker, [])
        try:
            print(f"Generating persona for: {speaker} ({len(lines)} lines samples)")

            if narrator_description and speaker in _NARRATOR_LABELS:
                print(f"Using generation.narrator_voice_description for {speaker}")
                if _save_generated_preview(root, engine, voice_config, speaker,
                                           narrator_description, pick_ref_text(lines), design_opts):
                    progress["speakers_done"].append(speaker)
                else:
                    failed += 1
                checkpoint()
                continue

            sample_text = "\n".join(lines[:8])
            candidates, from_narration = ref_candidates(lines, script, speaker)
            intro_ctx = narrator_context.get(speaker, [])
            intro_blob = "\n".join(intro_ctx) if intro_ctx else "(No nearby narrator intro lines found.)"
            facts = _guide_facts(guide, speaker)
            if facts:
                intro_blob = ("Character guide (whole book): "
                              + json.dumps(facts, ensure_ascii=False) + "\n" + intro_blob)

            user_prompt = persona_user.format(
                speaker=speaker,
                narrator_context=intro_blob,
                sample_lines=sample_text,
                ref_candidates=format_ref_candidates(candidates, from_narration),
            )

            response = _chat(
                client,
                model=model_name,
                messages=[
                    {"role": "system", "content": persona_system},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=max_tokens,
            )

            text = response.choices[0].message.content.strip()
            parsed = extract_json_object(text)
            description = ""
            voice_traits = ""
            if parsed:
                description = str(parsed.get("description", "") or "").strip()
                voice_traits = str(parsed.get("voice_traits", "") or "").strip()

            if not description:
                print(f"Warning: LLM did not return parseable JSON for {speaker}. Response preview:\n{text[:300]}")
                # Fallback to compiled fallback persona
                description, _ = _fallback_compiled_persona({
                    "name": speaker,
                    "sample_lines": lines
                })

            ref_text = chosen_ref_text(parsed, candidates, lines)

            # Generate and save voice preview
            if _save_generated_preview(root, engine, voice_config, speaker, description, ref_text, design_opts,
                                       voice_traits):
                progress["speakers_done"].append(speaker)
            else:
                failed += 1
            checkpoint()

            time.sleep(0.5)

        except LLMUnavailableError:
            raise
        except Exception as e:
            failed += 1
            print(f"Unhandled error for {speaker}: {e}")
    return failed



def main():
    parser = argparse.ArgumentParser(description="Generate personas for speakers in annotated script")
    parser.add_argument("--new-only", action="store_true", help="Process only speakers missing from voice_config.json")
    parser.add_argument("--alias-check", action="store_true", help="Use LLM + heuristics to decide alias_of vs truly new character")
    parser.add_argument("--advanced", action="store_true", help="Batch the full script into per-character reference files before compiling voice personas")
    parser.add_argument("--batch-size", type=int, default=40, help="Script entries per advanced discovery batch")
    parser.add_argument("--speakers", default="", help="Optional comma-separated speaker allowlist")
    parser.add_argument("--narration-window", type=int, default=4, help="How many preceding narrator lines to include as intro context")
    # CLAUDE CODE: Discovery needs only the LLM, so it can run with the LLM alone on
    # the GPU; its checkpoint stays, and the next run compiles the personas and
    # designs their voices (LLM and voice design server sharing the GPU).
    parser.add_argument("--discovery-only", action="store_true",
                        help="With --advanced: run only the discovery batches; the next run with the same "
                             "settings compiles the personas and designs their voices")
    # CLAUDE CODE: Compilation needs only the LLM too; the next run then designs the
    # voices with the voice design server alone (no LLM call).
    parser.add_argument("--compile-only", action="store_true",
                        help="With --advanced: run discovery and compile the personas, without voice design; "
                             "the next run with the same settings designs their voices without the LLM")
    args = parser.parse_args()
    for flag, name in ((args.discovery_only, "--discovery-only"), (args.compile_only, "--compile-only")):
        if flag and not args.advanced:
            print(f"Error: {name} needs --advanced.")
            sys.exit(1)
    if args.discovery_only and args.compile_only:
        print("Error: use either --discovery-only or --compile-only.")
        sys.exit(1)
    stop_after = "discovery" if args.discovery_only else "compile" if args.compile_only else None

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    voice_config_path = os.path.join(root, "voice_config.json")
    app_config_path = os.environ.get("ALEXANDRIA_CONFIG_PATH", os.path.join(os.path.dirname(__file__), "config.json"))

    # CLAUDE CODE: The Editor's lines, so speakers relabelled there get voices.
    script = load_speaker_lines(root)
    if not script:
        print("Error: no script lines in chunks.json or annotated_script.json. Generate script first.")
        sys.exit(1)

    # Collect sample lines per speaker + first-appearance narrator context
    samples = {}
    first_index = {}
    for i, entry in enumerate(script):
        speaker = _entry_speaker(entry)
        if not speaker:
            continue
        samples.setdefault(speaker, []).append(entry.get("text", "").strip())
        if speaker not in first_index:
            first_index[speaker] = i

    narrator_context = {}
    window = max(1, int(args.narration_window or 4))
    for speaker in samples.keys():
        narrator_context[speaker] = _collect_narrator_context(script, speaker, window)

    # Load LLM config
    config = {}
    if os.path.exists(app_config_path):
        try:
            with open(app_config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load app/config.json: {e}")

    llm_cfg = config.get("llm", {})
    base_url = llm_cfg.get("base_url", "http://127.0.0.1:8080/v1")
    api_key = llm_cfg.get("api_key", "local")
    model_name = llm_cfg.get("model_name", "qwen3.6-35b-a3b")

    client = OpenAI(base_url=base_url, api_key=api_key)

    # Load persona prompts from config, fall back to defaults
    prompts_cfg = config.get("prompts", {})
    persona_system = prompts_cfg.get("persona_system_prompt") or PERSONA_SYSTEM_PROMPT
    persona_user = prompts_cfg.get("persona_user_prompt") or PERSONA_USER_PROMPT
    persona_advanced = prompts_cfg.get("persona_advanced_prompt") or PERSONA_ADVANCED_PROMPT

    # Load existing voice_config (preserve other fields)
    voice_saver = VoiceConfigSaver(voice_config_path)
    voice_config = voice_saver.load()

    # Disable compile_codec for persona previews: compilation overhead
    # outweighs benefit for single generations, and subprocess context
    # can trigger HIP kernel errors on ROCm.
    tts_cfg = dict(config.get("tts", {}))
    tts_cfg["compile_codec"] = False
    engine = TTSEngine({"tts": tts_cfg})

    selected_speakers = list(samples.keys())
    if args.new_only:
        selected_speakers = [s for s in selected_speakers if s not in voice_config]
    if args.speakers.strip():
        allow = {s.strip() for s in args.speakers.split(",") if s.strip()}
        selected_speakers = [s for s in selected_speakers if s in allow]

    guide = load_character_guide(root) if selected_speakers else {}
    if guide:
        print(f"Using the character guide ({len(guide)} characters) for persona facts.")
        selected_speakers, auto_aliases = apply_guide_aliases(selected_speakers, samples, voice_config, guide)
        if auto_aliases:
            voice_saver.save(voice_config)
        report_same_person_candidates(selected_speakers, samples, guide)
    if selected_speakers:
        names = list(dict.fromkeys(list(voice_config) + list(samples)))
        selected_speakers, spelled = apply_same_spelling_aliases(selected_speakers, names, voice_config)
        if spelled:
            voice_saver.save(voice_config)

    if not selected_speakers:
        print("No speakers to process.")
        return

    # CLAUDE CODE: Every speaker needs a designed reference clip, so a missing voice
    # design server stops the run before any LLM work.
    from audiocpp_design import DesignError
    try:
        if stop_after is None:
            engine.check_voice_design()
    except DesignError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    max_tokens = int(config.get("generation", {}).get("max_tokens", 8192))
    # CLAUDE CODE: A third-person narrator has no age or gender in the text, so an
    # LLM-written description is vague and voice design varies run to run.
    narrator_description = str(config.get("generation", {}).get("narrator_voice_description") or "").strip()
    from ref_check import whisper_language
    design_opts = {
        "takes": max(1, int(config.get("generation", {}).get("persona_voice_takes", 3) or 1)),
        "language": whisper_language(tts_cfg.get("language")),
    }
    progress_path = os.path.join(root, PERSONA_PROGRESS_FILE)
    fingerprint = hashlib.sha256(json.dumps({
        "advanced": bool(args.advanced),
        "batch_size": args.batch_size,
        "alias_check": bool(args.alias_check),
        "narrator_description": narrator_description,
        "voice_takes": design_opts["takes"],
        "speakers": selected_speakers,
        "guide": guide,
        "script": script,
    }, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    progress = _load_persona_progress(progress_path, fingerprint)
    if progress["discovery_batches_done"] or progress["speakers_done"]:
        print(f"Resuming from checkpoint: {len(progress['speakers_done'])} speaker(s) done, "
              f"{progress['discovery_batches_done']} discovery batch(es) done, "
              f"{len(progress.get('compiled', {}))} persona(s) compiled")

    def checkpoint():
        # CLAUDE CODE: voice_config is written first. If the process dies
        # between the two writes, the checkpoint lags behind and that speaker
        # is redone; it can never claim a speaker whose voice was not saved.
        voice_saver.save(voice_config)
        _atomic_json_write(progress, progress_path)

    try:
        if args.advanced:
            failed = run_advanced_persona_generation(
                script=script,
                selected_speakers=selected_speakers,
                samples=samples,
                voice_config=voice_config,
                client=client,
                model_name=model_name,
                engine=engine,
                root=root,
                args=args,
                progress=progress,
                checkpoint=checkpoint,
                max_tokens=max_tokens,
                system_prompt=persona_system,
                advanced_prompt=persona_advanced,
                narrator_description=narrator_description,
                design_opts=design_opts,
                guide=guide,
                stop_after=stop_after,
            )
        else:
            failed = run_basic_persona_generation(
                selected_speakers, samples, narrator_context, voice_config, client,
                model_name, engine, root, args, progress, checkpoint, max_tokens,
                persona_system, persona_user, narrator_description, design_opts, guide, script,
            )
    except LLMUnavailableError as e:
        checkpoint()
        print(f"\nError: LLM API unavailable: {e}")
        print("Progress is saved; run Generate Personas again to resume.")
        sys.exit(1)

    voice_saver.save(voice_config)
    print(f"Updated voice_config saved to {voice_config_path}")
    if stop_after:
        _atomic_json_write(progress, progress_path)
        if stop_after == "discovery":
            print("Discovery done. Run Generate Personas (Advanced, same batch size) again to compile "
                  "the personas and design their voices.")
        else:
            print("Personas compiled. Run Generate Personas (Advanced, same batch size) again with the voice "
                  "design server to design their voices; it needs no LLM.")
        return
    if failed:
        _atomic_json_write(progress, progress_path)
        print(f"Error: {failed} speaker(s) did not get a generated voice. "
              f"Run Generate Personas again to retry only those.")
        sys.exit(1)
    if os.path.exists(progress_path):
        os.remove(progress_path)


if __name__ == '__main__':
    main()
