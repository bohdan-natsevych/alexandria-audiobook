import os
import json
import shutil
import time
import tempfile


def is_gemini_model(model_name):
    # CLAUDE CODE: Gemini's OpenAI-compatible API rejects non-OpenAI sampling
    # fields (top_k, min_p, banned_tokens) in extra_body, even when zero.
    return "gemini" in str(model_name or "").lower()


def keep_unsent(saved, sent, existing):
    """CLAUDE CODE: `saved` (a config about to be written, defaults filled in) with each
    setting that is not in `sent` (what the request set) taken from `existing` (the
    config file) where it has one, section by section. The Setup page sends only the
    settings it shows, so the others (e.g. tts.drama3_model) keep their values."""
    for key, value in saved.items():
        if key not in sent:
            if key in existing:
                saved[key] = existing[key]
        elif isinstance(value, dict) and isinstance(sent[key], dict) and isinstance(existing.get(key), dict):
            keep_unsent(value, sent[key], existing[key])
    return saved


def atomic_json_write(data, target_path, max_retries=5):
    """Atomically write JSON data using a temp file and os.replace.

    Includes retry logic with exponential backoff for Windows file locking
    (Access is denied / file in use errors).
    """
    directory = os.path.dirname(target_path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        _replace_with_retries(tmp_path, target_path, max_retries)
    finally:
        _remove_quietly(tmp_path)


def atomic_copy(src_path, target_path, max_retries=5):
    """Copy src_path over target_path through a temp file and os.replace, so a
    reader of target_path never sees a partly written file."""
    directory = os.path.dirname(target_path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=os.path.splitext(target_path)[1], dir=directory)
    os.close(fd)
    try:
        shutil.copy2(src_path, tmp_path)
        _replace_with_retries(tmp_path, target_path, max_retries)
    finally:
        _remove_quietly(tmp_path)


def _replace_with_retries(tmp_path, target_path, max_retries):
    """os.replace with exponential backoff for Windows file locks (Access is denied / file in use)."""
    for attempt in range(max_retries):
        try:
            os.replace(tmp_path, target_path)
            return
        except OSError as e:
            if attempt < max_retries - 1 and (
                e.errno == 5
                or "Access is denied" in str(e)
                or "being used by another process" in str(e)
            ):
                time.sleep(0.05 * (2 ** attempt))
                continue
            raise


def _remove_quietly(path):
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


# CLAUDE CODE: On Russian books the LLM sometimes types a Cyrillic letter inside
# a Latin label (or the reverse), e.g. NARRATOR typed with a Cyrillic first
# letter. Such a label looks right but is a separate speaker with its own voice.
# A slipped letter can be a look-alike (Cyrillic Er for Latin P) or a same-sound
# one (Cyrillic En for Latin N), so both readings are tried against known labels.
# The Cyrillic strings are upper-case letters, position-matched to the Latin ones.
_CYR_LOOKALIKE = "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425\u0423"
_LAT_LOOKALIKE = "ABEKMHOPCTXY"
_CYR_SOUND = ("\u0410\u0411\u0412\u0413\u0414\u0415\u0417\u0418\u041a\u041b"
              "\u041c\u041d\u041e\u041f\u0420\u0421\u0422\u0423\u0424")
_LAT_SOUND = "ABVGDEZIKLMNOPRSTUF"
_MIXED_SCRIPT_CANDIDATES = {
    "latin": (str.maketrans(_CYR_SOUND, _LAT_SOUND), str.maketrans(_CYR_LOOKALIKE, _LAT_LOOKALIKE)),
    "cyrillic": (str.maketrans(_LAT_LOOKALIKE, _CYR_LOOKALIKE), str.maketrans(_LAT_SOUND, _CYR_SOUND)),
}


def _letter_scripts(label):
    latin = sum(1 for ch in label if "A" <= ch.upper() <= "Z")
    cyrillic = sum(1 for ch in label if "\u0400" <= ch <= "\u04ff")
    return latin, cyrillic


def is_mixed_script_label(label):
    latin, cyrillic = _letter_scripts(label or "")
    return bool(latin and cyrillic)


def fix_mixed_script_label(label, known_labels):
    """Return the known single-script label that `label` was meant to be.

    `label` is returned unchanged when it is not mixed-script or when no
    reading of it matches a label in `known_labels`.
    """
    latin, cyrillic = _letter_scripts(label or "")
    if not (latin and cyrillic):
        return label
    majority = "latin" if latin >= cyrillic else "cyrillic"
    for table in _MIXED_SCRIPT_CANDIDATES[majority]:
        candidate = label.upper().translate(table)
        if candidate in known_labels:
            return candidate
    return label


def fix_mixed_script_speakers(entries, extra_known_labels=()):
    """Rename mixed-script speaker labels in script entries in place.

    Known labels are NARRATOR, `extra_known_labels` and every single-script
    speaker already in `entries`. Returns {old_label: new_label} for the renames.
    """
    known = {"NARRATOR"} | set(extra_known_labels)
    known.update(e.get("speaker") for e in entries
                 if e.get("speaker") and not is_mixed_script_label(e.get("speaker")))
    renamed = {}
    for entry in entries:
        speaker = entry.get("speaker")
        if speaker and is_mixed_script_label(speaker):
            fixed = fix_mixed_script_label(speaker, known)
            if fixed != speaker:
                entry["speaker"] = fixed
                renamed[speaker] = fixed
    return renamed


def load_speaker_lines(root_dir):
    """[{"speaker", "text"}] of every script line: from chunks.json (the Editor's
    lines, with its relabels and edits) when it has lines, else from
    annotated_script.json; [] when neither does.

    Script generation, review and script loading delete chunks.json, so it is
    never older than annotated_script.json. Only speaker and text are returned,
    so a value derived from the lines stays the same while clips render.
    """
    for name in ("chunks.json", "annotated_script.json"):
        try:
            with open(os.path.join(root_dir, name), encoding="utf-8") as f:
                entries = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(entries, list) and entries:
            return [{"speaker": str(e.get("speaker") or e.get("type") or "").strip(),
                     "text": str(e.get("text") or "")}
                    for e in entries if isinstance(e, dict)]
    return []


# CLAUDE CODE: ESpeech (F5-TTS) keeps only the first 12 s of a reference clip
# but all of its ref_text, so with a longer clip it speaks the cut-off end of
# ref_text instead of the requested text.
ESPEECH_MAX_REF_SECONDS = 12.0


def audio_duration_seconds(path):
    import soundfile as sf
    return sf.info(path).duration
