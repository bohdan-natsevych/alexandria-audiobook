import os
import json
import random
import shutil
import subprocess
import threading
import zipfile
import re
import time
import uuid
import hashlib
import logging
import tempfile
import numpy as np
import soundfile as sf
import clip_check
import drama3_tts
import ref_check
from utils import atomic_json_write
from book_structure import HEADING, SCENE_BREAK
from tts import (
    TTSEngine,
    DEFAULT_CLONE_INSTRUCT_MODE,
    clone_engine_name,
    sanitize_filename,
    DEFAULT_PAUSE_MS,
    SAME_SPEAKER_PAUSE_MS
)
from pydub import AudioSegment

MAX_CHUNK_CHARS = 500
# CLAUDE CODE: Shortest chunk text limit, however much an engine adds to the text.
MIN_CHUNK_CHARS = 50
# CLAUDE CODE: Default silence after the chunk before a scene break; config tts.pause_scene_break_ms.
SCENE_BREAK_PAUSE_MS = 1500
# CLAUDE CODE: Silence between the two halves of a line rendered in halves (last clip check retry).
HALF_JOIN_PAUSE_MS = 300
# CLAUDE CODE: A half cut at a space ends with a word of at least this many letters when it can:
# shorter words (и, к, of, the) belong to the next phrase, and a half ending in one made Drama 3
# add a junk word to finish it.
HALF_CUT_WORD_LETTERS = 4

# Voice config fields that change how a clip sounds; part of each clip's render signature.
_VOICE_SIGNATURE_FIELDS = ("type", "voice", "character_style", "default_style", "ref_audio",
                           "ref_text", "adapter_id", "adapter_path", "description")


def get_speaker(entry):
    """Get speaker from entry, checking both 'speaker' and 'type' fields."""
    return entry.get("speaker") or entry.get("type") or ""


def _is_structural_text(text):
    """Check if text is a title, chapter heading, dedication, or other structural fragment."""
    stripped = text.strip()
    if not stripped:
        return True
    # Very short and not a full sentence (no sentence-ending punctuation)
    if len(stripped) < 80 and not stripped[-1] in '.!?':
        return True
    return False


# Places to cut a line, best first: sentence ends, clause punctuation, spaces.
_CUT_PATTERNS = (r"[.!?…][\"'»”)]*\s", r"[,;:–—]\s", r"\s")


def split_long_text(text, max_chars=MAX_CHUNK_CHARS):
    """Split `text` into pieces of at most max_chars, preferring sentence ends,
    then clause punctuation, then spaces. Text without any of them is cut hard."""
    text = text.strip()
    pieces = []
    while len(text) > max_chars:
        window = text[:max_chars + 1]
        cut = -1
        for pattern in _CUT_PATTERNS:
            matches = list(re.finditer(pattern, window))
            if matches:
                cut = matches[-1].end()
                break
        if cut <= 0:
            cut = max_chars
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return pieces


def split_in_two(text):
    """`text` as two pieces, cut at the sentence end nearest its middle, else at
    clause punctuation, else at a space after a word of HALF_CUT_WORD_LETTERS
    letters (each only in the middle half of the text), else at any space nearest
    the middle; [text] when there is no place to cut."""
    text = text.strip()
    middle = len(text) / 2

    def in_middle(cut):
        return len(text) / 4 <= cut <= len(text) * 3 / 4

    def after_long_word(cut):
        return sum(ch.isalpha() for ch in text[:cut].split()[-1]) >= HALF_CUT_WORD_LETTERS

    for n, pattern in enumerate(_CUT_PATTERNS):
        cuts = [m.end() for m in re.finditer(pattern, text) if 0 < m.end() < len(text)]
        if n < len(_CUT_PATTERNS) - 1:
            cuts = [c for c in cuts if in_middle(c)]
        else:
            cuts = [c for c in cuts if in_middle(c) and after_long_word(c)] or cuts
        if cuts:
            cut = min(cuts, key=lambda c: abs(c - middle))
            return [text[:cut].strip(), text[cut:].strip()]
    return [text]


def check_failed(chunk):
    """True for a line whose clip failed the clip check and was not accepted."""
    return chunk.get("status") == "error" and (chunk.get("check") or {}).get("ok") is False


def _make_chunk(speaker, text, instruct, pause_after=None):
    """Build a chunk dict, omitting pause_after when None for clean JSON."""
    chunk = {"speaker": speaker, "text": text, "instruct": instruct}
    if pause_after is not None:
        chunk["pause_after"] = pause_after
    return chunk


def group_into_chunks(script_entries, max_chars=MAX_CHUNK_CHARS, text_limit=None):
    """Group consecutive entries by same speaker into chunks up to max_chars.

    `text_limit(speaker, instruct)`, when given, caps a chunk's text further (at
    least MIN_CHUNK_CHARS): what the TTS input allows beside what the engine adds.
    An entry longer than its limit is split at sentence or clause boundaries.
    A scene break record ends the current chunk and sets scene_break_after on
    it; a heading record becomes its own chunk with "heading": true. Text is
    never merged across either.
    """
    chunks = []
    current = None

    def flush():
        nonlocal current
        if current is not None:
            chunks.append(current)
            current = None

    for entry in script_entries:
        structure = entry.get("structure")
        if structure == SCENE_BREAK:
            flush()
            if chunks:
                chunks[-1]["scene_break_after"] = True
            continue
        if structure == HEADING:
            flush()
            heading = _make_chunk(get_speaker(entry), entry.get("text", ""), entry.get("instruct", ""))
            heading["heading"] = True
            chunks.append(heading)
            continue

        speaker = get_speaker(entry)
        instruct = entry.get("instruct", "")
        limit = max_chars if text_limit is None else max(MIN_CHUNK_CHARS, min(max_chars, text_limit(speaker, instruct)))
        pieces = split_long_text(entry.get("text", ""), limit) or [""]
        for n, text in enumerate(pieces):
            # Only the last piece of an entry carries the entry's pause_after.
            pause_after = entry.get("pause_after") if n == len(pieces) - 1 else None
            # Don't merge structural text (titles, chapter headings, dedications)
            if (current is not None and speaker == current["speaker"] and instruct == current["instruct"]
                    and not _is_structural_text(current["text"]) and not _is_structural_text(text)
                    and len(current["text"]) + 1 + len(text) <= limit):
                current["text"] = current["text"] + " " + text
                # Last merged entry's pause_after wins
                if pause_after is not None:
                    current["pause_after"] = pause_after
            else:
                flush()
                current = _make_chunk(speaker, text, instruct, pause_after)
    flush()
    return chunks


def _new_uid():
    return uuid.uuid4().hex[:12]


logger = logging.getLogger(__name__)


class ExportBlocked(Exception):
    """Some spoken chunks have no matching, decodable audio."""


# CLAUDE CODE: Part of chunks_tag: code changes take effect only with a restart.
_PROCESS_TAG = uuid.uuid4().hex
# CLAUDE CODE: Longest time a clip check result waits in memory for a chunks.json write.
CHECK_RESULT_SAVE_SECONDS = 60


class ProjectManager:
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.script_path = os.path.join(root_dir, "annotated_script.json")
        self.chunks_path = os.path.join(root_dir, "chunks.json")
        self.voicelines_dir = os.path.join(root_dir, "voicelines")
        self.voice_config_path = os.path.join(root_dir, "voice_config.json")
        self.config_path = os.environ.get("ALEXANDRIA_CONFIG_PATH") or os.path.join(root_dir, "app", "config.json")

        # Ensure voicelines dir exists
        os.makedirs(self.voicelines_dir, exist_ok=True)

        self.engine = None
        self._chunks_lock = threading.Lock()  # Thread-safe file writes
        # CLAUDE CODE: {uid: chunk fields} of clips stored as soon as the engine rendered
        # them, written to chunks.json with the rest of their batch (guarded by _chunks_lock).
        self._unsaved_clips = {}
        # CLAUDE CODE: Check results for clips already in chunks.json: {uid: [job, ok, heard,
        # error, reason, reported]}. _read_chunks applies them to every read, so readers see them at
        # once; the file gets them with its next write, at the latest CHECK_RESULT_SAVE_SECONDS
        # after the first one (_save_check_results), instead of a ~5 MB write per result. Results
        # lost in a crash leave their lines "checking", and resume_interrupted_checks checks them again.
        self._unsaved_checks = {}
        self._unsaved_checks_version = 0   # part of chunks_tag
        self._check_save_timer = None
        # CLAUDE CODE: Whisper checks of rendered clips (clip_check.py), on a background thread.
        self.clip_checker = clip_check.ClipChecker(self._apply_check_result)

    def get_engine(self):
        if self.engine:
            return self.engine

        # Load config
        config = {}
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
            except Exception:
                pass

        try:
            self.engine = TTSEngine(config)
            print(f"TTS engine initialized (mode={self.engine.mode})")
            return self.engine
        except Exception as e:
            print(f"Failed to initialize TTS engine: {e}")
            return None

    def _load_tts_config(self):
        """Load TTS config section from config.json for pause defaults."""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return json.load(f).get("tts", {})
        except Exception:
            return {}

    # --- Clip checks --------------------------------------------------------
    # CLAUDE CODE: A rendered clip of a line with at least clip_check.MIN_WORDS
    # words is "checking" until Whisper has checked it (its ending, or the whole line with Drama 3): then "done", or
    # "error" with chunk["check"]["ok"] False and ["reason"]. chunk["check"] records the result
    # for the clip at chunk["check"]["audio"]; "accepted" marks a failed clip the
    # user kept. tts.check_clips (default on) turns the checks off.

    def _checks_enabled(self):
        return bool(self._load_tts_config().get("check_clips", True))

    def _clip_fields(self, text, audio_path, render_sig):
        """Chunk fields for a freshly rendered clip and whether it must be checked.

        CLAUDE CODE: clip_version is new for every rendered clip (a re-render keeps the
        file name); the Editor puts it in the audio URL so the browser fetches a clip
        again only after it was re-rendered."""
        check = self._checks_enabled() and clip_check.needs_check(text)
        return {"status": "checking" if check else "done", "audio_path": audio_path,
                "render_sig": render_sig, "check": None, "clip_version": uuid.uuid4().hex[:12]}, check

    def _submit_checks(self, jobs):
        """Queue (uid, audio_path, render_sig, text, clip_version) clips for the clip check."""
        tts_cfg = self._load_tts_config()
        language = ref_check.whisper_language(tts_cfg.get("language", "English"))
        # CLAUDE CODE: Drama 3's failures (skipped words, repeats, drawn-out
        # sounds) usually keep the line's ending, so its clips are heard whole.
        whole = clone_engine_name(tts_cfg) == "drama3"
        threads = int(tts_cfg.get("check_threads") or 0)
        for uid, audio_path, render_sig, text, clip_version in jobs:
            self.clip_checker.submit({"uid": uid, "audio_path": audio_path, "render_sig": render_sig,
                                      "clip_version": clip_version, "threads": threads,
                                      "text": text, "language": language, "whole": whole,
                                      "path": os.path.join(self.root_dir, audio_path)})

    def _apply_check_result(self, job, ok, heard, error, reason=""):
        """Store a check result on its line, unless the line was edited or re-rendered meanwhile.
        A clip whose batch is still rendering gets it in its batch's fields (_unsaved_clips),
        any other in _unsaved_checks."""
        with self._chunks_lock:
            unsaved = self._unsaved_clips.get(job["uid"])
            if unsaved is not None:
                if self._is_checked_clip(unsaved, job):
                    self._set_check_result(unsaved, job, ok, heard, error, reason, f"line {job['uid']}")
                return
            if not os.path.exists(self.chunks_path):
                return
            self._unsaved_checks[job["uid"]] = [job, ok, heard, error, reason, False]
            self._unsaved_checks_version += 1
            if self._check_save_timer is None:
                self._check_save_timer = threading.Timer(CHECK_RESULT_SAVE_SECONDS, self._save_check_results)
                self._check_save_timer.daemon = True
                self._check_save_timer.start()

    def _merge_unsaved_checks(self, chunks):
        """Apply _unsaved_checks to `chunks` (just read from chunks.json); caller holds _chunks_lock."""
        by_uid = {c["uid"]: c for c in chunks}
        for uid, entry in self._unsaved_checks.items():
            job, ok, heard, error, reason, reported = entry
            chunk = by_uid.get(uid)
            if chunk is None or not self._is_checked_clip(chunk, job):
                continue
            line = f"line #{chunk.get('id', 0) + 1} ({chunk.get('speaker', '')})"
            self._set_check_result(chunk, job, ok, heard, error, reason, line, report=not reported)
            entry[5] = True

    def _save_check_results(self):
        """Write the results in _unsaved_checks to chunks.json."""
        with self._chunks_lock:
            if self._check_save_timer is not None:
                self._check_save_timer.cancel()
                self._check_save_timer = None
            if self._unsaved_checks and os.path.exists(self.chunks_path):
                atomic_json_write(self._read_chunks(), self.chunks_path)
            self._unsaved_checks.clear()

    @staticmethod
    def _is_checked_clip(fields, job):
        """True when `fields` (a chunk) still wait for the check of the clip `job` heard.
        CLAUDE CODE: A re-render keeps the file name and, for an unchanged line,
        the render_sig; only clip_version tells the checked clip from a newer one."""
        return (fields.get("status") == "checking"
                and fields.get("audio_path") == job["audio_path"]
                and fields.get("render_sig") == job["render_sig"]
                and fields.get("clip_version") == job["clip_version"])

    @staticmethod
    def _set_check_result(fields, job, ok, heard, error, reason, line, report=True):
        if error is not None:
            # A check that cannot run (e.g. Whisper fails to load) leaves the clip unchecked.
            if report:
                print(f"Clip check could not run for {line}: {error}")
            fields["status"] = "done"
            fields["check"] = {"audio": job["audio_path"], "error": error}
        else:
            fields["status"] = "done" if ok else "error"
            fields["check"] = {"audio": job["audio_path"], "ok": bool(ok), "heard": heard}
            if not ok:
                fields["check"]["reason"] = reason or "ends early"
                if report:
                    print(f"Clip check: {line} {fields['check']['reason']}; heard '...{heard[-80:]}'")

    def _release_unchecked(self, jobs):
        """Lines whose check was dropped (cancelled) go back to done, unchecked."""
        uids = {(job["uid"], job["audio_path"]) for job in jobs}
        if not uids:
            return
        with self._chunks_lock:
            chunks = self._read_chunks()
            for chunk in chunks:
                if chunk.get("status") == "checking" and (chunk["uid"], chunk.get("audio_path")) in uids:
                    chunk["status"] = "done"
            atomic_json_write(chunks, self.chunks_path)

    def resume_interrupted_checks(self):
        """Queue the check again for lines an earlier run of the app left "checking"
        (the check queue lives only in memory); with checks off they become "done".
        Call once at startup, before anything is rendered. Returns the number queued."""
        if not os.path.exists(self.chunks_path):
            return 0
        enabled = self._checks_enabled()
        jobs = []
        with self._chunks_lock:
            chunks = self._read_chunks()
            stuck = [c for c in chunks if c.get("status") == "checking"]
            for chunk in stuck:
                if enabled:
                    jobs.append((chunk["uid"], chunk.get("audio_path"), chunk.get("render_sig"),
                                 chunk.get("text", ""), chunk.get("clip_version")))
                else:
                    chunk["status"] = "done"
            if stuck and not enabled:
                atomic_json_write(chunks, self.chunks_path)
        self._submit_checks(jobs)
        return len(jobs)

    def _wait_for_checks(self, cancel_check):
        """Wait for queued clip checks; on cancel drop the rest. False when cancelled."""
        if self.clip_checker.wait(cancel_check):
            return True
        self._release_unchecked(self.clip_checker.drop_pending())
        return False

    def accept_clip(self, index):
        """Keep the clip of a line that failed the clip check (Whisper misheard it).
        Returns (chunk, error message)."""
        with self._chunks_lock:
            if not os.path.exists(self.chunks_path):
                return None, "No chunks"
            chunks = self._read_chunks()
            if not (0 <= index < len(chunks)):
                return None, "Invalid chunk index"
            chunk = chunks[index]
            if not check_failed(chunk):
                return None, "This line has no failed clip check"
            path = chunk.get("audio_path")
            if not path or not os.path.exists(os.path.join(self.root_dir, path)):
                return None, "The line's audio file is missing"
            chunk["status"] = "done"
            chunk["check"]["accepted"] = True
            atomic_json_write(chunks, self.chunks_path)
            return chunk, None

    def speaker_checks(self):
        """speaker_checks.check_lines flags of the Editor's lines, each with the line's
        `uid` and `id`, leaving out lines marked fine (`speaker_ok`); None when the
        uploaded book is gone (the checks read its dialogue marks)."""
        import speaker_checks

        book_text, guide, aliases = speaker_checks.load_inputs(self.root_dir)
        if not book_text:
            return None
        chunks = self.load_chunks()
        lines = [{"speaker": c.get("speaker", ""), "text": c.get("text", "")} for c in chunks]
        if speaker_checks.single_voice(lines):
            return []
        flags = speaker_checks.check_lines(lines, book_text, guide, aliases)
        return [dict(f, uid=chunks[f["index"]]["uid"], id=f["index"])
                for f in flags if not chunks[f["index"]].get("speaker_ok")]

    def set_speaker_ok(self, index, ok):
        """Mark a line's speaker as checked and fine (or clear the mark); update_chunk clears
        it when the speaker or text changes. Returns (chunk, error message)."""
        with self._chunks_lock:
            if not os.path.exists(self.chunks_path):
                return None, "No chunks"
            chunks = self._read_chunks()
            if not (0 <= index < len(chunks)):
                return None, "Invalid chunk index"
            chunk = chunks[index]
            if ok:
                chunk["speaker_ok"] = True
            else:
                chunk.pop("speaker_ok", None)
            atomic_json_write(chunks, self.chunks_path)
            return chunk, None

    def relabel_speaker(self, old, new):
        """Give every line labelled `old` the label `new`; returns how many changed.
        Failed lines become pending; done lines stay done until refresh_stale finds their
        clip's voice changed (another label of the same voice keeps the clip)."""
        new = (new or "").strip()
        if not new or new == old:
            raise ValueError("The new label must differ from the old one and not be empty")
        with self._chunks_lock:
            if not os.path.exists(self.chunks_path):
                return 0
            chunks = self._read_chunks()
            changed = [c for c in chunks if c.get("speaker") == old]
            for chunk in changed:
                chunk["speaker"] = new
                chunk.pop("speaker_ok", None)
                if chunk.get("status") == "error":
                    chunk["status"] = "pending"
            if changed:
                atomic_json_write(chunks, self.chunks_path)
            return len(changed)

    def clip_review(self, index):
        """The clip check result of a line with its words compared to what was heard.
        Returns (review, error message)."""
        chunks = self.load_chunks()
        if not (0 <= index < len(chunks)):
            return None, "Invalid chunk index"
        chunk = chunks[index]
        check = chunk.get("check") or {}
        if "heard" not in check:
            return None, "This line has no clip check result"
        language = ref_check.whisper_language(self._load_tts_config().get("language", "English"))
        line, heard = clip_check.compare_words(chunk.get("text", ""), check["heard"], language)
        return {"id": index, "speaker": chunk.get("speaker"), "status": chunk.get("status"),
                "audio_path": chunk.get("audio_path"), "clip_version": chunk.get("clip_version"),
                "ok": check.get("ok"), "accepted": bool(check.get("accepted")),
                "can_accept": check_failed(chunk), "line": line, "heard": heard}, None

    def check_existing_clips(self, indices=None, cancel_check=None):
        """Check up-to-date clips that have no check result yet (all, or those of `indices`).

        Lines that fail the check become "error"; Render Pending re-renders
        them. Returns {"checked": count, "failed": [row ids]}.
        """
        self.refresh_stale()
        wanted = None if indices is None else set(indices)
        jobs = []
        with self._chunks_lock:
            chunks = self._read_chunks()
            for chunk in chunks:
                path = chunk.get("audio_path")
                check = chunk.get("check") or {}
                if ((wanted is not None and chunk.get("id") not in wanted)
                        or chunk.get("status") not in ("done", "checking")
                        or not path or not os.path.exists(os.path.join(self.root_dir, path))
                        or not clip_check.needs_check(chunk.get("text", ""))
                        or (check.get("audio") == path and "ok" in check)):
                    continue
                chunk["status"] = "checking"
                jobs.append((chunk["uid"], path, chunk.get("render_sig"), chunk.get("text", ""),
                             chunk.get("clip_version")))
            if jobs:
                atomic_json_write(chunks, self.chunks_path)
        print(f"Checking {len(jobs)} clip(s) with speech recognition...")
        self._submit_checks(jobs)
        self._wait_for_checks(cancel_check)
        uids = {job[0] for job in jobs}
        failed = [c["id"] for c in self.load_chunks() if c["uid"] in uids and check_failed(c)]
        return {"checked": len(jobs), "failed": failed}

    def _load_voice_config(self):
        if os.path.exists(self.voice_config_path):
            with open(self.voice_config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _read_chunks(self):
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        # CLAUDE CODE: "uid" is a chunk's permanent identity (audio file names,
        # render results); "id" is only its current row position. Chunks that
        # arrive without a unique uid (restored or older files) get one here.
        seen = set()
        changed = False
        for chunk in chunks:
            if not chunk.get("uid") or chunk["uid"] in seen:
                chunk["uid"] = _new_uid()
                changed = True
            seen.add(chunk["uid"])
        if changed:
            atomic_json_write(chunks, self.chunks_path)
        self._merge_unsaved_checks(chunks)
        return chunks

    def load_chunks(self):
        if os.path.exists(self.chunks_path):
            try:
                with self._chunks_lock:
                    return self._read_chunks()
            except (json.JSONDecodeError, ValueError) as e:
                print(f"WARNING: chunks.json is corrupted ({e}). Regenerating from script...")
                os.remove(self.chunks_path)

        # If no chunks (or corrupted), generate from script
        if os.path.exists(self.script_path):
            try:
                with open(self.script_path, "r", encoding="utf-8") as f:
                    script = json.load(f)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"WARNING: annotated_script.json is also corrupted ({e}). Starting with empty chunks.")
                return []

            tts_cfg = self._load_tts_config()
            max_chars = int(tts_cfg.get("max_chunk_chars", MAX_CHUNK_CHARS))
            chunks = group_into_chunks(script, max_chars=max(MIN_CHUNK_CHARS, max_chars),
                                       text_limit=self._chunk_text_limit(tts_cfg))

            # Initialize chunk status
            for i, chunk in enumerate(chunks):
                chunk["uid"] = _new_uid()
                chunk["id"] = i
                chunk["status"] = "pending" # pending, generating, done, error
                chunk["audio_path"] = None

            self.save_chunks(chunks)
            return chunks

        return []

    def _chunk_text_limit(self, tts_cfg):
        """CLAUDE CODE: text_limit for group_into_chunks when Drama 3 renders clone voices:
        the longest text whose Drama 3 input (drama3_tts.compose_input: the line's direction,
        and the voice's traits under line_and_traits) fits tts.drama3_max_input_chars, so each
        line is one generation pass. Speakers without a voice yet count as clone voices
        (persona voices are). None for other engines."""
        if clone_engine_name(tts_cfg) != "drama3":
            return None
        limit = int(tts_cfg.get("drama3_max_input_chars", drama3_tts.DEFAULT_MAX_INPUT_CHARS))
        mode = tts_cfg.get("clone_instruct_mode", DEFAULT_CLONE_INSTRUCT_MODE)
        voice_config = self._load_voice_config()

        def text_limit(speaker, instruct):
            voice = voice_config.get(self._resolve_alias(speaker, voice_config), {})
            if voice.get("type", "clone") != "clone":
                return MAX_CHUNK_CHARS * 100
            direction = "" if mode == "reference_only" else instruct
            traits = (voice.get("character_style") or voice.get("default_style") or "") \
                if mode == "line_and_traits" else ""
            return limit - len(drama3_tts.compose_input("", direction, traits))
        return text_limit

    def _resolve_alias(self, speaker, voice_config):
        """Resolve speaker aliases by following `alias_of` chain in voice_config.

        Prevent infinite loops by limiting chain length.
        Returns the canonical speaker name (string).
        """
        if not speaker:
            return speaker
        name = speaker
        seen = set()
        for _ in range(8):
            if name in seen:
                logger.warning(f"Alias cycle detected for speaker '{speaker}': chain visited {seen}")
                break
            seen.add(name)
            entry = voice_config.get(name, {})
            alias = entry.get('alias_of') or entry.get('alias')
            if not alias:
                break
            # If alias is empty or same, stop
            if not isinstance(alias, str) or alias.strip() == '' or alias == name:
                break
            # Continue resolution
            name = alias
        return name

    def save_chunks(self, chunks):
        with self._chunks_lock:
            atomic_json_write(chunks, self.chunks_path)

    def _update_chunks_by_uid(self, updates, unsaved=()):
        """Apply {uid: fields} to chunks.json in one locked read-modify-write, together
        with the _unsaved_clips of the uids in `unsaved` (with the check results that
        arrived meanwhile).

        Chunks are found by uid, so rows inserted or deleted meanwhile do not
        receive another row's result. Returns the uids that no longer exist.
        """
        with self._chunks_lock:
            updates = dict(updates)
            for uid in unsaved:
                if uid in self._unsaved_clips:
                    updates[uid] = self._unsaved_clips.pop(uid)
            if not os.path.exists(self.chunks_path):
                return set(updates)
            chunks = self._read_chunks()
            by_uid = {c["uid"]: c for c in chunks}
            missing = set()
            for uid, fields in updates.items():
                if uid in by_uid:
                    by_uid[uid].update(fields)
                else:
                    missing.add(uid)
            atomic_json_write(chunks, self.chunks_path)
            return missing

    def insert_chunk(self, after_index):
        """Insert an empty chunk after the given index. Returns the new chunk list."""
        with self._chunks_lock:
            if not os.path.exists(self.chunks_path):
                return None
            chunks = self._read_chunks()
            if not (0 <= after_index < len(chunks)):
                return None

            # Copy speaker from the row we're splitting from
            source = chunks[after_index]
            new_chunk = {
                "uid": _new_uid(),
                "id": after_index + 1,
                "speaker": source.get("speaker", "NARRATOR"),
                "text": "",
                "instruct": "",
                "status": "pending",
                "audio_path": None
            }
            chunks.insert(after_index + 1, new_chunk)

            # Re-number all IDs
            for i, chunk in enumerate(chunks):
                chunk["id"] = i

            atomic_json_write(chunks, self.chunks_path)
            return chunks

    def delete_chunk(self, index):
        """Delete a chunk at the given index. Returns (deleted_chunk, updated_chunks) or None."""
        with self._chunks_lock:
            if not os.path.exists(self.chunks_path):
                return None
            chunks = self._read_chunks()
            if not (0 <= index < len(chunks)):
                return None
            if len(chunks) <= 1:
                return None  # don't allow deleting the last chunk

            deleted = chunks.pop(index)

            # Re-number all IDs
            for i, chunk in enumerate(chunks):
                chunk["id"] = i

            atomic_json_write(chunks, self.chunks_path)
            return deleted, chunks

    def restore_chunk(self, at_index, chunk_data):
        """Re-insert a chunk at a specific index. Returns the updated chunk list."""
        with self._chunks_lock:
            if not os.path.exists(self.chunks_path):
                return None
            chunks = self._read_chunks()

            at_index = max(0, min(at_index, len(chunks)))
            chunk_data = dict(chunk_data)
            if not chunk_data.get("uid") or any(c["uid"] == chunk_data["uid"] for c in chunks):
                chunk_data["uid"] = _new_uid()
            chunks.insert(at_index, chunk_data)

            # Re-number all IDs
            for i, chunk in enumerate(chunks):
                chunk["id"] = i

            atomic_json_write(chunks, self.chunks_path)
            return chunks

    def update_chunk(self, index, data):
        chunks = self.load_chunks()
        if 0 <= index < len(chunks):
            chunk = chunks[index]
            content_changed = any(key in data and data[key] != chunk.get(key)
                                  for key in ("text", "instruct", "speaker"))
            # CLAUDE CODE: "Speaker is fine" was said about this speaker and text.
            if any(key in data and data[key] != chunk.get(key) for key in ("speaker", "text")):
                chunk.pop("speaker_ok", None)
            # Update fields
            if "text" in data: chunk["text"] = data["text"]
            if "instruct" in data: chunk["instruct"] = data["instruct"]
            if "speaker" in data: chunk["speaker"] = data["speaker"]

            # pause_after: set or clear (None removes the key)
            if "pause_after" in data:
                if data["pause_after"] is not None:
                    chunk["pause_after"] = max(0, int(data["pause_after"]))
                else:
                    chunk.pop("pause_after", None)

            if content_changed:
                chunk["status"] = self._status_after_edit(chunk)

            self.save_chunks(chunks)
            return chunk
        return None

    # --- Render provenance ---------------------------------------------------

    def render_signature(self, chunk, voice_config, tts_cfg, file_stats=None):
        """Hash of everything that decides how a chunk's clip sounds: its text,
        instruct and canonical speaker, that speaker's voice settings and
        reference files, and the engine that renders that voice type.
        `file_stats` ({path: stat}) keeps the reference files' stats across calls."""
        canonical = self._resolve_alias(chunk.get("speaker", ""), voice_config)
        voice = voice_config.get(canonical, {})
        voice_type = voice.get("type", "custom")
        engine = {"mode": tts_cfg.get("mode", "external"), "language": tts_cfg.get("language", "English")}
        if voice_type == "clone":
            engine["clone_engine"] = clone_engine_name(tts_cfg)
            if engine["clone_engine"] in ("qwen", "qwen_stress", "drama3"):
                engine["clone_instruct_mode"] = tts_cfg.get("clone_instruct_mode", DEFAULT_CLONE_INSTRUCT_MODE)
            if engine["clone_engine"] == "drama3":
                engine["drama3_model"] = tts_cfg.get("drama3_model", drama3_tts.DEFAULT_MODEL)
            if engine["clone_engine"] == "qwen_stress":
                # The model reads a stress-marked copy of the text; approved
                # pronunciations of this line's words change that copy.
                import ru_stress
                engine["stress_prep"] = ru_stress.PREP_VERSION
                engine["pronunciations"] = ru_stress.relevant_overrides(
                    chunk.get("text", ""), ru_stress.load_overrides())
        if engine["mode"] != "local":
            engine["url"] = tts_cfg.get("url")
        files = {}
        for key in ("ref_audio", "adapter_path"):
            path = voice.get(key)
            if path:
                full = path if os.path.isabs(path) else os.path.join(self.root_dir, path)
                if file_stats is None or full not in file_stats:
                    try:
                        st = os.stat(full)
                        stat = [st.st_mtime_ns, st.st_size]
                    except OSError:
                        stat = None
                    if file_stats is None:
                        files[key] = stat
                        continue
                    file_stats[full] = stat
                files[key] = file_stats[full]
        payload = {
            "text": chunk.get("text", ""),
            "instruct": chunk.get("instruct", ""),
            "speaker": canonical,
            "voice": {k: voice.get(k) for k in _VOICE_SIGNATURE_FIELDS},
            "files": files,
            "engine": engine,
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def _status_after_edit(self, chunk):
        """CLAUDE CODE: Status of a line whose text, instruct or speaker was just edited:
        "pending", unless its clip was rendered from exactly this content (the edit was
        undone); then the clip's own status: "error" while its clip check failed and was
        not accepted, else "done". The old audio stays until the line is re-rendered."""
        path = chunk.get("audio_path")
        if (not path or not chunk.get("render_sig")
                or not os.path.exists(os.path.join(self.root_dir, path))
                or chunk["render_sig"] != self.render_signature(
                    chunk, self._load_voice_config(), self._load_tts_config())):
            return "pending"
        check = chunk.get("check") or {}
        return "error" if check.get("ok") is False and not check.get("accepted") else "done"

    def refresh_stale(self):
        """Mark done chunks whose clip no longer matches their current text,
        voice or engine as pending (the old audio stays until re-rendered).
        Returns the chunk list."""
        if not os.path.exists(self.chunks_path):
            return self.load_chunks()
        voice_config = self._load_voice_config()
        tts_cfg = self._load_tts_config()
        file_stats = {}
        with self._chunks_lock:
            chunks = self._read_chunks()
            changed = False
            for chunk in chunks:
                if chunk.get("status") == "done" and \
                        chunk.get("render_sig") != self.render_signature(chunk, voice_config, tts_cfg, file_stats):
                    chunk["status"] = "pending"
                    changed = True
            if changed:
                atomic_json_write(chunks, self.chunks_path)
            return chunks

    def chunks_tag(self):
        """CLAUDE CODE: Tag of everything refresh_stale's result depends on: this process's
        code, chunks.json and the check results not written to it yet, the voice settings and
        every voice's reference files, the TTS config and the approved pronunciations, from
        their file stats. Taken before
        refresh_stale, an equal tag later means an equal result; a file changed in
        between gives the next call another tag."""
        import ru_stress

        def stat(path):
            try:
                st = os.stat(path)
                return [st.st_mtime_ns, st.st_size, st.st_ino]
            except OSError:
                return None

        stats = [stat(self.voice_config_path)]
        try:
            voice_config = self._load_voice_config()
        except (OSError, ValueError):
            voice_config = {}
        for voice in voice_config.values() if isinstance(voice_config, dict) else ():
            for key in ("ref_audio", "adapter_path"):
                path = voice.get(key) if isinstance(voice, dict) else None
                if path:
                    stats.append(stat(path if os.path.isabs(path) else os.path.join(self.root_dir, path)))
        stats += [stat(p) for p in (self.chunks_path, self.config_path, ru_stress.PRONUNCIATIONS_PATH)]
        payload = json.dumps([_PROCESS_TAG, self._unsaved_checks_version, stats])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _store_clip(self, temp_path, uid, speaker):
        """Move a rendered WAV into voicelines/ under the chunk's uid; returns its relative path.

        Clips stay WAV (lossless) and are encoded once, when the book is merged."""
        filename = f"voiceline_{uid}_{sanitize_filename(speaker)}.wav"
        dest = os.path.join(self.voicelines_dir, filename)
        for attempt in range(3):
            try:
                os.replace(temp_path, dest)
                break
            except OSError:
                # May be briefly locked on Windows; fall back to a copy on the last try.
                if attempt == 2:
                    shutil.copy(temp_path, dest)
                else:
                    time.sleep(0.1 * (attempt + 1))
        return f"voicelines/{filename}"

    def generate_chunk_audio(self, index):
        chunks = self.load_chunks()
        if not (0 <= index < len(chunks)):
            return False, "Invalid chunk index"

        chunk = chunks[index]
        uid = chunk["uid"]
        self._update_chunks_by_uid({uid: {"status": "generating"}})

        try:
            engine = self.get_engine()
            if not engine:
                self._update_chunks_by_uid({uid: {"status": "error"}})
                return False, "TTS engine not initialized"

            voice_config = self._load_voice_config()
            render_sig = self.render_signature(chunk, voice_config, self._load_tts_config())

            speaker = chunk["speaker"]
            # Resolve aliases to canonical speaker used for TTS
            canonical_speaker = self._resolve_alias(speaker, voice_config)
            if canonical_speaker != speaker:
                print(f"Resolving alias: '{speaker}' -> '{canonical_speaker}'")
            text = chunk["text"]
            instruct = chunk.get("instruct", "")

            print(f"Generating chunk {index}: speaker={speaker}, instruct='{instruct}', text='{text[:50]}...'")

            # Generate to temp file (unique per chunk for parallel processing)
            temp_path = os.path.join(self.root_dir, f"temp_chunk_{uid}.wav")

            # Pass canonical speaker to the TTS engine so it uses the aliased config
            success = engine.generate_voice(text, instruct, canonical_speaker, voice_config, temp_path)
            if not success:
                self._update_chunks_by_uid({uid: {"status": "error"}})
                return False, "Generation failed"
            if not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
                self._update_chunks_by_uid({uid: {"status": "error"}})
                return False, "Generated audio file is missing or empty"
            if sf.info(temp_path).frames == 0:
                os.remove(temp_path)
                self._update_chunks_by_uid({uid: {"status": "error"}})
                return False, "Generated audio has 0 duration"

            audio_path = self._store_clip(temp_path, uid, canonical_speaker)
            fields, check = self._clip_fields(text, audio_path, render_sig)
            missing = self._update_chunks_by_uid({uid: fields})
            if missing:
                return False, "Chunk was deleted while it was rendered"
            if check:
                self._submit_checks([(uid, audio_path, render_sig, text, fields["clip_version"])])
            return True, audio_path

        except Exception as e:
            try:
                self._update_chunks_by_uid({uid: {"status": "error"}})
            except Exception as update_err:
                print(f"Warning: Failed to update chunk {index} status to error: {update_err}")
            return False, str(e)

    # --- Merge and export ----------------------------------------------------

    def _load_pause_defaults(self):
        """Return (pause_between_speakers_ms, pause_same_speaker_ms, pause_scene_break_ms) from config."""
        tts_cfg = self._load_tts_config()
        return (
            tts_cfg.get("pause_between_speakers_ms", DEFAULT_PAUSE_MS),
            tts_cfg.get("pause_same_speaker_ms", SAME_SPEAKER_PAUSE_MS),
            tts_cfg.get("pause_scene_break_ms", SCENE_BREAK_PAUSE_MS),
        )

    def export_plan(self):
        """(spoken_chunks, problems) for an export.

        Spoken chunks are all chunks with text. A problem is (chunk, reason) for
        a spoken chunk without an up-to-date, existing clip.
        """
        chunks = self.refresh_stale()
        spoken = [c for c in chunks if (c.get("text") or "").strip()]
        problems = []
        for chunk in spoken:
            path = chunk.get("audio_path")
            if check_failed(chunk):
                problems.append((chunk, chunk["check"].get("reason") or "ends early"))
            elif chunk.get("status") == "checking":
                problems.append((chunk, "not checked yet"))
            elif chunk.get("status") != "done":
                problems.append((chunk, "out of date" if path and chunk.get("status") == "pending"
                                 else chunk.get("status") or "not rendered"))
            elif not path or not os.path.exists(os.path.join(self.root_dir, path)):
                problems.append((chunk, "audio file missing"))
        return spoken, problems

    @staticmethod
    def _problem_summary(problems, total):
        rows = ", ".join(f"#{c.get('id', 0) + 1} ({why})" for c, why in problems[:10])
        more = f" and {len(problems) - 10} more" if len(problems) > 10 else ""
        return f"{len(problems)} of {total} lines have no up-to-date audio: {rows}{more}"

    def _write_timeline(self, chunks, wav_path, allow_partial, track_dir=None):
        """Decode the clips of `chunks` one at a time and write them, with pauses,
        to wav_path (and, with track_dir, to one track per speaker).

        Returns (timeline, problems, track_files): timeline is a list of (chunk,
        start_ms, end_ms); problems lists chunks whose clip could not be decoded;
        track_files maps each speaker to its track file, in order of first
        appearance. Raises ExportBlocked on an undecodable clip unless allow_partial.
        """
        pause_ms, same_speaker_pause_ms, scene_pause_ms = self._load_pause_defaults()
        timeline, problems = [], []
        out = None
        tracks = {}
        rate = None
        cursor = 0  # samples written to wav_path
        prev = None
        try:
            for chunk in chunks:
                full = os.path.join(self.root_dir, chunk["audio_path"])
                try:
                    segment = AudioSegment.from_file(full)
                    if len(segment) == 0:
                        raise ValueError("empty clip")
                except Exception as e:
                    if not allow_partial:
                        raise ExportBlocked(f"Line #{chunk.get('id', 0) + 1}: cannot decode "
                                            f"{chunk['audio_path']} ({e})")
                    problems.append((chunk, "audio cannot be decoded"))
                    continue
                if rate is None:
                    rate = segment.frame_rate
                    out = sf.SoundFile(wav_path, "w", samplerate=rate, channels=1, subtype="PCM_16")
                samples = np.frombuffer(
                    segment.set_frame_rate(rate).set_channels(1).set_sample_width(2).raw_data, dtype=np.int16)

                if prev is not None:
                    if prev.get("pause_after") is not None:
                        gap_ms = int(prev["pause_after"])
                    elif prev.get("scene_break_after"):
                        gap_ms = scene_pause_ms
                    elif chunk["speaker"] == prev["speaker"]:
                        gap_ms = same_speaker_pause_ms
                    else:
                        gap_ms = pause_ms
                    _write_silence(out, rate * gap_ms // 1000)
                    cursor += rate * gap_ms // 1000

                start = cursor
                out.write(samples)
                cursor += len(samples)
                timeline.append((chunk, start * 1000 // rate, cursor * 1000 // rate))

                if track_dir is not None:
                    speaker = chunk["speaker"]
                    if speaker not in tracks:
                        path = os.path.join(track_dir, f"{len(tracks):03d}.wav")
                        tracks[speaker] = [sf.SoundFile(path, "w", samplerate=rate, channels=1,
                                                        subtype="PCM_16"), 0, path]
                    track = tracks[speaker]
                    _write_silence(track[0], start - track[1])
                    track[0].write(samples)
                    track[1] = cursor
                prev = chunk
            for track in tracks.values():
                _write_silence(track[0], cursor - track[1])
        finally:
            if out is not None:
                out.close()
            for track in tracks.values():
                track[0].close()
        if not timeline:
            raise ExportBlocked("No decodable audio clips found")
        return timeline, problems, {speaker: t[2] for speaker, t in tracks.items()}

    def _prepare_export(self, allow_partial):
        """Chunks to export, or ExportBlocked when audio is missing and not allow_partial.

        Returns (chunks, problems, total_spoken)."""
        spoken, problems = self.export_plan()
        if not spoken:
            raise ExportBlocked("The script has no lines")
        if problems and not allow_partial:
            raise ExportBlocked(self._problem_summary(problems, len(spoken)) +
                                ". Render them (Render Pending) first, or merge a partial preview.")
        missing = {id(c) for c, _ in problems}
        return [c for c in spoken if id(c) not in missing], problems, len(spoken)

    def _partial_note(self, problems, total):
        if not problems:
            return ""
        return " PARTIAL PREVIEW: " + self._problem_summary(problems, total) + "."

    def merge_audio(self, allow_partial=False):
        """Write cloned_audiobook.mp3. Returns (success, message).

        Fails unless every line with text has an up-to-date clip, except with
        allow_partial, which merges what exists and says what is missing."""
        try:
            chunks, problems, total = self._prepare_export(allow_partial)
            output_filename = "cloned_audiobook.mp3"
            output_path = os.path.join(self.root_dir, output_filename)
            with tempfile.TemporaryDirectory(dir=self.root_dir, prefix="temp_merge_") as tmp:
                wav_path = os.path.join(tmp, "book.wav")
                _, decode_problems, _ = self._write_timeline(chunks, wav_path, allow_partial)
                problems += decode_problems
                tmp_mp3 = os.path.join(tmp, "book.mp3")
                _run_ffmpeg(["-i", wav_path, "-c:a", "libmp3lame", "-b:a", "128k", tmp_mp3])
                os.replace(tmp_mp3, output_path)
        except ExportBlocked as e:
            return False, str(e)
        return True, output_filename + self._partial_note(problems, total)

    def export_audacity(self, allow_partial=False):
        """Export project as an Audacity-compatible zip with per-speaker WAV tracks,
        a LOF file for auto-import, and a labels file for chunk annotations."""
        try:
            chunks, problems, total = self._prepare_export(allow_partial)
            zip_path = os.path.join(self.root_dir, "audacity_export.zip")
            with tempfile.TemporaryDirectory(dir=self.root_dir, prefix="temp_merge_") as tmp:
                timeline, decode_problems, track_files = self._write_timeline(
                    chunks, os.path.join(tmp, "book.wav"), allow_partial, track_dir=tmp)
                problems += decode_problems

                speakers_ordered = list(track_files)
                lof_content = "".join(f'file "{sanitize_filename(s)}.wav"\n' for s in speakers_ordered)
                label_lines = []
                for chunk, start_ms, end_ms in timeline:
                    label = f"[{chunk['speaker']}] {chunk.get('text', '')[:80]}"
                    label_lines.append(f"{start_ms / 1000.0:.6f}\t{end_ms / 1000.0:.6f}\t{label}")

                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr("project.lof", lof_content)
                    zf.writestr("labels.txt", "\n".join(label_lines) + "\n")
                    for speaker in speakers_ordered:
                        zf.write(track_files[speaker], f"{sanitize_filename(speaker)}.wav")
        except ExportBlocked as e:
            return False, str(e)
        return True, zip_path + self._partial_note(problems, total)

    def merge_m4b(self, per_chunk_chapters=False, metadata=None, allow_partial=False):
        """Merge audio chunks into an M4B audiobook with chapter markers.

        Args:
            per_chunk_chapters: If True, each chunk is a chapter. If False,
                chapters start at heading chunks (or at scene breaks when the
                book has no headings).
            metadata: Optional dict with keys: title, author, narrator, year,
                description, cover_path (absolute path to cover image).
            allow_partial: Export even if some lines have no up-to-date audio.

        Returns:
            tuple: (success: bool, message: str)
        """
        metadata = metadata or {}
        output_path = os.path.join(self.root_dir, "audiobook.m4b")
        try:
            chunks, problems, total = self._prepare_export(allow_partial)
            with tempfile.TemporaryDirectory(dir=self.root_dir, prefix="temp_merge_") as tmp:
                wav_path = os.path.join(tmp, "book.wav")
                timeline, decode_problems, _ = self._write_timeline(chunks, wav_path, allow_partial)
                problems += decode_problems

                chapters = self._build_m4b_chapters(timeline, per_chunk_chapters, metadata.get("title"))
                print(f"  M4B: {len(chapters)} chapters")

                meta_lines = [";FFMETADATA1"]
                meta_lines.append(f"title={self._escape_ffmeta(metadata.get('title') or 'Audiobook')}")
                meta_lines.append(f"artist={self._escape_ffmeta(metadata.get('author') or '')}")
                meta_lines.append(f"album_artist={self._escape_ffmeta(metadata.get('narrator') or '')}")
                meta_lines.append(f"date={self._escape_ffmeta(metadata.get('year') or '')}")
                meta_lines.append(f"comment={self._escape_ffmeta(metadata.get('description') or '')}")
                meta_lines.append("genre=Audiobook")
                meta_lines.append("")
                for title, start_ms, end_ms in chapters:
                    meta_lines.append("[CHAPTER]")
                    meta_lines.append("TIMEBASE=1/1000")
                    meta_lines.append(f"START={start_ms}")
                    meta_lines.append(f"END={end_ms}")
                    meta_lines.append(f"title={self._escape_ffmeta(title)}")
                    meta_lines.append("")
                meta_path = os.path.join(tmp, "meta.txt")
                with open(meta_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(meta_lines))

                # FFmpeg: WAV + chapters -> M4B (AAC)
                cover_path = metadata.get("cover_path") or ""
                has_cover = cover_path and os.path.exists(cover_path)
                args = ["-i", wav_path]
                if has_cover:
                    args += ["-i", cover_path]
                args += ["-i", meta_path, "-map_metadata", "2" if has_cover else "1", "-map", "0:a"]
                if has_cover:
                    args += ["-map", "1:v", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
                tmp_m4b = os.path.join(tmp, "book.m4b")
                args += ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", tmp_m4b]
                _run_ffmpeg(args)
                os.replace(tmp_m4b, output_path)
        except ExportBlocked as e:
            return False, str(e)
        return True, "audiobook.m4b" + self._partial_note(problems, total)

    @staticmethod
    def _escape_ffmeta(text):
        """Escape special characters for FFmpeg metadata format."""
        text = text.replace("\\", "\\\\")
        text = text.replace("=", "\\=")
        text = text.replace(";", "\\;")
        text = text.replace("#", "\\#")
        text = text.replace("\n", " ")
        return text

    @staticmethod
    def _build_m4b_chapters(timeline, per_chunk_chapters, book_title=None):
        """Build chapter list from timeline entries.

        Chapters start at heading chunks; text before the first heading is an
        "Introduction" chapter. A book without headings gets one chapter per
        scene (split at scene breaks), or one chapter if it has none.

        Returns:
            list of (title, start_ms, end_ms) tuples
        """
        if per_chunk_chapters:
            return [(f"[{chunk['speaker']}] {chunk.get('text', '')[:80]}", start_ms, end_ms)
                    for chunk, start_ms, end_ms in timeline]

        starts = [i for i, (chunk, _, _) in enumerate(timeline) if chunk.get("heading")]
        titles = {i: timeline[i][0].get("text", "").strip() for i in starts}
        if starts and starts[0] > 0:
            starts.insert(0, 0)
            titles[0] = "Introduction"
        if not starts:
            starts = [0] + [i + 1 for i, (chunk, _, _) in enumerate(timeline[:-1])
                            if chunk.get("scene_break_after")]
            if len(starts) == 1:
                titles = {0: book_title or "Audiobook"}
            else:
                titles = {i: f"{n}. {timeline[i][0].get('text', '').strip()[:60]}"
                          for n, i in enumerate(starts, 1)}

        chapters = []
        for n, first in enumerate(starts):
            last = (starts[n + 1] if n + 1 < len(starts) else len(timeline)) - 1
            title = titles[first]
            if len(title) > 120:
                title = title[:117] + "..."
            chapters.append((title, timeline[first][1], timeline[last][2]))
        return chapters

    # --- Rendering many chunks ---------------------------------------------

    def generate_chunks_parallel(self, indices, max_workers=2, progress_callback=None,
                                  cancel_check=None):
        """Generate multiple chunks in parallel using ThreadPoolExecutor.

        Uses individual TTS API calls with per-speaker voice settings.

        Args:
            indices: List of chunk indices to generate
            max_workers: Number of concurrent TTS workers
            progress_callback: Optional callback(completed, failed, total) for progress updates
            cancel_check: Optional callable returning True when cancellation is requested

        Returns:
            dict with 'completed', 'failed', and 'cancelled' keys
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results = {"completed": [], "failed": [], "cancelled": 0, "audio_seconds": 0.0, "wall_seconds": 0.0}
        t_start = time.time()

        # Filter out empty-text chunks
        chunks = self.load_chunks()
        if chunks:
            indices = [i for i in indices if 0 <= i < len(chunks) and chunks[i].get("text", "").strip()]
        uid_by_index = {i: chunks[i]["uid"] for i in indices}

        total = len(indices)

        if total == 0:
            return results

        print(f"Starting parallel generation of {total} chunks with {max_workers} workers...")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.generate_chunk_audio, idx): idx
                for idx in indices
            }

            cancelled = False
            for future in as_completed(futures):
                if cancel_check and cancel_check():
                    cancelled = True
                    print("[CANCEL] Cancellation requested — stopping parallel generation")
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

                idx = futures[future]
                try:
                    success, msg = future.result()
                    if success:
                        results["completed"].append(idx)
                        results["audio_seconds"] += self._clip_seconds(msg)
                        print(f"Chunk {idx} completed: {msg}")
                    else:
                        results["failed"].append((idx, msg))
                        print(f"Chunk {idx} failed: {msg}")
                except Exception as e:
                    results["failed"].append((idx, str(e)))
                    print(f"Chunk {idx} error: {e}")

                if progress_callback:
                    progress_callback(len(results["completed"]), len(results["failed"]), total)

            # Reset remaining "generating" chunks to "pending"
            if cancelled:
                done_indices = set(results["completed"]) | {idx for idx, _ in results["failed"]}
                pending = {uid_by_index[idx] for idx in indices if idx not in done_indices}
                for chunk in self.load_chunks():
                    if chunk["uid"] in pending and chunk.get("status") == "generating":
                        results["cancelled"] += 1
                self._update_chunks_by_uid({uid: {"status": "pending"} for uid in pending})

        results["wall_seconds"] = time.time() - t_start
        print(f"Parallel generation complete: {len(results['completed'])} succeeded, "
              f"{len(results['failed'])} failed, {results['cancelled']} cancelled; {throughput_text(results)}")
        return results

    def _clip_seconds(self, audio_path):
        try:
            return sf.info(os.path.join(self.root_dir, audio_path)).duration
        except Exception:
            return 0.0

    def _group_indices_by_voice_type(self, indices, chunks, voice_config):
        """Reorder indices so chunks with the same voice type are contiguous.

        Grouping key matches how tts.py routes batches:
        - "custom" for custom voices (all batched together)
        - "clone:{speaker}" for clone voices (batched per speaker)
        - "lora:{adapter}" for LoRA voices (batched per adapter)
        - "design" for voice design (always sequential)

        Within each group, original order is preserved.
        """
        from collections import OrderedDict
        groups = OrderedDict()

        for idx in indices:
            if not (0 <= idx < len(chunks)):
                groups.setdefault("custom", []).append(idx)
                continue
            speaker = chunks[idx].get("speaker", "")
            # Resolve alias before grouping so alias groups collate with their canonical speaker
            canonical = self._resolve_alias(speaker, voice_config)
            voice_data = voice_config.get(canonical, {})
            voice_type = voice_data.get("type", "custom")

            if voice_type == "clone":
                key = f"clone:{canonical}"
            elif voice_type in ("lora", "builtin_lora"):
                adapter_id = voice_data.get("adapter_id", "")
                key = f"lora:{adapter_id}"
            elif voice_type == "design":
                key = "design"
            else:
                key = "custom"

            groups.setdefault(key, []).append(idx)

        reordered = []
        for key, group_indices in groups.items():
            print(f"  Voice group '{key}': {len(group_indices)} chunks")
            reordered.extend(group_indices)

        return reordered

    def generate_chunks_batch(self, indices, batch_seed=-1, batch_size=4, progress_callback=None,
                               batch_group_by_type=True, cancel_check=None, split_halves=False):
        """Generate multiple chunks using batch TTS API with a single seed.

        Args:
            indices: List of chunk indices to generate
            batch_seed: Single seed for all generations (-1 for random)
            batch_size: Number of chunks per batch request
            progress_callback: Optional callback(completed, failed, total) for progress updates
            batch_group_by_type: Group indices by voice type before batching for
                GPU efficiency. When False, indices are batched in sequential order.
            cancel_check: Optional callable returning True when cancellation is requested
            split_halves: Render each line as two halves (split_in_two) joined into one clip

        Returns:
            dict with 'completed', 'failed', and 'cancelled' keys. A chunk is
            'cancelled' only when cancellation stopped it before its batch ran.
        """
        results = {"completed": [], "failed": [], "cancelled": 0, "audio_seconds": 0.0, "wall_seconds": 0.0}
        t_start = time.time()

        # Load chunks and voice config
        chunks = self.load_chunks()

        # Filter out empty-text chunks
        if chunks:
            indices = [i for i in indices if 0 <= i < len(chunks) and chunks[i].get("text", "").strip()]

        total = len(indices)

        if total == 0:
            return results

        print(f"Starting batch generation of {total} chunks (batch_size={batch_size}, seed={batch_seed}, "
              f"group_by_type={batch_group_by_type})...")
        voice_config = self._load_voice_config()
        tts_cfg = self._load_tts_config()

        # Get TTS engine
        engine = self.get_engine()
        if not engine:
            for idx in indices:
                results["failed"].append((idx, "TTS engine not initialized"))
            return results

        # Chunks are identified by uid from here on: rows inserted or deleted
        # during the render must not receive another row's result.
        uid_by_index = {idx: chunks[idx]["uid"] for idx in indices}
        chunk_by_index = {idx: chunks[idx] for idx in indices}
        self._update_chunks_by_uid({uid: {"status": "generating"} for uid in uid_by_index.values()})

        # Optionally reorder indices so same voice-type chunks are contiguous.
        # This produces larger homogeneous batches (e.g. all custom voices
        # together) instead of fragmenting each batch across voice types.
        if batch_group_by_type:
            indices = self._group_indices_by_voice_type(indices, chunks, voice_config)

        # Split indices into batches
        batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
        print(f"Processing {len(batches)} batches...")

        attempted = set()
        for batch_num, batch_indices in enumerate(batches):
            if cancel_check and cancel_check():
                print(f"[CANCEL] Cancellation requested before batch {batch_num + 1}")
                break

            print(f"Batch {batch_num + 1}/{len(batches)}: {len(batch_indices)} chunks")

            # Build batch request data
            batch_chunks = []
            render_sigs = {}
            halves = {}  # idx -> the request keys of its two halves
            for idx in batch_indices:
                chunk = chunk_by_index[idx]
                # Resolve aliases so batch uses canonical speaker config
                canonical = self._resolve_alias(chunk.get("speaker", ""), voice_config)
                render_sigs[idx] = self.render_signature(chunk, voice_config, tts_cfg)
                pieces = split_in_two(chunk.get("text", "")) if split_halves else [chunk.get("text", "")]
                keys = [idx] if len(pieces) == 1 else [f"{idx}_{n + 1}" for n in range(len(pieces))]
                if len(keys) > 1:
                    halves[idx] = keys
                for key, piece in zip(keys, pieces):
                    batch_chunks.append({
                        "index": key,
                        "text": piece,
                        "instruct": chunk.get("instruct", ""),
                        "speaker": canonical
                    })
            attempted.update(batch_indices)

            def store(idx):
                """Move a rendered line's clip into voicelines/; (its chunk fields, its check job or None)."""
                uid = uid_by_index[idx]
                temp_path = os.path.join(self.root_dir, f"temp_batch_{idx}.wav")
                if not os.path.exists(temp_path):
                    raise FileNotFoundError("Temp audio file not found")
                if sf.info(temp_path).frames == 0:
                    os.remove(temp_path)
                    raise ValueError("Audio has 0 duration")
                speaker = self._resolve_alias(chunk_by_index[idx].get("speaker", ""), voice_config)
                audio_path = self._store_clip(temp_path, uid, speaker)
                text = chunk_by_index[idx].get("text", "")
                fields, check = self._clip_fields(text, audio_path, render_sigs[idx])
                return fields, ((uid, audio_path, render_sigs[idx], text, fields["clip_version"]) if check else None)

            # CLAUDE CODE: Engines that render a batch line by line (Drama 3) report each
            # line when it is done: its clip is stored and its check starts at once, while
            # the batch renders on. Its fields wait in _unsaved_clips (where a check result
            # that comes first is applied) and are written to chunks.json with the batch.
            early = {}  # idx -> its error, or None once its clip was stored

            def on_item(idx):
                if idx not in uid_by_index or idx not in batch_indices or idx in halves or idx in early:
                    return
                try:
                    fields, job = store(idx)
                except Exception as e:
                    early[idx] = str(e)
                    return
                with self._chunks_lock:
                    self._unsaved_clips[uid_by_index[idx]] = fields
                early[idx] = None
                if job:
                    self._submit_checks([job])

            try:
                batch_results = engine.generate_batch(batch_chunks, voice_config, self.root_dir, batch_seed,
                                                      on_item=on_item)
            except BaseException:
                self._update_chunks_by_uid({}, unsaved=[uid_by_index[i] for i, e in early.items() if e is None])
                raise
            if halves:
                batch_results = self._join_halves(batch_results, halves)

            updates = {}
            check_jobs = []
            for idx in batch_results["completed"]:
                uid = uid_by_index.get(idx)
                if uid is None:
                    results["failed"].append((idx, "Temp audio file not found"))
                    continue
                try:
                    if idx in early:
                        if early[idx] is not None:
                            raise RuntimeError(early[idx])
                        with self._chunks_lock:
                            audio_path = self._unsaved_clips[uid]["audio_path"]
                    else:
                        updates[uid], job = store(idx)
                        audio_path = updates[uid]["audio_path"]
                        if job:
                            check_jobs.append(job)
                    results["completed"].append(idx)
                    results["audio_seconds"] += self._clip_seconds(audio_path)
                    print(f"Chunk {idx} completed: {audio_path}")
                except Exception as e:
                    print(f"Error processing chunk {idx}: {e}")
                    results["failed"].append((idx, str(e)))
                    updates[uid] = {"status": "error"}

            for idx, error in batch_results["failed"]:
                results["failed"].append((idx, error))
                if idx in uid_by_index:
                    updates[uid_by_index[idx]] = {"status": "error"}

            # CLAUDE CODE: The engine must report every requested chunk; one it
            # did not report was still not rendered, which is a failure.
            reported = set(batch_results["completed"]) | {idx for idx, _ in batch_results["failed"]}
            for idx in batch_indices:
                if idx not in reported:
                    results["failed"].append((idx, "TTS engine returned no result for this chunk"))
                    updates[uid_by_index[idx]] = {"status": "error"}

            deleted = self._update_chunks_by_uid(
                updates, unsaved=[uid_by_index[i] for i, e in early.items() if e is None])
            for uid in deleted:
                print(f"Chunk {uid} was deleted while it was rendered; its result was dropped")
            self._submit_checks([job for job in check_jobs if job[0] not in deleted])

            if progress_callback:
                progress_callback(len(results["completed"]), len(results["failed"]), total)

        # Chunks whose batch never ran (cancelled) go back to pending.
        not_run = [uid_by_index[idx] for idx in indices if idx not in attempted]
        results["cancelled"] = len(not_run)
        if not_run:
            self._update_chunks_by_uid({uid: {"status": "pending"} for uid in not_run})

        results["wall_seconds"] = time.time() - t_start
        print(f"Batch generation complete: {len(results['completed'])} succeeded, "
              f"{len(results['failed'])} failed, {results['cancelled']} cancelled; {throughput_text(results)}")
        return results

    def _join_halves(self, batch_results, halves):
        """Batch results with each line's two rendered halves joined into its
        temp_batch_{idx}.wav (HALF_JOIN_PAUSE_MS apart); a line fails when a half failed."""
        half_keys = {key for keys in halves.values() for key in keys}
        completed = set(batch_results["completed"])
        errors = dict(batch_results["failed"])
        joined = {"completed": [i for i in batch_results["completed"] if i not in half_keys],
                  "failed": [(i, e) for i, e in batch_results["failed"] if i not in half_keys]}
        for idx, keys in halves.items():
            paths = [os.path.join(self.root_dir, f"temp_batch_{key}.wav") for key in keys]
            try:
                missing = [key for key in keys if key not in completed]
                if missing:
                    joined["failed"].append((idx, "; ".join(errors.get(k, "no audio for a half") for k in missing)))
                    continue
                parts = [sf.read(p, dtype="float32") for p in paths]
                sr = parts[0][1]
                if any(rate != sr for _, rate in parts):
                    raise ValueError("halves have different sample rates")
                gap = np.zeros(sr * HALF_JOIN_PAUSE_MS // 1000, dtype=np.float32)
                audio = np.concatenate([parts[0][0], gap] + [a for a, _ in parts[1:]])
                sf.write(os.path.join(self.root_dir, f"temp_batch_{idx}.wav"), audio, sr)
                joined["completed"].append(idx)
            except Exception as e:
                joined["failed"].append((idx, f"Joining the halves failed: {e}"))
            finally:
                for p in paths:
                    if os.path.exists(p):
                        os.remove(p)
        return joined

    def render_with_checks(self, indices, first_pass, batch_size, progress_callback=None,
                           cancel_check=None, log=print):
        """Render lines with first_pass(indices), then re-render the lines whose
        clip check failed, after every other line, up to tts.check_retry_passes
        times (default 3). Each retry uses a new random seed; the last one renders
        each line as two halves joined into one clip.

        Returns first_pass's results plus "check_failed": row ids of lines that
        still fail after the last retry.
        """
        # CLAUDE CODE: Taken before the first pass: rows inserted or deleted in the
        # Editor during the render shift row positions, not uids.
        chunks = self.load_chunks()
        uids = {chunks[i]["uid"] for i in indices if 0 <= i < len(chunks)}
        results = first_pass(indices)
        results["check_failed"] = []
        if not self._checks_enabled():
            return results
        passes = max(0, int(self._load_tts_config().get("check_retry_passes", 3)))
        # CLAUDE CODE: {uid: words heard} of each failed line's last take, and the lines no
        # longer rendered: a take that fails with the same transcript as the one before
        # fails that way with any seed (often Whisper mishearing a name), so the user decides.
        last_heard, stopped = {}, set()
        for n in range(1, passes + 2):
            log("Waiting for clip checks...")
            if not self._wait_for_checks(cancel_check):
                log("[CANCEL] Clip checks stopped; unchecked lines stay done")
                break
            failed_chunks = [c for c in self.load_chunks() if c["uid"] in uids and check_failed(c)]
            results["check_failed"] = [c["id"] for c in failed_chunks]
            if not failed_chunks or n > passes or (cancel_check and cancel_check()):
                break
            repeated = []
            for c in failed_chunks:
                heard = clip_check.heard_words((c.get("check") or {}).get("heard", ""))
                if c["uid"] not in stopped and last_heard.get(c["uid"]) == heard:
                    stopped.add(c["uid"])
                    repeated.append(c["id"])
                last_heard[c["uid"]] = heard
            if repeated:
                log(f"Clip check: {len(repeated)} line(s) failed twice with the same transcript and are not "
                    f"rendered again (review them in the Editor): rows {', '.join(map(str, repeated))}")
            failed = [c["id"] for c in failed_chunks if c["uid"] not in stopped]
            if not failed:
                break
            halves = n == passes
            log(f"Clip check retry {n}/{passes}: {len(failed)} line(s) fail the clip check"
                + (", rendering each as two halves" if halves else ""))
            self.generate_chunks_batch(failed, random.randrange(1, 2 ** 31), batch_size, progress_callback,
                                       cancel_check=cancel_check, split_halves=halves)
        return results


def throughput_text(results):
    """Measured render speed of a generate_chunks_* result, for the task log."""
    audio, wall = results.get("audio_seconds", 0.0), results.get("wall_seconds", 0.0)
    rate = audio / wall if wall > 0 else 0.0
    return f"{audio / 60:.1f} min of audio in {wall / 60:.1f} min ({rate:.2f}x real-time)"


def _write_silence(soundfile, frames, block=48000):
    """Write `frames` zero samples to an open mono int16 SoundFile, in blocks."""
    zeros = np.zeros(block, dtype=np.int16)
    while frames > 0:
        n = min(frames, block)
        soundfile.write(zeros[:n])
        frames -= n


def _run_ffmpeg(args):
    """Run ffmpeg with `args` (overwriting outputs); raises ExportBlocked on failure."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error"] + args
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    except FileNotFoundError:
        raise ExportBlocked("ffmpeg was not found on PATH")
    if result.returncode != 0:
        print(f"FFmpeg stderr: {result.stderr[-500:]}")
        raise ExportBlocked(f"FFmpeg failed (exit {result.returncode})")
