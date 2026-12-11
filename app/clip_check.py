"""CLAUDE CODE: Check that a rendered clip speaks its line, to the end.

A TTS model can end a clip before the end of its line (sampling can emit the
end-of-speech token early, more often on long lines). Whisper transcribes the
last seconds of each clip on the CPU while the GPU keeps rendering; a line
whose last words are not heard is marked "error", so the render retries it and
exports refuse it until it passes or is accepted in the Editor.

Drama 3 clips get the whole-line check instead (whole=True): Whisper hears the
whole clip, which also catches skipped words, repeated phrases and drawn-out
sounds or silences that keep the line's ending (whole_line_problem).
"""
import difflib
import queue
import re
import threading

import ref_check

# Lines with fewer words are not checked: they practically never end early, and
# Whisper is unreliable on sub-second clips.
MIN_WORDS = 3
# The line's ending is its last TAIL_WORDS words. Whisper writes numbers as
# digits and mishears invented names, so words are compared fuzzily.
TAIL_WORDS = 4
TAIL_MATCH = 0.7
LAST_WORD_MATCH = 0.6
# Whisper sometimes returns only the last phrase of a window, so a clip that
# fails in the first window is heard again in the second before it fails.
TAIL_WINDOWS_SECONDS = (20, 12)
# Whole-line check: share of the line's words that must be heard; most words
# heard (times the line's words, plus a few Whisper may add); and the slowest
# speech that is not drawn out (characters per second, plus slack for pauses).
WHOLE_MIN_COVERAGE = 0.85
MAX_EXTRA_WORDS = (1.25, 2)
MIN_CHARS_PER_SECOND = 5.0
SLACK_SECONDS = 3.0
# Words heard in one place that are not in the line: Drama 3 loops back to an
# earlier phrase or speaks a junk word (e.g. before an invented name). A run of
# REPEAT_RUN_WORDS such words fails the clip; inside the line, so does a single
# one of at least JUNK_WORD_LETTERS letters (Whisper's own slips are short
# function words, or a sign-off after the end of the clip).
REPEAT_RUN_WORDS = 3
JUNK_WORD_LETTERS = 3
# Line words not heard in one place inside the line: a dropped phrase fails the
# clip even when coverage stays above WHOLE_MIN_COVERAGE (e.g. Drama 3 re-reads
# the text before a mid-sentence cut instead of the words after it, and Whisper
# writes the repeat once). Laughter ("ха-ха") that Whisper does not write and a
# hyphenated name heard as one word stay below DROPPED_RUN_LETTERS or match.
DROPPED_RUN_WORDS = 2
DROPPED_RUN_LETTERS = 8
# Heard words that say the letters of a stretch of the line with other word
# boundaries count as the line's words: a word glued in the book ("всякойпоследовательности"),
# "не правда" heard as "неправда", an invented name heard as several words. At most
# RESPLIT_LETTERS letters on either side may differ, fewer than a junk word
# (JUNK_WORD_LETTERS) or a dropped phrase (DROPPED_RUN_LETTERS) has.
RESPLIT_LETTERS = 2
# A code that joins letters and digits ("KRRJ-1211", "Альфа-Ро-25") or digit groups
# ("HG-245-12-12"). Lines with one are heard with digits allowed (ref_check.transcribe),
# and their digits are left out of the comparison on both sides: Whisper groups a code's
# digits its own way ("AL-141-0-CVI-55-(0023)" -> "АЛ-10410CVI-550023", "Эхо-эхо 71").
_CODE = re.compile(r"[^\W\d_]-?\d|\d-\d")


def _words(text, language=None, codes=False):
    """Normalized words of `text`; codes=True (a line with a code, see has_code) leaves digits out."""
    text = re.sub(r"\d+", " ", str(text or "")) if codes else text
    return ref_check._normalize(text, language).split()


def _ratio(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def heard_words(heard):
    """A transcript as normalized words, for comparing two takes of a line."""
    return _words(heard or "")


def needs_check(text):
    return len(_words(text)) >= MIN_WORDS


def has_code(text):
    return bool(_CODE.search(str(text or "")))


def ending_heard(expected, heard, language=None):
    """True when the transcript `heard` ends with the last words of `expected`.

    The line's last word must be among the last three heard words (Whisper may
    add a word or two at the end), and its last TAIL_WORDS words must match a
    run of the last heard words. `language` (a Whisper language name) spells out
    the line's numbers the way Whisper writes them.
    """
    codes = has_code(expected)
    return _ending_heard(_words(expected, language, codes), _words(heard, language, codes))


def _ending_heard(exp, got):
    """ending_heard for normalized word lists."""
    if not exp:
        return True
    if not got:
        return False
    tail = exp[-TAIL_WORDS:]
    recent = got[-(len(tail) + 2):]
    if max(_ratio(tail[-1], w) for w in recent[-3:]) < LAST_WORD_MATCH:
        return False
    target = " ".join(tail)
    best = 0.0
    for size in range(max(1, len(tail) - 1), len(tail) + 2):
        for start in range(max(1, len(recent) - size + 1)):
            best = max(best, _ratio(target, " ".join(recent[start:start + size])))
    return best >= TAIL_MATCH


def _resplit(exp, got):
    """`got` with every stretch that differs from its stretch of `exp` only in word
    boundaries (RESPLIT_LETTERS) replaced by the line's words."""
    out = []
    for op, i1, i2, j1, j2 in _alignment(exp, got):
        if op == "replace":
            line, heard = "".join(exp[i1:i2]), "".join(got[j1:j2])
            same = sum(block.size for block in
                       difflib.SequenceMatcher(None, line, heard, autojunk=False).get_matching_blocks())
            if len(line) - same <= RESPLIT_LETTERS and len(heard) - same <= RESPLIT_LETTERS:
                out += exp[i1:i2]
                continue
        out += got[j1:j2]
    return out


def _alignment(exp, got):
    """Word alignment of the line `exp` and the transcript `got` (difflib opcodes)."""
    return difflib.SequenceMatcher(None, exp, got, autojunk=False).get_opcodes()


def _coverage(exp, got, ops):
    """Share of the words `exp` that are heard in `got` (fuzzy per word, in order); ops = _alignment."""
    matched = 0
    for op, i1, i2, j1, j2 in ops:
        if op == "equal":
            matched += i2 - i1
        elif op == "replace":
            matched += sum(_ratio(exp[i1 + k], got[j1 + k]) >= LAST_WORD_MATCH
                           for k in range(min(i2 - i1, j2 - j1)))
    return matched / len(exp)


def _inserted_runs(exp, got, ops):
    """Stretches of heard words that stand for no word of the line:
    [(unmatched heard words, how many of them are insertions, inside the line)].

    A heard word that fuzzily matches a line word of the same differing stretch
    is a mishearing; in a stretch where line words are missing too, as many
    unmatched heard words count as substitutes for them, not as insertions.
    """
    runs = []
    for op, i1, i2, j1, j2 in ops:
        if op not in ("insert", "replace"):
            continue
        unmatched = [w for w in got[j1:j2] if not any(_ratio(w, e) >= LAST_WORD_MATCH for e in exp[i1:i2])]
        missing = sum(not any(_ratio(e, w) >= LAST_WORD_MATCH for w in got[j1:j2]) for e in exp[i1:i2])
        if len(unmatched) > missing:
            runs.append((unmatched, len(unmatched) - missing, i1 < len(exp)))
    return runs


def _dropped_runs(exp, got, ops):
    """Runs of consecutive line words, before the line's end, that are not heard
    (no fuzzy match among the heard words of the same differing stretch, not even
    as one joined word) and are long enough to be a dropped phrase."""
    runs = []
    for op, i1, i2, j1, j2 in ops:
        if op not in ("delete", "replace") or i2 >= len(exp):
            continue
        heard = got[j1:j2]
        run = []
        for word in exp[i1:i2] + [None]:
            if word is not None and not any(_ratio(word, w) >= LAST_WORD_MATCH for w in heard):
                run.append(word)
                continue
            joined = "".join(run)
            if (len(run) >= DROPPED_RUN_WORDS and len(joined) >= DROPPED_RUN_LETTERS
                    and not any(_ratio(joined, w) >= LAST_WORD_MATCH for w in heard)):
                runs.append(run)
            run = []
    return runs


def whole_line_problem(expected, heard, seconds, language=None):
    """Why a clip of `seconds` whose whole transcript is `heard` does not speak
    `expected`: "ends early", "misses words", "repeats words", "extra words", "too long", or ""."""
    codes = has_code(expected)
    exp, got = _words(expected, language, codes), _words(heard, language, codes)
    if not exp:
        return ""
    if not _ending_heard(exp, got):
        return "ends early"
    got = _resplit(exp, got)
    ops = _alignment(exp, got)
    if _coverage(exp, got, ops) < WHOLE_MIN_COVERAGE or _dropped_runs(exp, got, ops):
        return "misses words"
    factor, extra = MAX_EXTRA_WORDS
    if len(got) > factor * len(exp) + extra:
        return "repeats words"
    runs = _inserted_runs(exp, got, ops)
    line_words = set(exp)
    if any(count >= REPEAT_RUN_WORDS and sum(w in line_words for w in words) * 2 >= len(words)
           for words, count, _ in runs):
        return "repeats words"
    if any(inside and (count >= REPEAT_RUN_WORDS or max(map(len, words)) >= JUNK_WORD_LETTERS)
           for words, count, inside in runs):
        return "extra words"
    if seconds > len(ref_check._normalize(expected, language)) / MIN_CHARS_PER_SECOND + SLACK_SECONDS:
        return "too long"
    return ""


_STATE_ORDER = ("missing", "extra", "similar", "same", "before")


def compare_words(expected, heard, language=None):
    """Word-by-word comparison of a line with the transcript of its clip's end, for review.

    Returns (line, heard): lists of [word as written, state]. States: "same";
    "similar" (a fuzzy match, e.g. a misheard name); "missing" (a line word not
    heard); "extra" (heard, not in the line); "before" (words before the first
    match: the transcript covers only the clip's last seconds); "" for a token
    with no letters or digits.
    """
    codes = has_code(expected)

    def tokens(text):
        display = str(text or "").split()
        flat, owner = [], []
        for i, word in enumerate(display):
            for w in _words(word, language, codes):
                flat.append(w)
                owner.append(i)
        return display, flat, owner

    exp_display, exp, exp_owner = tokens(expected)
    got_display, got, got_owner = tokens(heard)
    exp_state, got_state = ["missing"] * len(exp), ["extra"] * len(got)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, exp, got, autojunk=False).get_opcodes():
        if op == "equal":
            exp_state[i1:i2] = ["same"] * (i2 - i1)
            got_state[j1:j2] = ["same"] * (j2 - j1)
        elif op == "replace":
            for k in range(min(i2 - i1, j2 - j1)):
                if _ratio(exp[i1 + k], got[j1 + k]) >= LAST_WORD_MATCH:
                    exp_state[i1 + k] = got_state[j1 + k] = "similar"
    for states in (exp_state, got_state):
        first = next((n for n, s in enumerate(states) if s in ("same", "similar")), 0)
        states[:first] = ["before"] * first

    def per_token(display, owner, states):
        merged = [set() for _ in display]
        for n, state in enumerate(states):
            merged[owner[n]].add(state)
        return [[word, next((s for s in _STATE_ORDER if s in found), "")]
                for word, found in zip(display, merged)]

    return per_token(exp_display, exp_owner, exp_state), per_token(got_display, got_owner, got_state)


def check_clip(path, text, language, whole=False):
    """(ok, transcript heard, reason it failed or "") for a clip of `text`.

    whole=False hears the clip's last seconds and checks only its ending;
    whole=True hears the whole clip (whole_line_problem)."""
    import soundfile as sf

    seconds = sf.info(path).duration
    digits = has_code(text)
    if whole:
        heard = ref_check.transcribe(path, language=language, last_seconds=None, digits=digits)
        reason = whole_line_problem(text, heard, seconds, language)
        return not reason, heard, reason
    heard = ""
    for n, window in enumerate(TAIL_WINDOWS_SECONDS):
        if n and seconds <= window:
            break  # this window would hear the same audio again
        heard = ref_check.transcribe(path, language=language, last_seconds=window, digits=digits)
        if ending_heard(text, heard, language):
            return True, heard, ""
    return False, heard, "ends early"


class ClipChecker:
    """Checks submitted clips one at a time on a background thread.

    A job is a dict with "path", "text", "language" and "whole" (see check_clip),
    optionally "threads" (ref_check.set_cpu_threads; 0 or missing leaves PyTorch's setting),
    plus any keys the caller needs back; on_result(job, ok, heard, error, reason)
    receives each result, with error set (and ok None) when the check itself
    could not run.
    """

    def __init__(self, on_result, check_fn=check_clip):
        self._on_result = on_result
        self._check_fn = check_fn
        self._queue = queue.Queue()
        self._cond = threading.Condition()
        self._pending = 0
        self._thread = None

    def submit(self, job):
        with self._cond:
            self._pending += 1
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="clip-check", daemon=True)
                self._thread.start()
        self._queue.put(job)

    def _run(self):
        while True:
            job = self._queue.get()
            try:
                try:
                    if job.get("threads"):
                        ref_check.set_cpu_threads(job["threads"])
                    ok, heard, reason = self._check_fn(job["path"], job["text"], job["language"],
                                                       job.get("whole", False))
                    error = None
                except Exception as e:
                    ok, heard, reason, error = None, "", "", str(e)
                self._on_result(job, ok, heard, error, reason)
            except Exception as e:
                print(f"Clip check result could not be saved: {e}")
            finally:
                with self._cond:
                    self._pending -= 1
                    self._cond.notify_all()

    def wait(self, cancel_check=None):
        """Wait until every submitted clip is checked; False when cancel_check() fires first."""
        with self._cond:
            while self._pending:
                if cancel_check and cancel_check():
                    return False
                self._cond.wait(0.5)
        return True

    def drop_pending(self):
        """Take the clips not checked yet off the queue; returns their jobs."""
        dropped = []
        while True:
            try:
                dropped.append(self._queue.get_nowait())
            except queue.Empty:
                break
        with self._cond:
            self._pending -= len(dropped)
            self._cond.notify_all()
        return dropped
