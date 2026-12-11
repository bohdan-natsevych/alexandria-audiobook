"""Checks for designed reference clips: trim silent edges, hear what was said.

CLAUDE CODE: A clone voice copies its reference clip and assumes the clip says
exactly ref_text. VoiceDesign sometimes drops, repeats or changes words, so
persona generation makes several takes and keeps the one whose speech
recognition transcript matches ref_text best.
"""

import difflib
import re
import threading

# The model F5-TTS itself uses to transcribe reference clips.
ASR_MODEL = "openai/whisper-large-v3-turbo"
# On CPU, because during persona generation the GPU already holds the
# VoiceDesign model and part of the LLM, and during rendering the TTS model.
ASR_DEVICE = "cpu"

_asr = None  # (processor, model, token ids suppressed by default, the same plus every digit token)
_asr_lock = threading.Lock()


def digit_token_ids(tokenizer):
    """Ids of every vocabulary token that contains a digit.

    CLAUDE CODE: Whisper writes spoken numbers as digits ("426-й"), while script
    text spells them out ("четыреста двадцать шестой"). Suppressing these tokens
    while decoding makes Whisper spell numbers out too (WhisperX's
    suppress_numerals does the same).
    """
    return sorted(i for token, i in tokenizer.get_vocab().items()
                  if any(ch.isdigit() for ch in tokenizer.convert_tokens_to_string([token])))


def _get_asr():
    # CLAUDE CODE: The model is called directly rather than through a
    # transformers pipeline, whose audio preprocessing imports torchcodec, and
    # torchcodec builds that do not match the installed torch fail to load.
    global _asr
    with _asr_lock:
        if _asr is None:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            print(f"Loading speech recognition ({ASR_MODEL}, {ASR_DEVICE}) to check clips...")
            processor = WhisperProcessor.from_pretrained(ASR_MODEL)
            model = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL, dtype=torch.float32)
            # suppress_tokens replaces the model's default list (non-speech symbols), so keep it.
            default = sorted(set(model.generation_config.suppress_tokens or []))
            no_digits = sorted(set(default) | set(digit_token_ids(processor.tokenizer)))
            _asr = (processor, model.to(ASR_DEVICE).eval(), default, no_digits)
    return _asr


def set_cpu_threads(threads):
    """Set PyTorch's CPU threads for the following transcriptions; PyTorch also applies
    it to threads started later.

    CLAUDE CODE: Measured 2026-12-10 on 40 lines with Drama 3 keeping 30 expert layers
    in RAM (6-core CPU): Whisper on PyTorch's default 6 threads slowed the render 25%;
    on 2 threads 7%, and the checks still kept up, so the lines were done 13% sooner."""
    import torch

    if threads and torch.get_num_threads() != threads:
        torch.set_num_threads(threads)


def whisper_language(tts_language):
    """Whisper language name for the TTS language setting, or None to auto-detect."""
    lang = str(tts_language or "").strip().lower()
    return None if lang in ("", "auto") else lang


# CLAUDE CODE: Whisper hears at most 30 s at a time, so a longer clip is heard in
# windows cut at the quietest 50 ms frame (a pause between words) of each span.
_WINDOW_FRAME_SECONDS = 0.05


def speech_windows(audio, sr, max_seconds=28.0, min_seconds=18.0):
    """Sample ranges [(start, end), ...] that cover `audio`, each at most max_seconds
    long; every cut is at the quietest frame between min_seconds and max_seconds
    after the previous cut."""
    import numpy as np

    n, start, windows = len(audio), 0, []
    frame = max(1, int(_WINDOW_FRAME_SECONDS * sr))
    while n - start > int(max_seconds * sr):
        lo, hi = start + int(min_seconds * sr), start + int(max_seconds * sr)
        frames = audio[lo:hi - (hi - lo) % frame].reshape(-1, frame)
        quietest = int(np.argmin(np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))))
        cut = lo + quietest * frame + frame // 2
        windows.append((start, cut))
        start = cut
    windows.append((start, n))
    return windows


def transcribe(wav_path, language=None, last_seconds=None, digits=False):
    """What Whisper hears in the clip: the whole clip (heard in windows, see
    speech_windows), or only its last `last_seconds`. Numbers come out spelled
    as words, unless `digits` lets Whisper write them as digits.

    CLAUDE CODE: Made to spell out a code such as "KRRJ-1211" or "AL-141-0-CVI-55",
    Whisper loops on it ("ПЯТЬ-ПЯТЬ-ПЯТЬ..."); with digits allowed it writes the code."""
    import soundfile as sf
    import torch
    import torchaudio

    processor, model, default, no_digits = _get_asr()
    suppress = default if digits else no_digits
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if last_seconds:
        audio = audio[-int(last_seconds * sr):]
    rate = processor.feature_extractor.sampling_rate
    texts = []
    for start, end in speech_windows(audio, sr):
        waveform = torch.from_numpy(audio[start:end].copy())
        if sr != rate:
            waveform = torchaudio.functional.resample(waveform, sr, rate)
        features = processor(waveform.numpy(), sampling_rate=rate, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = model.generate(features.to(ASR_DEVICE), language=language, task="transcribe",
                                 suppress_tokens=suppress)
        texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
    return " ".join(t for t in texts if t)


# CLAUDE CODE: Whisper spells numbers out (see digit_token_ids), so digits in the
# text are spelled out too before the two are compared. Keys are Whisper language
# names; num2words has no Chinese, so Chinese text (and Auto) keeps its digits.
_NUMBER_WORDS_LANG = {"russian": "ru", "english": "en", "german": "de", "french": "fr", "spanish": "es",
                      "italian": "it", "portuguese": "pt", "japanese": "ja", "korean": "ko"}
# A number with an optional written suffix: "426-\u0439", "5-\u0442\u0438", "21st", "2e", "1\u00ba".
_NUMBER = re.compile(r"(\d+)(?:-?([^\W\d_]+))?")
# A number written in groups of three digits ("40,000", "200 000"); it is read as one number.
_DIGIT_GROUPS = re.compile(r"(?<![\d,.])([1-9]\d{0,2})((?:[, \u00a0\u202f]\d{3})+)(?!\d|[,.]\d)")
# Suffixes that make the number an ordinal (Russian: every suffix except the
# cardinal case endings, as in "2-\u0445", "5-\u0442\u0438", "7-\u043c\u0438").
_ORDINAL_SUFFIXES = {"en": {"st", "nd", "rd", "th"}, "fr": {"e", "er", "re", "\u00e8re", "eme", "\u00e8me"},
                     "es": {"\u00ba", "\u00aa"}, "it": {"\u00ba", "\u00aa"}, "pt": {"\u00ba", "\u00aa"}}
_RU_CARDINAL_SUFFIXES = {"\u0445", "\u0443\u0445", "\u0435\u0445", "\u0451\u0445", "\u0442\u0438", "\u043c\u0438", "\u043c\u044f"}
# Russian number endings have at most 3 letters ("-\u043e\u0433\u043e", "-\u044b\u043c\u0438"); more letters glued to a
# number are a word of their own. Such a number is usually read as an ordinal: a
# heading that lost its line break ("\u0413\u043b\u0430\u0432\u0430 23\u0420\u0410\u0421\u0421\u0412\u0415\u0422", read "\u0434\u0432\u0430\u0434\u0446\u0430\u0442\u044c \u0442\u0440\u0435\u0442\u044c\u044f"), a year that lost its space.
_RU_MAX_SUFFIX_LETTERS = 3
_CYRILLIC = re.compile(r"[\u0400-\u04ff]")


def spell_numbers(text, language):
    """`text` with its numbers written as words in `language` (a Whisper language name).

    Words come in their base form ("426-\u0439" -> "\u0447\u0435\u0442\u044b\u0440\u0435\u0441\u0442\u0430 \u0434\u0432\u0430\u0434\u0446\u0430\u0442\u044c \u0448\u0435\u0441\u0442\u043e\u0439" even
    where the sentence needs "\u0448\u0435\u0441\u0442\u043e\u043c"); the comparisons are fuzzy enough for that.
    """
    lang = _NUMBER_WORDS_LANG.get(str(language or "").lower())
    if not lang:
        return text
    from num2words import num2words

    def spell(match):
        digits, suffix = match.group(1), (match.group(2) or "").lower()
        number = int(digits)
        if lang == "ru" and suffix and not _CYRILLIC.search(suffix):
            # A code such as "0-CVI": the letters are no Russian ending.
            return f" {spell(_NUMBER.match(digits))} {match.group(2)} "
        # Leading zeros are read one by one, as in a code: "0023" -> "zero zero twenty-three".
        rest = digits.lstrip("0") or "0"
        if len(rest) < len(digits) and not suffix:
            spoken = [num2words(0, lang=lang)] * (len(digits) - len(rest)) + [num2words(int(rest), lang=lang)]
            return " " + " ".join(spoken) + " "
        if lang == "ru" and len(suffix) > _RU_MAX_SUFFIX_LETTERS:
            return f" {num2words(number, lang=lang, to='ordinal')} {match.group(2)} "
        if lang == "ru":
            ordinal = bool(suffix) and suffix not in _RU_CARDINAL_SUFFIXES
        else:
            ordinal = suffix in _ORDINAL_SUFFIXES.get(lang, ())
        words = num2words(number, lang=lang, to="ordinal" if ordinal else "cardinal")
        keep = "" if ordinal or lang == "ru" or not suffix else " " + match.group(2)
        return f" {words}{keep} "

    text = _DIGIT_GROUPS.sub(lambda m: m.group(1) + re.sub(r"\D", "", m.group(2)), str(text or ""))
    return _NUMBER.sub(spell, text)


# CLAUDE CODE: Whisper writes the Latin words of a Russian clip in Cyrillic ("Pax Imperialis" ->
# "пакс империалис"), so Latin letters in Russian text are compared as Russian usually reads
# them. The comparisons are fuzzy, so a close reading is enough.
_LATIN_SOUNDS = {"sch": "ш", "tch": "ч", "sh": "ш", "ch": "х", "ph": "ф", "th": "т", "qu": "кв", "ck": "к",
                 "zh": "ж", "kh": "х", "ts": "ц", "ee": "и", "oo": "у", "ou": "у", "ae": "е", "oe": "е",
                 "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и",
                 "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
                 "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс", "y": "и", "z": "з"}
_LATIN_SOUND = re.compile("|".join(sorted(_LATIN_SOUNDS, key=len, reverse=True)))
# Latin and Cyrillic letters glued together ("называлосьcruciamen") are two words.
_ALPHABET_CHANGE = re.compile(r"(?<=[а-я])(?=[a-z])|(?<=[a-z])(?=[а-я])")


def latin_to_cyrillic(text):
    """Lowercase `text` with its Latin letters written in Cyrillic."""
    text = _ALPHABET_CHANGE.sub(" ", text)

    def sound(match):
        letters, after = match.group(0), text[match.end():match.end() + 1]
        if letters == "c" and after in ("e", "i", "y") and after:
            return "ц"
        if letters == "e" and (match.start() == 0 or not text[match.start() - 1].isalpha()):
            return "э"
        return _LATIN_SOUNDS[letters]

    return _LATIN_SOUND.sub(sound, text)


def _normalize(text, language=None):
    text = spell_numbers(text, language) if language else str(text or "")
    text = text.lower().replace("\u0451", "\u0435").replace("+", "").replace("\u0301", "")
    # CLAUDE CODE: An apostrophe inside a word (a stress mark in invented names,
    # "Винде'канна") joins it; Whisper writes such a word as one.
    text = re.sub(r"(?<=\w)['\u2019\u02bc](?=\w)", "", text)
    if language == "russian":
        text = latin_to_cyrillic(text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def text_match(expected, heard, language=None):
    """Similarity of two texts from 0 to 1, ignoring case, punctuation, stress marks
    and e/yo; with `language`, numbers written as digits match their spoken words."""
    # autojunk would ignore the most frequent characters of a text of 200+ characters
    # (spaces, common letters) and score small differences as large ones.
    return difflib.SequenceMatcher(None, _normalize(expected, language), _normalize(heard, language),
                                   autojunk=False).ratio()


def contains_text(haystack_lines, text):
    """True when `text` appears word for word (ignoring punctuation and case) in the lines."""
    needle = _normalize(text)
    return bool(needle) and needle in _normalize(" ".join(haystack_lines))


def trim_silent_edges(wav_path, threshold_db=-42.0, keep_seconds=0.1):
    """Cut leading and trailing silence in place, keeping keep_seconds of it on each side.

    The threshold matches F5-TTS remove_silence_edges, so the stored clip is
    about as long as the part F5-TTS actually uses.
    """
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(wav_path, dtype="float32")
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    frame = max(1, int(sr * 0.01))
    frames = len(mono) // frame
    if frames == 0:
        return
    rms = np.sqrt(np.mean(mono[:frames * frame].reshape(frames, frame) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(20 * np.log10(rms) > threshold_db)[0]
    if len(loud) == 0:
        return
    keep = int(sr * keep_seconds)
    start = max(0, loud[0] * frame - keep)
    end = min(len(mono), (loud[-1] + 1) * frame + keep)
    if start > 0 or end < len(mono):
        sf.write(wav_path, audio[start:end], sr)
