"""Checks for designed reference clips: trim silent edges, hear what was said.

CLAUDE CODE: A clone voice copies its reference clip and assumes the clip says
exactly ref_text. VoiceDesign sometimes drops, repeats or changes words, so
persona generation makes several takes and keeps the one whose speech
recognition transcript matches ref_text best.
"""

import difflib
import re

# The model F5-TTS itself uses to transcribe reference clips.
ASR_MODEL = "openai/whisper-large-v3-turbo"
# On CPU, because during persona generation the GPU already holds the
# VoiceDesign model and part of the LLM.
ASR_DEVICE = "cpu"

_asr = None  # (processor, model)


def _get_asr():
    # CLAUDE CODE: The model is called directly rather than through a
    # transformers pipeline, whose audio preprocessing imports torchcodec, and
    # torchcodec builds that do not match the installed torch fail to load.
    global _asr
    if _asr is None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        print(f"Loading speech recognition ({ASR_MODEL}, {ASR_DEVICE}) to check reference clips...")
        processor = WhisperProcessor.from_pretrained(ASR_MODEL)
        model = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL, dtype=torch.float32)
        _asr = (processor, model.to(ASR_DEVICE).eval())
    return _asr


def whisper_language(tts_language):
    """Whisper language name for the TTS language setting, or None to auto-detect."""
    lang = str(tts_language or "").strip().lower()
    return None if lang in ("", "auto") else lang


def transcribe(wav_path, language=None):
    import soundfile as sf
    import torch
    import torchaudio

    processor, model = _get_asr()
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    rate = processor.feature_extractor.sampling_rate
    waveform = torch.from_numpy(audio)
    if sr != rate:
        waveform = torchaudio.functional.resample(waveform, sr, rate)
    features = processor(waveform.numpy(), sampling_rate=rate, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = model.generate(features.to(ASR_DEVICE), language=language, task="transcribe")
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _normalize(text):
    text = str(text or "").lower().replace("\u0451", "\u0435").replace("+", "")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def text_match(expected, heard):
    """Similarity of two texts from 0 to 1, ignoring case, punctuation, stress marks and e/yo."""
    return difflib.SequenceMatcher(None, _normalize(expected), _normalize(heard)).ratio()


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
