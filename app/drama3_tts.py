"""Client for Fish Audio Drama 3 served by the audio.cpp server (Alexandria clone voices).

The server owns sampling, text chunking and context settings (the notebook writes
its config); this client only sends the line, the reference clip and the seed.
"""

import random
import re
import threading

import audiocpp_http

DEFAULT_URL = "http://127.0.0.1:8035"
DEFAULT_MODEL = "drama-3"
# CLAUDE CODE: Fish Audio recommends 10-30 s of reference audio.
MAX_REF_SECONDS = 30.0
REQUEST_TIMEOUT_SECONDS = 1800
# CLAUDE CODE: Characters of input the server renders in one generation pass (its
# text_chunk_size request option; the notebook's start_tts() sets 300). Longer input is
# rendered in several passes: in example1.txt, lines over 350 characters failed their
# clip check 8-11% of the time, against about 2% up to 300.
DEFAULT_MAX_INPUT_CHARS = 300

# CLAUDE CODE: The server runs one request per model at a time and answers a
# waiting request with HTTP 503 after its busy timeout, so every client in the
# process (parallel render workers, Editor auditions) queues here instead.
_REQUEST_LOCK = threading.Lock()


class Drama3Error(RuntimeError):
    pass


def _direction_part(text):
    part = re.sub(r"\s+", " ", (text or "").replace("[", " ").replace("]", " ")).strip()
    part = part.rstrip(". ")
    return part[:1].lower() + part[1:]


def compose_input(text, instruct="", character_style=""):
    """Drama 3 performs a leading "[direction]" as a director's note for the line."""
    # CLAUDE CODE: Brackets in the book text (footnote marks, editorial notes) would
    # read as directions too; in parentheses Drama 3 reads them as text.
    text = (text or "").replace("[", "(").replace("]", ")")
    parts = [p for p in (_direction_part(instruct), _direction_part(character_style)) if p]
    if not parts:
        return text
    return f"[{'; '.join(parts)}] {text}"


def resolve_seed(seed):
    return seed if seed >= 0 else random.randrange(2 ** 31)


class Drama3Client:
    def __init__(self, url=DEFAULT_URL, model=DEFAULT_MODEL, timeout=REQUEST_TIMEOUT_SECONDS):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def synthesize(self, tts_input, ref_audio_path, ref_text, seed, output_path):
        """Render tts_input in the voice of ref_audio_path and write the WAV to output_path."""
        body = {"model": self.model, "input": tts_input, "voice_ref": ref_audio_path,
                "reference_text": ref_text, "seed": seed}
        audiocpp_http.post_speech(self.url, body, self.timeout, _REQUEST_LOCK, Drama3Error,
                                  "Drama 3", "Step 11", output_path)
