"""Client for Fish Audio Drama 3 served by the audio.cpp server (Alexandria clone voices).

The server owns sampling, text chunking and context settings (the notebook writes
its config); this client only sends the line, the reference clip and the seed.
"""

import json
import random
import re
import threading
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8035"
DEFAULT_MODEL = "drama-3"
# CLAUDE CODE: Fish Audio recommends 10-30 s of reference audio.
MAX_REF_SECONDS = 30.0
REQUEST_TIMEOUT_SECONDS = 1800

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
        body = json.dumps({"model": self.model, "input": tts_input, "voice_ref": ref_audio_path,
                           "reference_text": ref_text, "seed": seed}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(f"{self.url}/v1/audio/speech", data=body, method="POST",
                                         headers={"Content-Type": "application/json; charset=utf-8"})
        with _REQUEST_LOCK:
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    audio = response.read()
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")
                raise Drama3Error(f"Drama 3 server returned HTTP {e.code}: {detail[:300]}") from e
            except (urllib.error.URLError, ConnectionRefusedError) as e:
                raise Drama3Error(
                    f"Drama 3 server is not reachable at {self.url}: start it (notebook Step 11)") from e
            except TimeoutError as e:
                raise Drama3Error(f"Drama 3 server did not answer within {self.timeout} s ({self.url})") from e
            except OSError as e:
                raise Drama3Error(f"Drama 3 request to {self.url} failed: {e}") from e
        if not audio.startswith(b"RIFF"):
            raise Drama3Error(f"Drama 3 server did not return WAV audio: {audio[:200]!r}")
        with open(output_path, "wb") as f:
            f.write(audio)
