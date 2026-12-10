"""Client for Qwen3-TTS VoiceDesign served by the audio.cpp server (persona reference clips,
Designer previews, Voice Design voices).

The server owns the model and its precision settings (the notebook writes its config);
this client sends the description, the text, the language and the seed.
"""

import threading
import urllib.error
import urllib.request

import audiocpp_http

DEFAULT_URL = "http://127.0.0.1:8036"
DEFAULT_MODEL = "qwen3-tts-voicedesign"
REQUEST_TIMEOUT_SECONDS = 1800

# CLAUDE CODE: The server runs one request per model at a time and answers a
# waiting request with HTTP 503 after its busy timeout, so requests from this
# process (Designer previews, dataset samples) queue here instead.
_REQUEST_LOCK = threading.Lock()


class DesignError(RuntimeError):
    pass


class DesignClient:
    def __init__(self, url=DEFAULT_URL, model=DEFAULT_MODEL, timeout=REQUEST_TIMEOUT_SECONDS):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def check(self):
        """Raise DesignError unless the server answers /health."""
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=10) as response:
                if response.status == 200:
                    return
        except urllib.error.HTTPError as e:
            raise DesignError(f"Voice design server at {self.url} is not ready (HTTP {e.code})") from e
        except OSError as e:
            raise DesignError(
                f"Voice design server is not reachable at {self.url}: start it (notebook Step 8)") from e
        raise DesignError(f"Voice design server at {self.url} is not ready")

    def design(self, description, text, language, seed, output_path):
        """Speak text in a voice designed from description and write the WAV to output_path.
        A negative seed lets the server pick a random one."""
        body = {"model": self.model, "input": text,
                "options": {"instruct": description, "language": language}}
        if seed is not None and seed >= 0:
            body["seed"] = seed
        audiocpp_http.post_speech(self.url, body, self.timeout, _REQUEST_LOCK, DesignError,
                                  "Voice design", "Step 8", output_path)
