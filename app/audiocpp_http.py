"""Speech requests to an audio.cpp server, shared by the Drama 3 and VoiceDesign clients."""

import json
import urllib.error
import urllib.request


def post_speech(url, body, timeout, lock, error_cls, server_name, start_step, output_path):
    """POST body to {url}/v1/audio/speech while holding lock and write the returned WAV
    to output_path. Every failure raises error_cls; server_name ("Drama 3") and
    start_step ("Step 11") name the server and the notebook step that starts it."""
    request = urllib.request.Request(f"{url}/v1/audio/speech", method="POST",
                                     data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                     headers={"Content-Type": "application/json; charset=utf-8"})
    with lock:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                audio = response.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise error_cls(f"{server_name} server returned HTTP {e.code}: {detail[:300]}") from e
        except (urllib.error.URLError, ConnectionRefusedError) as e:
            raise error_cls(
                f"{server_name} server is not reachable at {url}: start it (notebook {start_step})") from e
        except TimeoutError as e:
            raise error_cls(f"{server_name} server did not answer within {timeout} s ({url})") from e
        except OSError as e:
            raise error_cls(f"{server_name} request to {url} failed: {e}") from e
    if not audio.startswith(b"RIFF"):
        raise error_cls(f"{server_name} server did not return WAV audio: {audio[:200]!r}")
    with open(output_path, "wb") as f:
        f.write(audio)
