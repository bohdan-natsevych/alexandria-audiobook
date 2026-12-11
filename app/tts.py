import os
import re
import json
import threading
import shutil
import numpy as np
import soundfile as sf

import audiocpp_design
import drama3_tts

DEFAULT_PAUSE_MS = 500  # Pause between different speakers
SAME_SPEAKER_PAUSE_MS = 250  # Shorter pause for same speaker continuing


def sanitize_filename(name):
    """Make a string safe for use in filenames"""
    name = re.sub(r'[^\w\-]', '_', name)
    return name.lower()


# CLAUDE CODE: Community fine-tune of Qwen3-TTS 1.7B Base that follows Russian
# stress marks (U+0301 after the stressed vowel); a drop-in Base replacement
# for voice cloning. Apache-2.0.
QWEN_RU_STRESS_MODEL = "siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
QWEN_BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def clone_engine_name(tts_config):
    """Engine that renders clone voices for this TTS config:
    "drama3", "espeech", "qwen_stress", "qwen" or "external".

    Russian clone voices use Fish Audio Drama 3 on the audio.cpp server (default),
    local ESpeech, the Qwen Russian Stress model with RUAccent stress marks, or
    plain Qwen Base, per tts.russian_clone_engine.
    """
    language = str(tts_config.get("language", "English") or "").strip().lower()
    choice = str(tts_config.get("russian_clone_engine", "drama3")).strip().lower()
    if language == "russian" and choice == "drama3":
        return "drama3"
    if language == "russian" and choice == "espeech":
        return "espeech"
    if tts_config.get("mode", "external") != "local":
        return "external"
    return "qwen_stress" if language == "russian" and choice == "qwen_stress" else "qwen"


CLONE_ENGINE_LABELS = {"drama3": "Drama 3", "espeech": "ESpeech", "qwen_stress": "Qwen Russian Stress",
                       "qwen": "Qwen", "external": "external server"}


# CLAUDE CODE: Qwen3-TTS 12Hz models emit about 12.5 codec tokens per second
# of audio, so a clip at least this close to max_new_tokens / 12.5 seconds
# ran into the token ceiling and is cut off.
CODEC_TOKENS_PER_SECOND = 12.5
CUT_OFF_SHARE = 0.98

# How local Qwen and Drama 3 clone voices use instructs (tts.clone_instruct_mode):
#   line_and_traits - the line's instruct plus the voice's character_style
#   line_only       - only the line's instruct
#   reference_only  - no instruct; the voice comes from the reference clip alone
CLONE_INSTRUCT_MODES = ("line_and_traits", "line_only", "reference_only")
DEFAULT_CLONE_INSTRUCT_MODE = "line_only"


# CLAUDE CODE: Where Qwen3-TTS VoiceDesign runs (tts.voice_design_engine): "audiocpp" sends
# each request to the audio.cpp server at tts.voice_design_url (audiocpp_design.py);
# "pytorch" loads the model into this process with qwen-tts.
VOICE_DESIGN_ENGINES = ("audiocpp", "pytorch")


def effective_seed(batch_seed, voice_data):
    """Seed for a batch render: batch_seed when >= 0, else the voice's own seed (-1 = random)."""
    if batch_seed is not None and int(batch_seed) >= 0:
        return int(batch_seed)
    seed = (voice_data or {}).get("seed", -1)
    return int(seed) if seed not in (None, "") else -1


class TTSEngine:
    """TTS engine supporting local (qwen-tts / ESpeech) and external (Gradio) backends.

    Mode is determined by config["tts"]["mode"]:
      - "local": Loads Qwen3TTSModel directly. No external server needed.
      - "external": Connects via Gradio client to a running TTS server.

    When language is Russian and tts.russian_clone_engine is "drama3" (the
    default), clone voices are rendered by Fish Audio Drama 3 on the audio.cpp
    server (drama3_tts.py), one request at a time, reading plain text with the
    line's instruct as a leading "[direction]". With "qwen_stress" they use the
    Qwen Russian Stress fine-tune of Base and read a copy of each line with
    RUAccent stress marks (ru_stress.py). With "espeech" they use local ESpeech,
    which ignores instruct; with "qwen" they use the Qwen Base model like other
    languages. Local Qwen clones receive each line's instruct (see
    clone_instruct_mode).

    Models and clients are lazily initialized on first use.
    """

    def __init__(self, config):
        tts_config = config.get("tts", {})
        self._mode = tts_config.get("mode", "external")
        self._url = tts_config.get("url", "http://127.0.0.1:7860")
        self._device = tts_config.get("device", "auto")
        self._compile_codec_enabled = tts_config.get("compile_codec", False)

        # Language setting (passed to Qwen3-TTS)
        self._language = tts_config.get("language", "English")
        self._russian_clone_engine = str(tts_config.get("russian_clone_engine", "drama3")).strip().lower()
        self._clone_instruct_mode = str(tts_config.get("clone_instruct_mode", DEFAULT_CLONE_INSTRUCT_MODE))
        if self._clone_instruct_mode not in CLONE_INSTRUCT_MODES:
            raise ValueError(f"tts.clone_instruct_mode must be one of {', '.join(CLONE_INSTRUCT_MODES)}")
        # Ceiling on generated codec tokens per line (local Qwen custom, clone and LoRA voices).
        self._max_new_tokens = max(256, int(tts_config.get("max_new_tokens", 2048)))

        # Sub-batching config
        self._sub_batch_enabled = tts_config.get("sub_batch_enabled", True)
        self._sub_batch_min_size = max(1, tts_config.get("sub_batch_min_size", 4))
        self._sub_batch_ratio = max(1.0, float(tts_config.get("sub_batch_ratio", 5)))
        self._sub_batch_max_items = int(tts_config.get("sub_batch_max_items", 12))  # 0 = auto; 12 fits a 12 GB GPU

        # Lazy-loaded backends (guarded by _model_lock to prevent concurrent loads)
        self._model_lock = threading.Lock()
        self._local_custom_model = None
        self._local_clone_model = None
        self._local_design_model = None
        self._local_lora_model = None
        self._warmup_needed = True  # cleared after first batch warmup
        self._lora_adapter_path = None  # track which adapter is currently loaded
        self._gradio_client = None

        # Clone prompt cache: speaker_name ->
        # (ref_audio_path, ref_text, audio_mtime_ns, audio_size, reusable prompt)
        # The transcript is part of a clone prompt. It is not merely display
        # metadata, so changing it must invalidate the prompt too.
        self._clone_prompt_cache = {}
        # LoRA clone prompt cache: adapter_path -> reusable voice_clone_prompt
        self._lora_prompt_cache = {}

        # CURSOR: ESpeech used for Russian clone voices; lazy-loaded on first use
        self._espeech_engine = None
        # CLAUDE CODE: Drama 3 server client; created on first use
        self._drama3_url = tts_config.get("drama3_url") or drama3_tts.DEFAULT_URL
        self._drama3_model = tts_config.get("drama3_model") or drama3_tts.DEFAULT_MODEL
        self._drama3 = None
        self._voice_design_engine = str(tts_config.get("voice_design_engine", "audiocpp")).strip().lower()
        if self._voice_design_engine not in VOICE_DESIGN_ENGINES:
            raise ValueError(f"tts.voice_design_engine must be one of {', '.join(VOICE_DESIGN_ENGINES)}")
        self._voice_design_url = tts_config.get("voice_design_url") or audiocpp_design.DEFAULT_URL
        self._voice_design_model = tts_config.get("voice_design_model") or audiocpp_design.DEFAULT_MODEL
        self._design_client = None

    @property
    def mode(self):
        return self._mode

    def _is_russian_tts(self):
        return str(self._language or "").strip().lower() == "russian"

    def _clone_engine(self):
        return clone_engine_name({"language": self._language, "mode": self._mode,
                                  "russian_clone_engine": self._russian_clone_engine})

    def clone_engine_label(self):
        """Display name of the engine that renders clone voices."""
        return CLONE_ENGINE_LABELS.get(self._clone_engine(), self._clone_engine())

    def _prefer_espeech_clone(self):
        """Russian clone voices use local ESpeech unless the config selects Qwen."""
        return self._clone_engine() == "espeech"

    def _clone_tts_text(self, text):
        """The text the local clone model reads: with the Qwen Russian Stress model,
        a copy with RUAccent stress marks and restored "ё" (ru_stress.prepare)."""
        if self._clone_engine() != "qwen_stress":
            return text
        import ru_stress
        return ru_stress.prepare(text)

    def _clone_non_streaming(self):
        """non_streaming_mode for local clone renders.

        CLAUDE CODE: The Qwen Russian Stress fine-tune was trained only on the
        streaming text layout (the line fed alongside the audio frames, which is
        also what its model card's generate_voice_clone defaults use). Given the
        whole line before the audio (non-streaming), it ended most long lines
        early. Qwen Base keeps the non-streaming layout.
        """
        return self._clone_engine() != "qwen_stress"

    def max_clone_ref_seconds(self):
        """Longest usable reference clip for clone voices, or None for no limit."""
        if self._prefer_espeech_clone():
            from utils import ESPEECH_MAX_REF_SECONDS
            return ESPEECH_MAX_REF_SECONDS
        if self._clone_engine() == "drama3":
            return drama3_tts.MAX_REF_SECONDS
        return None

    def _drama3_client(self):
        if self._drama3 is None:
            self._drama3 = drama3_tts.Drama3Client(self._drama3_url, self._drama3_model)
        return self._drama3

    def _voice_design_client(self):
        if self._design_client is None:
            self._design_client = audiocpp_design.DesignClient(self._voice_design_url, self._voice_design_model)
        return self._design_client

    def check_voice_design(self):
        """Raise audiocpp_design.DesignError when voice design needs a server that is not running."""
        if self._voice_design_engine == "audiocpp":
            self._voice_design_client().check()

    def _get_espeech(self):
        if self._espeech_engine is None:
            from espeech_tts import ESpeechEngine
            self._espeech_engine = ESpeechEngine(device=self._device)
        return self._espeech_engine

    def _resolve_clone_refs(self, speaker, voice_config):
        """Return absolute (ref_audio_path, ref_text) for a clone speaker."""
        voice_data = voice_config.get(speaker, {})
        ref_audio_path = voice_data.get("ref_audio")
        ref_text = voice_data.get("ref_text")
        if not ref_audio_path or not ref_text:
            raise ValueError(f"Clone voice for '{speaker}' missing ref_audio or ref_text")
        if not os.path.isabs(ref_audio_path):
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            ref_audio_path = os.path.join(root_dir, ref_audio_path)
        if not os.path.exists(ref_audio_path):
            raise FileNotFoundError(f"Reference audio not found for '{speaker}': {ref_audio_path}")
        return ref_audio_path, ref_text

    @staticmethod
    def _concat_audio(wav):
        """Concatenate audio array(s) into a single numpy array."""
        if isinstance(wav, list):
            return np.concatenate(wav) if len(wav) > 1 else wav[0]
        return wav

    @staticmethod
    def _clear_gpu_cache():
        """Free GPU memory: garbage-collect Python objects, then clear CUDA cache."""
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()

    @staticmethod
    def _reset_compile_cache():
        """Reset torch.compile dynamo state to prevent guard accumulation.

        torch.compile(dynamic=True) accumulates shape guards across calls.
        With varying batch sizes and sequence lengths, the guard list grows
        and CPU-side guard evaluation becomes a bottleneck, causing
        progressive throughput degradation.  Resetting clears all in-memory
        guards; the next call pays a one-time recompilation cost (fast due
        to inductor disk cache) but prevents the slowdown from compounding.

        Only applied on ROCm (AMD GPUs). On NVIDIA, max-autotune mode
        re-benchmarks all kernel variants after each reset, and the
        benchmarking cost scales with tensor size — causing worse slowdown
        than the guard accumulation it prevents.
        """
        import torch
        if not (hasattr(torch.version, "hip") and torch.version.hip):
            return  # skip on NVIDIA/CPU — recompilation cost outweighs benefit
        torch._dynamo.reset()

    def _estimate_max_batch_size(self, model, clone_prompt_tokens=0,
                                ref_text_chars=0, max_text_chars=0,
                                max_new_tokens=None):
        """Estimate how many sequences fit in free VRAM based on KV cache math.

        Uses the talker's architecture (num_layers, num_kv_heads, head_dim) to
        calculate KV cache bytes per token, then estimates total tokens per
        sequence from clone prompt size + text length + max generation length.

        Returns max batch size (>= 1).  Falls back to a large default on CPU
        or if the model config is inaccessible.
        """
        import torch
        if not torch.cuda.is_available():
            return 9999
        max_new_tokens = max_new_tokens or self._max_new_tokens

        try:
            config = model.model.talker.config
            num_layers = config.num_hidden_layers
            num_kv_heads = config.num_key_value_heads
            head_dim = config.hidden_size // config.num_attention_heads
        except AttributeError:
            return 9999  # can't read config, skip estimation

        dtype_bytes = 2  # bf16
        kv_per_token = num_layers * 2 * num_kv_heads * head_dim * dtype_bytes

        # Total tokens per sequence (worst case: padded to longest + full generation)
        overhead = 10  # role tokens + prefix + special tokens
        ref_text_tokens = ref_text_chars // 3 if ref_text_chars else 0
        text_tokens = max_text_chars // 3 if max_text_chars else 0
        total_tokens = overhead + clone_prompt_tokens + ref_text_tokens + text_tokens + max_new_tokens

        # Overhead factor covers prefill activations, codec, allocator fragmentation
        OVERHEAD_FACTOR = 2.0
        mem_per_seq = total_tokens * kv_per_token * OVERHEAD_FACTOR

        # Available = driver-level free + PyTorch reserved-but-unallocated
        free_driver, _ = torch.cuda.mem_get_info()
        reserved_unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        free_total = free_driver + reserved_unused

        budget = int(free_total * 0.8)
        max_batch = max(1, budget // mem_per_seq)

        print(f"VRAM estimate: {free_total / 1e9:.1f}GB free, "
              f"{total_tokens} tok/seq ({clone_prompt_tokens} prompt + "
              f"{ref_text_tokens + text_tokens} text + {max_new_tokens} gen), "
              f"{mem_per_seq / 1e6:.0f}MB/seq -> max_batch={max_batch}")

        return max_batch

    def _build_sub_batches(self, texts, max_items=None):
        """Split sorted-by-length texts into sub-batches.

        Splits on three criteria (checked in order):
        1. VRAM item limit: when max_items is set (from _estimate_max_batch_size)
        2. Length ratio: when longest/shortest > sub_batch_ratio
        3. Minimum size: ratio splits only happen after sub_batch_min_size items

        Returns list of (start, end) index tuples.
        """
        if not self._sub_batch_enabled or len(texts) <= 1:
            return [(0, len(texts))]

        # Manual cap overrides VRAM estimate when set (take the stricter of the two)
        if self._sub_batch_max_items > 0:
            max_items = min(max_items, self._sub_batch_max_items) if max_items else self._sub_batch_max_items

        sub_batches = []
        batch_start = 0

        for i in range(1, len(texts)):
            shortest = max(len(texts[batch_start]), 1)
            should_split = False

            # VRAM-estimated item limit (highest priority — based on actual
            # free GPU memory and per-sequence KV cache cost)
            if max_items is not None and (i - batch_start) >= max_items:
                should_split = True
            # Ratio split: large length disparity wastes padding —
            # only split after min_size items to preserve parallelism
            elif (i - batch_start) >= self._sub_batch_min_size:
                if len(texts[i]) > self._sub_batch_ratio * shortest:
                    should_split = True

            if should_split:
                sub_batches.append((batch_start, i))
                batch_start = i

        sub_batches.append((batch_start, len(texts)))
        return sub_batches

    # ── Lazy initialization ──────────────────────────────────────

    def _warmup_model(self, model, voice_clone_prompt=None):
        """Run a short warmup generation to pre-tune MIOpen/GPU solvers.

        First generation after model load is ~2x slower due to MIOpen autotuning.
        This warmup pays that cost upfront so real generations run at full speed.
        Pass voice_clone_prompt for a Base (clone/LoRA) model; without it the
        model must be CustomVoice.
        """
        import time
        t0 = time.time()
        text = ("The ancient library stood at the crossroads of two forgotten paths, its weathered "
                "stone walls covered in ivy that had been growing for centuries.")
        try:
            if voice_clone_prompt is not None:
                model.generate_voice_clone(
                    text=text,
                    language=self._language,
                    voice_clone_prompt=voice_clone_prompt,
                    non_streaming_mode=True,
                    max_new_tokens=2048,
                )
            else:
                model.generate_custom_voice(
                    text=text,
                    language=self._language,
                    speaker="serena",
                    instruct="neutral",
                    non_streaming_mode=True,
                    max_new_tokens=2048,
                )
            print(f"Warmup done in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"Warmup failed (non-fatal): {e}")

    def _resolve_device(self):
        """Resolve 'auto' device to the best available."""
        if self._device != "auto":
            return self._device

        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"


    def _enable_rocm_optimizations(self):
        """Apply ROCm-specific optimizations. No-op on NVIDIA/CPU.

        1. FLASH_ATTENTION_TRITON_AMD_ENABLE: Lets qwen_tts whisper encoder
           use native flash attention via Triton AMD backend.
        2. MIOPEN_FIND_MODE=2: Forces MIOpen to use fast-find instead of
           exhaustive search, avoiding workspace allocation failures that
           cause fallback to slow GEMM algorithms.
        3. MIOPEN_LOG_LEVEL=4: Suppress noisy MIOpen workspace warnings.
        4. triton_key shim: Bridges pytorch-triton-rocm's get_cache_key()
           to the triton_key() that PyTorch's inductor expects.
        """
        try:
            import torch
            if not (hasattr(torch.version, "hip") and torch.version.hip):
                return  # not ROCm
        except ImportError:
            return

        # MIOpen: use fast-find to avoid workspace allocation failures
        os.environ.setdefault("MIOPEN_FIND_MODE", "2")
        # Suppress MIOpen workspace warnings
        os.environ.setdefault("MIOPEN_LOG_LEVEL", "4")

        # Flash attention via Triton AMD backend
        os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")

        # Fix triton_key compatibility for torch.compile on ROCm
        try:
            from triton.compiler import compiler as triton_compiler
            if not hasattr(triton_compiler, "triton_key"):
                import triton
                triton_compiler.triton_key = lambda: f"pytorch-triton-rocm-{triton.__version__}"
        except ImportError:
            pass

        # Correct under-reported GPU properties on consumer RDNA2/3.
        # ROCm reports half the CU count and warp size 32 instead of 64,
        # causing PyTorch to under-schedule work on RX 6000/7000 GPUs.
        self._patch_rdna_device_properties(torch)


    @staticmethod
    def _patch_rdna_device_properties(torch):
        """Monkey-patch torch.cuda.get_device_properties to report correct
        CU count and wavefront size for consumer RDNA2/3 GPUs.

        ROCm exposes these GPUs with half CU count and warp_size=32
        (matching the CDNA/MI convention). The actual hardware has the
        full CU count and native wavefront64. Under-reporting causes
        PyTorch to generate smaller kernel launches.

        Based on AMD-GPU-BOOST (github.com/Painter3000/AMD-GPU-BOOST).
        """
        if hasattr(torch.cuda, '_rdna_props_patched'):
            return

        # Known RDNA GPU corrections: {name_substring: (true_CUs, true_warp)}
        _rdna_corrections = {
            "7900 XTX": (96, 64),
            "7900 XT":  (84, 64),
            "7900 GRE": (80, 64),
            "7800 XT":  (60, 64),
            "7700 XT":  (54, 64),
            "7600":     (32, 64),
            "6950 XT":  (80, 64),
            "6900 XT":  (80, 64),
            "6800 XT":  (72, 64),
            "6800":     (60, 64),
            "6750 XT":  (40, 64),
            "6700 XT":  (40, 64),
            "6700":     (36, 64),
            "6650 XT":  (32, 64),
            "6600 XT":  (32, 64),
            "6600":     (28, 64),
        }

        original_fn = torch.cuda.get_device_properties
        _cache = {}

        def _patched_get_device_properties(device=None):
            if device is None:
                device = torch.cuda.current_device()
            key = int(device) if not isinstance(device, int) else device

            if key in _cache:
                return _cache[key]

            props = original_fn(device)

            # Find matching correction
            correction = None
            for substr, vals in _rdna_corrections.items():
                if substr in props.name:
                    correction = vals
                    break

            if correction:
                from types import SimpleNamespace
                true_cus, true_warp = correction
                patched = SimpleNamespace()
                for attr in dir(props):
                    if not attr.startswith('_'):
                        try:
                            setattr(patched, attr, getattr(props, attr))
                        except (AttributeError, RuntimeError):
                            pass
                patched.multi_processor_count = true_cus
                patched.warp_size = true_warp
                old_threads = props.multi_processor_count * props.warp_size
                new_threads = true_cus * true_warp
                print(f"  [RDNA fix] {props.name}: CUs {props.multi_processor_count}->{true_cus}, "
                      f"warp {props.warp_size}->{true_warp}, "
                      f"threads {old_threads}->{new_threads}")
                _cache[key] = patched
                return patched

            _cache[key] = props
            return props

        torch.cuda.get_device_properties = _patched_get_device_properties
        torch.cuda._rdna_props_patched = True

    def _compile_codec(self, model):
        """Apply torch.compile to the audio codec for faster decoding.

        The codec decoder has 136 attention modules and many small ops that
        benefit enormously from compilation.  Profiling shows the codec is
        47% of single-gen time and 85% of batch time uncompiled.  With
        torch.compile (dynamic=True, max-autotune), batch throughput
        improves from ~1.3x to ~4.3x real-time and single generation
        drops from ~14s to ~9s.

        max-autotune mode benchmarks GPU kernels to pick the fastest and
        handles varying batch sizes gracefully (unlike reduce-overhead
        which uses CUDA graphs that break on shape changes).
        """
        import torch
        try:
            codec = model.model.speech_tokenizer.model
            model.model.speech_tokenizer.model = torch.compile(
                codec, mode="max-autotune", dynamic=True,
            )
            print("Codec compiled with torch.compile (dynamic=True).")
        except Exception as e:
            print(f"Codec compilation skipped (non-fatal): {e}")

    @staticmethod
    def _resolve_local_model_path(model_id):
        """Check if a HuggingFace model is cached locally and return its snapshot path.

        Uses try_to_load_from_cache to find the local snapshot directory.
        Returns the local path string if cached, or None if not cached.
        """
        from huggingface_hub import try_to_load_from_cache
        result = try_to_load_from_cache(model_id, "config.json")
        if isinstance(result, str):
            # result is the full path to config.json inside the snapshot dir
            return os.path.dirname(result)
        return None

    @staticmethod
    def _load_model(model_cls, model_id, load_kwargs):
        """Load a model, preferring local cache to avoid network issues.

        Checks if the model snapshot exists in the HF cache and loads from
        the local directory path directly, bypassing all HF Hub network calls.
        Falls back to normal download on first install when cache is empty.
        If loading from local cache fails (e.g. incomplete snapshot), retries
        with the model ID so HF Hub can download any missing files.
        """
        local_path = TTSEngine._resolve_local_model_path(model_id)
        if local_path:
            print(f"  Loading from local cache: {local_path}")
            try:
                return model_cls.from_pretrained(local_path, **load_kwargs)
            except Exception as e:
                import traceback
                print(f"  Warning: Failed to load from local cache: {e}")
                traceback.print_exc()
                print(f"  Retrying with model ID (may download missing files)...")
                return model_cls.from_pretrained(model_id, **load_kwargs)
        else:
            print(f"  Model not cached locally, downloading {model_id}...")
            return model_cls.from_pretrained(model_id, **load_kwargs)

    def _unload_other_qwen_models(self, keep):
        """Drop every loaded Qwen3-TTS variant except `keep` and free GPU memory.

        Each variant is a separate ~4 GB checkpoint, so only one stays loaded.
        The caller must hold _model_lock. Clone prompts stay cached: they are
        plain tensors and remain valid when the Base model is loaded again.
        """
        unloaded = []
        for attr in ("_local_custom_model", "_local_clone_model",
                     "_local_design_model", "_local_lora_model"):
            if attr != keep and getattr(self, attr) is not None:
                setattr(self, attr, None)
                unloaded.append(attr)
        if "_local_lora_model" in unloaded:
            self._lora_adapter_path = None
            self._lora_prompt_cache.clear()
        if unloaded:
            print(f"Unloading TTS models to free GPU memory: {', '.join(unloaded)}")
            self._clear_gpu_cache()

    def _init_local_custom(self):
        """Load Qwen3-TTS CustomVoice model on demand."""
        if self._local_custom_model is not None:
            return self._local_custom_model

        with self._model_lock:
            if self._local_custom_model is not None:
                return self._local_custom_model

            self._enable_rocm_optimizations()

            import torch
            from qwen_tts import Qwen3TTSModel

            device = self._resolve_device()
            dtype = torch.bfloat16 if "cuda" in device else torch.float32

            self._unload_other_qwen_models(keep="_local_custom_model")
            print(f"Loading Qwen3-TTS CustomVoice model on {device} ({dtype})...")
            load_kwargs = {"dtype": dtype}
            if device != "cpu":
                load_kwargs["device_map"] = device
            self._local_custom_model = self._load_model(
                Qwen3TTSModel, "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", load_kwargs,
            )
            if self._compile_codec_enabled:
                self._compile_codec(self._local_custom_model)
            print("CustomVoice model loaded.")
            return self._local_custom_model

    def _init_local_clone(self):
        """Load the voice-cloning model on demand: Qwen3-TTS Base, or the Qwen
        Russian Stress fine-tune of it when that engine is selected."""
        if self._local_clone_model is not None:
            return self._local_clone_model

        with self._model_lock:
            if self._local_clone_model is not None:
                return self._local_clone_model

            self._enable_rocm_optimizations()

            import torch
            from qwen_tts import Qwen3TTSModel

            device = self._resolve_device()
            dtype = torch.bfloat16 if "cuda" in device else torch.float32

            self._unload_other_qwen_models(keep="_local_clone_model")
            model_id = QWEN_RU_STRESS_MODEL if self._clone_engine() == "qwen_stress" else QWEN_BASE_MODEL
            print(f"Loading {model_id} (voice cloning) on {device} ({dtype})...")
            load_kwargs = {"dtype": dtype}
            if device != "cpu":
                load_kwargs["device_map"] = device
            self._local_clone_model = self._load_model(Qwen3TTSModel, model_id, load_kwargs)
            if self._compile_codec_enabled:
                self._compile_codec(self._local_clone_model)
            print("Voice cloning model loaded.")
            return self._local_clone_model

    def _init_local_design(self):
        """Load Qwen3-TTS VoiceDesign model on demand."""
        if self._local_design_model is not None:
            return self._local_design_model

        with self._model_lock:
            if self._local_design_model is not None:
                return self._local_design_model

            self._enable_rocm_optimizations()

            import torch
            from qwen_tts import Qwen3TTSModel

            device = self._resolve_device()
            dtype = torch.bfloat16 if "cuda" in device else torch.float32

            self._unload_other_qwen_models(keep="_local_design_model")
            print(f"Loading Qwen3-TTS VoiceDesign model on {device} ({dtype})...")
            load_kwargs = {"dtype": dtype}
            if device != "cpu":
                load_kwargs["device_map"] = device
            self._local_design_model = self._load_model(
                Qwen3TTSModel, "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", load_kwargs,
            )
            if self._compile_codec_enabled:
                self._compile_codec(self._local_design_model)
            print("VoiceDesign model loaded.")
            return self._local_design_model

    def _init_local_lora(self, adapter_path):
        """Load Qwen3-TTS Base model with a LoRA adapter on demand.

        Caches the model; if a different adapter is requested the old one
        is unloaded first to free VRAM.
        """
        if self._local_lora_model is not None and self._lora_adapter_path == adapter_path:
            return self._local_lora_model

        with self._model_lock:
            if self._local_lora_model is not None and self._lora_adapter_path == adapter_path:
                return self._local_lora_model

            # Unload previous adapter if switching
            if self._local_lora_model is not None:
                print(f"Unloading previous LoRA adapter ({self._lora_adapter_path})...")
                del self._local_lora_model
                self._local_lora_model = None
                self._lora_adapter_path = None
                self._lora_prompt_cache.clear()
                self._clear_gpu_cache()

            self._enable_rocm_optimizations()

            import torch
            from qwen_tts import Qwen3TTSModel
            from peft import PeftModel

            device = self._resolve_device()
            dtype = torch.bfloat16 if "cuda" in device else torch.float32

            self._unload_other_qwen_models(keep="_local_lora_model")
            print(f"Loading Qwen3-TTS Base model + LoRA adapter on {device} ({dtype})...")
            load_kwargs = {"dtype": dtype}
            if device != "cpu":
                load_kwargs["device_map"] = device

            model = self._load_model(
                Qwen3TTSModel, QWEN_BASE_MODEL, load_kwargs,
            )

            # Wrap the talker with the LoRA adapter
            model.model.talker = PeftModel.from_pretrained(
                model.model.talker,
                adapter_path,
            )
            model.model.talker.eval()

            if self._compile_codec_enabled:
                self._compile_codec(model)

            self._local_lora_model = model
            self._lora_adapter_path = adapter_path
            print(f"LoRA adapter loaded from {adapter_path}")
            return model

    def unload_models(self):
        """Free all cached local TTS models and clear GPU cache.

        Called after a full conversion finishes (or via /api/unload) so
        Qwen3-TTS base/clone/design/LoRA weights don't sit in VRAM
        indefinitely. Next TTS call re-loads on demand.
        """
        with self._model_lock:
            unloaded = []
            for attr in ("_local_custom_model", "_local_clone_model",
                         "_local_design_model", "_local_lora_model"):
                if getattr(self, attr) is not None:
                    setattr(self, attr, None)
                    unloaded.append(attr)
            self._lora_adapter_path = None
            self._lora_prompt_cache.clear()
            self._clone_prompt_cache.clear()
            self._warmup_needed = True
            if unloaded:
                print(f"Unloaded TTS models: {', '.join(unloaded)}")
                self._clear_gpu_cache()
            return unloaded

    def _init_external(self):
        """Create Gradio client on demand."""
        if self._gradio_client is not None:
            return self._gradio_client

        from gradio_client import Client

        print(f"Connecting to TTS server at {self._url}...")
        self._gradio_client = Client(self._url)
        print("Connected to external TTS server.")
        return self._gradio_client

    @staticmethod
    def _style_instruct_ids(model, instructs, character_style):
        """Tokenized Base-model instructs, one per text (None where empty).

        Each line's instruct is followed by the speaker's character_style.
        """
        instruct_ids = []
        for inst in instructs:
            instruct = (inst or "").strip()
            if character_style:
                instruct = f"{instruct} {character_style}".strip()
            if instruct:
                instruct_formatted = f"<|im_start|>user\n{instruct}<|im_end|>\n"
                instruct_ids.append(model._tokenize_texts([instruct_formatted])[0])
            else:
                instruct_ids.append(None)
        return instruct_ids

    def _clone_instructs(self, instructs, voice_data):
        """(instructs, character_style) for a local Qwen clone voice under clone_instruct_mode."""
        if self._clone_instruct_mode == "reference_only":
            return [""] * len(instructs), ""
        if self._clone_instruct_mode == "line_only":
            return list(instructs), ""
        return list(instructs), self._character_style(voice_data)

    def _cut_off(self, seconds):
        """True if a clip this long hit the max_new_tokens ceiling (its end is missing)."""
        return seconds >= CUT_OFF_SHARE * self._max_new_tokens / CODEC_TOKENS_PER_SECOND

    def _cut_off_message(self, seconds):
        return (f"audio stopped at the max_new_tokens limit ({seconds:.0f}s, max_new_tokens="
                f"{self._max_new_tokens}); the end of the line is missing. Split the line or raise "
                f"Max New Tokens in Setup")

    @staticmethod
    def _character_style(voice_data):
        return voice_data.get("character_style", "") or voice_data.get("default_style", "")

    # ── Clone prompt cache (local mode) ──────────────────────────

    def _get_clone_prompt(self, speaker, voice_config):
        """Get or create a cached voice clone prompt for a speaker."""
        ref_audio_path, ref_text = self._resolve_clone_refs(speaker, voice_config)

        # The reference transcript and the source file contents both affect
        # the prompt. Include the latter's stat signature so re-uploading or
        # replacing a file at the same path cannot keep an old prompt alive.
        audio_stat = os.stat(ref_audio_path)
        cache_key = (
            ref_audio_path,
            ref_text,
            audio_stat.st_mtime_ns,
            audio_stat.st_size,
        )

        # Check cache — invalidate when any part of the clone reference changes.
        if speaker in self._clone_prompt_cache:
            cached_path, cached_text, cached_mtime_ns, cached_size, cached_prompt = \
                self._clone_prompt_cache[speaker]
            if (cached_path, cached_text, cached_mtime_ns, cached_size) == cache_key:
                return cached_prompt
            print(f"Clone reference changed for '{speaker}', rebuilding clone prompt...")

        model = self._init_local_clone()

        # Load reference audio as numpy array
        audio_array, sample_rate = sf.read(ref_audio_path)
        # Ensure mono
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        print(f"Creating clone prompt for '{speaker}'...")
        prompt = model.create_voice_clone_prompt(
            ref_audio=(audio_array, sample_rate),
            ref_text=ref_text,
        )
        self._clone_prompt_cache[speaker] = (*cache_key, prompt)
        print(f"Clone prompt cached for '{speaker}'.")
        return prompt

    # ── Core generation methods ──────────────────────────────────

    def generate_custom_voice(self, text, instruct_text, speaker, voice_config, output_path):
        """Generate audio using CustomVoice model. Returns True on success."""
        if self._mode == "local":
            return self._local_generate_custom(text, instruct_text, speaker, voice_config, output_path)
        else:
            return self._external_generate_custom(text, instruct_text, speaker, voice_config, output_path)

    def generate_clone_voice(self, text, speaker, voice_config, output_path, instruct_text=""):
        """Generate audio using voice cloning. Returns True on success.

        instruct_text is used only by local Qwen and Drama 3 clones; ESpeech
        and the external server ignore it.
        """
        if self._clone_engine() == "drama3":
            return self._drama3_generate_clone(text, speaker, voice_config, output_path, instruct_text)
        # CURSOR: Prefer ESpeech for Russian clones; fall back to Qwen otherwise
        if self._prefer_espeech_clone():
            return self._espeech_generate_clone(text, speaker, voice_config, output_path)
        if self._mode == "local":
            return self._local_generate_clone(text, speaker, voice_config, output_path, instruct_text)
        else:
            return self._external_generate_clone(text, speaker, voice_config, output_path)

    def _drama3_generate_clone(self, text, speaker, voice_config, output_path, instruct_text="", seed=-1):
        """Render one clone line with Drama 3. seed >= 0 overrides the voice's seed.
        Returns True on success; a server error is printed and returns False."""
        import time
        try:
            voice_data = voice_config.get(speaker) or {}
            ref_audio_path, ref_text = self._resolve_clone_refs(speaker, voice_config)
            instructs, style = self._clone_instructs([instruct_text or ""], voice_data)
            tts_input = drama3_tts.compose_input(text, instructs[0], style)
            seed = drama3_tts.resolve_seed(seed if seed is not None and seed >= 0
                                           else effective_seed(-1, voice_data))
            t_start = time.time()
            self._drama3_client().synthesize(tts_input, ref_audio_path, ref_text, seed, output_path)
            gen_time = time.time() - t_start
            audio_seconds = sf.info(output_path).duration
            print(f"TTS [Drama 3] '{speaker}' seed={seed}: {audio_seconds:.1f}s audio in {gen_time:.1f}s")
            return True
        except Exception as e:
            # A line that cannot be rendered fails alone; the batch goes on.
            print(f"Error generating Drama 3 clone for '{speaker}': {e}")
            return False

    def _drama3_batch_clone(self, chunks, voice_config, output_dir, batch_seed=-1, on_item=None):
        """Render clone chunks one by one with Drama 3, in the order given; on_item(index)
        after each one rendered."""
        results = {"completed": [], "failed": []}
        print(f"Batch [Drama 3]: {len(chunks)} clone chunks, one at a time")
        for chunk in chunks:
            idx = chunk["index"]
            voice_data = voice_config.get(chunk.get("speaker")) or {}
            seed = drama3_tts.resolve_seed(effective_seed(batch_seed, voice_data))
            output_path = os.path.join(output_dir, f"temp_batch_{idx}.wav")
            if self._drama3_generate_clone(chunk["text"], chunk["speaker"], voice_config, output_path,
                                           chunk.get("instruct", ""), seed):
                results["completed"].append(idx)
                if on_item:
                    on_item(idx)
            else:
                results["failed"].append((idx, "Drama 3 render failed (see the log)"))
        return results

    def _espeech_generate_clone(self, text, speaker, voice_config, output_path):
        """Generate clone audio via local ESpeech (Russian)."""
        try:
            import time

            voice_data = voice_config.get(speaker) or {}
            seed = int(voice_data.get("seed", -1))
            ref_audio_path, ref_text = self._resolve_clone_refs(speaker, voice_config)

            print(
                f"TTS [ESpeech] generating for speaker='{speaker}', "
                f"text='{text[:50]}...'"
            )
            engine = self._get_espeech()
            t_start = time.time()
            ok = engine.synthesize(
                text=text,
                ref_audio_path=ref_audio_path,
                ref_text=ref_text,
                output_path=output_path,
                seed=seed,
            )
            gen_time = time.time() - t_start
            if not ok:
                print(f"Error: ESpeech returned no audio for: '{text[:50]}...'")
                return False
            print(f"TTS [ESpeech] done in {gen_time:.1f}s -> {output_path}")
            return True
        except Exception as e:
            import traceback
            print(f"Error generating ESpeech clone for '{speaker}': {e}")
            traceback.print_exc()
            return False

    def generate_voice(self, text, instruct_text, speaker, voice_config, output_path):
        """Generate audio using the appropriate method based on voice type config."""
        voice_data = voice_config.get(speaker)
        if not voice_data:
            print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
            return False

        voice_type = voice_data.get("type", "custom")

        if voice_type == "clone":
            return self.generate_clone_voice(text, speaker, voice_config, output_path, instruct_text)
        elif voice_type in ("lora", "builtin_lora"):
            return self.generate_lora_voice(text, instruct_text, voice_data, output_path)
        elif voice_type == "design":
            return self.generate_design_voice(text, instruct_text, voice_data, output_path)
        else:
            return self.generate_custom_voice(text, instruct_text, speaker, voice_config, output_path)

    # ── Voice design generation ──────────────────────────────────

    def generate_voice_design(self, description, sample_text, language=None, seed=-1):
        """Generate a voice from a text description using the VoiceDesign model.

        Args:
            description: Natural language description of the desired voice
            sample_text: Text to synthesize with the designed voice
            language: Language code (defaults to engine's configured language)
            seed: Random seed (-1 for random, >= 0 for reproducible)

        Returns:
            (wav_path, sample_rate) on success

        Raises:
            RuntimeError: If generation fails
        """
        import time

        lang = language or self._language
        print(f"VoiceDesign: generating preview for description='{description[:80]}...'"
              f"{f', seed={seed}' if seed >= 0 else ''}")

        previews_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "designed_voices", "previews")
        os.makedirs(previews_dir, exist_ok=True)
        wav_path = os.path.join(previews_dir, f"preview_{int(time.time() * 1000)}.wav")

        t_start = time.time()
        if self._voice_design_engine == "audiocpp":
            self._voice_design_client().design(description, sample_text, lang, seed, wav_path)
            info = sf.info(wav_path)
            sr, duration = info.samplerate, info.duration
        else:
            import torch

            model = self._init_local_design()
            if seed >= 0:
                torch.manual_seed(seed)
            wavs, sr = model.generate_voice_design(
                text=sample_text,
                instruct=description,
                language=lang,
                non_streaming_mode=True,
                max_new_tokens=2048,
            )
            if wavs is None or len(wavs) == 0:
                raise RuntimeError("VoiceDesign model returned no audio")
            audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
            duration = len(audio) / sr
            self._save_wav(audio, sr, wav_path)
        print(f"VoiceDesign ({self._voice_design_engine}): done in {time.time() - t_start:.1f}s -> {duration:.1f}s audio")

        return wav_path, sr

    def generate_design_voice(self, text, instruct_text, voice_data, output_path):
        """Generate audio using VoiceDesign model with combined description + instruct.

        The voice_data 'description' field provides the base voice identity,
        and the per-line instruct_text is appended for delivery/emotion direction.
        """
        import shutil

        base_desc = (voice_data.get("description") or "").strip()
        instruct = (instruct_text or "").strip()

        if base_desc and instruct:
            description = f"{base_desc}, {instruct}"
        elif base_desc:
            description = base_desc
        elif instruct:
            description = instruct
        else:
            print("Warning: Design voice has no description or instruct. Using generic.")
            description = "A clear, natural speaking voice"

        wav_path, sr = self.generate_voice_design(description=description, sample_text=text)
        shutil.copy2(wav_path, output_path)
        return True

    # ── LoRA voice generation ────────────────────────────────────

    def generate_lora_voice(self, text, instruct_text, voice_data, output_path):
        """Generate audio using a LoRA-finetuned Base model.

        The adapter directory must contain:
          - PEFT adapter weights (adapter_model.safetensors / adapter_config.json)
          - ref_sample.wav (reference audio for voice cloning prompt)
          - training_meta.json (with ref_sample_text)

        The LoRA weights refine voice identity beyond what the reference alone provides.
        """
        try:
            import torch
            import time

            adapter_path = voice_data.get("adapter_path")
            if not adapter_path:
                print(f"Error: No adapter_path in voice_data")
                return False

            # Resolve relative paths against project root
            if not os.path.isabs(adapter_path):
                root_dir = os.path.dirname(os.path.dirname(__file__))
                adapter_path = os.path.join(root_dir, adapter_path)

            if not os.path.isdir(adapter_path):
                # Auto-download built-in adapters from HF
                adapter_id = os.path.basename(adapter_path)
                if adapter_id.startswith("builtin_"):
                    print(f"Adapter {adapter_id} not downloaded, attempting auto-download...")
                    try:
                        from hf_utils import download_builtin_adapter
                        builtin_dir = os.path.dirname(adapter_path)
                        download_builtin_adapter(adapter_id, builtin_dir)
                    except Exception as e:
                        print(f"Error: Auto-download failed for {adapter_id}: {e}")
                        return False
                else:
                    print(f"Error: LoRA adapter path not found: {adapter_path}")
                    return False

            # Load reference audio and text from adapter directory
            ref_wav_path = os.path.join(adapter_path, "ref_sample.wav")
            meta_path = os.path.join(adapter_path, "training_meta.json")

            if not os.path.exists(ref_wav_path):
                print(f"Error: ref_sample.wav not found in {adapter_path}")
                return False
            if not os.path.exists(meta_path):
                print(f"Error: training_meta.json not found in {adapter_path}")
                return False

            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            ref_text = meta.get("ref_sample_text", "")
            if not ref_text:
                print(f"Error: ref_sample_text missing from training_meta.json")
                return False

            print(f"TTS [local lora] generating for adapter={os.path.basename(adapter_path)}, "
                  f"text='{text[:50]}...'")

            model = self._init_local_lora(adapter_path)

            # Build or reuse voice clone prompt for this adapter
            if adapter_path not in self._lora_prompt_cache:
                audio_array, sample_rate = sf.read(ref_wav_path)
                if audio_array.ndim > 1:
                    audio_array = audio_array.mean(axis=1)
                print(f"Creating clone prompt for LoRA adapter...")
                prompt = model.create_voice_clone_prompt(
                    ref_audio=(audio_array, sample_rate),
                    ref_text=ref_text,
                    x_vector_only_mode=True,
                )
                self._lora_prompt_cache[adapter_path] = prompt
                print(f"Clone prompt cached for LoRA adapter.")

            prompt = self._lora_prompt_cache[adapter_path]

            # Build instruct_ids so the Base model can follow style prompts
            gen_extra = {}
            instruct_ids = self._style_instruct_ids(model, [instruct_text], self._character_style(voice_data))
            if instruct_ids[0] is not None:
                gen_extra["instruct_ids"] = instruct_ids

            t_start = time.time()
            wavs, sr = model.generate_voice_clone(
                text=text,
                voice_clone_prompt=prompt,
                non_streaming_mode=True,
                max_new_tokens=self._max_new_tokens,
                **gen_extra,
            )
            gen_time = time.time() - t_start

            if wavs is None or len(wavs) == 0:
                print(f"Error: No audio generated for: '{text[:50]}...'")
                return False

            audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
            duration = len(audio) / sr
            rtf = duration / gen_time if gen_time > 0 else 0
            print(f"TTS [local lora] done: {gen_time:.1f}s -> {duration:.1f}s audio ({rtf:.2f}x real-time)")
            if self._cut_off(duration):
                print(f"Error: {self._cut_off_message(duration)}")
                return False
            self._save_wav(audio, sr, output_path)
            return True

        except Exception as e:
            import traceback
            print(f"Error generating LoRA voice: {e}")
            traceback.print_exc()
            return False

    # ── Batch generation ─────────────────────────────────────────

    def generate_batch(self, chunks, voice_config, output_dir, batch_seed=-1, on_item=None):
        """Generate multiple audio files.

        Local mode: uses native list-based batch API for custom voices.
        External mode: sequential individual calls.

        Args:
            chunks: List of dicts with 'text', 'instruct', 'speaker', 'index' keys
            voice_config: Voice configuration dict
            output_dir: Directory to save output files
            batch_seed: Single seed for all generations; -1 uses each voice's own seed
                (local clone, LoRA and ESpeech voices) or a random one
            on_item: Optional callback(index) as soon as one chunk's file is written, for
                engines that render one chunk at a time (Drama 3); the others report only
                through the returned lists

        Returns:
            dict with 'completed' (list of indices) and 'failed' (list of (index, error) tuples).
            Every chunk is in exactly one of the two lists.
        """
        results = {"completed": [], "failed": []}

        if not chunks:
            return results

        # Reset torch.compile state to prevent progressive slowdown
        # from dynamo guard accumulation across batches
        if self._compile_codec_enabled:
            self._reset_compile_cache()

        # Separate chunks by voice type
        custom_chunks = []
        clone_chunks = []
        lora_chunks = []
        design_chunks = []

        for chunk in chunks:
            speaker = chunk.get("speaker")
            voice_data = voice_config.get(speaker, {})
            voice_type = voice_data.get("type", "custom")

            if voice_type == "clone":
                clone_chunks.append(chunk)
            elif voice_type in ("lora", "builtin_lora"):
                lora_chunks.append(chunk)
            elif voice_type == "design":
                design_chunks.append(chunk)
            else:
                custom_chunks.append(chunk)

        # Process custom voice chunks
        if custom_chunks:
            if self._mode == "local":
                batch_results = self._local_batch_custom(custom_chunks, voice_config, output_dir, batch_seed)
            else:
                batch_results = self._sequential_custom(custom_chunks, voice_config, output_dir, batch_seed)
            results["completed"].extend(batch_results["completed"])
            results["failed"].extend(batch_results["failed"])
            self._clear_gpu_cache()

        # Process clone voice chunks (batched by speaker in local mode)
        if clone_chunks:
            if self._clone_engine() == "drama3":
                batch_results = self._drama3_batch_clone(clone_chunks, voice_config, output_dir, batch_seed,
                                                         on_item)
            elif self._prefer_espeech_clone():
                batch_results = self._espeech_batch_clone(clone_chunks, voice_config, output_dir, batch_seed)
            elif self._mode == "local":
                batch_results = self._local_batch_clone(clone_chunks, voice_config, output_dir, batch_seed)
            else:
                batch_results = {"completed": [], "failed": []}
                for chunk in clone_chunks:
                    idx = chunk["index"]
                    output_path = os.path.join(output_dir, f"temp_batch_{idx}.wav")
                    try:
                        success = self.generate_clone_voice(
                            chunk["text"], chunk["speaker"], voice_config, output_path,
                            chunk.get("instruct", ""),
                        )
                        if success:
                            batch_results["completed"].append(idx)
                        else:
                            batch_results["failed"].append((idx, "Clone voice generation failed"))
                    except Exception as e:
                        batch_results["failed"].append((idx, str(e)))
            results["completed"].extend(batch_results["completed"])
            results["failed"].extend(batch_results["failed"])
            self._clear_gpu_cache()

        # Process LoRA voice chunks (batched by adapter in local mode)
        if lora_chunks:
            if self._mode == "local":
                batch_results = self._local_batch_lora(lora_chunks, voice_config, output_dir, batch_seed)
            else:
                batch_results = {"completed": [], "failed": []}
                for chunk in lora_chunks:
                    idx = chunk["index"]
                    output_path = os.path.join(output_dir, f"temp_batch_{idx}.wav")
                    speaker = chunk.get("speaker")
                    voice_data = voice_config.get(speaker, {})
                    try:
                        success = self.generate_lora_voice(
                            text=chunk["text"],
                            instruct_text=chunk.get("instruct", ""),
                            voice_data=voice_data,
                            output_path=output_path,
                        )
                        if success:
                            batch_results["completed"].append(idx)
                        else:
                            batch_results["failed"].append((idx, "LoRA voice generation failed"))
                    except Exception as e:
                        batch_results["failed"].append((idx, str(e)))
            results["completed"].extend(batch_results["completed"])
            results["failed"].extend(batch_results["failed"])
            self._clear_gpu_cache()

        # Process design voice chunks (sequential — each line has unique description)
        if design_chunks:
            for chunk in design_chunks:
                idx = chunk["index"]
                output_path = os.path.join(output_dir, f"temp_batch_{idx}.wav")
                speaker = chunk.get("speaker")
                voice_data = voice_config.get(speaker, {})
                try:
                    success = self.generate_design_voice(
                        text=chunk["text"],
                        instruct_text=chunk.get("instruct", ""),
                        voice_data=voice_data,
                        output_path=output_path,
                    )
                    if success:
                        results["completed"].append(idx)
                    else:
                        results["failed"].append((idx, "Design voice generation failed"))
                except Exception as e:
                    results["failed"].append((idx, str(e)))

        return results

    # ── Connection test ──────────────────────────────────────────

    # ── Local backend methods ────────────────────────────────────

    def _local_generate_custom(self, text, instruct_text, speaker, voice_config, output_path):
        """Generate custom voice audio using local Qwen3-TTS model."""
        try:
            import torch

            voice_data = voice_config.get(speaker)
            if not voice_data:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                return False

            voice = voice_data.get("voice", "Ryan")
            default_style = voice_data.get("default_style", "")
            seed = int(voice_data.get("seed", -1))

            instruct = instruct_text if instruct_text else (default_style if default_style else "neutral")

            import time

            print(f"TTS [local] generating with instruct='{instruct}' for text='{text[:50]}...'")

            model = self._init_local_custom()

            if seed >= 0:
                torch.manual_seed(seed)

            t_start = time.time()
            wavs, sr = model.generate_custom_voice(
                text=text,
                language=self._language,
                speaker=voice,
                instruct=instruct,
                non_streaming_mode=True,
                max_new_tokens=self._max_new_tokens,
            )
            gen_time = time.time() - t_start

            if wavs is None or len(wavs) == 0:
                print(f"Error: No audio generated for: '{text[:50]}...'")
                return False

            # wavs is a list of numpy arrays; concatenate them
            audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
            duration = len(audio) / sr
            rtf = duration / gen_time if gen_time > 0 else 0
            print(f"TTS [local] done: {gen_time:.1f}s -> {duration:.1f}s audio ({rtf:.2f}x real-time)")
            if self._cut_off(duration):
                print(f"Error: {self._cut_off_message(duration)}")
                return False
            self._save_wav(audio, sr, output_path)
            return True

        except Exception as e:
            import traceback
            print(f"Error generating custom voice for '{speaker}': {e}")
            traceback.print_exc()
            return False

    def _local_generate_clone(self, text, speaker, voice_config, output_path, instruct_text=""):
        """Generate voice-cloned audio using local Qwen3-TTS Base model."""
        try:
            import torch

            voice_data = voice_config.get(speaker)
            if not voice_data:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                return False

            seed = int(voice_data.get("seed", -1))

            import time

            text = self._clone_tts_text(text)
            print(f"TTS [local clone] generating for speaker='{speaker}', "
                  f"instruct='{instruct_text}', text='{text[:50]}...'")

            prompt = self._get_clone_prompt(speaker, voice_config)
            model = self._init_local_clone()

            gen_extra = {}
            instructs, style = self._clone_instructs([instruct_text], voice_data)
            instruct_ids = self._style_instruct_ids(model, instructs, style)
            if instruct_ids[0] is not None:
                gen_extra["instruct_ids"] = instruct_ids

            if seed >= 0:
                torch.manual_seed(seed)

            t_start = time.time()
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=self._language,
                voice_clone_prompt=prompt,
                non_streaming_mode=self._clone_non_streaming(),
                max_new_tokens=self._max_new_tokens,
                **gen_extra,
            )
            gen_time = time.time() - t_start

            if wavs is None or len(wavs) == 0:
                print(f"Error: No audio generated for: '{text[:50]}...'")
                return False

            audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
            duration = len(audio) / sr
            rtf = duration / gen_time if gen_time > 0 else 0
            print(f"TTS [local clone] done: {gen_time:.1f}s -> {duration:.1f}s audio ({rtf:.2f}x real-time)")
            if self._cut_off(duration):
                print(f"Error: {self._cut_off_message(duration)}")
                return False
            self._save_wav(audio, sr, output_path)
            return True

        except Exception as e:
            import traceback
            print(f"Error generating clone voice for '{speaker}': {e}")
            traceback.print_exc()
            return False

    def _local_batch_custom(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Batch generate custom voice using native list API with sub-batching.

        Autoregressive batch generation runs for as long as the longest sequence.
        Shorter sequences waste compute on padding. To minimize this, chunks are
        sorted by text length and split into sub-batches when the length ratio
        exceeds the configured threshold. Sub-batching can be disabled entirely
        via config, in which case everything runs as one batch.
        """
        import torch
        import time

        results = {"completed": [], "failed": []}

        texts = []
        speakers = []
        instructs = []
        indices = []

        for chunk in chunks:
            idx = chunk["index"]
            text = chunk.get("text", "")
            instruct_text = chunk.get("instruct", "")
            speaker_name = chunk.get("speaker", "")

            voice_data = voice_config.get(speaker_name, {})
            voice = voice_data.get("voice", "Ryan")
            character_style = voice_data.get("character_style", "") or voice_data.get("default_style", "")

            instruct = instruct_text if instruct_text else "neutral"
            if character_style:
                instruct = f"{instruct} {character_style}"

            texts.append(text)
            speakers.append(voice)
            instructs.append(instruct)
            indices.append(idx)

        total_text_chars = sum(len(t) for t in texts)

        # Sort by text length to group similar-length chunks together.
        # This reduces wasted padding during autoregressive generation
        # (the LLM runs until ALL sequences finish, so short chunks
        # waste compute waiting for long ones).
        sort_order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        texts = [texts[i] for i in sort_order]
        speakers = [speakers[i] for i in sort_order]
        instructs = [instructs[i] for i in sort_order]
        indices = [indices[i] for i in sort_order]

        model = self._init_local_custom()

        # Warmup on first batch to pre-tune MIOpen/GPU solvers
        if self._warmup_needed:
            print("Running batch warmup generation...")
            self._warmup_model(model)
            self._warmup_needed = False

        # Clear stale GPU cache from any prior generation to avoid
        # fragmented VRAM blocking large batch allocations (ROCm especially).
        self._clear_gpu_cache()


        max_items = self._estimate_max_batch_size(
            model, max_text_chars=len(texts[-1]),
        )
        sub_batches = self._build_sub_batches(texts, max_items=max_items)

        print(f"Batch [local]: generating {len(texts)} chunks ({total_text_chars} chars) "
              f"in {len(sub_batches)} sub-batch(es)...")

        t_total_start = time.time()
        total_audio_duration = 0.0

        for sb_idx, (start, end) in enumerate(sub_batches):
            sb_texts = texts[start:end]
            sb_speakers = speakers[start:end]
            sb_instructs = instructs[start:end]
            sb_indices = indices[start:end]
            sb_chars = sum(len(t) for t in sb_texts)

            print(f"  Sub-batch {sb_idx+1}/{len(sub_batches)}: {len(sb_texts)} chunks "
                  f"({sb_chars} chars, {len(sb_texts[0])}-{len(sb_texts[-1])} chars/chunk)")

            try:
                def generate(positions, sb_texts=sb_texts, sb_speakers=sb_speakers, sb_instructs=sb_instructs):
                    if batch_seed >= 0:
                        torch.manual_seed(batch_seed)
                    return model.generate_custom_voice(
                        text=[sb_texts[p] for p in positions],
                        language=[self._language] * len(positions),
                        speaker=[sb_speakers[p] for p in positions],
                        instruct=[sb_instructs[p] for p in positions],
                        non_streaming_mode=True,
                        max_new_tokens=self._max_new_tokens,
                    )

                t_start = time.time()
                sb_audio_duration = self._run_sub_batch(generate, sb_indices, output_dir, results)
                gen_time = time.time() - t_start
                total_audio_duration += sb_audio_duration
                sb_rtf = sb_audio_duration / gen_time if gen_time > 0 else 0
                print(f"  Sub-batch {sb_idx+1} done: {gen_time:.1f}s -> {sb_audio_duration:.1f}s audio ({sb_rtf:.2f}x RT)")

            except Exception as e:
                print(f"  Sub-batch {sb_idx+1} failed: {e}")
                for idx in sb_indices:
                    results["failed"].append((idx, f"Batch error: {e}"))

            # Free GPU memory between sub-batches to prevent VRAM exhaustion
            self._clear_gpu_cache()

        total_time = time.time() - t_total_start
        rtf = total_audio_duration / total_time if total_time > 0 else 0
        print(f"Batch total: {total_time:.1f}s -> {total_audio_duration:.1f}s audio ({rtf:.2f}x real-time)")



        return results

    def _save_batch_wav(self, wav, sr, idx, output_dir, results):
        """Save one batch result as temp_batch_{idx}.wav; returns its seconds (0 on failure)."""
        try:
            output_path = os.path.join(output_dir, f"temp_batch_{idx}.wav")
            audio = self._concat_audio(wav)
            seconds = len(audio) / sr
            if self._cut_off(seconds):
                print(f"    Chunk {idx}: {self._cut_off_message(seconds)}")
                results["failed"].append((idx, self._cut_off_message(seconds)))
                return 0.0
            self._save_wav(audio, sr, output_path)
            results["completed"].append(idx)
            return seconds
        except Exception as e:
            print(f"    Error saving chunk {idx}: {e}")
            results["failed"].append((idx, str(e)))
            return 0.0

    def _run_sub_batch(self, generate, sb_indices, output_dir, results):
        """Run one sub-batch and save one clip per request; returns seconds of audio.

        generate(positions) renders the sub-batch items at those positions and
        returns (wavs, sample_rate). A model reply that does not hold exactly one
        waveform per request cannot be matched to its requests, so those items
        are rendered again one at a time; an item still without a waveform fails.
        """
        wavs_list, sr = generate(list(range(len(sb_indices))))
        if wavs_list is not None and len(wavs_list) == len(sb_indices):
            return sum(self._save_batch_wav(wav, sr, idx, output_dir, results)
                       for wav, idx in zip(wavs_list, sb_indices))
        got = "no" if wavs_list is None else len(wavs_list)
        print(f"    Model returned {got} waveform(s) for {len(sb_indices)} requests; "
              f"rendering them one at a time")
        seconds = 0.0
        for pos, idx in enumerate(sb_indices):
            try:
                wavs_one, sr_one = generate([pos])
            except Exception as e:
                results["failed"].append((idx, f"Single retry error: {e}"))
                continue
            if wavs_one is None or len(wavs_one) != 1:
                results["failed"].append((idx, "Model returned no waveform for this line"))
                continue
            seconds += self._save_batch_wav(wavs_one[0], sr_one, idx, output_dir, results)
        return seconds

    def _espeech_batch_clone(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Batch ESpeech clone generation, grouped by speaker.

        Chunks sharing a speaker share one reference voice, so their text
        pieces go through the model together. Pieces are split into model
        calls by the same sub-batch settings as the Qwen batch paths.
        """
        import time

        results = {"completed": [], "failed": []}

        speaker_groups = {}
        for chunk in chunks:
            speaker_groups.setdefault(chunk.get("speaker", ""), []).append(chunk)

        engine = self._get_espeech()
        print(f"Batch [ESpeech]: {len(chunks)} clone chunks across {len(speaker_groups)} speaker(s)")

        for speaker, group in speaker_groups.items():
            indices = [c["index"] for c in group]
            output_paths = [os.path.join(output_dir, f"temp_batch_{idx}.wav") for idx in indices]
            try:
                ref_audio_path, ref_text = self._resolve_clone_refs(speaker, voice_config)
                voice_data = voice_config.get(speaker) or {}
                t_start = time.time()
                successes = engine.synthesize_batch(
                    texts=[c["text"] for c in group],
                    ref_audio_path=ref_audio_path,
                    ref_text=ref_text,
                    output_paths=output_paths,
                    seed=effective_seed(batch_seed, voice_data),
                    plan_sub_batches=self._build_sub_batches,
                )
                print(f"  Speaker '{speaker}': {len(group)} chunks in {time.time() - t_start:.1f}s")
                for idx, success in zip(indices, successes):
                    if success:
                        results["completed"].append(idx)
                    else:
                        results["failed"].append((idx, "ESpeech returned no audio (empty text?)"))
            except Exception as e:
                import traceback
                print(f"  Error generating ESpeech batch for '{speaker}': {e}")
                traceback.print_exc()
                for idx in indices:
                    results["failed"].append((idx, str(e)))
            self._clear_gpu_cache()
        return results

    def _local_batch_clone(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Batch generate clone voices, grouped by speaker.

        Chunks sharing the same speaker (same reference audio) are batched
        together through generate_voice_clone(text=[list], ...).
        Sub-batching by text length is applied within each speaker group.
        """
        import torch
        import time

        results = {"completed": [], "failed": []}

        # Group chunks by speaker
        speaker_groups = {}
        for chunk in chunks:
            speaker = chunk.get("speaker", "")
            speaker_groups.setdefault(speaker, []).append(chunk)

        model = self._init_local_clone()
        self._clear_gpu_cache()


        t_total_start = time.time()
        total_audio_duration = 0.0

        for speaker, group in speaker_groups.items():
            try:
                prompt = self._get_clone_prompt(speaker, voice_config)
            except Exception as e:
                print(f"  Error building clone prompt for '{speaker}': {e}")
                for chunk in group:
                    results["failed"].append((chunk["index"], str(e)))
                continue

            if self._warmup_needed:
                print("Running batch warmup generation...")
                self._warmup_model(model, voice_clone_prompt=prompt)
                self._warmup_needed = False

            seed = effective_seed(batch_seed, voice_config.get(speaker, {}))
            texts = [self._clone_tts_text(c["text"]) for c in group]
            instructs_raw = [c.get("instruct", "") for c in group]
            indices = [c["index"] for c in group]

            # Sort by text length for sub-batching efficiency
            sort_order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            texts = [texts[i] for i in sort_order]
            instructs_raw = [instructs_raw[i] for i in sort_order]
            indices = [indices[i] for i in sort_order]

            # Estimate max batch size from VRAM + clone prompt overhead
            clone_tokens = prompt[0].ref_code.shape[0] if prompt[0].ref_code is not None else 0
            ref_text_chars = len(prompt[0].ref_text) if prompt[0].ref_text else 0
            max_items = self._estimate_max_batch_size(
                model, clone_tokens, ref_text_chars, len(texts[-1]),
            )
            sub_batches = self._build_sub_batches(texts, max_items=max_items)

            print(f"Batch [clone] speaker='{speaker}': {len(texts)} chunks "
                  f"in {len(sub_batches)} sub-batch(es)")

            for sb_idx, (start, end) in enumerate(sub_batches):
                sb_texts = texts[start:end]
                sb_instructs = instructs_raw[start:end]
                sb_indices = indices[start:end]

                print(f"  Sub-batch {sb_idx+1}/{len(sub_batches)}: {len(sb_texts)} chunks "
                      f"({len(sb_texts[0])}-{len(sb_texts[-1])} chars/chunk)")

                try:
                    instructs, style = self._clone_instructs(sb_instructs, voice_config.get(speaker, {}))
                    instruct_ids = self._style_instruct_ids(model, instructs, style)

                    def generate(positions, sb_texts=sb_texts, instruct_ids=instruct_ids, prompt=prompt, seed=seed):
                        gen_extra = {}
                        if any(instruct_ids[p] is not None for p in positions):
                            gen_extra["instruct_ids"] = [instruct_ids[p] for p in positions]
                        if seed >= 0:
                            torch.manual_seed(seed)
                        return model.generate_voice_clone(
                            text=[sb_texts[p] for p in positions],
                            language=[self._language] * len(positions),
                            voice_clone_prompt=prompt,
                            non_streaming_mode=self._clone_non_streaming(),
                            max_new_tokens=self._max_new_tokens,
                            **gen_extra,
                        )

                    t_start = time.time()
                    sb_audio_duration = self._run_sub_batch(generate, sb_indices, output_dir, results)
                    gen_time = time.time() - t_start
                    total_audio_duration += sb_audio_duration
                    sb_rtf = sb_audio_duration / gen_time if gen_time > 0 else 0
                    print(f"  Sub-batch {sb_idx+1} done: {gen_time:.1f}s -> {sb_audio_duration:.1f}s audio ({sb_rtf:.2f}x RT)")

                except Exception as e:
                    print(f"  Sub-batch {sb_idx+1} failed: {e}")
                    for idx in sb_indices:
                        results["failed"].append((idx, f"Batch error: {e}"))

                self._clear_gpu_cache()

        total_time = time.time() - t_total_start
        rtf = total_audio_duration / total_time if total_time > 0 else 0
        print(f"Batch [clone] total: {total_time:.1f}s -> {total_audio_duration:.1f}s audio ({rtf:.2f}x real-time)")



        return results

    def _local_batch_lora(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Batch generate LoRA voices, grouped by adapter.

        Chunks sharing the same adapter are batched together through
        generate_voice_clone(text=[list], instruct_ids=[list], ...).
        Sub-batching by text length is applied within each adapter group.
        """
        import torch
        import time

        results = {"completed": [], "failed": []}
        root_dir = os.path.dirname(os.path.dirname(__file__))

        # CLAUDE CODE: Group chunks by (adapter_path, seed). Several speakers can share
        # one adapter; they batch together unless their seeds differ, because the seed
        # is set once per generate call. Styles are applied per chunk below.
        adapter_groups = {}  # (adapter_path, seed) -> [chunks]
        for chunk in chunks:
            speaker = chunk.get("speaker", "")
            voice_data = voice_config.get(speaker, {})
            adapter_path = voice_data.get("adapter_path", "")

            if not adapter_path:
                results["failed"].append((chunk["index"], "No adapter_path"))
                continue

            if not os.path.isabs(adapter_path):
                adapter_path = os.path.join(root_dir, adapter_path)

            seed = effective_seed(batch_seed, voice_data)
            adapter_groups.setdefault((adapter_path, seed), []).append(chunk)

        self._clear_gpu_cache()


        t_total_start = time.time()
        total_audio_duration = 0.0

        for (adapter_path, seed), group in adapter_groups.items():
            if not os.path.isdir(adapter_path):
                print(f"  Error: adapter path not found: {adapter_path}")
                for chunk in group:
                    results["failed"].append((chunk["index"], f"Adapter not found: {adapter_path}"))
                continue

            # Load adapter and build/get clone prompt
            try:
                ref_wav_path = os.path.join(adapter_path, "ref_sample.wav")
                meta_path = os.path.join(adapter_path, "training_meta.json")
                if not os.path.exists(ref_wav_path) or not os.path.exists(meta_path):
                    raise FileNotFoundError(f"Missing ref_sample.wav or training_meta.json in {adapter_path}")

                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                ref_text = meta.get("ref_sample_text", "")
                if not ref_text:
                    raise ValueError("ref_sample_text missing from training_meta.json")

                model = self._init_local_lora(adapter_path)

                if adapter_path not in self._lora_prompt_cache:
                    audio_array, sample_rate = sf.read(ref_wav_path)
                    if audio_array.ndim > 1:
                        audio_array = audio_array.mean(axis=1)
                    print(f"Creating clone prompt for LoRA adapter...")
                    prompt = model.create_voice_clone_prompt(
                        ref_audio=(audio_array, sample_rate),
                        ref_text=ref_text,
                        x_vector_only_mode=True,
                    )
                    self._lora_prompt_cache[adapter_path] = prompt
                    print(f"Clone prompt cached for LoRA adapter.")

                prompt = self._lora_prompt_cache[adapter_path]
            except Exception as e:
                print(f"  Error loading LoRA adapter {os.path.basename(adapter_path)}: {e}")
                for chunk in group:
                    results["failed"].append((chunk["index"], str(e)))
                continue

            if self._warmup_needed:
                print("Running batch warmup generation...")
                self._warmup_model(model, voice_clone_prompt=prompt)
                self._warmup_needed = False

            texts = [c["text"] for c in group]
            # Each line's instruct followed by its own speaker's character_style.
            instructs_raw = [
                f"{(c.get('instruct', '') or '').strip()} "
                f"{self._character_style(voice_config.get(c.get('speaker', ''), {}))}".strip()
                for c in group
            ]
            indices = [c["index"] for c in group]

            # Sort by text length
            sort_order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            texts = [texts[i] for i in sort_order]
            instructs_raw = [instructs_raw[i] for i in sort_order]
            indices = [indices[i] for i in sort_order]

            # Estimate max batch size from VRAM + clone prompt overhead
            clone_tokens = prompt[0].ref_code.shape[0] if prompt[0].ref_code is not None else 0
            ref_text_chars = len(prompt[0].ref_text) if prompt[0].ref_text else 0
            max_items = self._estimate_max_batch_size(
                model, clone_tokens, ref_text_chars, len(texts[-1]),
            )
            sub_batches = self._build_sub_batches(texts, max_items=max_items)

            print(f"Batch [lora] adapter='{os.path.basename(adapter_path)}': {len(texts)} chunks "
                  f"in {len(sub_batches)} sub-batch(es)")

            for sb_idx, (start, end) in enumerate(sub_batches):
                sb_texts = texts[start:end]
                sb_instructs = instructs_raw[start:end]
                sb_indices = indices[start:end]

                print(f"  Sub-batch {sb_idx+1}/{len(sub_batches)}: {len(sb_texts)} chunks "
                      f"({len(sb_texts[0])}-{len(sb_texts[-1])} chars/chunk)")

                try:
                    # Build instruct_ids list for this sub-batch
                    instruct_ids = self._style_instruct_ids(model, sb_instructs, "")

                    def generate(positions, sb_texts=sb_texts, instruct_ids=instruct_ids, prompt=prompt, seed=seed):
                        gen_extra = {}
                        if any(instruct_ids[p] is not None for p in positions):
                            gen_extra["instruct_ids"] = [instruct_ids[p] for p in positions]
                        if seed >= 0:
                            torch.manual_seed(seed)
                        return model.generate_voice_clone(
                            text=[sb_texts[p] for p in positions],
                            voice_clone_prompt=prompt,
                            non_streaming_mode=True,
                            max_new_tokens=self._max_new_tokens,
                            **gen_extra,
                        )

                    t_start = time.time()
                    sb_audio_duration = self._run_sub_batch(generate, sb_indices, output_dir, results)
                    gen_time = time.time() - t_start
                    total_audio_duration += sb_audio_duration
                    sb_rtf = sb_audio_duration / gen_time if gen_time > 0 else 0
                    print(f"  Sub-batch {sb_idx+1} done: {gen_time:.1f}s -> {sb_audio_duration:.1f}s audio ({sb_rtf:.2f}x RT)")

                except Exception as e:
                    print(f"  Sub-batch {sb_idx+1} failed: {e}")
                    for idx in sb_indices:
                        results["failed"].append((idx, f"Batch error: {e}"))

                self._clear_gpu_cache()

        total_time = time.time() - t_total_start
        rtf = total_audio_duration / total_time if total_time > 0 else 0
        print(f"Batch [lora] total: {total_time:.1f}s -> {total_audio_duration:.1f}s audio ({rtf:.2f}x real-time)")



        return results

    # ── External backend methods ─────────────────────────────────

    def _external_generate_custom(self, text, instruct_text, speaker, voice_config, output_path):
        """Generate custom voice audio via external Gradio server."""
        try:
            voice_data = voice_config.get(speaker)
            if not voice_data:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                return False

            voice = voice_data.get("voice", "Ryan")
            default_style = voice_data.get("default_style", "")
            seed = int(voice_data.get("seed", -1))

            instruct = instruct_text if instruct_text else (default_style if default_style else "neutral")

            print(f"TTS [external] generating with instruct='{instruct}' for text='{text[:50]}...'")

            client = self._init_external()

            result = client.predict(
                text=text,
                language=self._language,
                speaker=voice,
                instruct=instruct,
                model_size="1.7B",
                seed=seed,
                api_name="/generate_custom_voice"
            )

            generated_audio_filepath = result[0]
            if not generated_audio_filepath or not os.path.exists(generated_audio_filepath):
                print(f"Error: No audio file generated for: '{text[:50]}...'")
                return False

            if os.path.getsize(generated_audio_filepath) == 0:
                print(f"Error: Generated audio file is empty for: '{text[:50]}...'")
                return False

            shutil.copy(generated_audio_filepath, output_path)
            return True

        except Exception as e:
            import traceback
            print(f"Error generating custom voice for '{speaker}': {e}")
            traceback.print_exc()
            return False

    def _external_generate_clone(self, text, speaker, voice_config, output_path):
        """Generate voice-cloned audio via external Gradio server."""
        try:
            from gradio_client import handle_file

            voice_data = voice_config.get(speaker)
            if not voice_data:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                return False

            ref_audio = voice_data.get("ref_audio")
            ref_text = voice_data.get("ref_text")
            seed = int(voice_data.get("seed", -1))

            if not ref_audio or not ref_text:
                print(f"Warning: Clone voice for '{speaker}' missing ref_audio or ref_text. Skipping.")
                return False

            # Resolve relative paths against project root
            if not os.path.isabs(ref_audio):
                root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                ref_audio = os.path.join(root_dir, ref_audio)

            if not os.path.exists(ref_audio):
                print(f"Warning: Reference audio not found for '{speaker}': {ref_audio}")
                return False

            client = self._init_external()

            result = client.predict(
                handle_file(ref_audio),
                ref_text,
                text,
                self._language,
                False,       # use_xvector_only
                "1.7B",
                200,         # max_chunk_chars
                0,           # chunk_gap
                seed,
                api_name="/generate_voice_clone"
            )

            generated_audio_filepath = result[0]
            if not generated_audio_filepath or not os.path.exists(generated_audio_filepath):
                print(f"Error: No audio file generated for: '{text[:50]}...'")
                return False

            if os.path.getsize(generated_audio_filepath) == 0:
                print(f"Error: Generated audio file is empty for: '{text[:50]}...'")
                return False

            shutil.copy(generated_audio_filepath, output_path)
            return True

        except Exception as e:
            import traceback
            print(f"Error generating clone voice for '{speaker}': {e}")
            traceback.print_exc()
            return False

    def _sequential_custom(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Sequential custom voice generation for external mode (no native batch)."""
        results = {"completed": [], "failed": []}

        for chunk in chunks:
            idx = chunk["index"]
            output_path = os.path.join(output_dir, f"temp_batch_{idx}.wav")
            try:
                success = self.generate_custom_voice(
                    chunk.get("text", ""),
                    chunk.get("instruct", ""),
                    chunk.get("speaker", ""),
                    voice_config,
                    output_path,
                )
                if success:
                    results["completed"].append(idx)
                    print(f"Batch chunk {idx} saved: {os.path.getsize(output_path)} bytes")
                else:
                    results["failed"].append((idx, "Custom voice generation failed"))
            except Exception as e:
                results["failed"].append((idx, str(e)))

        return results

    # ── Utility ──────────────────────────────────────────────────

    @staticmethod
    def _save_wav(audio_array, sample_rate, output_path):
        """Save a numpy audio array as a WAV file."""
        # Ensure numpy array
        if not isinstance(audio_array, np.ndarray):
            audio_array = np.array(audio_array)
        # Flatten if needed
        if audio_array.ndim > 1:
            audio_array = audio_array.flatten()
        sf.write(output_path, audio_array, sample_rate)
