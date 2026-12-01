"""Russian stress marks for the TTS copy of a line (Qwen Russian Stress model).

The Qwen Russian Stress model reads the combining acute U+0301 placed after a
stressed vowel ("замо́к") and reads unmarked words by its own judgement. Each
line sent to it is prepared here:

1. RUAccent (full: yo restoration, homograph resolution, dictionary and neural
   stress) runs on the line, with Title-case words lowercased first because
   RUAccent stresses capitalised words worse.
2. Its "+" before a stressed vowel becomes U+0301 after that vowel, and its
   restored "ё" is copied into the line. Only stress and "ё" are taken from
   RUAccent: the line keeps its own letters' case, punctuation and spacing.
3. A word that already carries U+0301 in the text (author-supplied stress) is
   left exactly as written.
4. Approved pronunciations (pronunciations.json in the repo root, e.g.
   {"Кеннет": "Ке́ннет"}) replace RUAccent's choice for those word forms.

Only the copy sent to the TTS model changes; the book, script and chunks keep
the original text.
"""
import difflib
import json
import os
import re
import threading

ACUTE = "́"
VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
# Bump when the preparation changes, so rendered clips are marked out of date.
PREP_VERSION = "ru-stress-v1"
PRONUNCIATIONS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "pronunciations.json")

_WORD = re.compile(r"[А-Яа-яЁё][А-Яа-яЁё́]*")
_RUACCENT_WORD = re.compile(r"[+А-Яа-яЁё]+")
_TITLE_WORD = re.compile(r"\b[А-ЯЁ][а-яё]+\b")

_lock = threading.Lock()
_accentizer = None
_overrides_cache = (None, {})


def _key(word):
    """Matching key of a word: lower case, no stress marks, ё as е."""
    return word.replace(ACUTE, "").replace("+", "").lower().replace("ё", "е")


def _parse_marked(word):
    """(letters, set of stressed letter indexes) from a word marked with U+0301
    after the vowel or "+" before it."""
    letters, stressed = [], set()
    plus = False
    for ch in word:
        if ch == "+":
            plus = True
        elif ch == ACUTE:
            if letters:
                stressed.add(len(letters) - 1)
        else:
            if plus:
                stressed.add(len(letters))
                plus = False
            letters.append(ch)
    return "".join(letters), stressed


def _apply(original, marked):
    """`original` with the "ё" letters and stress of `marked` (same word, any
    case), keeping original's case. A stress on "ё" is dropped: "ё" is always
    stressed."""
    letters, stressed = _parse_marked(marked)
    out = []
    for i, ch in enumerate(original):
        source = letters[i] if i < len(letters) else ch
        if source.lower() == "ё" and ch.lower() == "е":
            ch = "Ё" if ch.isupper() else "ё"
        out.append(ch)
        if i in stressed and ch in VOWELS and ch.lower() != "ё":
            out.append(ACUTE)
    return "".join(out)


def load_overrides(path=PRONUNCIATIONS_PATH):
    """Approved pronunciations as {key: marked word}; reread when the file changes.

    The file maps a word form to its stressed form, e.g. {"Кеннет": "Ке́ннет",
    "Кеннету": "Ке+ннету"}; stress is U+0301 after or "+" before the vowel.
    Entries whose letters do not match their key are ignored with a warning.
    """
    global _overrides_cache
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return {}
    if _overrides_cache[0] == (path, mtime):
        return _overrides_cache[1]
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError) as e:
        print(f"Warning: ignoring unreadable {path} ({e})")
        return {}
    overrides = {}
    for word, marked in (raw or {}).items():
        letters, stressed = _parse_marked(str(marked))
        if _key(word) != _key(letters) or any(letters[i] not in VOWELS for i in stressed):
            print(f"Warning: pronunciations.json: '{marked}' is not a stressed form of '{word}' "
                  f"(mark the vowel: U+0301 after it or '+' before it); ignored")
            continue
        overrides[_key(word)] = str(marked)
    _overrides_cache = ((path, mtime), overrides)
    return overrides


def relevant_overrides(text, overrides):
    """The approved pronunciations that apply to words of `text` (for render signatures)."""
    return {k: overrides[k] for k in sorted({_key(w) for w in _WORD.findall(text or "")}) if k in overrides}


def _get_accentizer():
    global _accentizer
    if _accentizer is None:
        from ruaccent import RUAccent
        print("Loading RUAccent (stress and yo restoration)...")
        accentizer = RUAccent()
        accentizer.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)
        _accentizer = accentizer
    return _accentizer


def prepare(text, overrides=None, accentize=None):
    """The TTS copy of `text` with stress marks and restored "ё" (see module doc).

    accentize(text) -> RUAccent-style text; defaults to the loaded RUAccent.
    """
    if not text or not _WORD.search(text):
        return text
    if overrides is None:
        overrides = load_overrides()
    if accentize is None:
        with _lock:
            accentizer = _get_accentizer()
            accented = accentizer.process_all(_TITLE_WORD.sub(lambda m: m.group(0).lower(), text))
    else:
        accented = accentize(_TITLE_WORD.sub(lambda m: m.group(0).lower(), text))

    words = list(_WORD.finditer(text))
    proposed = _RUACCENT_WORD.findall(accented or "")
    # RUAccent drops some characters (e.g. U+0301, "...") and moves spaces, so
    # its words are matched to the line's words by their letters, in order.
    matcher = difflib.SequenceMatcher(None, [_key(m.group(0)) for m in words],
                                      [_key(w) for w in proposed], autojunk=False)
    from_ruaccent = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            from_ruaccent[block.a + k] = proposed[block.b + k]

    out, pos = [], 0
    for i, m in enumerate(words):
        word = m.group(0)
        out.append(text[pos:m.start()])
        if ACUTE in word:
            out.append(word)                                    # author-supplied stress
        elif _key(word) in overrides:
            out.append(_apply(word, overrides[_key(word)]))     # approved pronunciation
        elif i in from_ruaccent:
            out.append(_apply(word, from_ruaccent[i]))
        else:
            out.append(word)
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)
