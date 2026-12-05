"""Scene breaks and headings of a book, kept as non-spoken structure records.

They are found in the book text before any LLM call and never pass through
the LLM, so they cannot be dropped or merged into narration. In the script
they are entries with a "structure" key:

  {"speaker": "", "text": "", "instruct": "", "structure": "scene_break"}
  {"speaker": "NARRATOR", "text": "<heading>", "instruct": "...", "structure": "heading"}

A scene break is not spoken; the chunk before it gets "scene_break_after" and
a longer pause. A heading is spoken as its own chunk with "heading": true and
starts an M4B chapter.
"""
import re

SCENE_BREAK = "scene_break"
HEADING = "heading"
HEADING_INSTRUCT = "Professional audiobook narration, neutral and even."

# A line made only of three or more *, #, ~, =, -, en/em dashes, bullets or
# underscores (spaces allowed), or the asterism character.
_SCENE_BREAK_RE = re.compile(r"^(?:[*#~=_\-–—•·]\s*){3,}$|^⁂$")

_HEADING_WORDS = (
    "chapter", "part", "book", "volume", "prologue", "epilogue", "introduction",
    "conclusion", "interlude", "afterword", "foreword", "preface", "act",
    "глава", "часть", "книга", "том", "пролог", "эпилог", "интермедия", "интерлюдия",
    "предисловие", "послесловие", "вступление", "заключение",
)
# "<heading word> [anything]" or a bare chapter number / Roman numeral, e.g.
# "Chapter 3", "Part Two: The Road", "12", "IV.". Optional markdown "#" prefix.
_HEADING_RE = re.compile(
    r"^(?:#+\s*)?(?:(?:" + "|".join(_HEADING_WORDS) + r")(?:\s+\S.*)?|\d{1,3}\.?|(?-i:[IVXLCDM]{1,7})\.?)$",
    re.IGNORECASE,
)
_HEADING_MAX_CHARS = 80


def is_scene_break(line):
    return bool(_SCENE_BREAK_RE.match(line.strip()))


def heading_text(line):
    """The heading on `line` (markdown "#" removed), or None if it is not a heading.

    A heading is one short line that does not end like a sentence, so prose such
    as "Part of the crowd left." is not taken for one.
    """
    line = line.strip()
    if not line or len(line) > _HEADING_MAX_CHARS or line[0] in "-–—\"'«":
        return None
    if not _HEADING_RE.match(line):
        return None
    body = line.lstrip("#").strip()
    if body[-1] in "!?,;:…" or (body.endswith(".") and not re.match(r"^(?:\d{1,3}|[IVXLCDM]{1,7})\.$", body)):
        return None
    return body


def split_book(text):
    """Split a book into ("text", str), ("scene_break", None) and ("heading", str) parts, in order."""
    parts = []
    lines = []

    def flush():
        segment = "\n".join(lines).strip()
        if segment:
            parts.append(("text", segment))
        lines.clear()

    for line in str(text or "").splitlines():
        if is_scene_break(line):
            flush()
            parts.append((SCENE_BREAK, None))
            continue
        heading = heading_text(line)
        if heading is not None:
            flush()
            parts.append((HEADING, heading))
            continue
        lines.append(line)
    flush()
    return parts


def structure_entry(kind, text=None, speaker="NARRATOR"):
    """Script entry for a structure record; `speaker` reads the heading."""
    if kind == SCENE_BREAK:
        return {"speaker": "", "text": "", "instruct": "", "structure": SCENE_BREAK}
    return {"speaker": speaker, "text": text, "instruct": HEADING_INSTRUCT, "structure": HEADING}


def is_structure(entry):
    return isinstance(entry, dict) and entry.get("structure") in (SCENE_BREAK, HEADING)
