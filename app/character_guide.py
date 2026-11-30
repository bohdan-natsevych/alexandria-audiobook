"""Character guide: read the whole book in large sections before the script is
written, and list every character with the other ways the text refers to them.

Script chunks are small (the model must write each one back as JSON), so on its
own a chunk cannot know that "девочка" in chapter 1 is the Меехала named in
chapter 3. The guide is built from the whole book first and then given to every
chunk, so speaker labels are right and spelled the same way from the start.

Sections are read in order; each pass gets the guide so far and returns an
updated one, so long books work in several passes. Progress is saved after each
section and reused when the run is resumed.
"""
import hashlib
import json
import math
import os

import openai

GUIDE_PATH = os.path.join("..", "character_guide.json")

GUIDE_PROMPT = """You are preparing a character guide that will help turn a book into an audiobook script.
Read the BOOK SECTION and return ONLY the CHANGES to the CURRENT GUIDE.

Return ONLY a JSON array, most important characters first. One object per character who speaks or might speak:
{"label": "...", "also_called": ["..."], "gender": "male|female|unknown", "about": "...", "replaces": ["..."]}

Include only:
- NEW characters who are not in the CURRENT GUIDE yet;
- characters from the CURRENT GUIDE whose entry this section changes (more ways the text refers to them, a revealed name, a correction). Return the complete updated entry under the same label.
Do NOT repeat characters that stay the same. If nothing changes, return [].

- "label": the name the book uses most often for this person (e.g. ЛИДИЯ, not a full formal name), in UPPERCASE, in the book's alphabet (a Russian book gives e.g. КЕННЕТ; never transliterate). If the name is never given, a short generic label in the book's language (e.g. БУРГОМИСТР).
- "also_called": other ways the text refers to this person, copied exactly as written in the book: full names, surnames, titles, ranks, roles, nicknames, descriptions (e.g. "лейтенант", "девочка", "малышка"). Only words that really refer to this person.
- "about": at most 15 English words: role, relationships, traits that help recognise who is speaking. Refer to other characters by their labels.
- "replaces": labels from the CURRENT GUIDE that turn out to be this same person, e.g. when the text shows that ДЕВОЧКА is МЕЕХАЛА, return МЕЕХАЛА with "replaces": ["ДЕВОЧКА"]. Leave it out otherwise.
- Do not include the narrator.

CURRENT GUIDE:
{guide}

BOOK SECTION ({part}):
{section}"""


def _fingerprint(book_content, section_chars):
    # Bump the version when GUIDE_PROMPT changes, so an old guide is rebuilt.
    return hashlib.sha256(f"guide-v2\n{section_chars}\n{book_content}".encode("utf-8")).hexdigest()


def _load_progress(fingerprint):
    if not os.path.exists(GUIDE_PATH):
        return 0, []
    try:
        with open(GUIDE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        print(f"Warning: ignoring unreadable character guide ({e})")
        return 0, []
    if data.get("fingerprint") != fingerprint:
        print("Ignoring character guide from a different book or section size.")
        return 0, []
    return int(data.get("sections_done", 0)), list(data.get("guide", []))


def _save_progress(fingerprint, sections_done, total_sections, guide):
    tmp = GUIDE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"fingerprint": fingerprint, "sections_done": sections_done,
                   "total_sections": total_sections, "guide": guide}, f, indent=2, ensure_ascii=False)
    os.replace(tmp, GUIDE_PATH)


def _normalize(raw):
    """Validate the model's changes: upper-case labels, merge duplicate labels.
    Returns a list (possibly empty), or None if the reply is not a list."""
    if not isinstance(raw, list):
        return None
    merged = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip().upper()
        if not label or label == "NARRATOR":
            continue
        entry = merged.setdefault(label, {"label": label, "also_called": [], "gender": "unknown",
                                          "about": "", "replaces": []})
        _add_aliases(entry, item.get("also_called") or [])
        gender = str(item.get("gender") or "").strip().lower()
        if gender in ("male", "female"):
            entry["gender"] = gender
        about = str(item.get("about") or "").strip()
        if about and len(about) > len(entry["about"]):
            entry["about"] = about
        for old in item.get("replaces") or []:
            old = str(old).strip().upper()
            if old and old != label and old not in entry["replaces"]:
                entry["replaces"].append(old)
    return list(merged.values())


def _add_aliases(entry, aliases):
    for alias in aliases:
        alias = str(alias).strip()
        if alias and alias.upper() != entry["label"] and alias not in entry["also_called"]:
            entry["also_called"].append(alias)


def _merge_changes(guide, changes):
    """Apply one section's changes to the guide. Returns (guide, counts).

    A changed character replaces its entry but keeps the old "also called"
    words; "replaces" folds other entries (e.g. ДЕВОЧКА) into this one and
    keeps their label as an "also called" word.
    """
    guide = [dict(e, also_called=list(e.get("also_called", []))) for e in guide]
    counts = {"new": 0, "updated": 0, "merged": 0}
    for change in changes:
        label = change["label"]
        labels = [e["label"] for e in guide]
        absorbed = [e for e in guide if e["label"] in change["replaces"]]
        previous = next((e for e in guide if e["label"] == label), None)

        entry = {"label": label, "also_called": [], "gender": change["gender"], "about": change["about"]}
        for old in ([previous] if previous else []) + absorbed:
            _add_aliases(entry, old.get("also_called", []))
            if old["label"] != label:
                _add_aliases(entry, [old["label"].lower()])
            if entry["gender"] == "unknown":
                entry["gender"] = old.get("gender", "unknown")
            if not entry["about"]:
                entry["about"] = old.get("about", "")
        _add_aliases(entry, change["also_called"])

        # Keep the position of the existing (or first absorbed) entry; new ones go last.
        anchor = previous or (absorbed[0] if absorbed else None)
        position = labels.index(anchor["label"]) if anchor else len(guide)
        gone = {label} | {e["label"] for e in absorbed}
        before = [e for e in guide[:position] if e["label"] not in gone]
        after = [e for e in guide[position:] if e["label"] not in gone]
        guide = before + [entry] + after

        counts["merged"] += len(absorbed)
        if previous:
            counts["updated"] += 1
        elif not absorbed:
            counts["new"] += 1
    return guide, counts


def build_character_guide(client, model_name, book_content, split_into_chunks, repair_json_array,
                          clean_json_string, section_chars=110000, max_tokens=8192, max_retries=2):
    """Return the character guide (list of dicts), building or resuming it as needed."""
    # Balanced sections: e.g. a 150k-char book with 110k sections gives 2 x ~75k, not 110k + 40k.
    n_sections = max(1, math.ceil(len(book_content) / section_chars))
    sections = split_into_chunks(book_content, max_size=math.ceil(len(book_content) / n_sections) + 2000)
    fingerprint = _fingerprint(book_content, section_chars)
    done, guide = _load_progress(fingerprint)
    if done >= len(sections):
        print(f"Using saved character guide ({len(guide)} characters).")
        return guide
    if done:
        print(f"Resuming character guide: {done}/{len(sections)} sections already read.")
    print(f"Building character guide from the whole book: {len(sections)} section(s) of up to "
          f"{max(len(s) for s in sections)} chars.")

    for i, section in enumerate(sections, 1):
        if i <= done:
            continue
        print(f"Reading section {i}/{len(sections)} for the character guide ({len(section)} chars)...")
        prompt = (GUIDE_PROMPT
                  .replace("{guide}", json.dumps(guide, ensure_ascii=False) if guide else "[] (none yet)")
                  .replace("{part}", f"part {i} of {len(sections)}")
                  .replace("{section}", section))
        changes = None
        for attempt in range(max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "system", "content": "You produce concise JSON only."},
                              {"role": "user", "content": prompt}],
                    temperature=0.2, top_p=0.8, max_tokens=max_tokens,
                    extra_body={"top_k": 20},
                )
            except openai.BadRequestError as e:
                print(f"  ERROR: the LLM server rejected the section ({e}).")
                print("  The section is probably larger than the server's context window. Raise the "
                      "server context (LLM_CONTEXT in the local notebook, cell 1; 49152 fits 110000-char "
                      "sections) or lower Character Guide Section in Setup -> Prompt Settings "
                      "(generation.character_guide_section_chars in config.json; 0 = off).")
                print("  Continuing without the rest of the character guide.")
                return guide
            except (openai.APIConnectionError, openai.APITimeoutError):
                raise
            except Exception as e:
                print(f"  Guide request failed (attempt {attempt + 1}): {e}")
                continue
            choice = response.choices[0]
            usage = getattr(response, "usage", None)
            if usage:
                print(f"  finish_reason={choice.finish_reason} | tokens: prompt={usage.prompt_tokens} "
                      f"completion={usage.completion_tokens}")
            if choice.finish_reason == "length":
                print(f"  Guide reply was cut off at max_tokens={max_tokens} (attempt {attempt + 1}).")
                continue
            json_text = clean_json_string(choice.message.content or "")
            if json_text and "".join(json_text.split()) == "[]":
                changes = []  # nothing new in this section
            else:
                changes = _normalize(repair_json_array(json_text))
            if changes is not None:
                break
            print(f"  Could not read the guide reply as JSON (attempt {attempt + 1}).")
        if changes is not None:
            guide, counts = _merge_changes(guide, changes)
            print(f"  Section {i}: {counts['new']} new, {counts['updated']} updated, "
                  f"{counts['merged']} merged into a named character; guide now has {len(guide)}.")
        else:
            print(f"  WARNING: section {i} could not be added to the character guide; keeping the guide so far.")
        _save_progress(fingerprint, i, len(sections), guide)

    print(f"Character guide: {len(guide)} characters: {', '.join(e['label'] for e in guide)}")
    return guide


def format_guide_for_chunk(guide):
    """The whole guide as prompt lines, one per character, most important first."""
    lines = []
    for e in guide or []:
        text = f"- {e['label']} ({e.get('gender', 'unknown')})"
        aliases = ", ".join(e.get("also_called", []))
        if aliases:
            text += f"; also called: {aliases}"
        if e.get("about"):
            text += f" — {e['about']}"
        lines.append(text)
    return "\n".join(lines)
