#!/usr/bin/env python3
"""Generate src/core/locales.inc from third_party/larp/locales/*.json.

Checks what larp-core's build.rs and its catalog test check, and stops before
writing anything if a catalog fails: duplicate JSON keys, unknown fields, an
empty tag or name, a tag or alias used twice (ASCII case ignored), a message key
that is not dotted lowercase, a key set that differs from English's, and a
translation whose placeholders differ from the English text's.

The output is the same bytes on every platform: C++ literals with every byte
outside printable ASCII written as a three-digit octal escape (which, unlike a
hex escape, cannot run into the character after it), and LF line endings.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "third_party" / "larp" / "locales"
OUT_FILE = ROOT / "src" / "core" / "locales.inc"

KEY_PART = re.compile(r"[a-z0-9_]+")


def c_str(s: str) -> str:
    """`s` as a C++ string literal, UTF-8, escaped byte by byte."""
    out = ['"']
    after_escape = False
    for b in s.encode("utf-8"):
        # A digit right after an octal escape is escaped too: it would not be
        # read into the escape (three digits at most), but MSVC warns (C4125).
        if after_escape and 0x30 <= b <= 0x39:
            out.append(f"\\{b:03o}")
            continue
        after_escape = False
        if b == 0x22:
            out.append('\\"')
        elif b == 0x5C:
            out.append("\\\\")
        elif 0x20 <= b <= 0x7E:
            out.append(chr(b))
        else:
            out.append(f"\\{b:03o}")
            after_escape = True
    out.append('"')
    return "".join(out)


def ascii_lower(s: str) -> str:
    """What Rust's `eq_ignore_ascii_case` compares."""
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


def no_duplicates(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def placeholders(text: str) -> set:
    """The `{...}` tokens of a text, as the Rust catalog test reads them."""
    found = set()
    rest = text
    while "{" in rest:
        after_open = rest.split("{", 1)[1]
        if "}" not in after_open:
            break
        token, rest = after_open.split("}", 1)
        found.add(token)
    return found


def load(path: Path) -> dict:
    text = path.read_bytes().decode("utf-8")
    if text.startswith("﻿"):
        text = text[1:]
    data = json.loads(text, object_pairs_hook=no_duplicates)
    unknown = set(data) - {"tag", "name", "aliases", "messages"}
    if unknown:
        raise ValueError(f"unknown top-level field {sorted(unknown)[0]!r}")
    for field in ("tag", "name", "messages"):
        if field not in data:
            raise ValueError(f"missing {field!r}")
    if not isinstance(data["tag"], str) or not isinstance(data["name"], str):
        raise ValueError("tag and name must be strings")
    aliases = data.get("aliases", [])
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise ValueError("aliases must be an array of strings")
    messages = data["messages"]
    if not isinstance(messages, dict) or not all(isinstance(v, str) for v in messages.values()):
        raise ValueError("messages must be an object of strings")
    return data


def check(locales: list) -> list:
    """Every problem with the catalogs, as `file: problem` lines."""
    problems = []
    english = next((loc for _, loc in locales if loc["tag"] == "en"), None)
    if english is None:
        return ["missing English catalog"]
    seen_ids = []
    for path, loc in locales:
        where = path.name
        if not loc["tag"].strip() or not loc["name"].strip():
            problems.append(f"{where}: missing language tag or name")
        for ident in [loc["tag"], *loc.get("aliases", [])]:
            if any(ascii_lower(prev) == ascii_lower(ident) for prev in seen_ids):
                problems.append(f"{where}: duplicate locale tag or alias {ident!r}")
            seen_ids.append(ident)
        for key, text in loc["messages"].items():
            if "." not in key or not all(KEY_PART.fullmatch(part) for part in key.split(".")):
                problems.append(f"{where}: invalid message key {key!r}")
            if key not in english["messages"]:
                problems.append(f"{where}: message key {key!r} has no English text")
            elif placeholders(text) != placeholders(english["messages"][key]):
                problems.append(f"{where}: placeholder mismatch on {key!r}")
        missing = sorted(set(english["messages"]) - set(loc["messages"]))
        for key in missing:
            problems.append(f"{where}: must translate every English key: {key!r} missing")
    return problems


def render(locales: list) -> str:
    english_idx = next(i for i, (_, d) in enumerate(locales) if d["tag"] == "en")
    lines = [
        "// Generated by tools/i18n-locales.py from third_party/larp/locales/*.json.",
        "// Do not edit by hand.",
        "",
    ]
    for i, (_, loc) in enumerate(locales):
        aliases = loc.get("aliases", [])
        if aliases:
            lines.append(f"constexpr std::string_view kAliases_{i}[] = {{")
            for a in aliases:
                lines.append(f"    {c_str(a)},")
            lines.append("};")
        # Byte order, as Rust's BTreeMap<String, _> and the binary search want.
        msgs = sorted(loc["messages"].items(), key=lambda kv: kv[0].encode("utf-8"))
        lines.append(f"constexpr MessageEntry kMessages_{i}[] = {{")
        for k, v in msgs:
            lines.append(f"    {{{c_str(k)}, {c_str(v)}}},")
        lines.append("};")
        lines.append("")

    lines.append(f"constexpr usize kEnglishIndex = {english_idx};")
    lines.append("constexpr Catalog kCatalogs[] = {")
    for i, (_, loc) in enumerate(locales):
        aliases = loc.get("aliases", [])
        alias_span = f"kAliases_{i}" if aliases else "std::span<const std::string_view>{}"
        lines.append(f"    {{{c_str(loc['tag'])}, {c_str(loc['name'])}, {alias_span}, kMessages_{i}}},")
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    locales = []
    for path in sorted(SRC_DIR.glob("*.json")):
        try:
            locales.append((path, load(path)))
        except (ValueError, UnicodeDecodeError) as e:
            print(f"{path.name}: {e}", file=sys.stderr)
            return 1
    # build.rs keeps the files' order (sorted by path); the catalogs are indexed in that order.
    problems = check(locales)
    if problems:
        for p in problems:
            print(p, file=sys.stderr)
        return 1
    text = render(locales)
    OUT_FILE.write_bytes(text.encode("utf-8"))
    english_idx = next(i for i, (_, d) in enumerate(locales) if d["tag"] == "en")
    print(f"Wrote {OUT_FILE} ({len(locales)} locales, english index {english_idx})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
