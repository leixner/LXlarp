#!/usr/bin/env python3
"""Tests of tools/i18n-locales.py: its C++ literals and its catalog checks.

Run directly (`python tools/i18n-locales-test.py`); ctest runs it when Python 3
is found.
"""
import importlib.util
import re
import sys

sys.dont_write_bytecode = True
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("i18n_locales", HERE / "i18n-locales.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

SIMPLE = {'"': 0x22, "\\": 0x5C, "n": 0x0A, "r": 0x0D, "t": 0x09, "'": 0x27, "?": 0x3F}


def decode(literal: str) -> bytes:
    """The bytes a C++ compiler makes of one ordinary string literal."""
    if not (literal.startswith('"') and literal.endswith('"')) or len(literal) < 2:
        raise ValueError(f"not one literal: {literal!r}")
    body, out, i = literal[1:-1], bytearray(), 0
    while i < len(body):
        c = body[i]
        if c == '"':
            raise ValueError(f"unescaped quote ends the literal early: {literal!r}")
        if c != "\\":
            out += c.encode("utf-8")
            i += 1
            continue
        nxt = body[i + 1]
        if nxt in SIMPLE:
            out.append(SIMPLE[nxt])
            i += 2
        elif nxt in "01234567":
            digits = re.match(r"[0-7]{1,3}", body[i + 1:]).group(0)
            out.append(int(digits, 8))
            i += 1 + len(digits)
        elif nxt == "x":
            digits = re.match(r"[0-9a-fA-F]+", body[i + 2:]).group(0)
            value = int(digits, 16)
            if value > 0xFF:
                raise ValueError(f"hex escape runs on: {literal!r}")
            out.append(value)
            i += 2 + len(digits)
        else:
            raise ValueError(f"unknown escape \\{nxt}")
    return bytes(out)


def catalog(tag, messages, aliases=()):
    return (Path(f"{tag}.json"), {"tag": tag, "name": tag.upper(), "aliases": list(aliases), "messages": messages})


class Literals(unittest.TestCase):
    def round_trip(self, text):
        literal = gen.c_str(text)
        self.assertEqual(decode(literal), text.encode("utf-8"), literal)
        self.assertNotIn("\n", literal)

    def test_trailing_quote(self):
        self.round_trip('say "hi"')
        self.round_trip('"')
        self.round_trip('""')

    def test_backslash(self):
        self.round_trip("C:\\larp\\")
        self.round_trip("\\")

    def test_non_ascii_then_hex_digit(self):
        self.round_trip("é1")
        self.round_trip("中a")
        self.round_trip("Größe 0xF")

    def test_non_ascii_then_decimal_digit(self):
        # MSVC warns (C4125) when a digit follows an octal escape: escaped too.
        self.round_trip("Kanäle 3–4")
        self.assertNotRegex(gen.c_str("ä4–9"), r"\\[0-7]{3}[0-9]")

    def test_control_and_empty(self):
        self.round_trip("a\nb\r\tc\x01")
        self.round_trip("")
        self.assertEqual(gen.c_str(""), '""')


class Checks(unittest.TestCase):
    def test_good_catalogs_pass(self):
        en = catalog("en", {"a.b": "x {0}"})
        de = catalog("de", {"a.b": "{0} y"}, aliases=["de-DE"])
        self.assertEqual(gen.check([de, en]), [])

    def test_missing_placeholder(self):
        en = catalog("en", {"a.b": "x {0} {1}"})
        de = catalog("de", {"a.b": "y {0}"})
        self.assertEqual(gen.check([de, en]), ["de.json: placeholder mismatch on 'a.b'"])

    def test_missing_key(self):
        en = catalog("en", {"a.b": "x", "a.c": "y"})
        de = catalog("de", {"a.b": "x"})
        self.assertEqual(gen.check([de, en]), ["de.json: must translate every English key: 'a.c' missing"])

    def test_key_without_english_text(self):
        en = catalog("en", {"a.b": "x"})
        de = catalog("de", {"a.b": "x", "a.z": "z"})
        self.assertIn("de.json: message key 'a.z' has no English text", gen.check([de, en]))

    def test_duplicate_tag_or_alias_ignoring_ascii_case(self):
        en = catalog("en", {"a.b": "x"}, aliases=["EN-us"])
        de = catalog("de", {"a.b": "x"}, aliases=["en-US"])
        self.assertEqual(gen.check([de, en]), ["en.json: duplicate locale tag or alias 'EN-us'"])
        self.assertEqual(gen.check([catalog("en", {"a.b": "x"}), catalog("EN", {"a.b": "x"})]),
                         ["EN.json: duplicate locale tag or alias 'EN'"])

    def test_invalid_key(self):
        en = catalog("en", {"nodot": "x", "a.B": "y"})
        problems = gen.check([en])
        self.assertIn("en.json: invalid message key 'nodot'", problems)
        self.assertIn("en.json: invalid message key 'a.B'", problems)

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            gen.no_duplicates([("a", "1"), ("a", "2")])

    # The catalogs come from the Rust submodule (third_party/larp), which a build without the Rust layer, such
    # as CI's, does not check out.
    @unittest.skipUnless(any(gen.SRC_DIR.glob("*.json")), "third_party/larp/locales is not checked out")
    def test_bundled_catalogs_pass(self):
        locales = [(p, gen.load(p)) for p in sorted(gen.SRC_DIR.glob("*.json"))]
        self.assertEqual(len(locales), 11)
        self.assertEqual(gen.check(locales), [])

    # The catalogs come from the Rust submodule (third_party/larp), which a build without the Rust layer, such
    # as CI's, does not check out.
    @unittest.skipUnless(any(gen.SRC_DIR.glob("*.json")), "third_party/larp/locales is not checked out")
    def test_checked_in_output_is_current(self):
        locales = [(p, gen.load(p)) for p in sorted(gen.SRC_DIR.glob("*.json"))]
        self.assertEqual(gen.OUT_FILE.read_bytes().replace(b"\r\n", b"\n"), gen.render(locales).encode("utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
