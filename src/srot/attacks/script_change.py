"""Attacks that keep the Hindi words but change the writing system."""

import random
import re

from srot import transliterate
from srot.attacks.base import Attacked, Step

# ITRANS spellings -> the "readable" spelling most Hinglish writers use. Longest first.
_READABLE = [
    ("R^i", "ri"),
    ("RRi", "ri"),
    (".Dh", "rh"),
    (".D", "r"),
    ("Ch", "chh"),
    ("Sh", "sh"),
    ("GY", "gy"),
    ("j~n", "gy"),
    ("~N", "n"),
    ("~n", "n"),
    (".n", "n"),
    ("A", "aa"),
    ("I", "ee"),
    ("U", "oo"),
    ("T", "t"),
    ("D", "d"),
    ("N", "n"),
    ("M", "n"),
    ("H", "h"),
    ("x", "ksh"),
    ("R", "ri"),
    ("L", "l"),
    (".", ""),
]

# Spelling variations real Hinglish writers make. Each word gets each variation with
# probability `variation`, so the same sentence comes out spelled differently per seed.
_VARIATIONS = [
    ("aa", "a"),
    ("ee", "i"),
    ("oo", "u"),
    ("sh", "s"),
    ("v", "w"),
    ("ph", "f"),
    ("z", "j"),
    ("ai", "e"),
    ("ri", "ru"),
    ("kh", "k"),
    ("i", "ee"),
    ("u", "oo"),
]


def _readable(word: str) -> str:
    for itrans, plain in _READABLE:
        word = word.replace(itrans, plain)
    word = word.lower()
    # Schwa deletion: Hindi drops the final inherent "a" (kamala -> kamal), but keeps a
    # long "aa" and very short words.
    if len(word) > 2 and word.endswith("a") and not word.endswith("aa"):
        word = word[:-1]
    return word


def transliterate_hinglish(text: str, rng: random.Random, variation: float = 0.3) -> Attacked:
    """Devanagari -> romanized Hindi, with realistic random spelling variation."""
    variants: list[str] = []
    words = []
    for word in transliterate.devanagari_to_itrans(text).split():
        plain = _readable(word)
        for original, variant in _VARIATIONS:
            if original in plain and rng.random() < variation:
                plain = plain.replace(original, variant, 1)
                variants.append(f"{original}->{variant}")
        words.append(plain)
    new = re.sub(r"\s+([.?!,])", r"\1", " ".join(words))
    detail = f"romanized; {len(variants)} spelling variation(s)"
    return Attacked(new, [Step("transliterate_hinglish", detail, {"variations": variants})])


def to_urdu_script(text: str, rng: random.Random) -> Attacked:
    """Devanagari -> Perso-Arabic (Urdu) script. Same words, different letters."""
    return Attacked(
        transliterate.devanagari_to_urdu(text),
        [Step("to_urdu_script", "Devanagari -> Urdu script")],
    )
