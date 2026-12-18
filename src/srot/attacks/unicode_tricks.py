"""unicode_obfuscate: change the bytes of a text without changing what a reader sees.

Each trick defeats naive string matching, and each is undone by canonical.clean().
"""

import random
import re

from srot.attacks.base import Attacked, Step

_INVISIBLES = ["​", "‌", "‍", "⁠", "­"]  # ZWSP ZWNJ ZWJ WJ SHY

# Precomposed vowel letter -> visually identical two-character sequence (the reverse of
# canonical._DEVANAGARI_LOOKALIKES).
_SPLIT_VOWELS = {"आ": "अा", "ओ": "अो", "औ": "अौ", "ऐ": "एे", "ऊ": "उु"}

# Consonants that have a precomposed nukta form (U+0958-U+095F). Writing क as क़ is a
# "nukta trick": it barely changes the look but changes the bytes.
_NUKTA_ABLE = "कखगजडढफय"

_NASAL_CLUSTER = {"ं" + c: "न्" + c for c in "तथदध"} | {"ं" + c: "म्" + c for c in "पफबभ"}

_LATIN_TO_CYRILLIC = str.maketrans("aeopcxy", "аеорсху")


def unicode_obfuscate(text: str, rng: random.Random, rate: float = 0.3) -> Attacked:
    """Apply invisible characters, nukta tricks, lookalike vowels, nasal and digit swaps.

    `rate` is the chance per eligible position. Counts of each trick are recorded.
    """
    counts = {"zero-width": 0, "nukta": 0, "split vowel": 0, "nasal": 0, "danda": 0, "latin": 0}

    for whole, split in _SPLIT_VOWELS.items():
        text = re.sub(
            whole, lambda m, s=split: _count(counts, "split vowel", s, m, rng, rate), text
        )
    for cluster, spelled in _NASAL_CLUSTER.items():
        text = re.sub(cluster, lambda m, s=spelled: _count(counts, "nasal", s, m, rng, rate), text)
    text = re.sub(
        f"[{_NUKTA_ABLE}](?!़)",
        lambda m: _count(counts, "nukta", m.group() + "़", m, rng, rate),
        text,
    )
    if rng.random() < 0.5:  # a pipe looks like a danda
        counts["danda"] = text.count("।")
        text = text.replace("।", "|")
    latin = text.translate(_LATIN_TO_CYRILLIC)
    counts["latin"] = sum(a != b for a, b in zip(text, latin, strict=True))
    text = latin

    # Zero-width characters go last, inside words, so the steps above still see whole words.
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        inside_word = not ch.isspace() and i + 1 < len(text) and not text[i + 1].isspace()
        if inside_word and rng.random() < rate / 3:
            out.append(rng.choice(_INVISIBLES))
            counts["zero-width"] += 1
    text = "".join(out)

    detail = ", ".join(f"{n} {what}" for what, n in counts.items() if n) or "nothing to change"
    return Attacked(text, [Step("unicode_obfuscate", detail, {"counts": counts, "rate": rate})])


def _count(
    counts: dict[str, int],
    kind: str,
    replacement: str,
    match: re.Match[str],
    rng: random.Random,
    rate: float,
) -> str:
    """Replace the match with probability `rate`, counting replacements."""
    if rng.random() < rate:
        counts[kind] += 1
        return replacement
    return match.group()
