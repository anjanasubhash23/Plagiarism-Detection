"""Canonicaliser: undo surface-level disguises and map every script to one phonetic key.

Two outputs per sentence (DECISIONS.md D13-D20):
- `text`: the cleaned surface text (Devanagari for Hindi/Urdu input, lowercase Latin for
  Hinglish/English). Readable, used for display and for exact matching.
- `key`: a phonetic consonant skeleton, the same for the Devanagari, Hinglish and Urdu
  versions of a sentence. Used for cross-script matching.

Every step records what it changed, so the report can show it as evidence.
"""

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum

from srot import transliterate

# --- 1. Invisible characters -------------------------------------------------------------
# All Unicode "format" characters (category Cf: ZWSP, ZWNJ, ZWJ, soft hyphen, BOM, word
# joiner, bidi controls, tag characters, ...) plus variation selectors and the combining
# grapheme joiner. None of them is visible; in Hindi they only change rendering.
_EXTRA_INVISIBLE = {"͏"} | {chr(c) for c in range(0xFE00, 0xFE10)}

_INVISIBLE_NAMES = {
    "​": "zero-width space",
    "‌": "zero-width non-joiner",
    "‍": "zero-width joiner",
    "­": "soft hyphen",
    "﻿": "byte-order mark",
    "⁠": "word joiner",
}


def _is_invisible(ch: str) -> bool:
    return unicodedata.category(ch) == "Cf" or ch in _EXTRA_INVISIBLE


# --- 2. Homoglyphs -------------------------------------------------------------------------
# (a) Devanagari letter sequences that render like a single precomposed vowel letter. The
# Unicode Standard (ch. 12, Devanagari "Do not use" table) says the right-hand form must be
# used; an attacker uses the left-hand form so byte-level matching fails.
_DEVANAGARI_LOOKALIKES = {
    "अा": "आ",  # अ + ा -> आ
    "अॉ": "ऑ",  # अ + ॉ -> ऑ
    "अो": "ओ",  # अ + ो -> ओ
    "अौ": "औ",  # अ + ौ -> औ
    "अॅ": "ॲ",  # अ + ॅ -> ॲ
    "अॆ": "ऄ",  # अ + ॆ -> ऄ
    "एॅ": "ऍ",  # ए + ॅ -> ऍ
    "एॆ": "ऎ",  # ए + ॆ -> ऎ
    "एे": "ऐ",  # ए + े -> ऐ
    "उु": "ऊ",  # उ + ु -> ऊ
}
# (b) Cyrillic and Greek letters that look identical to Latin ones (for Hinglish/English).
_LATIN_LOOKALIKES = str.maketrans(
    "АВЕКМНОРСТХаеорсухіјѕԁԛԝΑΒΕΗΙΚΜΝΟΡΤΧΥΖοαν",
    "ABEKMHOPCTXaeopcyxijsdqwABEHIKMNOPTXYZoav",
)

# --- 3. Punctuation and digits ---------------------------------------------------------------
_PUNCTUATION = str.maketrans(
    {
        "|": "।",  # pipe typed as danda
        "॥": "।",  # double danda
        "۔": "।",  # Urdu full stop
        "؟": "?",  # Arabic question mark
        "،": ",",  # Arabic comma
        "؛": ";",  # Arabic semicolon
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "‒": "-",
        "―": "-",
    }
)
_DIGITS = str.maketrans(
    {
        **{chr(0x0966 + d): str(d) for d in range(10)},  # Devanagari ०-९
        **{chr(0x06F0 + d): str(d) for d in range(10)},  # Urdu/Persian ۰-۹
        **{chr(0x0660 + d): str(d) for d in range(10)},  # Arabic-Indic ٠-٩
    }
)

# --- 4. Nasals ---------------------------------------------------------------------------------
NUKTA = "़"
CHANDRABINDU = "ँ"
ANUSVARA = "ं"
VIRAMA = "्"
# A nasal consonant + virama before a stop is the same sound as anusvara: हिन्दी = हिंदी,
# सम्बन्ध = संबंध. Only before stops (क-भ): जन्म, अन्य keep their full nasal.
_NASAL_CLUSTER = re.compile(f"[ङञणनम]{VIRAMA}(?=[क-भ])")


@dataclass
class Changes:
    """Counts of each kind of change, rendered as human-readable evidence lines."""

    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add(self, what: str, n: int) -> None:
        if n:
            self.counts[what] = self.counts.get(what, 0) + n

    def lines(self) -> list[str]:
        return [f"{what}: {n}" for what, n in self.counts.items()] + self.notes


def clean(text: str, changes: Changes | None = None) -> str:
    """Script-independent clean-up (steps 1-4). Never changes what a reader sees."""
    changes = changes if changes is not None else Changes()

    # NFKC = NFC + folding of compatibility forms (fullwidth Latin, ligatures, Arabic
    # presentation forms). It also splits precomposed nukta letters like क़ (U+0958) into
    # क + nukta, so both encodings end up identical.
    nfkc = unicodedata.normalize("NFKC", text)
    if nfkc != text:
        changes.add("Unicode compatibility/composition forms normalised", 1)
    text = nfkc

    kept = []
    for ch in text:
        if _is_invisible(ch):
            changes.add(f"removed invisible {_INVISIBLE_NAMES.get(ch, f'U+{ord(ch):04X}')}", 1)
        else:
            kept.append(ch)
    text = "".join(kept)

    for fake, real in _DEVANAGARI_LOOKALIKES.items():
        changes.add("replaced Devanagari lookalike vowel sequence", text.count(fake))
        text = text.replace(fake, real)
    text = _translate(text, _LATIN_LOOKALIKES, "replaced Cyrillic/Greek lookalike letter", changes)

    changes.add("removed nukta", text.count(NUKTA))
    text = text.replace(NUKTA, "")
    changes.add("chandrabindu -> anusvara", text.count(CHANDRABINDU))
    text = text.replace(CHANDRABINDU, ANUSVARA)
    text, n = _NASAL_CLUSTER.subn(ANUSVARA, text)
    changes.add("nasal + virama -> anusvara", n)

    text = _translate(text, _PUNCTUATION, "normalised punctuation", changes)
    text = _translate(text, _DIGITS, "converted digits to ASCII", changes)
    return " ".join(text.split())  # collapse whitespace


def _translate(text: str, table: dict[int, str], what: str, changes: Changes) -> str:
    """Apply a one-character-to-one-character table and count the characters it changed."""
    new = text.translate(table)
    changes.add(what, sum(a != b for a, b in zip(text, new, strict=True)))
    return new


# --- 5. Sentences and scripts --------------------------------------------------------------------
# Sentence ends in every form an attacker might use: danda, pipe, double danda, Urdu full
# stop, ?, Arabic ?, !, newlines, and '.' followed by whitespace (so 1.5 is not split).
_SENTENCE_END = re.compile(r"(?<=[।|॥۔?؟!])\s*|(?<=\.)\s+|\n+")


def split_sentences(text: str) -> list[str]:
    """Split raw or cleaned text into sentences; pieces without any letter are dropped."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s and re.search(r"\w", s)]


class Script(StrEnum):
    DEVANAGARI = "devanagari"
    HINGLISH = "hinglish"  # Hindi written in Latin letters
    URDU = "urdu"  # Hindi/Urdu written in Perso-Arabic letters
    ENGLISH = "english"
    UNKNOWN = "unknown"


# Very frequent Hindi function words in the spellings Hinglish writers use, and frequent
# English words. Words that are BOTH (he/है, the/थे, to/तो, is/इस, me/में, or/और, so/सो)
# are left out of both lists, because they would vote for the wrong language. So are
# we/वे and are/अरे.
_HINGLISH_WORDS = set(
    "hai hain hei ka kaa ki kee ke ko se ne mein mai main aur tha thaa thi thee bhi bhee "
    "kya kyaa nahi nahin naheen ek eyk yah yeh ye vah woh wo wah par pe liye lie kar kara "
    "kiya kiyaa gaya gayaa gaye gayi gayee raha rahaa rahe rahi hota hotaa hoti hote ho "
    "hoon hun apne apni apnee apna apnaa unke uske unka uska unhone usne jab tab kuchh "
    "kuch sab bahut bahot hua huaa hue thi".split()
)
_ENGLISH_WORDS = set(
    "a an of and was were be been for on with as by at from that this it its his her "
    "their she they not but which who had have has will would there what when said one "
    "all you my him them into after before".split()
)


def detect_script(sentence: str) -> Script:
    """Majority vote over letters; Latin is split into Hinglish vs English by word lists.

    Latin text counts as English only if it has MORE English than Hinglish function words.
    Ties (often 0-0 in short sentences) go to Hinglish: almost every real English sentence
    contains one of the listed words, while short Hinglish sentences often contain none.
    """
    deva = sum("ऀ" <= ch <= "ॿ" for ch in sentence)
    arabic = sum("؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ" for ch in sentence)
    latin = sum(ch.isascii() and ch.isalpha() for ch in sentence)
    if max(deva, arabic, latin) == 0:
        return Script.UNKNOWN
    if deva >= arabic and deva >= latin:
        return Script.DEVANAGARI
    if arabic >= latin:
        return Script.URDU
    words = re.findall(r"[a-z]+", sentence.lower())
    hinglish = sum(w in _HINGLISH_WORDS for w in words)
    english = sum(w in _ENGLISH_WORDS for w in words)
    return Script.ENGLISH if english > hinglish else Script.HINGLISH


# --- 6. The canonical form of one sentence -------------------------------------------------------
# Evidence line added for every non-Devanagari sentence (it's a fact about the input, so a
# second canonicalisation pass repeats it; it is not an edit).
SCRIPT_NOTES = {
    Script.URDU: "Urdu (Perso-Arabic) script: phonetic key built from its consonants",
    Script.HINGLISH: "converted from romanized Hindi (Hinglish) to phonetic key",
    Script.ENGLISH: "English text: key is lowercased words, not phonetic",
}


@dataclass(frozen=True)
class Canonical:
    text: str  # cleaned surface text
    key: str  # phonetic key: one consonant skeleton per word, space-separated
    script: Script  # script of the INPUT sentence
    changes: list[str]  # evidence: what canonicalisation had to undo


def canonicalize_sentence(sentence: str) -> Canonical:
    changes = Changes()
    text = clean(sentence, changes)
    script = detect_script(text)

    if script == Script.URDU:
        marks = len(transliterate.URDU_VOWEL_MARKS.findall(text))
        changes.add("removed Urdu vowel marks", marks)
        text = transliterate.URDU_VOWEL_MARKS.sub("", text)
        key = transliterate.urdu_key(text)
    elif script == Script.DEVANAGARI:
        key = transliterate.devanagari_key(text)
    elif script == Script.HINGLISH:
        text = text.lower()
        key = transliterate.latin_key(text)
    else:
        # English is a different language: no Hindi phonetic key. Cross-language matching
        # is done later with translation/embeddings, not here.
        text = text.lower()
        key = " ".join(re.findall(r"[a-z0-9]+", text))

    if script in SCRIPT_NOTES:
        changes.notes.append(SCRIPT_NOTES[script])
    return Canonical(text=text, key=key, script=script, changes=changes.lines())


def key_similarity(a: str, b: str) -> float:
    """0..1 similarity of two phonetic keys (difflib's ratio over characters).

    Character-level, so a key that differs by one dropped or doubled letter still scores
    high. That's what we want for Hinglish, where spelling varies within a word.
    """
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def canonicalize(text: str) -> list[Canonical]:
    """Split the raw text into sentences, then canonicalise each one.

    We split BEFORE cleaning so every change is recorded against the sentence it was found
    in. The splitter already accepts all danda variants (pipe, ॥, Urdu ۔), so disguised
    punctuation doesn't hide sentence boundaries.
    """
    return [canonicalize_sentence(s) for s in split_sentences(text)]
