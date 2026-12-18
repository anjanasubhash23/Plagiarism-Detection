"""Script conversion and the phonetic key. See DECISIONS.md D17-D19.

The key is a consonant skeleton in Latin letters, one per word:

    Devanagari --aksharamukha--> ITRANS --+
    Hinglish (already Latin) -------------+--> latin_key() --> "bgn sr krsn ..."
    Urdu --letter table (_URDU)-----------+

One reduction function (latin_key) handles all three, so they line up by construction.
It deliberately throws away what Hinglish writers and Urdu script are inconsistent
about: vowels, vowel length, y/v/h (which Urdu uses for vowels too), aspiration,
retroflex vs dental, sh/s, z/j, f/ph.
"""

import re
import warnings

with warnings.catch_warnings():
    # aksharamukha 2.3 has ~60 old-style regex strings that trigger SyntaxWarning on
    # Python 3.12+ the first time they are compiled, and imports ast.Str (deprecated;
    # REMOVED in Python 3.14, hence requires-python < 3.14). Harmless here; hide the noise.
    warnings.simplefilter("ignore", SyntaxWarning)
    warnings.simplefilter("ignore", DeprecationWarning)
    from aksharamukha import transliterate as _aksharamukha

# Arabic-script vowel marks (zabar, zer, pesh, tanwin, shadda, sukun, superscript alif...).
# Everyday Urdu omits them; we strip them so marked and unmarked Urdu look the same.
URDU_VOWEL_MARKS = re.compile("[ً-ٰٟ]")

# --- Library wrappers ---------------------------------------------------------------------


def devanagari_to_itrans(text: str) -> str:
    """Devanagari -> ITRANS, the ASCII romanization our Hinglish and keys start from."""
    return _aksharamukha.process("Devanagari", "ITRANS", text)


def devanagari_to_urdu(text: str) -> str:
    """Devanagari -> everyday Urdu script (vowel marks removed, as people write it)."""
    return URDU_VOWEL_MARKS.sub("", _aksharamukha.process("Devanagari", "Urdu", text))


# --- The phonetic key -------------------------------------------------------------------------

# Applied in order to each lowercase word.
_RULES = [
    (re.compile(r"x"), "ks"),  # क्ष written as x
    # No rule for ज्ञ (Hinglish "gyan" vs ITRANS "j~nAna"): any gy/jn rewrite also fires
    # on vowel-less Urdu, where g+y (گیا gaya) and j+n (جنکے jinke) are adjacent in common
    # words. Accepted cost: Hinglish "gyan" keys as "gn", Devanagari ज्ञान as "jn" (D19).
    (re.compile(r"z"), "j"),  # ज़ / ज
    (re.compile(r"q"), "k"),  # क़ / क
    (re.compile(r"f"), "p"),  # फ़ / फ
    (re.compile(r"[aeiouyvwh~]"), ""),  # vowels, semivowels, aspiration h
    (re.compile(r"m(?=[pb])"), "n"),  # nasal before p/b: sambandh = sanbandh
    (re.compile(r"(.)\1+"), r"\1"),  # doubled consonants: pattar = patar
]


def latin_key(text: str) -> str:
    """Reduce Latin-script Hindi to a space-separated consonant skeleton per word."""
    keys = []
    for word in re.findall(r"[a-z~]+", text.lower()):
        for pattern, replacement in _RULES:
            word = pattern.sub(replacement, word)
        if word:
            keys.append(word)
    return " ".join(keys)


def devanagari_key(text: str) -> str:
    itrans = devanagari_to_itrans(text)
    # ITRANS marks inside words: anusvara "M" -> n (so हिंदी = hindi), and the "." / "^"
    # in ".D" (ड़), "R^i" (ऋ) which would otherwise split the word.
    itrans = itrans.replace("M", "n").replace(".N", "n").replace("^", "")
    itrans = re.sub(r"\.(?=[A-Za-z])", "", itrans)
    return latin_key(itrans)


# Urdu letter -> Latin consonant (or "" for letters that only carry vowels). We use our
# own table because aksharamukha's Urdu reader expects vowel-marked text and fails on
# everyday Urdu (DECISIONS.md D18).
_URDU = {
    "ا": "",
    "آ": "",
    "أ": "",
    "إ": "",
    "ع": "",
    "ء": "",
    "ئ": "",
    "ؤ": "",
    "ب": "b",
    "پ": "p",
    "ت": "t",
    "ٹ": "t",
    "ث": "s",
    "ج": "j",
    "چ": "c",
    "ح": "h",
    "خ": "k",
    "د": "d",
    "ڈ": "d",
    "ذ": "j",
    "ر": "r",
    "ڑ": "d",
    "ز": "j",
    "ژ": "j",
    "س": "s",
    "ش": "s",
    "ص": "s",
    "ض": "j",
    "ط": "t",
    "ظ": "j",
    "غ": "g",
    "ف": "p",
    "ق": "k",
    "ک": "k",
    "ك": "k",
    "گ": "g",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ں": "n",
    "و": "v",
    "ہ": "h",
    "ھ": "h",
    "ۂ": "h",
    "ه": "h",
    "ة": "t",
    "ی": "y",
    "ے": "y",
    "ي": "y",
    "ى": "y",
}


def urdu_key(text: str) -> str:
    text = URDU_VOWEL_MARKS.sub("", text)
    # Anything that isn't an Urdu letter (spaces, punctuation) becomes a word break.
    latin = "".join(_URDU.get(ch, " ") for ch in text)
    return latin_key(latin)
