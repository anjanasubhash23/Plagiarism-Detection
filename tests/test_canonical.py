import statistics

import pytest

from srot.attacks import chain, to_urdu_script, transliterate_hinglish, unicode_obfuscate
from srot.canonical import (
    SCRIPT_NOTES,
    Script,
    canonicalize,
    canonicalize_sentence,
    clean,
    detect_script,
    key_similarity,
    split_sentences,
)

# --- clean(): each disguise is undone ------------------------------------------------------


@pytest.mark.parametrize(
    "disguised, plain",
    [
        ("रा​म", "राम"),  # zero-width space
        ("रा‍म­", "राम"),  # zero-width joiner, soft hyphen
        ("﻿राम⁠", "राम"),  # BOM, word joiner
        ("ज़मीन", "जमीन"),  # precomposed ज़
        ("ज़मीन", "जमीन"),  # ज + nukta
        ("जहाँ", "जहां"),  # chandrabindu
        ("हिन्दी", "हिंदी"),  # nasal + virama before a stop
        ("सम्बन्ध", "संबंध"),
        ("अाम", "आम"),  # अ + ा lookalike
        ("एेसा", "ऐसा"),  # ए + े lookalike
        ("१५२२ ۱۲", "1522 12"),  # Devanagari and Urdu digits
        ("राम|", "राम।"),  # pipe as danda
        ("राम॥", "राम।"),
        ("ｒａｍ", "ram"),  # fullwidth Latin (NFKC)
        ("rаm", "ram"),  # Cyrillic а
    ],
)
def test_clean_undoes_disguise(disguised: str, plain: str) -> None:
    assert clean(disguised) == plain


def test_nasal_rule_only_before_stops() -> None:
    # जन्म and अन्य are pronounced with a full n, so they must not become anusvara.
    assert clean("जन्म अन्य") == "जन्म अन्य"


def test_clean_reports_what_it_changed() -> None:
    result = canonicalize_sentence("रा​म क़")
    assert "removed invisible zero-width space: 1" in result.changes
    assert "removed nukta: 1" in result.changes


# --- sentences and scripts ---------------------------------------------------------------------


def test_split_sentences_handles_danda_variants() -> None:
    text = "एक। दो| तीन॥ चार۔ five. 1.5 kilo? six!"
    assert split_sentences(text) == ["एक।", "दो|", "तीन॥", "चार۔", "five.", "1.5 kilo?", "six!"]


@pytest.mark.parametrize(
    "sentence, script",
    [
        ("राजा दशरथ के तीन पत्नियां थी", Script.DEVANAGARI),
        ("راجا دشرتھ کے تین پتنیاں تھی", Script.URDU),
        ("raja dashrath ki teen patniyan thi", Script.HINGLISH),
        ("ve donon achchhe dost ban gae", Script.HINGLISH),  # no function word: tie
        ("King Dasharatha had three wives and no son.", Script.ENGLISH),
        ("The war began after all attempts at peace had failed.", Script.ENGLISH),
        ("Krishna became the charioteer of Arjuna.", Script.ENGLISH),
        ("1234 ...", Script.UNKNOWN),
    ],
)
def test_detect_script(sentence: str, script: Script) -> None:
    assert detect_script(sentence) == script


def test_canonicalize_splits_raw_text_and_keeps_evidence_per_sentence() -> None:
    result = canonicalize("रा​म| raja dashrath ki teen patniyan thi")
    assert [c.script for c in result] == [Script.DEVANAGARI, Script.HINGLISH]
    assert "removed invisible zero-width space: 1" in result[0].changes
    assert result[1].changes == [SCRIPT_NOTES[Script.HINGLISH]]


# --- the phonetic key: same sentence in three scripts -> same key ---------------------------


def test_three_scripts_give_the_same_key() -> None:
    devanagari = canonicalize_sentence("राजा दशरथ के तीन पत्नियां थी")
    urdu = canonicalize_sentence("راجا دشرتھ کے تین پتنیاں تھی")
    hinglish = canonicalize_sentence("raja dashrath ke teen patniyan thi")
    # patniyan -> p t n (y) n -> "ptnn" -> doubled n collapses -> "ptn"
    assert devanagari.key == urdu.key == hinglish.key == "rj dsrt k tn ptn t"


def test_obfuscation_is_fully_undone(corpus_sentences: list[str]) -> None:
    for i, sentence in enumerate(corpus_sentences):
        original = canonicalize_sentence(sentence)
        attacked = canonicalize_sentence(chain(sentence, [unicode_obfuscate], seed=i).text)
        assert attacked.text == original.text
        assert attacked.key == original.key


def test_urdu_script_maps_back_to_original_key(corpus_sentences: list[str]) -> None:
    scores = [
        key_similarity(
            canonicalize_sentence(s).key,
            canonicalize_sentence(chain(s, [to_urdu_script], seed=i).text).key,
        )
        for i, s in enumerate(corpus_sentences)
    ]
    assert min(scores) >= 0.9
    assert statistics.mean(scores) >= 0.98


def test_hinglish_maps_back_to_original_key(corpus_sentences: list[str]) -> None:
    """Hinglish spelling varies, so we require 'nearly', not exactly, the same key."""
    scores = []
    for i, s in enumerate(corpus_sentences):
        attacked = canonicalize_sentence(chain(s, [transliterate_hinglish], seed=i).text)
        assert attacked.script == Script.HINGLISH, attacked.text
        scores.append(key_similarity(canonicalize_sentence(s).key, attacked.key))
    # Full corpus, 3 seeds: min 0.83, mean 0.990 (DECISIONS.md D20).
    assert min(scores) >= 0.8
    assert statistics.mean(scores) >= 0.97


def test_stacked_script_and_unicode_attack(corpus_sentences: list[str]) -> None:
    """Obfuscating Hinglish (Cyrillic lookalikes, zero-width chars) changes nothing in the key."""
    for i, s in enumerate(corpus_sentences[:40]):
        # Same seed, so the Hinglish step makes identical choices in both chains.
        hinglish = chain(s, [transliterate_hinglish], seed=i).text
        stacked = chain(s, [transliterate_hinglish, unicode_obfuscate], seed=i).text
        assert stacked != hinglish
        assert canonicalize_sentence(stacked).key == canonicalize_sentence(hinglish).key


# --- idempotence -------------------------------------------------------------------------------


def _variants(sentence: str, seed: int) -> list[str]:
    return [
        sentence,
        chain(sentence, [unicode_obfuscate], seed=seed).text,
        chain(sentence, [to_urdu_script], seed=seed).text,
        chain(sentence, [transliterate_hinglish], seed=seed).text,
        "King Dasharatha had three wives.",
    ]


def test_canonicalization_is_idempotent(corpus_sentences: list[str]) -> None:
    for i, sentence in enumerate(corpus_sentences[:60]):
        for variant in _variants(sentence, seed=i):
            once = canonicalize_sentence(variant)
            twice = canonicalize_sentence(once.text)
            assert (twice.text, twice.key, twice.script) == (once.text, once.key, once.script)
            # The second pass finds nothing left to undo; only the script note may repeat.
            note = SCRIPT_NOTES.get(twice.script)
            assert twice.changes == ([note] if note else [])
