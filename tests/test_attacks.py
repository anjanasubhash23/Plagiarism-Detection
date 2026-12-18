import random
from functools import partial

import pytest

from srot import llm
from srot.attacks import (
    ai_paraphrase,
    back_translate,
    chain,
    sentence_reorder,
    synonym_swap,
    to_urdu_script,
    translate_en_to_hi,
    transliterate_hinglish,
    unicode_obfuscate,
    verbatim_partial,
)
from srot.canonical import Script, detect_script

SENTENCE = "राजा दशरथ ने वन में एक हिरण देखा, उन्होंने बाण चलाया ।"


def test_every_attack_records_itself() -> None:
    for attack in (
        verbatim_partial,
        sentence_reorder,
        synonym_swap,
        transliterate_hinglish,
        to_urdu_script,
        unicode_obfuscate,
    ):
        result = attack(
            SENTENCE, random.Random(0), **({"synonyms": {}} if attack is synonym_swap else {})
        )
        assert [s.name for s in result.steps] == [attack.__name__]
        assert result.steps[0].detail


def test_chain_is_reproducible_and_records_full_chain() -> None:
    attacks = [
        partial(synonym_swap, synonyms={"वन": "जंगल"}, rate=1.0),
        transliterate_hinglish,
        unicode_obfuscate,
    ]
    first = chain(SENTENCE, attacks, seed=3)
    assert first == chain(SENTENCE, attacks, seed=3)
    assert first.chain_names == ["synonym_swap", "transliterate_hinglish", "unicode_obfuscate"]
    assert chain(SENTENCE, attacks, seed=4).text != first.text


def test_verbatim_partial_copies_a_contiguous_run() -> None:
    result = verbatim_partial(SENTENCE, random.Random(1), fraction=0.5)
    assert result.text in SENTENCE
    assert len(result.text.split()) == round(len(SENTENCE.split()) * 0.5)


def test_sentence_reorder_shuffles_sentences_or_clauses() -> None:
    two = "पहला वाक्य है। दूसरा वाक्य है। तीसरा वाक्य है।"
    result = sentence_reorder(two, random.Random(0))
    assert sorted(result.text.split("। ")) != result.text.split("। ") or result.text != two
    clauses = sentence_reorder(SENTENCE, random.Random(0))
    assert clauses.text.startswith("उन्होंने बाण चलाया")


def test_synonym_swap_uses_only_the_given_table() -> None:
    result = synonym_swap(
        SENTENCE, random.Random(0), rate=1.0, synonyms={"वन": "जंगल", "बाण": "तीर"}
    )
    assert "जंगल" in result.text and "तीर" in result.text
    assert result.steps[0].params["swaps"] == [("वन", "जंगल"), ("बाण", "तीर")]


def test_synonym_swap_without_approved_pairs_changes_nothing() -> None:
    # synonyms.tsv has no approved rows yet (D10), so the default table is empty.
    result = synonym_swap(SENTENCE, random.Random(0), rate=1.0)
    assert result.text == SENTENCE
    assert "none approved" in result.steps[0].detail


def test_hinglish_and_urdu_change_the_script() -> None:
    assert detect_script(transliterate_hinglish(SENTENCE, random.Random(0)).text) == Script.HINGLISH
    urdu = to_urdu_script(SENTENCE, random.Random(0)).text
    assert detect_script(urdu) == Script.URDU
    assert not any("ً" <= ch <= "ٟ" for ch in urdu)  # no vowel marks, like real Urdu


def test_unicode_obfuscate_changes_bytes_not_letters() -> None:
    result = unicode_obfuscate(SENTENCE, random.Random(0), rate=0.5)
    assert result.text != SENTENCE
    assert sum(result.steps[0].params["counts"].values()) > 0


# --- LLM attacks, with the provider replaced by a fake ------------------------------------------


@pytest.fixture
def fake_llm(monkeypatch):
    """Online mode, but every 'API call' goes to a fake that answers deterministically."""
    calls: list[str] = []

    def fake_provider(request: dict[str, str]) -> str:
        calls.append(request["prompt"])
        if "into natural English" in request["prompt"]:
            return "King Dasharatha saw a deer in the forest."
        return "महाराज दशरथ ने जंगल में हिरण को देखा ।"

    monkeypatch.delenv("SROT_LLM_OFFLINE")
    monkeypatch.setattr(llm, "_call_provider", fake_provider)
    return calls


def test_llm_answers_are_cached(fake_llm: list[str]) -> None:
    first = ai_paraphrase(SENTENCE, random.Random(0))
    second = ai_paraphrase(SENTENCE, random.Random(0))
    assert first.text == second.text == "महाराज दशरथ ने जंगल में हिरण को देखा ।"
    assert len(fake_llm) == 1  # the second call was served from the cache


def test_back_translate_records_the_english_pivot(fake_llm: list[str]) -> None:
    result = back_translate(SENTENCE, random.Random(0))
    assert result.steps[0].params["english"] == "King Dasharatha saw a deer in the forest."
    assert len(fake_llm) == 2  # hi->en, then en->hi


def test_translate_en_to_hi_requires_english(fake_llm: list[str]) -> None:
    with pytest.raises(ValueError):
        translate_en_to_hi(SENTENCE, random.Random(0))
    result = translate_en_to_hi("King Dasharatha saw a deer in the forest.", random.Random(0))
    assert detect_script(result.text) == Script.DEVANAGARI


def test_offline_cache_miss_is_a_clear_error() -> None:
    with pytest.raises(llm.LLMUnavailable):
        ai_paraphrase(SENTENCE, random.Random(0))


def test_llm_synonyms_are_parsed_and_applied(fake_llm, monkeypatch) -> None:
    monkeypatch.setattr(llm, "_call_provider", lambda request: "वन => जंगल\nगलत लाइन\nबाण => तीर")
    result = synonym_swap(SENTENCE, random.Random(0), rate=1.0, synonyms={}, use_llm=True)
    assert "जंगल" in result.text and "तीर" in result.text
    assert "2 LLM pairs" in result.steps[0].detail
