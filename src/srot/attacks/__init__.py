"""Evasion toolkit: one function per disguise, all with the same shape (see base.py)."""

from srot.attacks.base import Attack, Attacked, Step, chain
from srot.attacks.lexical import sentence_reorder, synonym_swap, verbatim_partial
from srot.attacks.llm_based import ai_paraphrase, back_translate, translate_en_to_hi
from srot.attacks.script_change import to_urdu_script, transliterate_hinglish
from srot.attacks.unicode_tricks import unicode_obfuscate

__all__ = [
    "Attack",
    "Attacked",
    "Step",
    "ai_paraphrase",
    "back_translate",
    "chain",
    "sentence_reorder",
    "synonym_swap",
    "to_urdu_script",
    "translate_en_to_hi",
    "transliterate_hinglish",
    "unicode_obfuscate",
    "verbatim_partial",
]
