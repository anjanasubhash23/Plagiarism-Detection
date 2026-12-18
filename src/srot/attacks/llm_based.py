"""Attacks that need a language model: paraphrase and translation.

All calls go through srot.llm, so results are cached and reproducible. The prompts ask
for the rewritten text only, which keeps the output usable without parsing.
"""

import random

from srot import llm
from srot.attacks.base import Attacked, Step
from srot.canonical import Script, detect_script, split_sentences

_SYSTEM = (
    "You rewrite text for a plagiarism-detection research benchmark. "
    "Reply with the rewritten text only: no quotes, notes or explanations."
)


def ai_paraphrase(text: str, rng: random.Random) -> Attacked:
    """Ask the LLM to reword the Hindi text while keeping its meaning."""
    prompt = (
        "Paraphrase this Hindi text in Hindi (Devanagari). Keep the meaning and all facts, "
        "but change the wording and sentence structure as much as natural Hindi allows.\n\n"
        f"{text}"
    )
    new = llm.complete(prompt, system=_SYSTEM)
    return Attacked(new, [Step("ai_paraphrase", "reworded by LLM", {"model": llm.current_model()})])


def translate_hi_to_en(text: str) -> str:
    prompt = f"Translate this Hindi text into natural English.\n\n{text}"
    return llm.complete(prompt, system=_SYSTEM)


def translate_en_to_hi(text: str, rng: random.Random) -> Attacked:
    """English source -> Hindi (Devanagari). The input must be English."""
    scripts = {detect_script(s) for s in split_sentences(text)}
    if scripts != {Script.ENGLISH}:
        raise ValueError(f"translate_en_to_hi needs English input, got {sorted(scripts)}")
    prompt = f"Translate this English text into natural Hindi (Devanagari script).\n\n{text}"
    new = llm.complete(prompt, system=_SYSTEM)
    return Attacked(new, [Step("translate_en_to_hi", "translated English -> Hindi by LLM")])


def back_translate(text: str, rng: random.Random) -> Attacked:
    """Hindi -> English -> Hindi. The round trip rewords the text without a paraphrase prompt."""
    english = translate_hi_to_en(text)
    prompt = f"Translate this English text into natural Hindi (Devanagari script).\n\n{english}"
    new = llm.complete(prompt, system=_SYSTEM)
    return Attacked(
        new, [Step("back_translate", "Hindi -> English -> Hindi by LLM", {"english": english})]
    )
