"""Attacks that copy, reorder or swap words without changing the script."""

import csv
import random
import re
from pathlib import Path

from srot import llm
from srot.attacks.base import Attacked, Step
from srot.canonical import split_sentences

ROOT = Path(__file__).resolve().parents[3]
SYNONYMS_TSV = ROOT / "data" / "resources" / "synonyms.tsv"

# A Devanagari word: letters and signs, excluding the dandas (same rule as the corpus build).
_WORD = re.compile(r"[ऀ-ॣ०-ॿ]+")


def verbatim_partial(text: str, rng: random.Random, fraction: float = 0.6) -> Attacked:
    """Copy one contiguous run of `fraction` of the words, unchanged."""
    words = text.split()
    n = max(1, round(len(words) * fraction))
    start = rng.randint(0, len(words) - n)
    copied = " ".join(words[start : start + n])
    return Attacked(
        copied,
        [
            Step(
                "verbatim_partial",
                f"copied words {start}-{start + n - 1} of {len(words)}",
                {"start": start, "length": n, "total": len(words)},
            )
        ],
    )


def sentence_reorder(text: str, rng: random.Random) -> Attacked:
    """Shuffle the sentences. With one sentence, shuffle its comma-separated clauses."""
    sentences = split_sentences(text)
    if len(sentences) > 1:
        order = list(range(len(sentences)))
        rng.shuffle(order)
        new = " ".join(sentences[i] for i in order)
        return Attacked(
            new, [Step("sentence_reorder", f"sentence order {order}", {"order": order})]
        )

    clauses = [c.strip() for c in text.rstrip("। ").split(",") if c.strip()]
    if len(clauses) < 2:
        return Attacked(text, [Step("sentence_reorder", "nothing to reorder (one clause)")])
    order = list(range(len(clauses)))
    while order == sorted(order):  # make sure something actually moves
        rng.shuffle(order)
    new = ", ".join(clauses[i] for i in order) + " ।"
    return Attacked(new, [Step("sentence_reorder", f"clause order {order}", {"order": order})])


def load_approved_synonyms(path: Path = SYNONYMS_TSV) -> dict[str, str]:
    """Only rows a human marked 'approved' (DECISIONS.md D10)."""
    with path.open(encoding="utf-8") as f:
        return {
            row["word"]: row["target"]
            for row in csv.DictReader(f, delimiter="\t")
            if row["status"] == "approved"
        }


_LLM_SYNONYM_PROMPT = """For each Hindi word below, give one common Hindi synonym that could \
replace it in this sentence without changing the meaning. Keep the same grammatical form \
(gender, number, tense). Skip words that have no good synonym.

Sentence: {sentence}
Words: {words}

Answer with one line per word in the form: word => synonym"""


def llm_synonyms(text: str, words: list[str]) -> dict[str, str]:
    """Ask the LLM for in-context synonyms of `words`. Lines that don't parse are ignored."""
    answer = llm.complete(_LLM_SYNONYM_PROMPT.format(sentence=text, words=", ".join(words)))
    pairs = {}
    for line in answer.splitlines():
        if "=>" in line:
            word, synonym = (part.strip(" -*\t") for part in line.split("=>", 1))
            if word in words and synonym and synonym != word:
                pairs[word] = synonym
    return pairs


def synonym_swap(
    text: str,
    rng: random.Random,
    rate: float = 0.5,
    synonyms: dict[str, str] | None = None,
    use_llm: bool = False,
) -> Attacked:
    """Replace each word that has a synonym with probability `rate`.

    Synonyms come from `synonyms` if given (tests), else from the human-approved rows of
    synonyms.tsv. With use_llm=True, the LLM proposes synonyms for words still uncovered.
    """
    table = dict(synonyms) if synonyms is not None else load_approved_synonyms()
    source = f"{len(table)} lexicon pairs"
    if use_llm:
        # Every distinct uncovered word, even short ones (वन = forest); the prompt tells
        # the model to skip words that have no good synonym.
        uncovered = sorted({w for w in _WORD.findall(text) if w not in table})
        from_llm = llm_synonyms(text, uncovered) if uncovered else {}
        table.update(from_llm)
        source += f" + {len(from_llm)} LLM pairs"

    swaps: list[tuple[str, str]] = []

    def maybe_swap(match: re.Match[str]) -> str:
        word = match.group()
        if word in table and rng.random() < rate:
            swaps.append((word, table[word]))
            return table[word]
        return word

    new = _WORD.sub(maybe_swap, text)
    detail = f"swapped {len(swaps)} word(s) using {source}"
    if not table:
        detail = "no synonyms available (none approved yet, LLM off); text unchanged"
    return Attacked(new, [Step("synonym_swap", detail, {"swaps": swaps, "rate": rate})])
