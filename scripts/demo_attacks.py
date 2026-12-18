"""Apply four attack chains to one corpus sentence and show what canonicalisation recovers.

    uv run python scripts/demo_attacks.py

Chains 1-2 run offline. Chains 3-4 need an LLM: set ANTHROPIC_API_KEY (in .env or the
environment) once; after that the answers are cached in data/llm_cache.
"""

import json
from functools import partial
from pathlib import Path

from srot.attacks import (
    ai_paraphrase,
    back_translate,
    chain,
    synonym_swap,
    to_urdu_script,
    transliterate_hinglish,
    unicode_obfuscate,
    verbatim_partial,
)
from srot.canonical import canonicalize_sentence, key_similarity, split_sentences
from srot.llm import LLMRefusal, LLMUnavailable

ROOT = Path(__file__).resolve().parents[1]

CHAINS = {
    "1. invisible-character attack": [unicode_obfuscate],
    "2. partial copy, Hinglish, obfuscated": [
        partial(verbatim_partial, fraction=0.7),
        transliterate_hinglish,
        unicode_obfuscate,
    ],
    "3. AI paraphrase, Urdu script (LLM)": [ai_paraphrase, to_urdu_script],
    "4. back-translation, LLM synonyms, Hinglish (LLM)": [
        back_translate,
        partial(synonym_swap, use_llm=True, rate=0.5),
        transliterate_hinglish,
    ],
}


def first_sentence(doc_id: str) -> str:
    rows = (ROOT / "data/corpus/manifest.jsonl").read_text(encoding="utf-8").splitlines()
    row = next(json.loads(r) for r in rows if json.loads(r)["doc_id"] == doc_id)
    return split_sentences((ROOT / row["path"]).read_text(encoding="utf-8"))[0]


def main() -> None:
    original = first_sentence("mahabharat-01")
    source = canonicalize_sentence(original)
    print(f"ORIGINAL   {original}\nKEY        {source.key}\n")

    for title, attacks in CHAINS.items():
        print("=" * 100 + f"\n{title}")
        try:
            result = chain(original, attacks, seed=7)
        except (LLMUnavailable, LLMRefusal) as e:
            print(f"  skipped: {e}\n")
            continue
        canon = canonicalize_sentence(result.text)
        print(f"  chain:      {' -> '.join(result.chain_names)}")
        for step in result.steps:
            print(f"    - {step.name}: {step.detail}")
        hidden = sum(not ch.isprintable() or ch == "­" for ch in result.text)
        print(f"  attacked:   {result.text}   ({hidden} invisible characters inside)")
        print(f"  script:     {canon.script}")
        print(f"  canonical:  {canon.text}")
        print(f"  key:        {canon.key}")
        print(f"  undone:     {'; '.join(canon.changes) or '-'}")
        print(f"  key similarity to original: {key_similarity(source.key, canon.key):.2f}\n")


if __name__ == "__main__":
    main()
