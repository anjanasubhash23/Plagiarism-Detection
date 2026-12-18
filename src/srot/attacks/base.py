"""The shared shape of every attack, and chain() to stack them. See DECISIONS.md D23.

Every attack is a plain function:

    def some_attack(text: str, rng: random.Random, **options) -> Attacked

- `rng` is the only source of randomness, so a seed reproduces an attack exactly.
  (LLM steps are made reproducible by the llm cache instead.)
- The returned `Attacked` holds the new text and a list of `Step` records, which the
  benchmark uses as ground truth for "which transformations were applied".
"""

import random
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    name: str  # attack function name, e.g. "synonym_swap"
    detail: str  # human-readable summary of what was done
    params: dict = field(default_factory=dict)  # the options and facts needed to replay it


@dataclass(frozen=True)
class Attacked:
    text: str
    steps: list[Step]

    @property
    def chain_names(self) -> list[str]:
        return [step.name for step in self.steps]


Attack = Callable[[str, random.Random], Attacked]


def chain(text: str, attacks: list[Attack], seed: int = 0) -> Attacked:
    """Apply attacks in order; each one gets the previous one's output.

    Options are bound beforehand, e.g. functools.partial(synonym_swap, rate=0.3).
    One rng is shared by the whole chain, so (text, attacks, seed) fully determines
    the result.
    """
    rng = random.Random(seed)
    steps: list[Step] = []
    for attack in attacks:
        result = attack(text, rng)
        text = result.text
        steps.extend(result.steps)
    return Attacked(text=text, steps=steps)
