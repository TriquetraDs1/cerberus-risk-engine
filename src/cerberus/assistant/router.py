"""Send a lookup to a small cheap model and a question that needs reasoning to a large one.

A keyword heuristic, on purpose: asking a model which model to use would cost a call to save a
call. It errs toward the large model, since the failure there is money and the failure the other
way is a shallow answer about why money was blocked.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

_NEEDS_REASONING = re.compile(
    r"\b(why|how come|compare|versus|vs|difference|explain|investigate|should|trade-?offs?|weak|weakness|"
    r"limitations?|wrong|confident|trust|devil|challenge|convince|improve|risk of|what if)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Route:
    tier: str  # "small" | "large"
    model: str
    effort: str


def choose(question: str, n_turns: int = 1) -> Route:
    if n_turns > 1 or len(question) > 160 or _NEEDS_REASONING.search(question):
        return Route("large", os.getenv("CERBERUS_ASSISTANT_MODEL", "claude-opus-5-6"), "medium")
    return Route("small", os.getenv("CERBERUS_ASSISTANT_SMALL_MODEL", "claude-haiku-5-5"), "low")
