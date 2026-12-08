from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

SEED = 417
BOOTSTRAP_RESAMPLES = 10_000
SYSTEM_PROMPT = (
    "Solve the math word problem carefully. Show concise reasoning. "
    "End with exactly one final line in this format: Final answer: <number>. "
    "Use only a plain numeric value on that final line, with no units or "
    "extra text after it."
)
NUMBER_PATTERN = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL_ANSWER_PATTERN = re.compile(
    rf"Final answer:\s*(?P<number>{NUMBER_PATTERN})",
    flags=re.IGNORECASE,
)
NUMERIC_PATTERN = re.compile(rf"{NUMBER_PATTERN}\Z")


def _decimal_number(value: str) -> Decimal | None:
    stripped = value.strip()
    if not NUMERIC_PATTERN.fullmatch(stripped):
        return None
    try:
        number = Decimal(stripped.replace(",", ""))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def parse_final_number(response: str) -> Decimal | None:
    """Return one explicitly marked number on the final non-empty line."""
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return None

    matches = [FINAL_ANSWER_PATTERN.fullmatch(line) for line in lines]
    if sum(match is not None for match in matches) != 1:
        return None
    final_match = matches[-1]
    if final_match is None:
        return None
    return _decimal_number(final_match.group("number"))


def parse_gold_number(gold_answer: str) -> Decimal:
    number = _decimal_number(gold_answer)
    if number is None:
        raise ValueError(f"Invalid numeric GSM8K answer: {gold_answer!r}")
    return number


def is_correct_response(response: str, gold_answer: str) -> bool:
    predicted = parse_final_number(response)
    return predicted is not None and predicted == parse_gold_number(gold_answer)


def build_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def bootstrap_accuracy_interval(
    outcomes: Sequence[bool],
    seed: int = SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    if not outcomes:
        raise ValueError("Cannot bootstrap an empty set of outcomes")
    if resamples < 1:
        raise ValueError("Bootstrap resamples must be positive")

    values = np.asarray(outcomes, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(resamples, len(values)), replace=True)
    lower, upper = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return float(lower), float(upper)


def paired_sign_test(
    left: Sequence[bool], right: Sequence[bool]
) -> dict[str, int | float]:
    if len(left) != len(right):
        raise ValueError("Paired outcomes must have equal lengths")
    if not left:
        raise ValueError("Cannot compare empty outcome sets")

    left_wins = sum(a and not b for a, b in zip(left, right, strict=True))
    right_wins = sum(b and not a for a, b in zip(left, right, strict=True))
    discordant = left_wins + right_wins
    p_value = (
        float(binomtest(left_wins, discordant, p=0.5, alternative="two-sided").pvalue)
        if discordant
        else 1.0
    )
    return {
        "left_only_correct": left_wins,
        "right_only_correct": right_wins,
        "discordant_questions": discordant,
        "p_value": p_value,
    }


def cohen_kappa(left: Sequence[bool], right: Sequence[bool]) -> float | None:
    if len(left) != len(right):
        raise ValueError("Rater labels must have equal lengths")
    if not left:
        raise ValueError("Cannot calculate kappa for empty labels")
    value = cohen_kappa_score(left, right)
    if not np.isfinite(value):
        return None
    return float(value)
