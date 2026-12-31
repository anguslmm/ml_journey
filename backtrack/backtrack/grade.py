"""Is a model's final answer right? Symbolic equivalence, so 1/2, 0.5 and \\frac{1}{2} all match."""

from math_verify import parse, verify


def split_thinking(text: str) -> tuple[str, str | None]:
    """The reasoning and the final answer part. None for the answer if the model never finished thinking."""
    if "</think>" in text:
        think, answer = text.split("</think>", 1)
        return think.replace("<think>", "").strip(), answer.strip()
    return text.replace("<think>", "").strip(), None


def is_correct(response: str, gold: str) -> bool:
    _, answer = split_thinking(response)
    if answer is None:
        return False  # ran out of tokens while thinking
    try:
        return bool(verify(parse(f"${gold}$"), parse(answer)))
    except Exception:
        return False
