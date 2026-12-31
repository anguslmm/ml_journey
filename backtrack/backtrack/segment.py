"""Ways to cut a reasoning trace into steps.

A "step" is the unit we check and, later, roll back. Too small (a single line of algebra) and there are
hundreds per trace, so finding "the step that went wrong" is nearly meaningless. Too big and rolling
back throws away good work. The pilot compares these options on real traces.
"""

import re

# Paragraphs where reasoning models change direction or check themselves.
TURNS = re.compile(r"^(wait|hmm|alternatively|actually|hold on|but wait|let me (check|verify|double[- ]check|re-?examine)"
                   r"|however|no,|oh|on second thought|let's (check|verify))\b", re.I)


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def merged(text: str, count, min_tokens: int) -> list[str]:
    """Paragraphs joined until each step has at least min_tokens tokens."""
    steps, cur = [], []
    for p in paragraphs(text):
        cur.append(p)
        if count("\n\n".join(cur)) >= min_tokens:
            steps.append("\n\n".join(cur))
            cur = []
    if cur:
        if steps and count("\n\n".join(cur)) < min_tokens // 2:
            steps[-1] += "\n\n" + "\n\n".join(cur)
        else:
            steps.append("\n\n".join(cur))
    return steps


def at_turns(text: str) -> list[str]:
    """A new step wherever the model starts a paragraph by reconsidering ("Wait", "Alternatively", ...)."""
    steps: list[list[str]] = [[]]
    for p in paragraphs(text):
        if TURNS.match(p.strip()) and steps[-1]:
            steps.append([])
        steps[-1].append(p)
    return ["\n\n".join(s) for s in steps if s]


def methods(count) -> dict:
    return {
        "paragraphs": paragraphs,
        "merged_64": lambda t: merged(t, count, 64),
        "merged_128": lambda t: merged(t, count, 128),
        "merged_256": lambda t: merged(t, count, 256),
        "at_turns": at_turns,
    }
