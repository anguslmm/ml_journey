"""Problems with known answers."""

import random

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]


def boxed(solution: str) -> str:
    """The contents of the last \\boxed{...} in a worked solution."""
    i = solution.rfind("\\boxed")
    if i < 0:
        return solution.strip()
    j = solution.index("{", i)
    depth = 0
    for k in range(j, len(solution)):
        depth += {"{": 1, "}": -1}.get(solution[k], 0)
        if depth == 0:
            return solution[j + 1:k]
    return solution[j + 1:]


def math_level5(split: str = "test") -> list[dict]:
    from datasets import load_dataset

    out = []
    for subject in MATH_SUBJECTS:
        for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", subject, split=split)):
            if r["level"] == "Level 5":
                out.append({"id": f"math-{subject}-{split}-{i}", "source": "MATH L5", "subject": subject,
                            "problem": r["problem"], "answer": boxed(r["solution"])})
    return out


def aime2025() -> list[dict]:
    from datasets import load_dataset

    return [{"id": f"aime25-{r['id']}", "source": "AIME 2025", "subject": "competition",
             "problem": r["problem"], "answer": str(r["answer"])} for r in load_dataset("math-ai/aime25", split="test")]


def pilot_set(n_math: int, n_aime: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    math, aime = math_level5(), aime2025()
    return rng.sample(math, n_math) + rng.sample(aime, n_aime)
