"""All steps, by kind."""

from .base import Step
from .simple import Generate, ImportHub, TrainTokenizer
from .script import Script
from .train import Train

STEPS: dict[str, Step] = {s.kind: s for s in (ImportHub(), TrainTokenizer(), Train(), Generate(), Script())}
