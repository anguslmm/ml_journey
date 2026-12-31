"""All steps, by kind."""

from .base import Step
from .simple import Generate, ImportHub, TrainTokenizer
from .evaluate import Evaluate, Host, Merge
from .sae import TrainSAE
from .script import Script
from .train import Train
from .reasoning import LabelSteps, Solve, SplitSteps
from .probing import AccuracyVsTokens, RecordActivations, SimulateRollback, SolveWithRollback, TrainDetector

STEPS: dict[str, Step] = {s.kind: s for s in (
    ImportHub(), TrainTokenizer(), Train(), Generate(), Evaluate(), Merge(), Host(), TrainSAE(), Script(),
    Solve(), SplitSteps(), LabelSteps(), RecordActivations(), TrainDetector(), SimulateRollback(), SolveWithRollback(),
    AccuracyVsTokens(),
)}
