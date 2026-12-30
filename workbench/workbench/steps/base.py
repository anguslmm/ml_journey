"""Steps: things you can do to blocks.

Each step declares its input slots, its settings, and a check() that explains in plain
English whether a set of inputs and settings will work. Checks only return an "error"
for things that cannot work; anything merely unusual is a "warning" so experiments are
never blocked.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from ..blocks import Block

if TYPE_CHECKING:
    from ..backends.base import BackendInfo


@dataclass
class Slot:
    name: str
    label: str
    accepts: list[str]  # block types
    help: str
    optional: bool = False


@dataclass
class Choice:
    value: Any
    label: str
    help: str = ""


@dataclass
class Setting:
    key: str
    label: str
    kind: str  # "choice" | "int" | "float" | "bool" | "text" | "lines" | "code"
    default: Any
    help: str
    choices: list[Choice] = field(default_factory=list)
    min: float | None = None
    max: float | None = None
    advanced: bool = False


@dataclass
class Issue:
    level: str  # "error" | "warning" | "note"
    message: str
    where: str | None = None  # slot name or setting key


@dataclass
class Estimate:
    """Rough numbers shown before launch. Every field is optional."""

    params: int | None = None
    trainable_params: int | None = None
    memory_gb: float | None = None
    seconds: float | None = None
    tokens: int | None = None
    cost: float | None = None  # dollars, for rented machines
    assumptions: list[str] = field(default_factory=list)


@dataclass
class Plan:
    """The result of checking a step: what it is, what's wrong, what it will cost."""

    summary: str  # one plain-English sentence on what this step will do
    issues: list[Issue]
    estimate: Estimate
    settings: dict[str, Any]  # the settings with defaults filled in
    outputs: list[str]  # block types it will make

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ok"] = self.ok
        return d


class Step:
    kind: str = ""
    label: str = ""
    summary: str = ""
    slots: list[Slot] = []
    makes: list[str] = []
    families: tuple[str, ...] = ("text",)  # the model families this step works with

    def settings(self, inputs: dict[str, Block]) -> list[Setting]:
        """Settings can depend on the inputs, such as which goals a model family offers."""
        return []

    def fill(self, inputs: dict[str, Block], settings: dict[str, Any]) -> dict[str, Any]:
        filled = {s.key: s.default for s in self.settings(inputs)}
        filled.update({k: v for k, v in settings.items() if v is not None})
        return filled

    def check_slots(self, inputs: dict[str, Block]) -> list[Issue]:
        issues = []
        known = {s.name for s in self.slots}
        for name in inputs:
            if name not in known:
                issues.append(Issue("error", f"This step has no input called {name!r}.", name))
        for slot in self.slots:
            block = inputs.get(slot.name)
            if block is None:
                if not slot.optional:
                    issues.append(Issue("error", f"Needs {slot.label.lower()}.", slot.name))
                continue
            if block.type not in slot.accepts:
                wanted = " or ".join(slot.accepts)
                issues.append(Issue(
                    "error", f"{block.name} is a {block.type}, but this slot takes a {wanted}.", slot.name
                ))
        return issues

    def check_settings(self, inputs: dict[str, Block], settings: dict[str, Any]) -> list[Issue]:
        issues = []
        for s in self.settings(inputs):
            v = settings.get(s.key)
            if v is None:
                continue
            if s.kind == "choice" and s.choices and v not in [c.value for c in s.choices]:
                options = ", ".join(str(c.label) for c in s.choices)
                issues.append(Issue("error", f"{s.label} must be one of: {options}.", s.key))
            if s.kind == "bool" and not isinstance(v, bool):
                issues.append(Issue("error", f"{s.label} must be on or off.", s.key))
            if s.kind in ("int", "float"):
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    issues.append(Issue("error", f"{s.label} must be a number.", s.key))
                    continue
                if s.min is not None and v < s.min:
                    issues.append(Issue("error", f"{s.label} must be at least {s.min:g}.", s.key))
                if s.max is not None and v > s.max:
                    issues.append(Issue("error", f"{s.label} must be at most {s.max:g}.", s.key))
        return issues

    def plan(self, inputs: dict[str, Block], settings: dict[str, Any], backend: "BackendInfo") -> Plan:
        issues = self.check_slots(inputs)
        if any(i.level == "error" for i in issues):
            # Don't try to reason about settings when the inputs themselves don't fit.
            return Plan(self.summary, issues, Estimate(), settings, self.makes)
        settings = self.fill(inputs, settings)
        issues += self.check_settings(inputs, settings)
        if any(i.level == "error" for i in issues):
            return Plan(self.summary, issues, Estimate(), settings, self.makes)
        summary, more, estimate = self.check(inputs, settings, backend)
        return Plan(summary, issues + more, estimate, settings, self.makes)

    def check(
        self, inputs: dict[str, Block], settings: dict[str, Any], backend: "BackendInfo"
    ) -> tuple[str, list[Issue], Estimate]:
        return self.summary, [], Estimate()

    def run(self, ctx: "RunContext") -> None:
        raise NotImplementedError

    def describe(self, inputs: dict[str, Block] | None = None) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "summary": self.summary,
            "slots": [asdict(s) for s in self.slots],
            "settings": [asdict(s) for s in self.settings(inputs or {})],
            "makes": self.makes,
        }


class RunContext:
    """What a step sees while running inside a worker."""

    def __init__(
        self,
        run_id: str,
        inputs: dict[str, Block],
        settings: dict[str, Any],
        workdir: str,
        emit: Callable[[str, dict], None],
        new_block: Callable[..., Block],
        should_stop: Callable[[], bool],
    ):
        self.run_id = run_id
        self.inputs = inputs
        self.settings = settings
        self.workdir = workdir
        self.emit = emit  # emit(kind, data): "log", "metric", "sample", "progress", "stage"
        self.new_block = new_block  # new_block(type, name, family, attrs, files_from=path)
        self.should_stop = should_stop
        # update_block(block_id, attrs, family=None): merge attrs, and optionally correct the family
        # once the files show what kind of model it is.
        self.update_block: Callable[..., None] = lambda block_id, attrs, family=None: None

    def log(self, message: str) -> None:
        self.emit("log", {"message": message})

    def stage(self, name: str) -> None:
        self.emit("stage", {"name": name})


class StopRequested(Exception):
    """Raised inside a step when the user cancels the run."""
