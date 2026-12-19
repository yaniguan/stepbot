"""Draft loop: English assay description -> stepbot YAML, gated by `check --mock` and simulate.

The loop is generator-agnostic. A generator is anything implementing `DraftGenerator`
(`generate(request) -> str`); it receives the prompt, the stepbot JSON schema (for
schema-constrained decoding), and the checker/simulator feedback from the previous rounds.
No model is bundled and nothing here calls a hosted API. `ScriptedGenerator` and
`CallableGenerator` are deterministic stubs for tests; `CommandGenerator` pipes each request
as JSON to a local command so any locally hosted model can be plugged in.

Each round: parse the YAML -> `stepbot compile` (schema, volume, tip and lineage checks, plus
the final-state check when the episode carries an expectation) -> `stepbot check --mock` ->
optionally `opentrons.simulate`. Errors are fed back for up to `k` rounds. Python is only
emitted once every gate passes, and a receipt records every round.

The final-state expectation (`stepbot.expect.FinalStateExpectation`) belongs to the episode,
not to the candidate: it is passed to `draft_protocol(..., expect=...)` by the caller, shown to
the generator as read-only context, and a candidate YAML with an ``expect`` key is rejected.

Usage::

    python -m stepbot.draft --schema > stepbot.schema.json
    python -m stepbot.draft "Fill row A ..." --generator-cmd "python my_model.py" \
        -o draft.yaml --receipt draft.receipt.json --python draft.py
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import hashlib
import importlib.util
import io
import json
import logging
import multiprocessing
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Protocol
import warnings

import yaml

from stepbot.catalog import LABWARE_CATALOG, LIQUID_CLASS_CATALOG, PIPETTE_CATALOG
from stepbot.checker import PrimitiveAction, check_protocol_source, reduce_mock_log_actions
from stepbot.compiler import (
    _DECK_ENTRY_KEYS,
    _LIQUID_ENTRY_KEYS,
    _METADATA_KEYS,
    _PIPETTE_ENTRY_KEYS,
    _REQUIREMENTS_KEYS,
    _ROOT_KEYS,
    _STEP_ALLOWED_KEYS,
    _VALID_DISPENSE_POSITION,
    _VALID_NEW_TIP,
    compile_protocol,
)
from stepbot.expect import FinalStateExpectation, load_expectation
from stepbot.models import ValidationError

DRAFT_RECEIPT_SCHEMA = "stepbot-draft-receipt/v1"
DEFAULT_MAX_ROUNDS = 5
DEFAULT_SIMULATE_TIMEOUT_S = 60.0

_NUMBER: dict[str, Any] = {"type": "number"}
_WELLS: dict[str, Any] = {
    "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1}]
}
_KEY_SCHEMAS: dict[str, dict[str, Any]] = {
    "pipette": {"type": "string", "enum": ["left", "right"]},
    "src": _WELLS,
    "source": _WELLS,
    "dst": _WELLS,
    "dest": _WELLS,
    "destination": _WELLS,
    "well": _WELLS,
    "wells": _WELLS,
    "first_well": {"type": "string"},
    "diluent": {"type": "string"},
    "volume": _NUMBER,
    "disposal_volume": _NUMBER,
    "final_volume": _NUMBER,
    "factor": _NUMBER,
    "seconds": _NUMBER,
    "minutes": _NUMBER,
    "n": {"type": "integer", "minimum": 1},
    "count": {"type": "integer", "minimum": 1},
    "reps": {"type": "integer", "minimum": 1},
    "repetitions": {"type": "integer", "minimum": 1},
    "mix_reps": {"type": "integer", "minimum": 0},
    "new_tip": {"type": "string", "enum": sorted(_VALID_NEW_TIP)},
    "dispense_position": {"type": "string", "enum": sorted(_VALID_DISPENSE_POSITION)},
    "multi_aspirate": {"type": "boolean"},
    "allow_contamination": {"type": "boolean"},
    "touch_tip": {"type": "boolean"},
    "well_order": {"type": "string", "enum": ["row", "col"]},
    "liquid_class": {"type": "string", "enum": sorted(LIQUID_CLASS_CATALOG)},
    "text": {"type": "string"},
    "message": {"type": "string"},
    "msg": {"type": "string"},
}


def _keyed_object(keys: set[str], required: Sequence[str] = ()) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {k: _KEY_SCHEMAS.get(k, {}) for k in sorted(keys)},
        "additionalProperties": False,
        **({"required": list(required)} if required else {}),
    }


def protocol_json_schema() -> dict[str, Any]:
    """Return a JSON schema (draft 2020-12) for stepbot protocol YAML/JSON.

    The schema is derived from the compiler's own allowed-key tables and catalogs, so it
    stays in sync with `parse_and_validate`. It is a structural superset: semantic checks
    (volumes, tips, lineage, well names) still run in the compiler.
    """
    step_variants: list[dict[str, Any]] = []
    for kind in sorted(_STEP_ALLOWED_KEYS):
        params = _keyed_object(_STEP_ALLOWED_KEYS[kind])
        if kind == "comment":
            params = {"anyOf": [{"type": "string"}, params]}
        step_variants.append(
            {
                "type": "object",
                "properties": {kind: params},
                "required": [kind],
                "additionalProperties": False,
            }
        )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://github.com/yaniguan/stepbot/protocol.schema.json",
        "title": "stepbot protocol",
        "type": "object",
        "properties": {
            "metadata": {
                **_keyed_object(_METADATA_KEYS),
                "properties": {
                    k: ({"type": "string", "pattern": r"^\d+\.\d+$"} if k == "apiLevel" else {"type": "string"})
                    for k in sorted(_METADATA_KEYS)
                },
            },
            "requirements": _keyed_object(_REQUIREMENTS_KEYS),
            "robot_type": {"type": "string", "enum": ["OT-2", "Flex"]},
            "trash_slot": {"type": ["string", "integer"]},
            "allow_contamination": {"type": "boolean"},
            "deck": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": {
                    **_keyed_object(_DECK_ENTRY_KEYS, required=("labware", "slot")),
                    "properties": {
                        "labware": {"type": "string", "enum": sorted(LABWARE_CATALOG)},
                        "slot": {"type": ["integer", "string"]},
                    },
                },
            },
            "pipettes": {
                "type": "object",
                "minProperties": 1,
                "propertyNames": {"enum": ["left", "right"]},
                "additionalProperties": {
                    **_keyed_object(_PIPETTE_ENTRY_KEYS, required=("tip_racks",)),
                    "properties": {
                        "model": {"type": "string", "enum": sorted(PIPETTE_CATALOG)},
                        "name": {"type": "string", "enum": sorted(PIPETTE_CATALOG)},
                        "tip_racks": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    },
                },
            },
            "liquids": {
                "type": "object",
                "additionalProperties": {
                    **_keyed_object(_LIQUID_ENTRY_KEYS),
                    "properties": {
                        **{k: {"type": "string"} for k in sorted(_LIQUID_ENTRY_KEYS)},
                        "wells": _WELLS,
                        "well": _WELLS,
                        "volume": _NUMBER,
                        "liquid_class": _KEY_SCHEMAS["liquid_class"],
                        "well_order": _KEY_SCHEMAS["well_order"],
                    },
                },
            },
            "steps": {"type": "array", "minItems": 1, "items": {"oneOf": step_variants}},
        },
        "required": ["deck", "pipettes", "steps"],
        "additionalProperties": False,
        "x-root-keys": sorted(_ROOT_KEYS),
    }


# --------------------------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DraftRequest:
    """Everything a generator sees in one round."""

    prompt: str
    round_index: int
    feedback: tuple[str, ...]
    previous_output: str | None
    schema: dict[str, Any]
    output_format: str = "yaml"
    expect: FinalStateExpectation | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "round_index": self.round_index,
            "feedback": list(self.feedback),
            "previous_output": self.previous_output,
            "schema": self.schema,
            "output_format": self.output_format,
            "expect": self.expect.to_dict() if self.expect is not None else None,
        }


class DraftGenerator(Protocol):
    """Pluggable text generator for the draft loop."""

    def generate(self, request: DraftRequest) -> str: ...


class ScriptedGenerator:
    """Deterministic stub: returns `outputs[i]` in round `i` (the last one repeats)."""

    def __init__(self, outputs: Sequence[str]) -> None:
        if not outputs:
            raise ValueError("ScriptedGenerator needs at least one output")
        self.outputs = list(outputs)
        self.requests: list[DraftRequest] = []

    def generate(self, request: DraftRequest) -> str:
        self.requests.append(request)
        return self.outputs[min(request.round_index, len(self.outputs) - 1)]


class CallableGenerator:
    """Adapter for a plain function `fn(request) -> str`."""

    def __init__(self, fn: Callable[[DraftRequest], str]) -> None:
        self.fn = fn

    def generate(self, request: DraftRequest) -> str:
        return self.fn(request)


class CommandGenerator:
    """Run a local command per round; the request is JSON on stdin, the draft is stdout."""

    def __init__(self, command: Sequence[str] | str, *, timeout_s: float = 600.0) -> None:
        self.command = shlex.split(command) if isinstance(command, str) else list(command)
        self.timeout_s = timeout_s

    def generate(self, request: DraftRequest) -> str:
        proc = subprocess.run(
            self.command,
            input=json.dumps(request.as_dict()),
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"generator command exited {proc.returncode}: {proc.stderr.strip()[:400]}"
            )
        return proc.stdout


# --------------------------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GateResult:
    """Outcome of gating one candidate."""

    ok: bool
    stage: str
    errors: tuple[str, ...] = ()
    python: str | None = None
    actions: tuple[PrimitiveAction, ...] = ()


_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)


def extract_code_block(text: str) -> str:
    """Return the first fenced code block in `text`, or `text` itself when unfenced."""
    m = _FENCE_RE.search(text)
    return m.group(1) if m else text


def _simulate_inline(python_src: str) -> tuple[str, ...] | None:
    try:
        from opentrons import simulate as ot_simulate
    except ImportError:
        return None
    prev = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ot_simulate.simulate(io.StringIO(python_src))
    except Exception as exc:  # noqa: BLE001 - any simulator exception is a deny
        return (f"{type(exc).__name__}: {exc}"[:600],)
    finally:
        logging.disable(prev)
    return ()


def _simulate_child(conn: Any, python_src: str) -> None:
    try:
        conn.send(_simulate_inline(python_src))
    except BaseException as exc:  # noqa: BLE001 - report anything to the parent
        conn.send((f"{type(exc).__name__}: {exc}"[:600],))
    finally:
        conn.close()


def raw_simulate_errors(
    python_src: str, *, timeout_s: float = DEFAULT_SIMULATE_TIMEOUT_S
) -> tuple[str, ...] | None:
    """Run plain `opentrons.simulate`; return error strings, or None if unavailable.

    `opentrons.simulate` 8.8.2 does not return on an infinite transfer volume, so on
    platforms with `fork` the call runs in a child process and a timeout becomes an error.
    """
    if importlib.util.find_spec("opentrons") is None:
        return None
    if timeout_s <= 0 or "fork" not in multiprocessing.get_all_start_methods():
        return _simulate_inline(python_src)
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_simulate_child, args=(child, python_src), daemon=True)
    proc.start()
    child.close()
    try:
        if parent.poll(timeout_s):
            result: tuple[str, ...] | None = parent.recv()
            return result
    except EOFError:
        return (f"simulator process exited with code {proc.exitcode}",)
    finally:
        parent.close()
        if proc.is_alive():
            proc.kill()
        proc.join()
    return (f"opentrons.simulate did not finish within {timeout_s:g} s",)


def gate_yaml(
    text: str, *, simulate: bool = False, expect: FinalStateExpectation | None = None
) -> GateResult:
    """Parse -> compile (+ final-state check) -> `check --mock` -> optional simulate.

    `expect` comes from the episode, never from `text`; a candidate carrying its own
    ``expect`` key fails at the compile stage.
    """
    try:
        data = yaml.safe_load(extract_code_block(text))
    except yaml.YAMLError as exc:
        return GateResult(False, "parse", (f"YAML parse error: {exc}"[:600],))
    if not isinstance(data, dict):
        return GateResult(False, "parse", ("top level must be a mapping",))
    try:
        python_src = compile_protocol(data, expect=expect)
    except ValidationError as exc:
        return GateResult(False, "compile", (f"ValidationError: {exc}",))
    mock = check_protocol_source(python_src, use_mock=True)
    if not mock.ok:
        return GateResult(False, "check_mock", tuple(mock.errors), python_src)
    actions = tuple(reduce_mock_log_actions(mock.lines))
    if simulate:
        sim = raw_simulate_errors(python_src)
        if sim:
            return GateResult(False, "simulate", sim, python_src, actions)
        if sim is None:
            return GateResult(True, "check_mock(simulate unavailable)", (), python_src, actions)
    return GateResult(True, "simulate" if simulate else "check_mock", (), python_src, actions)


def gate_python_simulate_only(text: str) -> GateResult:
    """Baseline arm: direct Python, accepted if `opentrons.simulate` raises nothing."""
    python_src = extract_code_block(text)
    sim = raw_simulate_errors(python_src)
    if sim is None:
        return GateResult(False, "unavailable", ("opentrons is not installed",), python_src)
    if sim:
        return GateResult(False, "simulate", sim, python_src)
    mock = check_protocol_source(python_src, use_mock=True)
    actions = tuple(reduce_mock_log_actions(mock.lines)) if mock.ok else ()
    return GateResult(True, "simulate", (), python_src, actions)


# --------------------------------------------------------------------------------------------
# Loop
# --------------------------------------------------------------------------------------------


@dataclass
class DraftResult:
    """Outcome of one draft loop."""

    ok: bool
    rounds: int
    output: str | None
    python: str | None
    actions: tuple[PrimitiveAction, ...]
    receipt: dict[str, Any] = field(default_factory=dict)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_feedback(gate: GateResult) -> tuple[str, ...]:
    """Turn gate errors into feedback lines for the next round."""
    return tuple(f"[{gate.stage}] {err}" for err in gate.errors) or (f"[{gate.stage}] failed",)


def draft_protocol(
    prompt: str,
    generator: DraftGenerator,
    *,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    simulate: bool = False,
    output_format: str = "yaml",
    expect: FinalStateExpectation | None = None,
) -> DraftResult:
    """Run the generate -> gate -> feedback loop for up to `max_rounds` rounds.

    `output_format="yaml"` gates with the stepbot compiler and checker (plus simulate when
    `simulate=True`); `output_format="python"` is the simulate-only baseline arm. `expect`
    is the episode's final-state expectation (YAML arm only).
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    if output_format not in ("yaml", "python"):
        raise ValueError(f"unknown output_format {output_format!r}")
    schema = protocol_json_schema() if output_format == "yaml" else {}
    expect_sha = expect.sha256() if expect is not None else None
    feedback: tuple[str, ...] = ()
    previous: str | None = None
    history: list[dict[str, Any]] = []
    for idx in range(max_rounds):
        request = DraftRequest(prompt, idx, feedback, previous, schema, output_format, expect)
        try:
            text = generator.generate(request)
        except Exception as exc:  # noqa: BLE001 - generator failures end the loop cleanly
            history.append({"round": idx + 1, "ok": False, "stage": "generate", "errors": [str(exc)]})
            break
        gate = gate_yaml(text, simulate=simulate, expect=expect) if output_format == "yaml" else (
            gate_python_simulate_only(text)
        )
        history.append(
            {
                "round": idx + 1,
                "ok": gate.ok,
                "stage": gate.stage,
                "errors": list(gate.errors),
                "output_sha256": _sha(text),
            }
        )
        if gate.ok:
            receipt = {
                "schema": DRAFT_RECEIPT_SCHEMA,
                "prompt_sha256": _sha(prompt),
                "output_format": output_format,
                "expect_sha256": expect_sha,
                "ok": True,
                "rounds": idx + 1,
                "max_rounds": max_rounds,
                "output_sha256": _sha(text),
                "python_sha256": _sha(gate.python) if gate.python is not None else None,
                "n_actions": len(gate.actions),
                "history": history,
            }
            return DraftResult(True, idx + 1, text, gate.python, gate.actions, receipt)
        if gate.stage == "unavailable":
            break
        feedback = format_feedback(gate)
        previous = text
    receipt = {
        "schema": DRAFT_RECEIPT_SCHEMA,
        "prompt_sha256": _sha(prompt),
        "output_format": output_format,
        "expect_sha256": expect_sha,
        "ok": False,
        "rounds": len(history),
        "max_rounds": max_rounds,
        "history": history,
    }
    return DraftResult(False, len(history), None, None, (), receipt)


def action_trace(protocol: dict[str, Any]) -> tuple[PrimitiveAction, ...]:
    """Canonical mock action trace of a protocol dict (used to score against gold)."""
    res = check_protocol_source(compile_protocol(protocol), use_mock=True)
    if not res.ok:
        raise ValueError(f"gold protocol fails check --mock: {'; '.join(res.errors)}")
    return tuple(reduce_mock_log_actions(res.lines))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m stepbot.draft",
        description="Draft a stepbot YAML protocol from English, gated by check --mock.",
    )
    parser.add_argument("prompt", nargs="?", help="English assay description.")
    parser.add_argument("--schema", action="store_true", help="Print the JSON schema and exit.")
    parser.add_argument(
        "--generator-cmd",
        default=None,
        help="Local command that reads a JSON request on stdin and prints a YAML draft.",
    )
    parser.add_argument("-k", "--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    parser.add_argument("--simulate", action="store_true", help="Also gate on opentrons.simulate.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Accepted YAML path.")
    parser.add_argument("--receipt", type=Path, default=None, help="Receipt JSON path.")
    parser.add_argument("--python", type=Path, default=None, help="Emit Python after passing.")
    parser.add_argument(
        "--expect",
        type=Path,
        default=None,
        help="Expected final deck state JSON (from `stepbot expect`) the draft must reach.",
    )
    args = parser.parse_args(argv)

    if args.schema:
        print(json.dumps(protocol_json_schema(), indent=2))
        return 0
    if not args.prompt or not args.generator_cmd:
        parser.error("a prompt and --generator-cmd are required unless --schema is given")
    result = draft_protocol(
        args.prompt,
        CommandGenerator(args.generator_cmd),
        max_rounds=args.max_rounds,
        simulate=args.simulate,
        expect=load_expectation(args.expect) if args.expect is not None else None,
    )
    if args.receipt is not None:
        args.receipt.write_text(json.dumps(result.receipt, indent=2) + "\n", encoding="utf-8")
    if not result.ok:
        last = result.receipt["history"][-1] if result.receipt["history"] else {}
        print(f"draft failed after {result.rounds} round(s): {last.get('errors')}", file=sys.stderr)
        return 1
    assert result.output is not None
    if args.output is not None:
        args.output.write_text(extract_code_block(result.output), encoding="utf-8", newline="\n")
    if args.python is not None and result.python is not None:
        args.python.write_text(result.python, encoding="utf-8", newline="\n")
    print(f"draft passed in {result.rounds} round(s); {len(result.actions)} actions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
