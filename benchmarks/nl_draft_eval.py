"""Evaluation harness for the NL-to-YAML draft loop (`stepbot.draft`, issue #46).

Builds a deterministic English prompt suite whose gold YAML is the bundled examples and the
public-assay fixtures, runs one or more *arms* through `draft_protocol`, and reports:

* pass rate within k rounds,
* action-trace match against the gold protocol (canonical mock trace, exact sequence),
* mean rounds for passing prompts,
* outputs that pass `opentrons.simulate` but fail stepbot's own checks (Python arm).

Generators are pluggable. This file only ships deterministic stub arms, so the numbers it
produces measure the *harness and the gates*, not a language model:

* ``stub_oracle``            -- returns the gold YAML in round 1.
* ``stub_fault_then_repair`` -- round 1 returns a seeded fault from `seeded_faults.py`;
  after any feedback it returns the gold YAML.
* ``stub_python_fault``      -- direct-Python baseline: always returns the seeded fault's
  unchecked Python, gated by `opentrons.simulate` only.

With ``--expect dest|full`` every episode carries an environment-owned final-state
expectation derived by simulating the gold protocol (`stepbot.expect.derive_expectation`). It
is passed to `draft_protocol(..., expect=...)` by the harness; the generator only sees it as
read-only request context and cannot supply or edit it.

To evaluate a real model, pass ``--generator-cmd`` (a local command that reads the JSON
request on stdin and prints a draft); it is run as the ``command`` arm.

Usage::

    python benchmarks/nl_draft_eval.py --suite 20 --output benchmarks/nl_draft_stub_report.json
"""

from __future__ import annotations

import argparse
import importlib.util
from collections.abc import Callable
import json
from pathlib import Path
import sys
import time
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
BENCH_DIR = str(REPO_ROOT / "benchmarks")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from public_protocols_eval import build_public_assay_suite  # noqa: E402

from stepbot.checker import check_protocol_source  # noqa: E402
from stepbot.compiler import load_protocol_data  # noqa: E402
from stepbot.draft import (  # noqa: E402
    CommandGenerator,
    DraftGenerator,
    DraftRequest,
    ScriptedGenerator,
    action_trace,
    draft_protocol,
)
from stepbot.expect import EXPECT_MODES, derive_expectation  # noqa: E402

EXAMPLE_FILES = ("dilution_series.yaml", "plate_fill.yaml", "reservoir_mix.yaml")


# --------------------------------------------------------------------------------------------
# Prompt suite
# --------------------------------------------------------------------------------------------


def _fmt_wells(raw: Any) -> str:
    if isinstance(raw, list):
        return ", ".join(str(w) for w in raw)
    return str(raw)


def _fmt_num(value: Any) -> str:
    return f"{float(value):g}" if isinstance(value, (int, float)) else str(value)


def _describe_step(kind: str, p: Any) -> str:
    if not isinstance(p, dict):
        return f"note '{p}'" if kind == "comment" else kind
    src = p.get("src", p.get("source"))
    dst = p.get("dst", p.get("dest", p.get("destination")))
    extras = [
        f"{k.replace('_', ' ')} {_fmt_num(v) if not isinstance(v, (list, dict)) else json.dumps(v)}"
        for k, v in p.items()
        if k not in ("src", "source", "dst", "dest", "destination", "volume", "pipette", "text", "message")
    ]
    tail = f" ({'; '.join(extras)})" if extras else ""
    who = f" with the {p['pipette']} pipette" if "pipette" in p else ""
    if kind in ("transfer", "distribute"):
        return f"{kind} {_fmt_num(p.get('volume'))} uL from {_fmt_wells(src)} to {_fmt_wells(dst)}{who}{tail}"
    if kind == "mix":
        return f"mix {_fmt_wells(p.get('wells', p.get('well')))} at {_fmt_num(p.get('volume'))} uL{who}{tail}"
    if kind == "discard":
        return f"discard {_fmt_num(p.get('volume'))} uL from {_fmt_wells(src)}{who}{tail}"
    if kind == "dilution_series":
        return f"run a dilution series{who}{tail}"
    if kind in ("delay", "pause"):
        return f"{kind}{tail}"
    if kind == "comment":
        return f"note '{p.get('text', p.get('message', ''))}'"
    return f"{kind}{tail}"


def render_prompt(proto: dict[str, Any]) -> str:
    """Deterministically describe a gold protocol in 3-4 English sentences."""
    meta = proto.get("metadata", {})
    deck = ", ".join(
        f"{d['labware']} as '{alias}' in slot {d['slot']}" for alias, d in proto["deck"].items()
    )
    pips = ", ".join(
        f"a {p.get('model', p.get('name'))} on the {mount} mount using tip racks {', '.join(p['tip_racks'])}"
        for mount, p in proto["pipettes"].items()
    )
    robot = proto.get("robot_type") or (proto.get("requirements") or {}).get("robotType")
    sentences = [
        f"Write a protocol for the {robot or 'OT-2'} named '{meta.get('name', 'protocol')}'"
        + (f" at API level {meta['apiLevel']}" if "apiLevel" in meta else "")
        + f" with {deck}, and {pips}."
    ]
    liquids = proto.get("liquids") or {}
    if liquids:
        sentences.append(
            "Load "
            + "; ".join(
                f"{_fmt_num(v['volume'])} uL of {name} in {_fmt_wells(v.get('wells', v.get('well')))}"
                + (f" ({v['liquid_class']})" if "liquid_class" in v else "")
                for name, v in liquids.items()
            )
            + "."
        )
    steps = [_describe_step(str(k), v) for s in proto["steps"] for k, v in s.items()]
    sentences.append("Then, in order: " + "; ".join(steps) + ".")
    return " ".join(sentences)


def prompt_suite(size: int = 20) -> list[dict[str, Any]]:
    """Return the 20-prompt (3 examples + 17 assays) or 36-prompt (public assays) suite."""
    public = build_public_assay_suite()
    items: list[tuple[str, dict[str, Any]]]
    if size == 36:
        items = [(aid, proto) for aid, _fam, proto in public]
    elif size == 20:
        items = [
            (f"example_{Path(n).stem}", load_protocol_data(REPO_ROOT / "examples" / n))
            for n in EXAMPLE_FILES
        ]
        items += [(aid, proto) for aid, _fam, proto in public[0:34:2]]
    else:
        raise ValueError("suite size must be 20 or 36")
    return [
        {"index": idx, "prompt_id": pid, "prompt": render_prompt(proto), "gold": proto}
        for idx, (pid, proto) in enumerate(items)
    ]


# --------------------------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------------------------

ArmFactory = Callable[[dict[str, Any]], tuple[DraftGenerator, str]]


def _gold_yaml(item: dict[str, Any]) -> str:
    return yaml.safe_dump(item["gold"], sort_keys=False)


def _first_mutant(item: dict[str, Any], seed: int) -> Any:
    """Pick one non-equivalent seeded fault per prompt, rotating operators by prompt index."""
    from seeded_faults import build_mutants

    mutants = [m for m in build_mutants(seed=seed, protocol_ids=[item["prompt_id"]]) if not m.equivalent]
    return mutants[item["index"] % len(mutants)] if mutants else None


def make_arms(seed: int, generator_cmd: str | None = None) -> dict[str, ArmFactory]:
    def oracle(item: dict[str, Any]) -> tuple[DraftGenerator, str]:
        return ScriptedGenerator([_gold_yaml(item)]), "yaml"

    def fault_then_repair(item: dict[str, Any]) -> tuple[DraftGenerator, str]:
        m = _first_mutant(item, seed)
        gold = _gold_yaml(item)
        if m is None:
            return ScriptedGenerator([gold]), "yaml"
        return ScriptedGenerator([m.protocol_yaml, gold]), "yaml"

    def python_fault(item: dict[str, Any]) -> tuple[DraftGenerator, str]:
        m = _first_mutant(item, seed)
        if m is None or m.raw_python is None:
            from stepbot.compiler import compile_protocol

            return ScriptedGenerator([compile_protocol(item["gold"])]), "python"
        return ScriptedGenerator([m.raw_python]), "python"

    arms: dict[str, ArmFactory] = {
        "stub_oracle": oracle,
        "stub_fault_then_repair": fault_then_repair,
        "stub_python_fault": python_fault,
    }
    if generator_cmd:
        arms["command"] = lambda item: (CommandGenerator(generator_cmd), "yaml")
    return arms


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------


def evaluate_arm(
    suite: list[dict[str, Any]],
    factory: ArmFactory,
    *,
    max_rounds: int = 5,
    simulate: bool = False,
    expect_mode: str | None = None,
) -> dict[str, Any]:
    rows = []
    for item in suite:
        generator, fmt = factory(item)
        expect = (
            derive_expectation(item["gold"], mode=expect_mode)
            if expect_mode is not None and fmt == "yaml"
            else None
        )
        result = draft_protocol(
            item["prompt"],
            generator,
            max_rounds=max_rounds,
            simulate=simulate and fmt == "yaml",
            output_format=fmt,
            expect=expect,
        )
        match = result.ok and result.actions == action_trace(item["gold"])
        stepbot_fault = None
        if result.ok and fmt == "python" and result.python is not None:
            stepbot_fault = not check_protocol_source(result.python, use_mock=True).ok
        rows.append(
            {
                "prompt_id": item["prompt_id"],
                "ok": result.ok,
                "rounds": result.rounds,
                "trace_match": match,
                "passes_simulate_fails_stepbot": stepbot_fault,
                "first_round_stage": result.receipt["history"][0]["stage"]
                if result.receipt["history"]
                else None,
            }
        )
    n = len(rows)
    passed = [r for r in rows if r["ok"]]
    return {
        "n_prompts": n,
        "pass": len(passed),
        "pass_rate": round(len(passed) / n, 4) if n else None,
        "trace_match": sum(1 for r in rows if r["trace_match"]),
        "trace_match_rate": round(sum(1 for r in rows if r["trace_match"]) / n, 4) if n else None,
        "mean_rounds_passing": round(sum(r["rounds"] for r in passed) / len(passed), 4)
        if passed
        else None,
        "passes_simulate_fails_stepbot": sum(
            1 for r in rows if r["passes_simulate_fails_stepbot"]
        ),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", type=int, default=20, choices=(20, 36))
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("-k", "--max-rounds", type=int, default=5)
    parser.add_argument("--simulate", action="store_true", help="Also gate YAML on simulate.")
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument(
        "--expect",
        choices=("none", *EXPECT_MODES),
        default="none",
        help="Final-state expectation derived from the gold protocol and attached to each episode.",
    )
    parser.add_argument("--generator-cmd", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--export-prompts", type=Path, default=None)
    args = parser.parse_args(argv)

    suite = prompt_suite(args.suite)
    if args.export_prompts is not None:
        args.export_prompts.write_text(
            json.dumps(
                [{"prompt_id": i["prompt_id"], "prompt": i["prompt"]} for i in suite], indent=2
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    arms = make_arms(args.seed, args.generator_cmd)
    selected = args.arms or list(arms)
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "suite_size": args.suite,
        "seed": args.seed,
        "max_rounds": args.max_rounds,
        "simulate_available": importlib.util.find_spec("opentrons") is not None,
        "simulate_gate": bool(args.simulate),
        "expect_mode": args.expect,
        "note": "stub_* arms are deterministic stubs that test the loop and gates, not a model",
        "arms": {
            name: evaluate_arm(
                suite,
                arms[name],
                max_rounds=args.max_rounds,
                simulate=args.simulate,
                expect_mode=None if args.expect == "none" else args.expect,
            )
            for name in selected
        },
    }
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    if args.output is not None:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, arm in report["arms"].items():
        print(
            f"{name}: pass {arm['pass']}/{arm['n_prompts']}, trace match "
            f"{arm['trace_match']}/{arm['n_prompts']}, mean rounds {arm['mean_rounds_passing']}, "
            f"passes simulate but fails stepbot {arm['passes_simulate_fails_stepbot']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
