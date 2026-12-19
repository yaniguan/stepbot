"""Duty cycle, deck merging and co-execution trajectories."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from stepbot.cli import main
from stepbot.coexec import (
    TRAJECTORY_SCHEMA,
    check_schedule,
    coexecute,
    duty_cycle,
    merge_decks,
    protocol_ops,
)
from stepbot.compiler import load_protocol_data, parse_and_validate
from stepbot.models import ProtocolSpec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _data(name: str) -> dict[str, Any]:
    return load_protocol_data(EXAMPLES / f"{name}.yaml")


def _with_incubation(name: str, minutes: float, short_s: float = 60) -> dict[str, Any]:
    """Example protocol with a long incubation and a short timed delay before its last step."""
    data = copy.deepcopy(_data(name))
    steps = data["steps"]
    mid = len(steps) // 2
    data["steps"] = (
        steps[:mid] + [{"delay": {"minutes": minutes}}] + steps[mid:-1]
        + [{"delay": {"seconds": short_s}}] + steps[-1:]
    )
    return data


def _spec(data: dict[str, Any]) -> ProtocolSpec:
    return parse_and_validate(data)


def test_duty_cycle_counts_delays_as_idle() -> None:
    base = duty_cycle(_spec(_data("plate_fill")))
    slow = duty_cycle(_spec(_with_incubation("plate_fill", 30)))
    assert base["duty_cycle"] > 0.9
    assert slow["delay_s"] == pytest.approx(base["delay_s"] + 30 * 60 + 60)
    assert slow["active_s"] == pytest.approx(base["active_s"])
    assert slow["duty_cycle"] < 0.2


def test_merge_decks_remaps_slots_and_flags_mount_conflicts() -> None:
    specs = {n: _spec(_data(n)) for n in ("plate_fill", "dilution_series")}
    plan = merge_decks(specs)
    assert plan.feasible
    slots = [s for m in plan.slot_map.values() for s in m.values()]
    assert len(slots) == len(set(slots)) == 6
    assert plan.slot_map["plate_fill"] == {"plate": "1", "reservoir": "2", "tips": "3"}

    clash = copy.deepcopy(_data("reservoir_mix"))
    clash["pipettes"]["left"], clash["pipettes"]["right"] = clash["pipettes"]["right"], clash["pipettes"]["left"]
    for step in clash["steps"]:
        for body in step.values():
            if isinstance(body, dict) and "pipette" in body:
                body["pipette"] = {"left": "right", "right": "left"}[body["pipette"]]
    plan2 = merge_decks({"a": specs["plate_fill"], "b": _spec(clash)})
    assert not plan2.feasible and any("mount left" in c for c in plan2.conflicts)
    with pytest.raises(ValueError, match="cannot share one deck"):
        coexecute({"a": specs["plate_fill"], "b": _spec(clash)})

    too_many = {f"p{i}": specs["plate_fill"] for i in range(4)}
    assert any("no free slot" in c for c in merge_decks(too_many).conflicts)


def test_interleaving_fills_incubations_and_keeps_tight_delays() -> None:
    specs = {
        "fill": _spec(_with_incubation("plate_fill", 20)),
        "dil": _spec(_with_incubation("dilution_series", 20)),
    }
    res = coexecute(specs)
    m = res.metrics
    assert m["speedup_vs_serial"] > 1.3
    assert m["gantry_utilization"] > m["gantry_utilization_serial"]
    assert m["n_tight_delays"] >= 2
    chains: dict[str, list[Any]] = {}
    for op in res.ops:
        chains.setdefault(op.protocol_id, []).append(op)
    assert check_schedule(chains) == []
    for ops in chains.values():
        for prev, cur in zip(ops, ops[1:]):
            if prev.kind == "hold" and prev.pad_class == "tight_window":
                assert cur.start_s == pytest.approx(prev.end_s)


def test_checker_and_trajectory_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ops = protocol_ops("x", _spec(_with_incubation("plate_fill", 5)))
    for op in ops:
        op.start_s = 0.0
    errs = check_schedule({"x": ops})
    assert any("before step" in e for e in errs)

    res = coexecute({"fill": _spec(_data("plate_fill")), "dil": _spec(_data("dilution_series"))})
    d = res.to_dict()
    assert d["schema"] == TRAJECTORY_SCHEMA and d["capacities"]["gantry"] == 1
    assert "DECK P2.plate slot 1 -> 4" in d["text"]
    json.dumps(d)

    out = tmp_path / "traj.json"
    files = [str(EXAMPLES / "plate_fill.yaml"), str(EXAMPLES / "dilution_series.yaml")]
    assert main(["coexec", *files, "-o", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_remapped_labware"] == 3
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == TRAJECTORY_SCHEMA


def test_tight_window_delay_does_not_stretch_after_preceding_block():
    """Issue #51: tight delay must start immediately when preceding block ends."""
    from stepbot.coexec import Op, check_schedule, schedule

    a_ops = [
        Op(protocol_id="A", step_index=0, kind="active", resource="gantry", duration_s=100.0, text="dispense"),
        Op(protocol_id="A", step_index=1, kind="hold", resource="hold", duration_s=10.0, text="delay 10s", pad_class="tight_window"),
        Op(protocol_id="A", step_index=2, kind="active", resource="gantry", duration_s=20.0, text="quench"),
    ]
    b_ops = [
        Op(protocol_id="B", step_index=0, kind="active", resource="gantry", duration_s=50.0, text="other"),
    ]
    chains = {"A": a_ops, "B": b_ops}
    schedule(chains)
    assert check_schedule(chains) == []
    assert abs(a_ops[1].start_s - a_ops[0].end_s) < 1e-6
    assert abs(a_ops[2].start_s - a_ops[1].end_s) < 1e-6
