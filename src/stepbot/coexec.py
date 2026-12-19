"""Robot duty cycle, deck merging and co-execution trajectories for compiled protocols.

A validated ``ProtocolSpec`` runs as one thread on one robot: while it sits in a ``delay`` the
pipette is idle. This module measures that idle share (duty cycle), checks whether several
protocols can share one deck and one set of pipette mounts (slot remapping, mount conflicts),
interleaves them on the single gantry with time padding around short delays, and exports the
plan as a ``protocol-trajectory/v1`` record for sequence-model training.

Delays are split into two padding classes:

* ``tight_window`` (``seconds <= tight_delay_max_s``, default 300 s): the delay is a timed
  incubation that must be followed immediately by the next liquid-handling block, so the delay
  and that block are scheduled as one coupled unit and the gantry is reserved at the deadline.
* ``flexible_hold``: longer delays; other protocols run inside them.

Durations come from a documented ``TimingModel`` and the pipettes' nominal flow rates; they are
estimates, not measured run times.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from typing import Any

from stepbot.models import (
    CommentStep,
    DelayStep,
    DiscardStep,
    DistributeStep,
    DropTipStep,
    LoweredStep,
    MixStep,
    PauseStep,
    PickUpTipStep,
    ProtocolSpec,
    TransferStep,
)

TRAJECTORY_SCHEMA = "protocol-trajectory/v1"
OT2_SLOTS: tuple[str, ...] = tuple(str(i) for i in range(1, 12))
FLEX_SLOTS: tuple[str, ...] = tuple(f"{r}{c}" for r in "ABCD" for c in (1, 2, 3))


@dataclass(frozen=True)
class TimingModel:
    """Seconds per motion primitive (gantry move, tip handling); flow rates come from the spec."""

    move_s: float = 3.0
    tip_s: float = 4.0
    tight_delay_max_s: float = 300.0


@dataclass
class Op:
    protocol_id: str
    step_index: int
    kind: str  # active | hold
    resource: str
    duration_s: float
    text: str
    pad_class: str | None = None
    start_s: float = math.nan

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


def _rates(spec: ProtocolSpec, mount: str) -> tuple[float, float]:
    pip = spec.pipettes.get(mount)
    if pip is None:
        return 92.86, 92.86
    return pip.spec.nominal_aspirate_rate, pip.spec.nominal_dispense_rate


def step_seconds(spec: ProtocolSpec, step: LoweredStep, timing: TimingModel = TimingModel()) -> float:
    """Estimated gantry-busy seconds for one lowered step (0 for comments, delays and pauses)."""
    if isinstance(step, (CommentStep, DelayStep, PauseStep)):
        return 0.0
    if isinstance(step, (PickUpTipStep, DropTipStep)):
        return timing.tip_s
    asp, disp = _rates(spec, step.pipette)
    if isinstance(step, TransferStep):
        pairs = max(len(step.src), len(step.dst))
        per = 2 * timing.move_s + step.volume / asp + step.volume / disp
        if step.mix_after is not None:
            reps, vol = step.mix_after
            per += reps * (vol / asp + vol / disp)
        tips = pairs if step.new_tip == "always" else (1 if step.new_tip == "once" else 0)
        return pairs * per + tips * 2 * timing.tip_s
    if isinstance(step, DistributeStep):
        n = len(step.dst)
        extra = step.disposal_volume or 0.0
        tips = 1 if step.new_tip != "never" else 0
        return (
            timing.move_s + (n * step.volume + extra) / asp
            + n * (timing.move_s + step.volume / disp) + tips * 2 * timing.tip_s
        )
    if isinstance(step, MixStep):
        return len(step.wells) * (timing.move_s + step.reps * (step.volume / asp + step.volume / disp))
    if isinstance(step, DiscardStep):
        return sum(timing.move_s * 2 + v / asp + v / disp for v in step.effective_strokes())
    return 0.0


def delay_seconds(step: DelayStep) -> float:
    return float(step.seconds) + 60.0 * float(step.minutes)


def protocol_ops(
    protocol_id: str, spec: ProtocolSpec, timing: TimingModel = TimingModel()
) -> list[Op]:
    """Merge consecutive liquid-handling steps into active blocks separated by delay holds."""
    ops: list[Op] = []
    block: list[tuple[int, float, str]] = []

    def flush() -> None:
        if block:
            secs = sum(b[1] for b in block)
            names = sorted({b[2] for b in block})
            ops.append(Op(protocol_id, block[0][0], "active", "gantry", round(secs, 3),
                          f"steps {block[0][0]}-{block[-1][0]}: {', '.join(names)}"))
            block.clear()

    for i, step in enumerate(spec.steps):
        if isinstance(step, DelayStep):
            flush()
            secs = delay_seconds(step)
            if secs <= 0:
                continue
            pad = "tight_window" if secs <= timing.tight_delay_max_s else "flexible_hold"
            ops.append(Op(protocol_id, i, "hold", "timer", secs, f"delay {secs:g} s", pad))
        elif isinstance(step, PauseStep):
            flush()
            ops.append(Op(protocol_id, i, "hold", "operator", 0.0, f"pause: {step.message}", "manual"))
        else:
            secs = step_seconds(spec, step, timing)
            if secs > 0:
                block.append((i, secs, type(step).__name__.removesuffix("Step").lower()))
    flush()
    return ops


def duty_cycle(spec: ProtocolSpec, timing: TimingModel = TimingModel()) -> dict[str, float]:
    """Gantry-busy share of a protocol run on its own."""
    ops = protocol_ops("p", spec, timing)
    active = sum(o.duration_s for o in ops if o.kind == "active")
    delay = sum(o.duration_s for o in ops if o.kind == "hold")
    span = active + delay
    return {
        "active_s": round(active, 3),
        "delay_s": round(delay, 3),
        "span_s": round(span, 3),
        "duty_cycle": round(active / span, 4) if span else 0.0,
        "n_delays": float(sum(1 for o in ops if o.resource == "timer")),
        "n_pauses": float(sum(1 for o in ops if o.resource == "operator")),
    }


@dataclass
class DeckPlan:
    slot_map: dict[str, dict[str, str]]  # protocol -> alias -> slot
    remapped: list[tuple[str, str, str, str]]  # (protocol, alias, old, new)
    conflicts: list[str]
    mounts: dict[str, str]

    @property
    def feasible(self) -> bool:
        return not self.conflicts


def merge_decks(specs: Mapping[str, ProtocolSpec]) -> DeckPlan:
    """Assign every protocol's labware a distinct slot and check pipette-mount compatibility.

    The first protocol keeps its layout; later protocols keep a slot when it is still free and
    otherwise move to the lowest free slot. Protocols may share a mount only with the same
    pipette model (their tip racks stay separate).
    """
    robot_types = {s.robot_type for s in specs.values()}
    conflicts: list[str] = []
    if len(robot_types) > 1:
        conflicts.append(f"mixed robot types {sorted(robot_types)}")
    slots = FLEX_SLOTS if robot_types == {"Flex"} else OT2_SLOTS
    trash = {str(s.trash_slot) for s in specs.values() if s.trash_slot is not None}
    free = [s for s in slots if s not in trash]
    used: set[str] = set()
    slot_map: dict[str, dict[str, str]] = {}
    remapped: list[tuple[str, str, str, str]] = []
    mounts: dict[str, str] = {}
    for pid, spec in specs.items():
        for mount, pip in spec.pipettes.items():
            have = mounts.setdefault(mount, pip.model)
            if have != pip.model:
                conflicts.append(f"{pid}: mount {mount} needs {pip.model}, deck already has {have}")
        slot_map[pid] = {}
        for alias, item in sorted(spec.deck.items(), key=lambda kv: str(kv[1].slot)):
            want = str(item.slot)
            if want not in used and want in free:
                new = want
            else:
                avail = [s for s in free if s not in used]
                if not avail:
                    conflicts.append(f"{pid}: no free slot for {alias}")
                    continue
                new = avail[0]
                remapped.append((pid, alias, want, new))
            used.add(new)
            slot_map[pid][alias] = new
    return DeckPlan(slot_map, remapped, conflicts, mounts)


@dataclass
class CoexecResult:
    trajectory_id: str
    protocol_ids: list[str]
    ops: list[Op]
    deck: DeckPlan
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        events = sorted(self.ops, key=lambda o: (o.start_s, o.protocol_id, o.step_index))
        return {
            "schema": TRAJECTORY_SCHEMA,
            "trajectory_id": self.trajectory_id,
            "protocol_ids": self.protocol_ids,
            "time_unit": "s",
            "deck_slots": sum(len(v) for v in self.deck.slot_map.values()),
            "capacities": {"gantry": 1, "timer": None, "operator": None},
            "deck": self.deck.slot_map,
            "events": [
                {
                    "t_start": round(o.start_s, 3), "t_end": round(o.end_s, 3),
                    "protocol_id": o.protocol_id, "op_index": n, "step_index": o.step_index,
                    "kind": o.kind, "resource": o.resource, "text": o.text, "pad_class": o.pad_class,
                }
                for n, o in enumerate(events)
            ],
            "metrics": self.metrics,
            "text": render_text(self),
        }


def render_text(result: CoexecResult) -> str:
    alias = {pid: f"P{i + 1}" for i, pid in enumerate(result.protocol_ids)}
    lines = [
        f"<trajectory id={result.trajectory_id} protocols={len(result.protocol_ids)} "
        f"makespan_s={result.metrics.get('makespan_s', 0):g}>"
    ]
    lines += [f"{alias[p]} = {p}" for p in result.protocol_ids]
    for pid, old_alias, old, new in result.deck.remapped:
        lines.append(f"DECK {alias[pid]}.{old_alias} slot {old} -> {new}")
    for o in sorted(result.ops, key=lambda o: (o.start_s, o.protocol_id, o.step_index)):
        pad = f" pad={o.pad_class}" if o.pad_class else ""
        lines.append(
            f"[{o.start_s:.0f}-{o.end_s:.0f}] {alias[o.protocol_id]} {o.kind.upper()} "
            f"{o.resource}{pad} | {o.text}"
        )
    return "\n".join(lines)


def _units(ops: list[Op]) -> list[list[Op]]:
    """Coupled units: a tight delay is glued to both the preceding and following active blocks."""
    units: list[list[Op]] = []
    i = 0
    while i < len(ops):
        op = ops[i]
        if op.pad_class == "tight_window" and op.kind == "hold":
            if units and units[-1][-1].kind == "active":
                unit = units[-1]
            else:
                unit = []
                units.append(unit)
            unit.append(op)
            if i + 1 < len(ops) and ops[i + 1].kind == "active":
                ops[i + 1].pad_class = "tight_window"
                unit.append(ops[i + 1])
                i += 2
            else:
                i += 1
        else:
            units.append([op])
            i += 1
    return units


def _gantry_free(busy: list[tuple[float, float]], s: float, e: float) -> bool:
    return all(e <= a or s >= b for a, b in busy) if e > s else True


def schedule(chains: Mapping[str, list[Op]]) -> list[Op]:
    """Greedy list scheduling of per-protocol op chains on one gantry."""
    units = {pid: _units(ops) for pid, ops in chains.items()}
    nxt = {pid: 0 for pid in units}
    ready = {pid: 0.0 for pid in units}
    busy: list[tuple[float, float]] = []
    placed: list[Op] = []
    while any(nxt[p] < len(units[p]) for p in units):
        best: tuple[float, float, str] | None = None
        for pid in units:
            if nxt[pid] >= len(units[pid]):
                continue
            unit = units[pid][nxt[pid]]
            offs, t = [], 0.0
            for op in unit:
                offs.append(t)
                t += op.duration_s
            gops = [(o, op) for o, op in zip(offs, unit) if op.resource == "gantry"]
            cands = sorted({ready[pid]} | {b - o for _, b in busy for o, _ in gops if b - o > ready[pid]})
            start = next(
                c for c in cands
                if all(_gantry_free(busy, c + o, c + o + op.duration_s) for o, op in gops)
            )
            remaining = sum(op.duration_s for u in units[pid][nxt[pid]:] for op in u)
            key = (start, -remaining, pid)
            if best is None or key < best:
                best = key
        assert best is not None
        start, _, pid = best
        t = start
        for op in units[pid][nxt[pid]]:
            op.start_s = t
            if op.resource == "gantry" and op.duration_s > 0:
                busy.append((op.start_s, op.end_s))
            placed.append(op)
            t = op.end_s
        ready[pid] = t
        nxt[pid] += 1
    return placed


def check_schedule(chains: Mapping[str, list[Op]]) -> list[str]:
    errs: list[str] = []
    gantry = sorted((o.start_s, o.end_s) for ops in chains.values() for o in ops if o.resource == "gantry")
    for (a0, a1), (b0, _) in zip(gantry, gantry[1:]):
        if b0 < a1 - 1e-6:
            errs.append(f"gantry double-booked at t={b0:g}")
    for pid, ops in chains.items():
        for prev, cur in zip(ops, ops[1:]):
            if cur.start_s < prev.end_s - 1e-6:
                errs.append(f"{pid}: step {cur.step_index} starts before step {prev.step_index} ends")
            if prev.pad_class == "tight_window" and prev.kind == "hold" and cur.start_s > prev.end_s + 1e-6:
                errs.append(f"{pid}: tight delay before step {cur.step_index} slipped")
            if cur.pad_class == "tight_window" and cur.kind == "hold" and cur.start_s > prev.end_s + 1e-6:
                errs.append(f"{pid}: tight delay at step {cur.step_index} started late after step {prev.step_index}")
    return errs


def coexecute(
    specs: Mapping[str, ProtocolSpec],
    *,
    timing: TimingModel = TimingModel(),
    trajectory_id: str = "traj_0",
) -> CoexecResult:
    """Merge decks, interleave the protocols on one gantry and compare with running them serially."""
    deck = merge_decks(specs)
    if not deck.feasible:
        raise ValueError("protocols cannot share one deck: " + "; ".join(deck.conflicts))
    chains = {pid: protocol_ops(pid, spec, timing) for pid, spec in specs.items()}
    ops = schedule(chains)
    errors = check_schedule(chains)
    if errors:
        raise AssertionError("; ".join(errors[:5]))
    makespan = max((o.end_s for o in ops), default=0.0)
    per = {pid: duty_cycle(spec, timing) for pid, spec in specs.items()}
    serial = sum(v["span_s"] for v in per.values())
    active = sum(v["active_s"] for v in per.values())
    metrics: dict[str, Any] = {
        "n_protocols": len(specs),
        "makespan_s": round(makespan, 3),
        "serial_makespan_s": round(serial, 3),
        "speedup_vs_serial": round(serial / makespan, 4) if makespan else 1.0,
        "gantry_utilization": round(active / makespan, 4) if makespan else 0.0,
        "gantry_utilization_serial": round(active / serial, 4) if serial else 0.0,
        "n_tight_delays": sum(1 for o in ops if o.resource == "timer" and o.pad_class == "tight_window"),
        "n_remapped_labware": len(deck.remapped),
        "per_protocol": per,
    }
    return CoexecResult(trajectory_id, list(specs), ops, deck, metrics)


def write_jsonl(results: Sequence[CoexecResult], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r.to_dict()) + "\n")


__all__ = [
    "CoexecResult",
    "DeckPlan",
    "TRAJECTORY_SCHEMA",
    "TimingModel",
    "check_schedule",
    "coexecute",
    "delay_seconds",
    "duty_cycle",
    "merge_decks",
    "protocol_ops",
    "schedule",
    "step_seconds",
    "write_jsonl",
]
