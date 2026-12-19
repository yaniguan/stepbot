"""Seeded-fault (mutation) benchmark: what stepbot catches that `opentrons.simulate` misses.

Parity (`36/36` public assays, `311/311` seeded protocols) shows that stepbot's mock checker
agrees with `opentrons.simulate` on *valid* protocols. This benchmark measures the other half:
how many *planted* faults each verifier rejects.

Typed mutation operators are applied to the 36 public assays
(`benchmarks/public_protocols_eval.py`) and the 3 bundled examples. Every mutant is then run
through four verifiers:

  * ``stepbot_check_mock``  -- ``stepbot compile`` gate + ``stepbot check --mock``
  * ``stepbot_check_sim``   -- ``stepbot compile`` gate + ``stepbot check`` (``opentrons.simulate``)
  * ``mock_on_raw_python``  -- ``stepbot check --mock`` on the *unchecked* emitted Python only
  * ``raw_simulate``        -- plain ``opentrons.simulate`` on the *unchecked* emitted Python

With ``--expect`` (default ``dest full``) every mutant also carries an environment-owned
final-state expectation derived by simulating the *clean* base protocol
(`stepbot.expect.derive_expectation`). Mutation operators never see or edit it. Each mode adds
one verifier column, ``stepbot_check_mock+expect_<mode>``: the ``stepbot compile`` gate with
the differential final-state check, followed by ``stepbot check --mock``.

"Unchecked emitted Python" is the Opentrons script that stepbot's code generator produces when
its compile-time safety checks (well-volume conservation, reagent lineage, tip-rack capacity,
tip-rack compatibility, finiteness) are switched off, i.e. the script an author or a generator
would have written by hand. Non-finite and tip-rack mutants are emitted by patching the clean
script text directly.

Mutants are deterministic for a given ``--seed`` and can be exported (``--export-mutants``) as a
negative set for the NL-to-YAML draft loop (``stepbot.draft``).

Usage::

    python benchmarks/seeded_faults.py --seed 48 --output benchmarks/seeded_faults_report.json
    python benchmarks/seeded_faults.py --expect none    # the four original verifiers only
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
import contextlib
import copy
from dataclasses import dataclass, field
import hashlib
import io
import json
import logging
import math
import multiprocessing
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
from unittest import mock
import warnings

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
BENCH_DIR = str(REPO_ROOT / "benchmarks")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from public_protocols_eval import build_public_assay_suite  # noqa: E402

from stepbot import (  # noqa: E402
    ProtocolSpec,
    ValidationError,
    check_protocol_source,
    compile_protocol,
    parse_and_validate,
    reduce_mock_log_actions,
    reduce_opentrons_runlog_actions,
)
from stepbot import compiler as _compiler  # noqa: E402
from stepbot.catalog import (  # noqa: E402
    LABWARE_CATALOG,
    get_pipette_spec,
    is_flex_pipette,
    is_tip_rack_compatible,
)
from stepbot.compiler import load_protocol_data  # noqa: E402
from stepbot.expect import (  # noqa: E402
    EXPECT_MODES,
    FinalStateExpectation,
    expectation_from_spec,
    reference_sha256,
)
from stepbot.wells import resolve_well_refs  # noqa: E402

DEFAULT_SEED = 48
DEFAULT_SIM_TIMEOUT_S = 60.0
EXAMPLE_FILES = ("dilution_series.yaml", "plate_fill.yaml", "reservoir_mix.yaml")
BASE_VERIFIERS = ("stepbot_check_mock", "stepbot_check_sim", "mock_on_raw_python", "raw_simulate")
DEFAULT_EXPECT_MODES = ("dest", "full")


def expect_verifier(mode: str) -> str:
    """Report column name of the mock gate with a `mode` final-state expectation."""
    return f"stepbot_check_mock+expect_{mode}"


VERIFIERS = BASE_VERIFIERS + tuple(expect_verifier(m) for m in DEFAULT_EXPECT_MODES)
FAULT_CLASSES = ("volume", "lineage", "tip", "non_finite", "wrong_target")
_LIQUID_STEP_KINDS = ("transfer", "distribute")


# --------------------------------------------------------------------------------------------
# Base protocols
# --------------------------------------------------------------------------------------------


def load_base_protocols() -> list[tuple[str, dict[str, Any]]]:
    """Return `(protocol_id, protocol_dict)` for the 36 public assays and the 3 examples."""
    base: list[tuple[str, dict[str, Any]]] = [
        (assay_id, proto) for assay_id, _family, proto in build_public_assay_suite()
    ]
    for name in EXAMPLE_FILES:
        base.append(
            (f"example_{Path(name).stem}", load_protocol_data(REPO_ROOT / "examples" / name))
        )
    return base


# --------------------------------------------------------------------------------------------
# Unchecked emission (stepbot codegen with compile-time safety checks switched off)
# --------------------------------------------------------------------------------------------


def _lenient_consume_tips(self: Any, mount: str, pickup_count: int) -> None:
    if pickup_count > 0:
        self.tips_used_per_mount[mount] += pickup_count * self.pipettes[mount].spec.channels


@contextlib.contextmanager
def unchecked_compiler() -> Iterator[None]:
    """Disable volume, lineage, tip-capacity and tip-compatibility checks inside the compiler."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(_compiler._WellVolumeTracker, "apply", lambda *a, **k: None)
        )
        stack.enter_context(
            mock.patch.object(_compiler._TipStateTracker, "consume_tips", _lenient_consume_tips)
        )
        stack.enter_context(mock.patch.object(_compiler, "_check_well_capacity", lambda *a: None))
        stack.enter_context(
            mock.patch.object(_compiler, "is_tip_rack_compatible", lambda *a: True)
        )
        yield


def emit_unchecked_python(proto: dict[str, Any]) -> str:
    """Compile `proto` to Opentrons Python with stepbot's safety trackers disabled."""
    with unchecked_compiler():
        return compile_protocol(proto)


# --------------------------------------------------------------------------------------------
# Mutation operators
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MutationContext:
    """Clean-protocol facts shared by all operators."""

    protocol_id: str
    proto: dict[str, Any]
    spec: ProtocolSpec
    clean_python: str


@dataclass(frozen=True)
class Mutation:
    """Operator output: the mutated protocol plus an optional direct patch of the clean script."""

    protocol: dict[str, Any]
    description: str
    python_patch: Callable[[str], str | None] | None = None


OperatorFn = Callable[[MutationContext, random.Random], Mutation | None]


def _steps(proto: dict[str, Any]) -> list[tuple[int, str, dict[str, Any]]]:
    out: list[tuple[int, str, dict[str, Any]]] = []
    for pos, raw in enumerate(proto.get("steps", [])):
        if isinstance(raw, dict) and len(raw) == 1:
            kind, params = next(iter(raw.items()))
            if isinstance(params, dict):
                out.append((pos, str(kind), params))
    return out


def _step_mount(spec: ProtocolSpec, params: dict[str, Any]) -> str:
    mount = params.get("pipette")
    if isinstance(mount, str):
        return mount
    return next(iter(spec.pipettes))


def _refs(spec: ProtocolSpec, raw: Any) -> list[str]:
    return [f"{r.labware}:{r.well}" for r in resolve_well_refs(raw, spec.deck)]


def _src_of(params: dict[str, Any]) -> Any:
    return params.get("src", params.get("source"))


def _dst_of(params: dict[str, Any]) -> Any:
    return params.get("dst", params.get("dest", params.get("destination")))


def _liquid_of_well(spec: ProtocolSpec) -> dict[str, str]:
    return {f"{r.labware}:{r.well}": liq.name for liq in spec.liquids for r in liq.wells}


def _replace_step(proto: dict[str, Any], pos: int, kind: str, params: dict[str, Any]) -> None:
    proto["steps"][pos] = {kind: params}


def op_well_overfill(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Append a top-dispense transfer that pushes one destination well past its capacity."""
    cands = []
    for pos, kind, params in _steps(ctx.proto):
        if kind in _LIQUID_STEP_KINDS and _dst_of(params) is not None:
            cands.append((pos, kind, params))
    rng.shuffle(cands)
    for _pos, _kind, params in cands:
        mount = _step_mount(ctx.spec, params)
        pip = ctx.spec.pipettes[mount]
        src = _refs(ctx.spec, _src_of(params))[0]
        dst = rng.choice(_refs(ctx.spec, _dst_of(params)))
        dst_alias, dst_well = dst.split(":")
        cap = ctx.spec.deck[dst_alias].spec.max_volume_for(dst_well)
        summary = ctx.spec.well_summaries.get(dst)
        current = summary.final_ul if summary is not None else 0.0
        extra = round(cap - current + max(1.0, 0.05 * cap), 1)
        src_summary = ctx.spec.well_summaries.get(src)
        draw = extra * (pip.spec.channels if src_summary and src_summary.capacity_ul > 5000 else 1)
        if src_summary is None or src_summary.final_ul < draw:
            continue
        if extra < pip.spec.min_volume:
            continue
        mutated = copy.deepcopy(ctx.proto)
        mutated["steps"].append(
            {
                "transfer": {
                    **({"pipette": mount} if "pipette" in params else {}),
                    "src": src,
                    "dst": dst,
                    "volume": extra,
                    "new_tip": "once",
                    "multi_aspirate": True,
                    "dispense_position": "top",
                }
            }
        )
        return Mutation(mutated, f"append {extra:g} uL {src} -> {dst} (capacity {cap:g} uL)")
    return None


def _aspirated_liquids(spec: ProtocolSpec) -> list[tuple[str, float]]:
    """Return `(liquid_name, max_consumed_ul_per_well)` for liquids that are aspirated."""
    out: list[tuple[str, float]] = []
    for liq in spec.liquids:
        consumed = 0.0
        for ref in liq.wells:
            summ = spec.well_summaries.get(f"{ref.labware}:{ref.well}")
            if summ is not None:
                consumed = max(consumed, summ.initial_ul - summ.final_ul)
        if consumed > 1.0:
            out.append((liq.name, consumed))
    return out


def op_aspirate_underfilled_source(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Declare half of the volume that the protocol aspirates from one liquid."""
    cands = _aspirated_liquids(ctx.spec)
    if not cands:
        return None
    name, consumed = rng.choice(cands)
    new_vol = round(consumed * 0.5, 2)
    mutated = copy.deepcopy(ctx.proto)
    mutated["liquids"][name]["volume"] = new_vol
    return Mutation(mutated, f"liquid '{name}' starts at {new_vol:g} uL; protocol draws {consumed:g} uL")


def op_aspirate_empty_source(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Drop one aspirated liquid from `liquids` so its source wells start empty."""
    cands = _aspirated_liquids(ctx.spec)
    if not cands:
        return None
    name, _consumed = rng.choice(cands)
    mutated = copy.deepcopy(ctx.proto)
    del mutated["liquids"][name]
    if not mutated["liquids"]:
        del mutated["liquids"]
    return Mutation(mutated, f"liquid '{name}' removed; its source wells start empty")


def op_new_tip_never_across_liquids(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Reuse one tip (`new_tip: never`) across sources that hold distinct liquids."""
    owner = _liquid_of_well(ctx.spec)
    steps = [s for s in _steps(ctx.proto) if s[1] in _LIQUID_STEP_KINDS]
    within: list[tuple[int, str, dict[str, Any]]] = []
    for pos, kind, params in steps:
        species = {owner.get(r) for r in _refs(ctx.spec, _src_of(params))} - {None}
        if kind == "transfer" and len(species) >= 2 and params.get("new_tip") != "never":
            within.append((pos, kind, params))
    pairs: list[tuple[tuple[int, str, dict[str, Any]], tuple[int, str, dict[str, Any]]]] = []
    for first, second in zip(steps, steps[1:]):
        m1, m2 = _step_mount(ctx.spec, first[2]), _step_mount(ctx.spec, second[2])
        s1 = {owner.get(r) for r in _refs(ctx.spec, _src_of(first[2]))} - {None}
        s2 = {owner.get(r) for r in _refs(ctx.spec, _src_of(second[2]))} - {None}
        if m1 == m2 and s1 and s2 and s1 != s2:
            pairs.append((first, second))
    mutated = copy.deepcopy(ctx.proto)
    if within and (not pairs or rng.random() < 0.5):
        pos, kind, params = rng.choice(within)
        _replace_step(mutated, pos, kind, {**params, "new_tip": "never"})
        return Mutation(mutated, f"step {pos + 1} ({kind}) new_tip -> never across distinct sources")
    if pairs:
        (p1, k1, a1), (p2, k2, a2) = rng.choice(pairs)
        _replace_step(mutated, p1, k1, {**a1, "new_tip": "never"})
        _replace_step(mutated, p2, k2, {**a2, "new_tip": "never"})
        return Mutation(
            mutated, f"steps {p1 + 1} and {p2 + 1} new_tip -> never across distinct liquids"
        )
    return None


def op_tip_rack_exhaustion(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Keep one tip rack per pipette and, if needed, append tip-hungry steps to exhaust it."""
    mount = rng.choice(sorted(ctx.spec.pipettes))
    pip = ctx.spec.pipettes[mount]
    mutated = copy.deepcopy(ctx.proto)
    rack = pip.tip_racks[0]
    mutated["pipettes"][mount]["tip_racks"] = [rack]
    try:
        trimmed = parse_and_validate(mutated)
    except ValidationError:
        return Mutation(mutated, f"pipette '{mount}' keeps only tip rack '{rack}'")
    channels = pip.spec.channels
    remaining = len(ctx.spec.deck[rack].spec.wells) - trimmed.tips_used_per_rack.get(rack, 0)
    pickups = remaining // channels + 1
    sources = sorted(
        (
            (s.final_ul, key)
            for key, s in trimmed.well_summaries.items()
            if s.final_ul > 0 and key.split(":")[1].startswith("A")
        ),
        reverse=True,
    )
    if not sources:
        return None
    src_key = sources[0][1]
    src_alias = src_key.split(":")[0]
    plates = [
        alias
        for alias, item in ctx.spec.deck.items()
        if not item.spec.is_tiprack and alias != src_alias and item.spec.max_row >= 7
    ]
    if not plates:
        return None
    plate = rng.choice(plates)
    lw = ctx.spec.deck[plate].spec
    heads = [lw.coord_to_well[(0, c)] for c in range(lw.max_col + 1)]
    wells = heads if channels > 1 else list(lw.wells)
    dst = [f"{plate}:{wells[i % len(wells)]}" for i in range(pickups)]
    vol = max(pip.spec.min_volume, 1.0)
    per_well = vol * math.ceil(pickups / len(wells))
    if any(
        (trimmed.well_summaries[d].final_ul if d in trimmed.well_summaries else 0.0) + per_well
        > lw.max_volume_for(d.split(":")[1])
        for d in set(dst)
    ):
        return None
    mutated["steps"].append(
        {
            "transfer": {
                **({"pipette": mount} if len(ctx.spec.pipettes) > 1 else {}),
                "src": src_key,
                "dst": dst,
                "volume": vol,
                "new_tip": "always",
                "dispense_position": "top",
                "allow_contamination": True,
            }
        }
    )
    return Mutation(
        mutated,
        f"pipette '{mount}' keeps only '{rack}' and appends {pickups} new-tip transfers "
        f"({remaining} tips left)",
    )


def _incompatible_rack_for(model: str, robot_flex: bool) -> str | None:
    pip_spec = get_pipette_spec(model)
    if pip_spec is None:
        return None
    if is_flex_pipette(model):
        cands = ["opentrons_flex_96_tiprack_1000ul", "opentrons_96_tiprack_300ul"]
    elif pip_spec.max_volume <= 20.0:
        cands = ["opentrons_96_tiprack_300ul", "opentrons_96_tiprack_1000ul"]
    elif pip_spec.max_volume <= 300.0:
        cands = ["opentrons_96_tiprack_20ul", "opentrons_96_tiprack_1000ul"]
    else:
        cands = ["opentrons_96_tiprack_300ul", "opentrons_96_tiprack_20ul"]
    for name in cands:
        if not is_tip_rack_compatible(pip_spec, LABWARE_CATALOG[name]):
            return name
    return None


def op_incompatible_tip_rack(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Load a tip rack from the wrong volume family for one pipette."""
    mount = rng.choice(sorted(ctx.spec.pipettes))
    pip = ctx.spec.pipettes[mount]
    rack = pip.tip_racks[0]
    new_name = _incompatible_rack_for(pip.model, ctx.spec.robot_type == "Flex")
    if new_name is None:
        return None
    old_name = ctx.spec.deck[rack].load_name
    mutated = copy.deepcopy(ctx.proto)
    mutated["deck"][rack]["labware"] = new_name
    pattern = f"{rack} = protocol.load_labware({old_name!r},"

    def patch(src: str) -> str | None:
        if pattern not in src:
            return None
        return src.replace(pattern, f"{rack} = protocol.load_labware({new_name!r},", 1)

    return Mutation(mutated, f"tip rack '{rack}' {old_name} -> {new_name} for '{pip.model}'", patch)


def op_dispense_wrong_well_range(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Shift a transfer/distribute destination range by one column."""
    cands = [s for s in _steps(ctx.proto) if s[1] in _LIQUID_STEP_KINDS and _dst_of(s[2]) is not None]
    rng.shuffle(cands)
    for pos, kind, params in cands:
        refs = resolve_well_refs(_dst_of(params), ctx.spec.deck)
        for delta in (1, -1):
            shifted: list[str] = []
            for ref in refs:
                lw = ctx.spec.deck[ref.labware].spec
                row, col = lw.well_grid[ref.well]
                well = lw.coord_to_well.get((row, col + delta))
                if well is None:
                    break
                shifted.append(f"{ref.labware}:{well}")
            if len(shifted) == len(refs):
                mutated = copy.deepcopy(ctx.proto)
                new_params = {k: v for k, v in params.items() if k not in ("dest", "destination")}
                new_params["dst"] = shifted
                _replace_step(mutated, pos, kind, new_params)
                return Mutation(mutated, f"step {pos + 1} ({kind}) destinations shifted {delta:+d} column")
    return None


def op_swap_src_dst(ctx: MutationContext, rng: random.Random) -> Mutation | None:
    """Swap the source and destination of one transfer."""
    cands = [s for s in _steps(ctx.proto) if s[1] == "transfer" and _dst_of(s[2]) is not None]
    if not cands:
        return None
    pos, kind, params = rng.choice(cands)
    new_params = {
        k: v for k, v in params.items() if k not in ("src", "source", "dst", "dest", "destination")
    }
    new_params["src"] = _dst_of(params)
    new_params["dst"] = _src_of(params)
    mutated = copy.deepcopy(ctx.proto)
    _replace_step(mutated, pos, kind, new_params)
    return Mutation(mutated, f"step {pos + 1} (transfer) source and destination swapped")


_CALL_RE = re.compile(r"^(\s+pipette_\w+\.(?:transfer|distribute)\()([0-9.eE+-]+)(, )(.*)$")


def _non_finite_operator(literal: str, value: float) -> OperatorFn:
    def op(ctx: MutationContext, rng: random.Random) -> Mutation | None:
        cands = [s for s in _steps(ctx.proto) if s[1] in _LIQUID_STEP_KINDS]
        rng.shuffle(cands)
        lines = ctx.clean_python.split("\n")
        for pos, kind, params in cands:
            src_ref = resolve_well_refs(_src_of(params), ctx.spec.deck)[0]
            src_expr = f'{src_ref.labware}["{src_ref.well}"]'
            try:
                vol = float(params["volume"])
            except (KeyError, TypeError, ValueError):
                continue
            for i, line in enumerate(lines):
                m = _CALL_RE.match(line)
                if m and math.isclose(float(m.group(2)), vol) and m.group(4).startswith(src_expr):
                    patched = list(lines)
                    patched[i] = f"{m.group(1)}{literal}{m.group(3)}{m.group(4)}"
                    patched_src = "\n".join(patched)
                    mutated = copy.deepcopy(ctx.proto)
                    _replace_step(mutated, pos, kind, {**params, "volume": value})
                    return Mutation(
                        mutated,
                        f"step {pos + 1} ({kind}) volume -> {literal}",
                        lambda _src, _p=patched_src: _p,
                    )
        return None

    return op


OPERATORS: dict[str, tuple[str, OperatorFn]] = {
    "well_overfill": ("volume", op_well_overfill),
    "aspirate_underfilled_source": ("volume", op_aspirate_underfilled_source),
    "aspirate_empty_source": ("volume", op_aspirate_empty_source),
    "new_tip_never_across_liquids": ("lineage", op_new_tip_never_across_liquids),
    "tip_rack_exhaustion": ("tip", op_tip_rack_exhaustion),
    "incompatible_tip_rack": ("tip", op_incompatible_tip_rack),
    "dispense_wrong_well_range": ("wrong_target", op_dispense_wrong_well_range),
    "swap_src_dst": ("wrong_target", op_swap_src_dst),
    # Literals rather than float("nan") so the AST sandbox of the mock does not reject the
    # call itself; 1e999 overflows to inf when the script is parsed.
    "nan_volume": ("non_finite", _non_finite_operator("(1e999 - 1e999)", float("nan"))),
    "inf_volume": ("non_finite", _non_finite_operator("1e999", float("inf"))),
}


# --------------------------------------------------------------------------------------------
# Mutant set
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mutant:
    """A deterministic, seeded fault planted in one base protocol."""

    mutant_id: str
    protocol_id: str
    operator: str
    fault_class: str
    description: str
    protocol: dict[str, Any]
    protocol_yaml: str
    raw_python: str | None
    sha256: str
    equivalent: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    # Environment-owned expectations derived from the *clean* base protocol, keyed by mode.
    expect: dict[str, FinalStateExpectation] = field(default_factory=dict)


def _protocol_yaml(proto: dict[str, Any]) -> str:
    return yaml.safe_dump(proto, sort_keys=True, default_flow_style=None, width=100)


def _signature(python_src: str) -> tuple[Any, ...] | None:
    """Canonical action trace plus labware/instrument/liquid loads, or None if the mock rejects."""
    res = check_protocol_source(python_src, use_mock=True)
    if not res.ok:
        return None
    loads = tuple(
        sorted(
            line.strip()
            for line in python_src.splitlines()
            if "load_labware(" in line or "load_instrument(" in line or "load_liquid(" in line
        )
    )
    return (tuple(reduce_mock_log_actions(res.lines)), loads)


def _rng(seed: int, protocol_id: str, operator: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{protocol_id}:{operator}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def clean_expectations(
    proto: dict[str, Any], spec: ProtocolSpec | None = None
) -> dict[str, FinalStateExpectation]:
    """Expected final states (every mode) from simulating the clean reference protocol."""
    spec = spec if spec is not None else parse_and_validate(proto)
    ref_sha = reference_sha256(proto)
    return {m: expectation_from_spec(spec, mode=m, ref_sha256=ref_sha) for m in EXPECT_MODES}


def build_mutants(
    *,
    seed: int = DEFAULT_SEED,
    operators: list[str] | None = None,
    protocol_ids: list[str] | None = None,
) -> list[Mutant]:
    """Apply every operator to every base protocol; return applicable mutants in a fixed order."""
    selected = operators if operators is not None else list(OPERATORS)
    mutants: list[Mutant] = []
    for protocol_id, proto in load_base_protocols():
        if protocol_ids is not None and protocol_id not in protocol_ids:
            continue
        spec = parse_and_validate(proto)
        clean_python = compile_protocol(proto)
        clean_sig = _signature(clean_python)
        expectations = clean_expectations(proto, spec)
        ctx = MutationContext(protocol_id, proto, spec, clean_python)
        for name in selected:
            fault_class, fn = OPERATORS[name]
            mutation = fn(ctx, _rng(seed, protocol_id, name))
            if mutation is None:
                continue
            raw_python: str | None
            if mutation.python_patch is not None:
                raw_python = mutation.python_patch(clean_python)
            else:
                try:
                    raw_python = emit_unchecked_python(mutation.protocol)
                except ValidationError:
                    raw_python = None
            equivalent = raw_python is not None and _signature(raw_python) == clean_sig
            proto_yaml = _protocol_yaml(mutation.protocol)
            mutants.append(
                Mutant(
                    mutant_id=f"{protocol_id}::{name}",
                    protocol_id=protocol_id,
                    operator=name,
                    fault_class=fault_class,
                    description=mutation.description,
                    protocol=mutation.protocol,
                    protocol_yaml=proto_yaml,
                    raw_python=raw_python,
                    sha256=hashlib.sha256(proto_yaml.encode("utf-8")).hexdigest(),
                    equivalent=equivalent,
                    expect=expectations,
                )
            )
    return mutants


def equivalent_rewrites(proto: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Valid alternative protocols that should reach the clean protocol's final state.

    These probe false denies of the final-state check on protocols that are *not* the
    reference itself: a fresh tip for every transfer, distribute and mix
    (``new_tip_always``), and dispensing from the top of the well wherever no
    ``mix_after`` is set (``dispense_top``).
    """
    out: dict[str, dict[str, Any]] = {}
    always = copy.deepcopy(proto)
    for _pos, kind, params in _steps(always):
        if kind in (*_LIQUID_STEP_KINDS, "mix"):
            params["new_tip"] = "always"
    out["new_tip_always"] = always
    top = copy.deepcopy(proto)
    for _pos, kind, params in _steps(top):
        if kind in _LIQUID_STEP_KINDS and not params.get("mix_after"):
            params["dispense_position"] = "top"
    out["dispense_top"] = top
    return {name: p for name, p in out.items() if p != proto}


# --------------------------------------------------------------------------------------------
# Verifiers
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """One verifier's verdict on one protocol."""

    detected: bool | None
    stage: str
    reason: str = ""


def classify_reason(reason: str) -> str:
    """Bucket a deny message into a fault class (best effort, keyword based)."""
    low = reason.lower()
    if "expected final state" in low:
        return "final_state"
    if "finite" in low or "nan" in low or "inf" in low:
        return "non_finite"
    if "contamination" in low or "species" in low:
        return "lineage"
    if "tip" in low:
        return "tip"
    if "holds only" in low or "capacity" in low or "volume" in low or "liquid" in low:
        return "volume"
    return "other"


def _load_simulate() -> Any | None:
    try:
        from opentrons import simulate as ot_simulate
    except ImportError:
        return None
    return ot_simulate


def _raw_simulate_inline(python_src: str, ot_simulate: Any) -> Verdict:
    prev_disable = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ot_simulate.simulate(io.StringIO(python_src))
    except Exception as exc:  # noqa: BLE001 - any simulator exception is a deny
        return Verdict(True, "simulate", f"{type(exc).__name__}: {exc}"[:400])
    finally:
        logging.disable(prev_disable)
    return Verdict(False, "simulate")


def _child_entry(conn: Any, fn: Callable[..., Verdict], args: tuple[Any, ...]) -> None:
    try:
        conn.send(fn(*args))
    except BaseException as exc:  # noqa: BLE001 - report anything to the parent
        conn.send(Verdict(True, "crash", f"{type(exc).__name__}: {exc}"[:400]))
    finally:
        conn.close()


def run_with_timeout(fn: Callable[..., Verdict], *args: Any, timeout_s: float) -> Verdict:
    """Run a verifier in a forked child so a hung simulator cannot stall the benchmark.

    `opentrons.simulate` 8.8.2 never returns on an infinite transfer volume (its volume
    splitting loop does not terminate), so every simulator call is time-boxed. A timeout is
    recorded as *not detected* with stage ``timeout``: the verifier did not reject the
    protocol. Without ``fork`` (Windows) the call runs inline with no timeout.
    """
    if timeout_s <= 0 or "fork" not in multiprocessing.get_all_start_methods():
        return fn(*args)
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child_entry, args=(child, fn, args), daemon=True)
    proc.start()
    child.close()
    try:
        if parent.poll(timeout_s):
            verdict: Verdict = parent.recv()
            proc.join(5)
            return verdict
    except EOFError:
        proc.join(5)
        return Verdict(True, "crash", f"child exited with code {proc.exitcode}")
    finally:
        parent.close()
        if proc.is_alive():
            proc.kill()
            proc.join()
    return Verdict(False, "timeout", f"no verdict within {timeout_s:g} s")


def raw_simulate(python_src: str, ot_simulate: Any, *, timeout_s: float = 0.0) -> Verdict:
    """Run plain `opentrons.simulate.simulate` on a script; an exception counts as detection."""
    return run_with_timeout(_raw_simulate_inline, python_src, ot_simulate, timeout_s=timeout_s)


def _check_verdict(python_src: str, use_mock: bool) -> Verdict:
    res = check_protocol_source(python_src, use_mock=use_mock)
    if not use_mock and res.backend != "opentrons":
        return Verdict(None, "unavailable")
    if not res.ok:
        return Verdict(True, f"check_{res.backend}", "; ".join(res.errors)[:400])
    return Verdict(False, f"check_{res.backend}")


def stepbot_verdict(
    proto: dict[str, Any],
    *,
    use_mock: bool,
    timeout_s: float = 0.0,
    expect: FinalStateExpectation | None = None,
) -> Verdict:
    """`stepbot compile` (optionally with a final-state expectation) then `stepbot check`."""
    try:
        python_src = compile_protocol(proto, expect=expect)
    except ValidationError as exc:
        return Verdict(True, "compile", str(exc)[:400])
    if use_mock:
        return _check_verdict(python_src, True)
    return run_with_timeout(_check_verdict, python_src, False, timeout_s=timeout_s)


def evaluate_protocol(
    proto: dict[str, Any],
    raw_python: str | None,
    ot_simulate: Any | None,
    *,
    sim_timeout_s: float = DEFAULT_SIM_TIMEOUT_S,
    expect: dict[str, FinalStateExpectation] | None = None,
) -> dict[str, Verdict]:
    """Run the four base verifiers plus one expectation-gated verifier per `expect` mode."""
    verdicts = {
        "stepbot_check_mock": stepbot_verdict(proto, use_mock=True),
        "stepbot_check_sim": stepbot_verdict(proto, use_mock=False, timeout_s=sim_timeout_s)
        if ot_simulate is not None
        else Verdict(None, "unavailable"),
    }
    for mode, expectation in (expect or {}).items():
        verdicts[expect_verifier(mode)] = stepbot_verdict(proto, use_mock=True, expect=expectation)
    if raw_python is None:
        verdicts["mock_on_raw_python"] = Verdict(None, "not_emittable")
        verdicts["raw_simulate"] = Verdict(None, "not_emittable")
        return verdicts
    mock_res = check_protocol_source(raw_python, use_mock=True)
    verdicts["mock_on_raw_python"] = (
        Verdict(True, "check_mock", "; ".join(mock_res.errors)[:400])
        if not mock_res.ok
        else Verdict(False, "check_mock")
    )
    verdicts["raw_simulate"] = (
        raw_simulate(raw_python, ot_simulate, timeout_s=sim_timeout_s)
        if ot_simulate is not None
        else Verdict(None, "unavailable")
    )
    return verdicts


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def run_benchmark(
    *,
    seed: int = DEFAULT_SEED,
    operators: list[str] | None = None,
    protocol_ids: list[str] | None = None,
    require_opentrons: bool = False,
    sim_timeout_s: float = DEFAULT_SIM_TIMEOUT_S,
    expect_modes: tuple[str, ...] = DEFAULT_EXPECT_MODES,
) -> dict[str, Any]:
    """Build the seeded mutant set, run all verifiers, and return the detection report."""
    verifiers = BASE_VERIFIERS + tuple(expect_verifier(m) for m in expect_modes)
    ot_simulate = _load_simulate()
    if ot_simulate is None and require_opentrons:
        raise RuntimeError("opentrons package is required for --require-opentrons")
    ot_version: str | None = None
    if ot_simulate is not None:
        import opentrons

        ot_version = str(opentrons.__version__)

    t0 = time.perf_counter()
    base = [
        (pid, p)
        for pid, p in load_base_protocols()
        if protocol_ids is None or pid in protocol_ids
    ]

    # False-positive check on the unmutated protocols.
    clean_records = []
    clean_fp = {v: 0 for v in verifiers}
    clean_eval = {v: 0 for v in verifiers}
    gated = ("stepbot_check_mock", *(expect_verifier(m) for m in expect_modes))
    rewrite_fp: dict[str, dict[str, Any]] = {}
    expect_size: dict[str, dict[str, int]] = {}
    for pid, proto in base:
        all_expect = clean_expectations(proto)
        expectations = {m: all_expect[m] for m in expect_modes}
        n_steps = len(proto.get("steps", []))
        expect_size[pid] = {"n_steps": n_steps, **{m: len(e.wells) for m, e in expectations.items()}}
        verdicts = evaluate_protocol(
            proto,
            compile_protocol(proto),
            ot_simulate,
            sim_timeout_s=sim_timeout_s,
            expect=expectations,
        )
        for v, verdict in verdicts.items():
            if verdict.detected is not None:
                clean_eval[v] += 1
                clean_fp[v] += int(verdict.detected)
        clean_records.append(
            {"protocol_id": pid, "denied_by": [v for v, d in verdicts.items() if d.detected]}
        )
        for rw_name, rw_proto in equivalent_rewrites(proto).items():
            rw = rewrite_fp.setdefault(
                rw_name,
                {"generated": 0, "rejected_without_expect": 0, **{v: 0 for v in gated[1:]}},
            )
            rw["generated"] += 1
            if stepbot_verdict(rw_proto, use_mock=True).detected:
                rw["rejected_without_expect"] += 1
                continue
            for mode, expectation in expectations.items():
                rw[expect_verifier(mode)] += int(
                    bool(stepbot_verdict(rw_proto, use_mock=True, expect=expectation).detected)
                )
    public_ids = {pid for pid, _ in base if not pid.startswith("example_")}

    mutants = build_mutants(seed=seed, operators=operators, protocol_ids=protocol_ids)
    records: list[dict[str, Any]] = []
    matrix: dict[str, dict[str, Any]] = {}
    by_class: dict[str, dict[str, Any]] = {}
    for m in mutants:
        verdicts = evaluate_protocol(
            m.protocol,
            m.raw_python,
            ot_simulate,
            sim_timeout_s=sim_timeout_s,
            expect={mode: m.expect[mode] for mode in expect_modes},
        )
        records.append(
            {
                "mutant_id": m.mutant_id,
                "operator": m.operator,
                "fault_class": m.fault_class,
                "description": m.description,
                "sha256": m.sha256,
                "equivalent": m.equivalent,
                "expect_sha256": {mode: m.expect[mode].sha256() for mode in expect_modes},
                "verdicts": {
                    v: {
                        "detected": d.detected,
                        "stage": d.stage,
                        "reason": d.reason,
                        "reason_class": classify_reason(d.reason) if d.detected else None,
                    }
                    for v, d in verdicts.items()
                },
            }
        )
        if m.equivalent:
            continue
        for key, table in ((m.operator, matrix), (m.fault_class, by_class)):
            row = table.setdefault(
                key,
                {
                    **({"fault_class": m.fault_class} if table is matrix else {}),
                    "n": 0,
                    **{v: {"detected": 0, "evaluated": 0, "timeouts": 0} for v in verifiers},
                    "stepbot_only": 0,
                    "raw_simulate_only": 0,
                },
            )
            row["n"] += 1
            for v, d in verdicts.items():
                if d.detected is not None:
                    row[v]["evaluated"] += 1
                    row[v]["detected"] += int(d.detected)
                    row[v]["timeouts"] += int(d.stage == "timeout")
            sb = verdicts["stepbot_check_sim"].detected
            if sb is None:
                sb = verdicts["stepbot_check_mock"].detected
            rs = verdicts["raw_simulate"].detected
            if rs is not None and sb is not None:
                row["stepbot_only"] += int(bool(sb) and not rs)
                row["raw_simulate_only"] += int(bool(rs) and not sb)

    for table in (matrix, by_class):
        for row in table.values():
            for v in verifiers:
                row[v]["recall"] = _rate(row[v]["detected"], row[v]["evaluated"])

    n_effective = sum(1 for m in mutants if not m.equivalent)
    totals = {
        v: {
            "detected": sum(r[v]["detected"] for r in matrix.values()),
            "evaluated": sum(r[v]["evaluated"] for r in matrix.values()),
            "timeouts": sum(r[v]["timeouts"] for r in matrix.values()),
        }
        for v in verifiers
    }
    for v in verifiers:
        totals[v]["recall"] = _rate(totals[v]["detected"], totals[v]["evaluated"])
    stepbot_only = sum(r["stepbot_only"] for r in matrix.values())
    raw_only = sum(r["raw_simulate_only"] for r in matrix.values())
    classes_where_stepbot_wins = sorted(
        c
        for c, r in by_class.items()
        if r["stepbot_check_mock"]["evaluated"]
        and r["raw_simulate"]["evaluated"]
        and r["stepbot_check_mock"]["detected"] > r["raw_simulate"]["detected"]
    )

    return {
        "seed": seed,
        "opentrons_version": ot_version,
        "sim_timeout_seconds": sim_timeout_s,
        "n_base_protocols": len(base),
        "n_public_assays": len(public_ids),
        "operators": {name: OPERATORS[name][0] for name in (operators or list(OPERATORS))},
        "n_mutants": len(mutants),
        "n_equivalent_filtered": len(mutants) - n_effective,
        "n_effective_mutants": n_effective,
        "clean_false_positives": {
            v: {"denied": clean_fp[v], "evaluated": clean_eval[v]} for v in verifiers
        },
        "clean_public_assay_false_denies": {
            v: sum(1 for r in clean_records if r["protocol_id"] in public_ids and v in r["denied_by"])
            for v in verifiers
        },
        "expect_modes": list(expect_modes),
        "equivalent_rewrite_false_denies": {
            "note": (
                "valid rewrites of the clean protocols (see equivalent_rewrites); counts under "
                "each expect column are denials among rewrites that stepbot_check_mock accepts"
            ),
            **{
                name: {**row, "evaluated": row["generated"] - row["rejected_without_expect"]}
                for name, row in rewrite_fp.items()
            },
        },
        "expect_size": {
            "note": (
                "wells listed in each clean protocol's derived expectation vs. its steps; "
                "the expectation is derived by simulation, not written by hand"
            ),
            "public_assays_expect_longer_than_steps": {
                m: sum(
                    1
                    for pid, row in expect_size.items()
                    if pid in public_ids and row[m] > row["n_steps"]
                )
                for m in expect_modes
            },
            "per_protocol": expect_size,
        },
        "matrix": matrix,
        "by_fault_class": by_class,
        "totals": totals,
        "stepbot_only_detections": stepbot_only,
        "raw_simulate_only_detections": raw_only,
        "classes_where_stepbot_beats_raw_simulate": classes_where_stepbot_wins,
        "kill_criterion_triggered": (stepbot_only == 0) if ot_simulate is not None else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "mutants": records,
    }


def export_mutants(mutants: list[Mutant], path: Path) -> None:
    """Write the mutant set (YAML text + metadata) as JSON for reuse as a negative set."""
    payload = [
        {
            "mutant_id": m.mutant_id,
            "protocol_id": m.protocol_id,
            "operator": m.operator,
            "fault_class": m.fault_class,
            "description": m.description,
            "sha256": m.sha256,
            "equivalent": m.equivalent,
            "protocol_yaml": m.protocol_yaml,
            "expect": {mode: e.to_dict() for mode, e in m.expect.items()},
        }
        for m in mutants
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def format_matrix(report: dict[str, Any]) -> str:
    """Render the per-operator detection matrix as a Markdown table."""
    modes = list(report.get("expect_modes", []))
    verifiers = BASE_VERIFIERS + tuple(expect_verifier(m) for m in modes)
    header = (
        "| Operator | Class | Mutants | stepbot check --mock | stepbot check (simulate) "
        "| mock on raw Python | raw opentrons.simulate | "
        + "".join(f"--mock + expect {m} | " for m in modes)
        + "stepbot-only |\n"
        + "|---|---|---:|" + "---:|" * (len(verifiers) + 1) + "\n"
    )

    def cell(row: dict[str, Any], v: str) -> str:
        if not row[v]["evaluated"]:
            return "n/a"
        return f"{row[v]['detected']}/{row[v]['evaluated']}"

    lines = [
        f"| `{op}` | {row['fault_class']} | {row['n']} | "
        + " | ".join(cell(row, v) for v in verifiers)
        + f" | {row['stepbot_only']} |"
        for op, row in report["matrix"].items()
    ]
    return header + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--operators", nargs="*", default=None, choices=sorted(OPERATORS))
    parser.add_argument("--require-opentrons", action="store_true")
    parser.add_argument(
        "--sim-timeout",
        type=float,
        default=DEFAULT_SIM_TIMEOUT_S,
        help="Seconds per simulator call before it is recorded as a timeout (0 = no limit).",
    )
    parser.add_argument(
        "--expect",
        nargs="+",
        default=list(DEFAULT_EXPECT_MODES),
        choices=("none", *EXPECT_MODES),
        help=(
            "Final-state expectation modes to add as verifier columns (derived from the clean "
            "protocol): dest = destination wells, full = every well; none = no extra columns."
        ),
    )
    parser.add_argument("--output", type=Path, default=None, help="Write the JSON report here.")
    parser.add_argument(
        "--export-mutants", type=Path, default=None, help="Write the seeded mutant set as JSON."
    )
    args = parser.parse_args(argv)

    report = run_benchmark(
        seed=args.seed,
        operators=args.operators,
        require_opentrons=args.require_opentrons,
        sim_timeout_s=args.sim_timeout,
        expect_modes=tuple(m for m in args.expect if m != "none"),
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
    if args.export_mutants is not None:
        export_mutants(build_mutants(seed=args.seed, operators=args.operators), args.export_mutants)
    print(format_matrix(report))
    print(json.dumps({k: v for k, v in report.items() if k not in ("mutants", "matrix")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
