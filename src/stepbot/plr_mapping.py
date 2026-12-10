"""PyLabRobot resource-mapping spike: lower stepbot protocols to a LiquidHandler call list.

This module does not import or execute PyLabRobot. It lowers a validated stepbot protocol to a
list of `pylabrobot.liquid_handling.LiquidHandler` calls *as data* (method name, resources,
volumes, channels) and classifies every construct by how well it maps:

* ``equivalent`` -- a LiquidHandler call with the same semantics exists.
* ``partial``    -- expressible with a different PyLabRobot parameter or resource
  (for example a ``blow_out`` becomes ``dispense(..., blow_out_air_volume=...)``).
* ``host``       -- not a robot command; runs on the host (sleep, log line, operator prompt).
* ``none``       -- Opentrons-only; no LiquidHandler equivalent in the pinned PyLabRobot version.

The per-step lowering is derived from stepbot's canonical mock action trace (the same trace
that matches `opentrons.simulate` 36/36 and 311/311), so the call list inherits that parity.
Resource factory names were checked against the PyLabRobot ``0.2.2`` wheel source.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from stepbot.checker import PrimitiveAction, check_protocol_source, reduce_mock_log_actions
from stepbot.compiler import compile_protocol, parse_and_validate
from stepbot.models import ProtocolSpec

PLR_VERSION_CHECKED = "0.2.2"

EQUIVALENT = "equivalent"
PARTIAL = "partial"
HOST = "host"
NONE = "none"
SUPPORT_LEVELS = (EQUIVALENT, PARTIAL, HOST, NONE)


@dataclass(frozen=True)
class PlrResource:
    """How one Opentrons labware load name maps to a PyLabRobot resource."""

    status: str  # "factory" | "ot_definition" | "approximate" | "missing"
    factory: str | None
    note: str = ""
    module: str = "pylabrobot.resources"


_OT_TUBE_RACKS = "pylabrobot.resources.opentrons.tube_racks"

# Opentrons load name -> PyLabRobot resource. "factory" names exist verbatim in
# pylabrobot 0.2.2 (in `module`); "ot_definition" means the resource can be built
# with `pylabrobot.resources.opentrons.load_ot_tip_rack` from the Opentrons labware JSON.
PLR_RESOURCE_MAP: dict[str, PlrResource] = {
    "corning_96_wellplate_360ul_flat": PlrResource("factory", "cor_96_wellplate_360uL_Fb"),
    "corning_24_wellplate_3.4ml_flat": PlrResource("factory", "cor_cos_24_wellplate_3470uL_Fb"),
    "corning_12_wellplate_6.9ml_flat": PlrResource("factory", "cor_cos_12_wellplate_6900uL_Fb"),
    "corning_6_wellplate_16.8ml_flat": PlrResource("factory", "cor_cos_6_wellplate_16800uL_Fb"),
    "corning_384_wellplate_112ul_flat": PlrResource(
        "missing", None, "no Corning 384 flat-bottom factory; needs a custom Plate"
    ),
    "nest_12_reservoir_15ml": PlrResource("factory", "nest_12_troughplate_15000uL_Vb"),
    "nest_1_reservoir_195ml": PlrResource("factory", "nest_1_troughplate_195000uL_Vb"),
    "nest_96_wellplate_2ml_deep": PlrResource(
        "approximate",
        "NEST_96_wellplate_2200uL_Ub",
        "closest NEST deep-well factory; well volume and bottom geometry need review",
    ),
    "nest_96_wellplate_100ul_pcr_full_skirt": PlrResource(
        "missing", None, "no NEST 96 PCR full-skirt factory; needs a custom Plate"
    ),
    "nest_96_wellplate_200ul_flat": PlrResource(
        "missing", None, "no NEST 96 200 uL flat factory; needs a custom Plate"
    ),
    "agilent_1_reservoir_290ml": PlrResource(
        "missing", None, "no Agilent 1-well 290 mL factory; needs a custom Plate"
    ),
    "usascientific_12_reservoir_22ml": PlrResource(
        "missing", None, "no USA Scientific 12-well reservoir factory; needs a custom Plate"
    ),
    "opentrons_10_tuberack_falcon_4x50ml_6x15ml_conical": PlrResource(
        "factory", "opentrons_10_tuberack_falcon_4x50ml_6x15ml_conical", module=_OT_TUBE_RACKS
    ),
    "opentrons_15_tuberack_falcon_15ml_conical": PlrResource(
        "factory", "opentrons_15_tuberack_falcon_15ml_conical", module=_OT_TUBE_RACKS
    ),
    "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap": PlrResource(
        "factory", "opentrons_24_tuberack_eppendorf_1_5ml_safelock_snapcap", module=_OT_TUBE_RACKS
    ),
    "opentrons_24_tuberack_nest_1.5ml_snapcap": PlrResource(
        "factory", "opentrons_24_tuberack_nest_1_5ml_snapcap", module=_OT_TUBE_RACKS
    ),
    "opentrons_6_tuberack_falcon_50ml_conical": PlrResource(
        "factory", "opentrons_6_tuberack_falcon_50ml_conical", module=_OT_TUBE_RACKS
    ),
    "opentrons_96_tiprack_10ul": PlrResource("factory", "opentrons_96_tiprack_10ul"),
    "opentrons_96_tiprack_20ul": PlrResource("factory", "opentrons_96_tiprack_20ul"),
    "opentrons_96_tiprack_300ul": PlrResource("factory", "opentrons_96_tiprack_300ul"),
    "opentrons_96_tiprack_1000ul": PlrResource("factory", "opentrons_96_tiprack_1000ul"),
    "opentrons_96_filtertiprack_20ul": PlrResource("factory", "opentrons_96_filtertiprack_20ul"),
    "opentrons_96_filtertiprack_200ul": PlrResource(
        "factory", "opentrons_96_filtertiprack_200ul"
    ),
    "opentrons_96_filtertiprack_1000ul": PlrResource(
        "factory", "opentrons_96_filtertiprack_1000ul"
    ),
    **{
        name: PlrResource(
            "ot_definition",
            "load_ot_tip_rack",
            "built from the Opentrons labware definition",
            module="pylabrobot.resources.opentrons",
        )
        for name in (
            "opentrons_flex_96_tiprack_50ul",
            "opentrons_flex_96_tiprack_200ul",
            "opentrons_flex_96_tiprack_1000ul",
            "opentrons_flex_96_filtertiprack_50ul",
            "opentrons_flex_96_filtertiprack_200ul",
            "opentrons_flex_96_filtertiprack_1000ul",
        )
    },
}

# Canonical trace action -> (PyLabRobot LiquidHandler method, support level, note).
ACTION_SUPPORT: dict[str, tuple[str, str, str]] = {
    "pick_up_tip": ("pick_up_tips", EQUIVALENT, ""),
    "aspirate": ("aspirate", EQUIVALENT, ""),
    "dispense": ("dispense", EQUIVALENT, ""),
    "dispense_trash": (
        "dispense",
        PARTIAL,
        "dispense into deck.get_trash_area(); trash must be a liquid-accepting resource",
    ),
    "blow_out": (
        "dispense",
        PARTIAL,
        "no LiquidHandler.blow_out; use blow_out_air_volume on the preceding dispense",
    ),
    "air_gap": (
        "aspirate",
        PARTIAL,
        "no LiquidHandler.air_gap; use blow_out_air_volume on the preceding aspirate",
    ),
    "touch_tip": ("", NONE, "no LiquidHandler touch_tip in pylabrobot 0.2.2"),
    "drop_tip": ("discard_tips", EQUIVALENT, ""),
    "drop_tip_well": ("drop_tips", EQUIVALENT, ""),
    "delay": ("asyncio.sleep", HOST, "host-side wait"),
}

# Protocol-level constructs that only exist in the Opentrons Python API v2.
OPENTRONS_ONLY_CHECKLIST: dict[str, tuple[str, str]] = {
    "metadata.apiLevel": (NONE, "Opentrons API versioning; no PyLabRobot counterpart"),
    "requirements.robotType: Flex": (
        PARTIAL,
        "pick a PyLabRobot deck/backend instead (e.g. an OT-2 or STAR deck); not a protocol field",
    ),
    "protocol.load_trash_bin": (PARTIAL, "trash is a deck resource (deck.get_trash_area())"),
    "define_liquid / load_liquid": (
        PARTIAL,
        "set initial well volumes through the volume tracker (well.tracker.set_liquids)",
    ),
    "distribute disposal_volume blow_out to trash": (
        PARTIAL,
        "extra aspirate volume plus dispense into the trash area",
    ),
    "flow_rate overrides (liquid_class)": (EQUIVALENT, "flow_rates= on aspirate/dispense"),
    "dispense_position: top (well.top())": (EQUIVALENT, "offsets= / liquid_height= on dispense"),
    "touch_tip": (NONE, "no LiquidHandler.touch_tip in pylabrobot 0.2.2"),
    "pause (operator prompt)": (HOST, "host-side input(); no robot command"),
    "comment": (HOST, "host-side log line"),
}


@dataclass(frozen=True)
class PlrCall:
    """One PyLabRobot LiquidHandler call, as data."""

    method: str
    support: str
    resources: tuple[str, ...] = ()
    vols: tuple[float, ...] = ()
    use_channels: tuple[int, ...] = ()
    mount: str | None = None
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"method": self.method, "support": self.support}
        if self.resources:
            out["resources"] = list(self.resources)
        if self.vols:
            out["vols"] = list(self.vols)
        if self.use_channels:
            out["use_channels"] = list(self.use_channels)
        if self.mount is not None:
            out["mount"] = self.mount
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class StepMapping:
    """Mapping-table row for one YAML step."""

    index: int
    kind: str
    actions: tuple[PrimitiveAction, ...]
    calls: tuple[PlrCall, ...]

    @property
    def plr_methods(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for call in self.calls:
            if call.method:
                seen.setdefault(call.method, None)
        return tuple(seen)

    @property
    def support(self) -> str:
        """Worst support level among the step's calls (`host` for steps with no robot calls)."""
        levels = {call.support for call in self.calls}
        for level in (NONE, PARTIAL, EQUIVALENT):
            if level in levels:
                return level
        return HOST

    @property
    def unsupported(self) -> tuple[str, ...]:
        return tuple(sorted({c.note or c.method for c in self.calls if c.support == NONE}))


@dataclass(frozen=True)
class PlrLowering:
    """Result of lowering one protocol to PyLabRobot data."""

    name: str
    robot_type: str
    resources: dict[str, dict[str, Any]]
    steps: tuple[StepMapping, ...]
    protocol_constructs: dict[str, str] = field(default_factory=dict)

    @property
    def calls(self) -> tuple[PlrCall, ...]:
        return tuple(c for s in self.steps for c in s.calls)

    @property
    def missing_resources(self) -> tuple[str, ...]:
        return tuple(
            sorted(a for a, r in self.resources.items() if r["status"] in ("missing", "unknown"))
        )

    def summary(self) -> dict[str, Any]:
        counts = {level: 0 for level in SUPPORT_LEVELS}
        for step in self.steps:
            counts[step.support] += 1
        return {
            "name": self.name,
            "robot_type": self.robot_type,
            "n_steps": len(self.steps),
            "n_calls": len(self.calls),
            "step_support_counts": counts,
            "steps_needing_opentrons_only": counts[NONE],
            "missing_resources": list(self.missing_resources),
            "protocol_constructs": dict(self.protocol_constructs),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "resources": self.resources,
            "steps": [
                {
                    "index": s.index,
                    "kind": s.kind,
                    "support": s.support,
                    "plr_methods": list(s.plr_methods),
                    "unsupported": list(s.unsupported),
                    "calls": [c.as_dict() for c in s.calls],
                }
                for s in self.steps
            ],
        }


def _mock_actions(proto: dict[str, Any]) -> list[PrimitiveAction]:
    res = check_protocol_source(compile_protocol(proto), use_mock=True)
    if not res.ok:
        raise ValueError(f"protocol fails stepbot check --mock: {'; '.join(res.errors)}")
    return reduce_mock_log_actions(res.lines)


def _per_step_actions(proto: dict[str, Any]) -> list[list[PrimitiveAction]]:
    """Split the canonical trace by YAML step via prefix differencing.

    Every prefix of a valid protocol is valid (volume, tip and lineage checks only look
    backwards), so trace(prefix i) is a prefix of trace(prefix i + 1).
    """
    steps = list(proto.get("steps", []))
    out: list[list[PrimitiveAction]] = []
    prev: list[PrimitiveAction] = []
    for i in range(1, len(steps) + 1):
        prefix = copy.deepcopy(proto)
        prefix["steps"] = steps[:i]
        cur = _mock_actions(prefix)
        if cur[: len(prev)] != prev:
            raise ValueError(f"trace of step prefix {i} does not extend prefix {i - 1}")
        out.append(cur[len(prev) :])
        prev = cur
    return out


def _resource_table(spec: ProtocolSpec) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for alias, item in spec.deck.items():
        mapped = PLR_RESOURCE_MAP.get(item.load_name)
        table[alias] = {
            "opentrons": item.load_name,
            "slot": str(item.slot),
            "status": mapped.status if mapped else "unknown",
            "pylabrobot": mapped.factory if mapped else None,
            "module": mapped.module if mapped and mapped.factory else None,
            "note": mapped.note if mapped else "not in the mapping table",
        }
    return table


def _channel_targets(
    spec: ProtocolSpec, alias: str, well: str, channels: int
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Expand an 8-channel row-A head into the per-channel well list PyLabRobot expects."""
    if channels == 1:
        return (f"{alias}:{well}",), (0,)
    lw = spec.deck[alias].spec
    _row, col = lw.well_grid[well]
    column = lw.col_wells[col]
    if len(column) >= channels:
        wells = column[:channels]
    else:  # trough reservoirs: all channels share one well
        wells = tuple(column[0] for _ in range(channels))
    return tuple(f"{alias}:{w}" for w in wells), tuple(range(channels))


def lower_protocol(proto: dict[str, Any]) -> PlrLowering:
    """Lower a stepbot protocol dict to a PyLabRobot LiquidHandler call list (as data)."""
    spec = parse_and_validate(proto)
    slot_to_alias = {str(item.slot): alias for alias, item in spec.deck.items()}
    rack_to_mount = {
        rack: mount for mount, pip in spec.pipettes.items() for rack in pip.tip_racks
    }
    per_step = _per_step_actions(proto)
    active: str | None = None
    rows: list[StepMapping] = []
    for idx, (raw, actions) in enumerate(zip(proto.get("steps", []), per_step)):
        kind = str(next(iter(raw))) if isinstance(raw, dict) and raw else "?"
        calls: list[PlrCall] = []
        for act, vol, well, slot in actions:
            alias = slot_to_alias.get(slot) if slot is not None else None
            if act == "pick_up_tip" and alias is not None:
                active = rack_to_mount.get(alias, active)
            channels = spec.pipettes[active].spec.channels if active else 1
            vols: tuple[float, ...] = ()
            key = act
            resources: tuple[str, ...] = ()
            use_channels: tuple[int, ...] = ()
            if well == "TRASH":
                key = {"dispense": "dispense_trash", "drop_tip": "drop_tip"}.get(act, act)
                resources = ("trash",)
                use_channels = tuple(range(channels))
            elif well is not None and alias is not None:
                if act == "drop_tip":
                    key = "drop_tip_well"
                resources, use_channels = _channel_targets(spec, alias, well, channels)
            if vol is not None and act in ("aspirate", "dispense", "air_gap"):
                vols = tuple(vol for _ in range(max(1, len(use_channels))))
            method, support, note = ACTION_SUPPORT.get(key, ("", NONE, f"unmapped action {act}"))
            calls.append(
                PlrCall(
                    method=method,
                    support=support,
                    resources=resources,
                    vols=vols,
                    use_channels=use_channels,
                    mount=active if act not in ("delay",) else None,
                    note=note,
                )
            )
        rows.append(StepMapping(idx, kind, tuple(actions), tuple(calls)))

    constructs: dict[str, str] = {"metadata.apiLevel": NONE}
    if spec.robot_type == "Flex":
        constructs["requirements.robotType: Flex"] = PARTIAL
        constructs["protocol.load_trash_bin"] = PARTIAL
    if spec.liquids:
        constructs["define_liquid / load_liquid"] = PARTIAL
    return PlrLowering(
        name=spec.name,
        robot_type=spec.robot_type,
        resources=_resource_table(spec),
        steps=tuple(rows),
        protocol_constructs=constructs,
    )


def format_mapping_table(lowering: PlrLowering) -> str:
    """Render the per-step mapping table as Markdown."""
    lines = [
        f"#### {lowering.name}",
        "",
        "| # | Step | Canonical actions | PyLabRobot calls | Support | Unsupported |",
        "|---:|---|---:|---|---|---|",
    ]
    for s in lowering.steps:
        lines.append(
            f"| {s.index + 1} | `{s.kind}` | {len(s.actions)} | "
            f"{', '.join(f'`{m}`' for m in s.plr_methods) or '-'} | {s.support} | "
            f"{'; '.join(s.unsupported) or '-'} |"
        )
    lines += ["", "| Deck alias | Opentrons labware | PyLabRobot resource | Status |", "|---|---|---|---|"]
    for alias, r in lowering.resources.items():
        lines.append(
            f"| `{alias}` | `{r['opentrons']}` | "
            f"{'`' + r['pylabrobot'] + '`' if r['pylabrobot'] else '-'} | {r['status']} |"
        )
    return "\n".join(lines) + "\n"
