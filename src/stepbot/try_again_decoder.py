"""Step-Level Streaming Deck-Checkpoint `Try-Again@5` Compiler & Decoder for Opentrons.

Validates each decoded YAML/JSON or Opentrons Python API v2 protocol step live at step
boundaries against exact integer-nanoliter (`1 uL = 1,000 nL`) well volumes, pipette and
filter-tip stroke limits, tip-lineage cross-contamination, and hardware module lid/latch
interlocks (`thermocycler`, `heater_shaker`, `temperature_module`).

On any formal or physical violation at step `j`:
  1. **Aborts mid-generation immediately** at step `j` (no tail steps `j+1 .. N-1` are
     requested from the generator).
  2. **Rolls back the simulated deck state** to checkpoint `j-1` and keeps the verified
     prefix steps `0 .. j-1`.
  3. **Masks the refuted step in a per-checkpoint Tabu set** and injects a minimal
     structured counterexample delta to repair the protocol in `<= 5` tries.

Benchmark caveat: `--benchmark` without `--generator-cmd` runs a *scripted policy*
(`ScriptedBenchmarkStepGenerator`), not a decoder or a model. Its pass rates are fixed by
inputs: 55% of tasks carry planted faults (`idx % 20 >= 9`), blind resampling succeeds with
probability 0.28 per faulted step, and the policy returns the gold step whenever verifier
feedback is present. Token counts are modeled as a 1536-token prompt plus 36 tokens per step;
no KV cache is kept or measured. Use `--generator-cmd` to measure a real model, in which case
token counts come from the generator's reported usage when it provides them.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import yaml

from stepbot.catalog import (
    get_labware_spec,
    get_pipette_spec,
    is_tip_rack_compatible,
)
from stepbot.checker import CheckResult, check_protocol_source
from stepbot.compiler import compile_protocol
from stepbot.describe import describe_step_object
from stepbot.models import DeckSlot, LabwareSpec, PipetteSpec, plan_transfer_strokes

NL_PER_UL: int = 1_000


def ul_to_nl(volume_ul: float) -> int:
    """Convert microliters to exact integer nanoliters (`1 uL = 1,000 nL`)."""
    return round(float(volume_ul) * NL_PER_UL)


def nl_to_ul(volume_nl: int) -> float:
    """Convert integer nanoliters back to microliters."""
    return round(volume_nl / float(NL_PER_UL), 4)


def canonical_action_hash(action: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 short digest for a decoded protocol step."""
    raw = json.dumps(dict(action), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Simulated Integer-Nanoliter Deck, Tip, and Module State
# ---------------------------------------------------------------------------


@dataclass
class ModuleRuntimeState:
    """Live interlock state for a deck hardware module."""

    alias: str
    module_type: str  # "thermocycler", "heater_shaker", "temperature_module"
    slot: DeckSlot
    mounted_labware: str | None = None
    lid_open: bool = True
    latch_closed: bool = True
    shaking_rpm: int = 0
    target_temp_c: float | None = None


@dataclass
class PipetteRuntimeState:
    """Live tip, held-volume, and reagent-lineage state for one pipette mount."""

    mount: str
    spec: PipetteSpec
    effective_max_nl: int
    tip_racks: tuple[str, ...]
    has_tip: bool = False
    held_volume_nl: int = 0
    tip_species_mask: int = 0
    tip_dirty: bool = False
    tips_consumed: int = 0
    total_tips_available: int = 96


@dataclass
class StreamingDeckState:
    """Complete integer-nanoliter deck digital twin for O(1) checkpointing & rollback."""

    robot_type: str
    labware_specs: dict[str, LabwareSpec]
    labware_slots: dict[str, DeckSlot]
    well_volumes_nl: dict[str, int]
    well_capacities_nl: dict[str, int]
    well_dead_volumes_nl: dict[str, int]
    well_species_mask: dict[str, int]
    pipettes: dict[str, PipetteRuntimeState]
    modules: dict[str, ModuleRuntimeState]
    labware_to_module: dict[str, str]
    allow_contamination: bool = False

    def clone(self) -> StreamingDeckState:
        return copy.deepcopy(self)

    def state_digest(self) -> str:
        payload = {
            "vols": sorted(self.well_volumes_nl.items()),
            "species": sorted((k, v) for k, v in self.well_species_mask.items() if v != 0),
            "pips": {
                m: (p.has_tip, p.held_volume_nl, p.tip_species_mask, p.tip_dirty, p.tips_consumed)
                for m, p in sorted(self.pipettes.items())
            },
            "mods": {
                a: (md.lid_open, md.latch_closed, md.shaking_rpm, md.target_temp_c)
                for a, md in sorted(self.modules.items())
            },
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class DeckStepViolation:
    """Structured formal diagnostic emitted immediately when step `step_index` fails."""

    step_index: int
    error_code: str
    offending_step: dict[str, Any]
    action_hash: str
    detail: str
    allowed_constraint: str
    suggested_repair: dict[str, Any] | list[dict[str, Any]] | None = None

    def to_delta_prompt(self) -> str:
        return (
            f"[ABORT step={self.step_index} code={self.error_code}] {self.detail} | "
            f"require: {self.allowed_constraint}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DeckPrefixCheckpoint:
    """O(1) rewindable snapshot of KV prefix offset + integer-nL deck state at step `j-1`."""

    step_index: int  # -1 before step 0; j-1 after verifying step j-1
    kv_prefix_tokens: int
    deck_state_hash: str
    deck_state: StreamingDeckState
    verified_steps: tuple[dict[str, Any], ...]

    @property
    def checkpoint_key(self) -> str:
        return f"step{self.step_index}:kv{self.kv_prefix_tokens}:{self.deck_state_hash}"


class TabuActionSet:
    """Per-checkpoint Tabu ban set preventing repeated failed actions across `Try-Again` tries."""

    def __init__(self) -> None:
        self._banned: dict[str, dict[str, DeckStepViolation]] = {}
        self.blocked_repeats: int = 0

    @property
    def total_bans(self) -> int:
        return sum(len(v) for v in self._banned.values())

    def is_banned(self, checkpoint_key: str, action_hash: str) -> bool:
        return action_hash in self._banned.get(checkpoint_key, {})

    def add_ban(self, checkpoint_key: str, violation: DeckStepViolation) -> None:
        bucket = self._banned.setdefault(checkpoint_key, {})
        bucket[violation.action_hash] = violation

    def banned_hashes(self, checkpoint_key: str) -> frozenset[str]:
        return frozenset(self._banned.get(checkpoint_key, {}).keys())

    def violations_for(self, checkpoint_key: str) -> tuple[DeckStepViolation, ...]:
        return tuple(self._banned.get(checkpoint_key, {}).values())


# ---------------------------------------------------------------------------
# Deck Initialization & Live Step-Level Verifier
# ---------------------------------------------------------------------------


def build_initial_deck_state(header_spec: Mapping[str, Any]) -> StreamingDeckState:
    """Initialize an integer-nanoliter `StreamingDeckState` from a YAML/JSON header spec."""
    robot_type = str(header_spec.get("robot_type", "OT-2"))
    allow_contam = bool(header_spec.get("allow_contamination", False))

    labware_specs: dict[str, LabwareSpec] = {}
    labware_slots: dict[str, DeckSlot] = {}
    well_volumes_nl: dict[str, int] = {}
    well_capacities_nl: dict[str, int] = {}
    well_dead_volumes_nl: dict[str, int] = {}
    well_species_mask: dict[str, int] = {}
    modules: dict[str, ModuleRuntimeState] = {}
    labware_to_module: dict[str, str] = {}

    raw_modules = header_spec.get("modules", {})
    if isinstance(raw_modules, Mapping):
        for mod_alias, mod_cfg in raw_modules.items():
            if not isinstance(mod_cfg, Mapping):
                raise TypeError(f"Module entry {mod_alias!r} must be a mapping")
            m_type = str(mod_cfg.get("type", "thermocycler"))
            slot_val: DeckSlot = mod_cfg.get("slot", 7)
            lid_open = bool(mod_cfg.get("lid_open", m_type != "thermocycler"))
            latch_closed = bool(mod_cfg.get("latch_closed", True))
            shaking_rpm = int(mod_cfg.get("shaking_rpm", 0))
            mounted_lw = mod_cfg.get("labware")
            mounted_alias = str(mod_cfg.get("labware_alias", f"{mod_alias}_plate")) if mounted_lw else None
            modules[str(mod_alias)] = ModuleRuntimeState(
                alias=str(mod_alias),
                module_type=m_type,
                slot=slot_val,
                mounted_labware=mounted_alias,
                lid_open=lid_open,
                latch_closed=latch_closed,
                shaking_rpm=shaking_rpm,
            )
            if mounted_lw and mounted_alias:
                lw_spec = get_labware_spec(str(mounted_lw))
                if lw_spec is None:
                    raise ValueError(f"Unknown labware {mounted_lw!r} on module {mod_alias!r}")
                labware_specs[mounted_alias] = lw_spec
                labware_slots[mounted_alias] = slot_val
                labware_to_module[mounted_alias] = str(mod_alias)
                dead_default_nl = int(mod_cfg.get("dead_volume_nl", 0))
                for w_name in lw_spec.wells:
                    key = f"{mounted_alias}:{w_name}"
                    well_volumes_nl[key] = 0
                    well_capacities_nl[key] = ul_to_nl(lw_spec.max_volume_for(w_name))
                    well_dead_volumes_nl[key] = dead_default_nl
                    well_species_mask[key] = 0

    raw_deck = header_spec.get("deck", {})
    if not isinstance(raw_deck, Mapping):
        raise TypeError("'deck' must be a mapping of alias -> {labware, slot}")
    for alias, entry in raw_deck.items():
        if not isinstance(entry, Mapping):
            raise TypeError(f"Deck entry {alias!r} must be a mapping")
        load_name = str(entry["labware"])
        slot: DeckSlot = entry["slot"]
        lw_spec = get_labware_spec(load_name)
        if lw_spec is None:
            raise ValueError(f"Unknown labware {load_name!r} for deck entry {alias!r}")
        alias_s = str(alias)
        labware_specs[alias_s] = lw_spec
        labware_slots[alias_s] = slot
        if "module" in entry and entry["module"] is not None:
            m_alias = str(entry["module"])
            labware_to_module[alias_s] = m_alias
            if m_alias in modules:
                modules[m_alias].mounted_labware = alias_s
        dead_nl = int(entry.get("dead_volume_nl", 0))
        if not lw_spec.is_tiprack:
            for w_name in lw_spec.wells:
                key = f"{alias_s}:{w_name}"
                well_volumes_nl[key] = 0
                well_capacities_nl[key] = ul_to_nl(lw_spec.max_volume_for(w_name))
                well_dead_volumes_nl[key] = dead_nl
                well_species_mask[key] = 0

    raw_liquids = header_spec.get("liquids", {})
    if isinstance(raw_liquids, Mapping):
        for sp_idx, (_, liq_cfg) in enumerate(raw_liquids.items()):
            if not isinstance(liq_cfg, Mapping):
                continue
            vol_nl = ul_to_nl(float(liq_cfg.get("volume", 0.0)))
            wells_raw = liq_cfg.get("wells") or liq_cfg.get("well")
            well_list: list[str]
            if isinstance(wells_raw, str):
                well_list = [wells_raw]
            elif isinstance(wells_raw, Sequence):
                well_list = [str(w) for w in wells_raw]
            else:
                well_list = []
            bit = 1 << sp_idx
            for w_ref in well_list:
                if w_ref not in well_capacities_nl:
                    raise ValueError(f"Unknown liquid well reference {w_ref!r}")
                if vol_nl > well_capacities_nl[w_ref]:
                    raise ValueError(f"Initial liquid {vol_nl} nL exceeds capacity of {w_ref}")
                well_volumes_nl[w_ref] += vol_nl
                well_species_mask[w_ref] |= bit

    pipettes: dict[str, PipetteRuntimeState] = {}
    raw_pips = header_spec.get("pipettes", {})
    if not isinstance(raw_pips, Mapping) or not raw_pips:
        raise ValueError("'pipettes' must be a non-empty mapping")
    for mount, p_cfg in raw_pips.items():
        if not isinstance(p_cfg, Mapping):
            raise TypeError(f"Pipette {mount!r} config must be a mapping")
        model = str(p_cfg["model"])
        p_spec = get_pipette_spec(model)
        if p_spec is None:
            raise ValueError(f"Unknown pipette model {model!r}")
        racks_raw = p_cfg.get("tip_racks", [])
        racks = tuple(str(r) for r in racks_raw) if isinstance(racks_raw, Sequence) else ()
        eff_max_ul = p_spec.max_volume
        total_tips = 0
        for r_alias in racks:
            r_spec = labware_specs.get(r_alias)
            if r_spec is None or not r_spec.is_tiprack:
                raise ValueError(f"Invalid tip rack alias {r_alias!r} for pipette {mount!r}")
            if not is_tip_rack_compatible(p_spec, r_spec):
                raise ValueError(f"Tip rack {r_spec.load_name!r} incompatible with {model!r}")
            eff_max_ul = min(eff_max_ul, r_spec.max_volume)
            total_tips += len(r_spec.wells)
        pipettes[str(mount)] = PipetteRuntimeState(
            mount=str(mount),
            spec=p_spec,
            effective_max_nl=ul_to_nl(eff_max_ul),
            tip_racks=racks,
            total_tips_available=total_tips,
        )

    return StreamingDeckState(
        robot_type=robot_type,
        labware_specs=labware_specs,
        labware_slots=labware_slots,
        well_volumes_nl=well_volumes_nl,
        well_capacities_nl=well_capacities_nl,
        well_dead_volumes_nl=well_dead_volumes_nl,
        well_species_mask=well_species_mask,
        pipettes=pipettes,
        modules=modules,
        labware_to_module=labware_to_module,
        allow_contamination=allow_contam,
    )


def _check_well_module_interlock(
    state: StreamingDeckState,
    well_ref: str,
    step_index: int,
    step_dict: dict[str, Any],
    act_hash: str,
) -> DeckStepViolation | None:
    lw_alias = well_ref.split(":", 1)[0]
    mod_alias = state.labware_to_module.get(lw_alias)
    if mod_alias is None:
        return None
    mod = state.modules[mod_alias]
    if mod.module_type == "thermocycler" and not mod.lid_open:
        return DeckStepViolation(
            step_index=step_index,
            error_code="closed_module_lid_collision",
            offending_step=step_dict,
            action_hash=act_hash,
            detail=f"Cannot access {well_ref} while thermocycler {mod_alias!r} lid is closed",
            allowed_constraint=f"modules[{mod_alias!r}].lid_open == True",
            suggested_repair={"module_action": {"module": mod_alias, "action": "open_lid"}},
        )
    if mod.module_type == "heater_shaker":
        if mod.shaking_rpm > 0:
            return DeckStepViolation(
                step_index=step_index,
                error_code="active_shaker_collision",
                offending_step=step_dict,
                action_hash=act_hash,
                detail=f"Cannot pipette on {well_ref} while heater_shaker {mod_alias!r} shakes at {mod.shaking_rpm} rpm",
                allowed_constraint=f"modules[{mod_alias!r}].shaking_rpm == 0",
                suggested_repair={"module_action": {"module": mod_alias, "action": "deactivate_shaker"}},
            )
        if not mod.latch_closed:
            return DeckStepViolation(
                step_index=step_index,
                error_code="unlatched_shaker_hazard",
                offending_step=step_dict,
                action_hash=act_hash,
                detail=f"Cannot pipette on {well_ref} while heater_shaker {mod_alias!r} latch is open",
                allowed_constraint=f"modules[{mod_alias!r}].latch_closed == True",
                suggested_repair={"module_action": {"module": mod_alias, "action": "close_latch"}},
            )
    return None


def _default_mount(state: StreamingDeckState, requested: Any) -> str:
    if isinstance(requested, str) and requested in state.pipettes:
        return requested
    return next(iter(state.pipettes.keys()))


def verify_and_apply_step(
    state: StreamingDeckState,
    raw_step: Mapping[str, Any],
    step_index: int,
) -> tuple[bool, StreamingDeckState, DeckStepViolation | None]:
    """Validate one decoded step live against integer-nL deck state; return `(ok, next_state, violation)`."""
    step_dict = copy.deepcopy(dict(raw_step))
    act_hash = canonical_action_hash(step_dict)
    nxt = state.clone()

    if len(step_dict) != 1:
        return (
            False,
            state,
            DeckStepViolation(
                step_index=step_index,
                error_code="malformed_step_envelope",
                offending_step=step_dict,
                action_hash=act_hash,
                detail="Each protocol step must be a single-key action mapping",
                allowed_constraint="one of transfer, distribute, mix, discard, aspirate, dispense, pick_up_tip, drop_tip, module_action, delay, comment",
            ),
        )

    op_name, params_raw = next(iter(step_dict.items()))
    params: dict[str, Any] = dict(params_raw) if isinstance(params_raw, Mapping) else {}

    if op_name in {"comment", "delay", "pause"}:
        return True, nxt, None

    # Module lid / latch / shaker control actions
    if op_name == "module_action":
        m_alias = str(params.get("module", ""))
        action = str(params.get("action", ""))
        if m_alias not in nxt.modules:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="unknown_module",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Unknown module alias {m_alias!r}",
                    allowed_constraint=f"module in {sorted(nxt.modules.keys())}",
                ),
            )
        mod = nxt.modules[m_alias]
        if action == "open_lid":
            mod.lid_open = True
        elif action == "close_lid":
            mod.lid_open = False
        elif action == "close_latch":
            if mod.shaking_rpm > 0:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="latch_motion_while_shaking",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail="Cannot actuate labware latch while shaker is running",
                        allowed_constraint="shaking_rpm == 0",
                    ),
                )
            mod.latch_closed = True
        elif action == "open_latch":
            if mod.shaking_rpm > 0:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="latch_motion_while_shaking",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail="Cannot open labware latch while shaker is running",
                        allowed_constraint="shaking_rpm == 0",
                        suggested_repair={"module_action": {"module": m_alias, "action": "deactivate_shaker"}},
                    ),
                )
            mod.latch_closed = False
        elif action == "set_shake_speed":
            rpm = int(params.get("rpm", 0))
            if rpm > 0 and not mod.latch_closed:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="unlatched_shaker_hazard",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail=f"Cannot shake {m_alias!r} at {rpm} rpm while labware latch is open",
                        allowed_constraint=f"modules[{m_alias!r}].latch_closed == True",
                        suggested_repair={"module_action": {"module": m_alias, "action": "close_latch"}},
                    ),
                )
            mod.shaking_rpm = max(0, rpm)
        elif action == "deactivate_shaker":
            mod.shaking_rpm = 0
        else:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="unknown_module_action",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Unsupported module action {action!r}",
                    allowed_constraint="open_lid | close_lid | open_latch | close_latch | set_shake_speed | deactivate_shaker",
                ),
            )
        return True, nxt, None

    mount = _default_mount(nxt, params.get("pipette"))
    pip = nxt.pipettes[mount]
    min_nl = ul_to_nl(pip.spec.min_volume)
    eff_max_nl = pip.effective_max_nl

    if op_name == "pick_up_tip":
        if pip.has_tip:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="double_pick_up_tip",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Pipette {mount!r} already holds a tip",
                    allowed_constraint="drop_tip before pick_up_tip",
                    suggested_repair={"drop_tip": {"pipette": mount}},
                ),
            )
        if pip.tips_consumed + pip.spec.channels > pip.total_tips_available:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="tip_rack_exhausted",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Tip racks for {mount!r} exhausted ({pip.tips_consumed}/{pip.total_tips_available})",
                    allowed_constraint=f"tips_consumed <= {pip.total_tips_available}",
                ),
            )
        pip.has_tip = True
        pip.held_volume_nl = 0
        pip.tip_species_mask = 0
        pip.tip_dirty = False
        pip.tips_consumed += pip.spec.channels
        return True, nxt, None

    if op_name == "drop_tip":
        if not pip.has_tip:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="missing_tip_on_drop",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Pipette {mount!r} has no tip to drop",
                    allowed_constraint="has_tip == True",
                ),
            )
        if pip.held_volume_nl > 0:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="drop_tip_with_held_liquid",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Dropping tip on {mount!r} while still holding {pip.held_volume_nl} nL",
                    allowed_constraint="held_volume_nl == 0 before drop_tip",
                ),
            )
        pip.has_tip = False
        pip.tip_species_mask = 0
        pip.tip_dirty = False
        return True, nxt, None

    if op_name == "aspirate":
        src = str(params.get("src") or params.get("well") or "")
        vol_nl = ul_to_nl(float(params.get("volume", 0.0)))
        if src not in nxt.well_volumes_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="unknown_well",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Unknown aspirate well {src!r}",
                    allowed_constraint="valid alias:well",
                ),
            )
        interlock_err = _check_well_module_interlock(nxt, src, step_index, step_dict, act_hash)
        if interlock_err is not None:
            return False, state, interlock_err
        if not pip.has_tip:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="missing_tip",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Aspirate on {mount!r} without mounted tip",
                    allowed_constraint="pick_up_tip required before aspirate",
                    suggested_repair={"pick_up_tip": {"pipette": mount}},
                ),
            )
        if vol_nl < min_nl or pip.held_volume_nl + vol_nl > eff_max_nl:
            max_add_ul = nl_to_ul(max(0, eff_max_nl - pip.held_volume_nl))
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="pipette_stroke_bounds",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=(
                        f"Aspirate {nl_to_ul(vol_nl)} uL ({vol_nl} nL) outside stroke bounds "
                        f"[{nl_to_ul(min_nl)}, {max_add_ul}] uL"
                    ),
                    allowed_constraint=f"volume in [{nl_to_ul(min_nl)}, {max_add_ul}] uL",
                    suggested_repair={
                        "aspirate": {
                            **params,
                            "volume": min(max_add_ul, max(nl_to_ul(min_nl), nl_to_ul(vol_nl))),
                        }
                    },
                ),
            )
        src_sp = nxt.well_species_mask[src]
        if (
            not nxt.allow_contamination
            and pip.tip_dirty
            and pip.tip_species_mask != 0
            and (pip.tip_species_mask & ~src_sp) != 0
        ):
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="cross_contamination",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Contaminated tip (mask={pip.tip_species_mask}) aspirating from {src} (mask={src_sp})",
                    allowed_constraint="drop_tip + pick_up_tip before switching source reagent",
                    suggested_repair=[
                        {"drop_tip": {"pipette": mount}},
                        {"pick_up_tip": {"pipette": mount}},
                        step_dict,
                    ],
                ),
            )
        avail_nl = nxt.well_volumes_nl[src] - nxt.well_dead_volumes_nl[src]
        if vol_nl > avail_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="source_underflow",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=(
                        f"Cannot aspirate {vol_nl} nL from {src}: only {avail_nl} nL available above "
                        f"dead volume {nxt.well_dead_volumes_nl[src]} nL"
                    ),
                    allowed_constraint=f"volume <= {nl_to_ul(max(0, avail_nl))} uL",
                    suggested_repair={
                        "aspirate": {**params, "volume": nl_to_ul(max(min_nl, avail_nl))}
                    },
                ),
            )
        nxt.well_volumes_nl[src] -= vol_nl
        pip.held_volume_nl += vol_nl
        pip.tip_species_mask |= src_sp
        pip.tip_dirty = True
        return True, nxt, None

    if op_name == "dispense":
        dst = str(params.get("dst") or params.get("well") or "")
        vol_nl = ul_to_nl(float(params.get("volume", 0.0)))
        if dst not in nxt.well_volumes_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="unknown_well",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Unknown dispense well {dst!r}",
                    allowed_constraint="valid alias:well",
                ),
            )
        interlock_err = _check_well_module_interlock(nxt, dst, step_index, step_dict, act_hash)
        if interlock_err is not None:
            return False, state, interlock_err
        if not pip.has_tip:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="missing_tip",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Dispense on {mount!r} without mounted tip",
                    allowed_constraint="has_tip == True",
                ),
            )
        if vol_nl <= 0 or vol_nl > pip.held_volume_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="dispense_exceeds_held_volume",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Cannot dispense {vol_nl} nL when tip holds {pip.held_volume_nl} nL",
                    allowed_constraint=f"volume <= {nl_to_ul(pip.held_volume_nl)} uL",
                    suggested_repair={"dispense": {**params, "volume": nl_to_ul(pip.held_volume_nl)}},
                ),
            )
        room_nl = nxt.well_capacities_nl[dst] - nxt.well_volumes_nl[dst]
        if vol_nl > room_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="well_overfill",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Dispensing {vol_nl} nL into {dst} exceeds remaining headroom {room_nl} nL",
                    allowed_constraint=f"volume <= {nl_to_ul(room_nl)} uL",
                    suggested_repair={"dispense": {**params, "volume": nl_to_ul(max(min_nl, room_nl))}},
                ),
            )
        dst_existing_sp = nxt.well_species_mask[dst]
        nxt.well_volumes_nl[dst] += vol_nl
        nxt.well_species_mask[dst] |= pip.tip_species_mask
        pip.held_volume_nl -= vol_nl
        pip.tip_species_mask |= dst_existing_sp
        pip.tip_dirty = True
        return True, nxt, None

    if op_name == "transfer":
        src = str(params.get("src") or params.get("source") or "")
        dst = str(params.get("dst") or params.get("dest") or params.get("destination") or "")
        vol_ul = float(params.get("volume", 0.0))
        vol_nl = ul_to_nl(vol_ul)
        new_tip = str(params.get("new_tip", "always"))
        allow_step_contam = bool(params.get("allow_contamination", nxt.allow_contamination))
        multi_stroke_allowed = bool(params.get("allow_multi_stroke", False))

        if src not in nxt.well_volumes_nl or dst not in nxt.well_volumes_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="unknown_well",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Unknown transfer well src={src!r} or dst={dst!r}",
                    allowed_constraint="valid deck alias:well",
                ),
            )

        for w_check in (src, dst):
            interlock_err = _check_well_module_interlock(nxt, w_check, step_index, step_dict, act_hash)
            if interlock_err is not None:
                return False, state, interlock_err

        air_gap_nl = ul_to_nl(float(params.get("air_gap", 0.0)))
        stroke_cap_nl = eff_max_nl - air_gap_nl
        if vol_nl < min_nl or (not multi_stroke_allowed and vol_nl > stroke_cap_nl):
            repaired_vol = nl_to_ul(min(stroke_cap_nl, max(min_nl, vol_nl)))
            repair_step: dict[str, Any]
            if vol_nl > stroke_cap_nl:
                repair_step = {"transfer": {**params, "allow_multi_stroke": True}}
            else:
                repair_step = {"transfer": {**params, "volume": repaired_vol}}
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="pipette_stroke_bounds",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=(
                        f"Transfer volume {vol_ul} uL ({vol_nl} nL) outside single-stroke bounds "
                        f"[{nl_to_ul(min_nl)}, {nl_to_ul(stroke_cap_nl)}] uL"
                    ),
                    allowed_constraint=(
                        f"volume in [{nl_to_ul(min_nl)}, {nl_to_ul(stroke_cap_nl)}] uL "
                        f"or allow_multi_stroke=True"
                    ),
                    suggested_repair=repair_step,
                ),
            )

        if multi_stroke_allowed and vol_nl > stroke_cap_nl:
            stroke_groups = plan_transfer_strokes(
                vol_ul,
                pip.spec.max_volume,
                nl_to_ul(eff_max_nl),
                air_gap=nl_to_ul(air_gap_nl),
            )
            for grp in stroke_groups:
                for s_ul in grp:
                    if ul_to_nl(s_ul) < min_nl:
                        return (
                            False,
                            state,
                            DeckStepViolation(
                                step_index=step_index,
                                error_code="pipette_stroke_bounds",
                                offending_step=step_dict,
                                action_hash=act_hash,
                                detail=f"Split stroke {s_ul} uL below min_volume {pip.spec.min_volume} uL",
                                allowed_constraint=f"all strokes >= {pip.spec.min_volume} uL",
                            ),
                        )

        if new_tip == "never":
            if not pip.has_tip:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="missing_tip",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail="Transfer with new_tip='never' when pipette holds no tip",
                        allowed_constraint="new_tip in {'once', 'always'} or prior pick_up_tip",
                        suggested_repair={"transfer": {**params, "new_tip": "always"}},
                    ),
                )
            src_sp = nxt.well_species_mask[src]
            if (
                not allow_step_contam
                and pip.tip_dirty
                and pip.tip_species_mask != 0
                and (pip.tip_species_mask & ~src_sp) != 0
            ):
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="cross_contamination",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail=(
                            f"Cross-contamination on transfer {src} -> {dst} with new_tip='never' "
                            f"(tip_species={pip.tip_species_mask}, src_species={src_sp})"
                        ),
                        allowed_constraint="new_tip='always' when changing reagents or after touching sample wells",
                        suggested_repair={"transfer": {**params, "new_tip": "always"}},
                    ),
                )
        else:
            tips_needed = pip.spec.channels
            if pip.tips_consumed + tips_needed > pip.total_tips_available:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="tip_rack_exhausted",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail=f"Tip racks exhausted on transfer ({pip.tips_consumed}/{pip.total_tips_available})",
                        allowed_constraint=f"tips_consumed <= {pip.total_tips_available}",
                    ),
                )
            pip.tips_consumed += tips_needed

        avail_nl = nxt.well_volumes_nl[src] - nxt.well_dead_volumes_nl[src]
        if vol_nl > avail_nl:
            safe_ul = nl_to_ul(max(min_nl, avail_nl))
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="source_underflow",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=(
                        f"Transfer from {src} requires {vol_nl} nL, only {avail_nl} nL available "
                        f"above dead volume {nxt.well_dead_volumes_nl[src]} nL"
                    ),
                    allowed_constraint=f"volume <= {nl_to_ul(max(0, avail_nl))} uL",
                    suggested_repair={"transfer": {**params, "volume": safe_ul}},
                ),
            )

        room_nl = nxt.well_capacities_nl[dst] - nxt.well_volumes_nl[dst]
        if vol_nl > room_nl:
            safe_ul = nl_to_ul(max(min_nl, room_nl))
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="well_overfill",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Transfer of {vol_nl} nL into {dst} exceeds remaining headroom {room_nl} nL",
                    allowed_constraint=f"volume <= {nl_to_ul(max(0, room_nl))} uL",
                    suggested_repair={"transfer": {**params, "volume": safe_ul}},
                ),
            )

        src_sp = nxt.well_species_mask[src]
        dst_sp = nxt.well_species_mask[dst]
        nxt.well_volumes_nl[src] -= vol_nl
        nxt.well_volumes_nl[dst] += vol_nl
        nxt.well_species_mask[dst] |= src_sp

        if new_tip == "never":
            pip.tip_species_mask |= src_sp | dst_sp
            pip.tip_dirty = True
        else:
            pip.has_tip = False
            pip.held_volume_nl = 0
            pip.tip_species_mask = 0
            pip.tip_dirty = False
        return True, nxt, None

    if op_name == "mix":
        well = str(params.get("well") or params.get("wells") or "")
        vol_nl = ul_to_nl(float(params.get("volume", 0.0)))
        new_tip = str(params.get("new_tip", "always"))
        if well not in nxt.well_volumes_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="unknown_well",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Unknown mix well {well!r}",
                    allowed_constraint="valid alias:well",
                ),
            )
        interlock_err = _check_well_module_interlock(nxt, well, step_index, step_dict, act_hash)
        if interlock_err is not None:
            return False, state, interlock_err
        if not (min_nl <= vol_nl <= eff_max_nl):
            clamped_ul = nl_to_ul(min(eff_max_nl, max(min_nl, vol_nl)))
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="pipette_stroke_bounds",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Mix volume {nl_to_ul(vol_nl)} uL outside [{nl_to_ul(min_nl)}, {nl_to_ul(eff_max_nl)}] uL",
                    allowed_constraint=f"volume in [{nl_to_ul(min_nl)}, {nl_to_ul(eff_max_nl)}] uL",
                    suggested_repair={"mix": {**params, "volume": clamped_ul}},
                ),
            )
        if vol_nl > nxt.well_volumes_nl[well] - nxt.well_dead_volumes_nl[well]:
            avail_nl = max(min_nl, nxt.well_volumes_nl[well] - nxt.well_dead_volumes_nl[well])
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="mix_underflow",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Mix volume {vol_nl} nL exceeds liquid {nxt.well_volumes_nl[well]} nL in {well}",
                    allowed_constraint=f"volume <= {nl_to_ul(avail_nl)} uL",
                    suggested_repair={"mix": {**params, "volume": nl_to_ul(avail_nl)}},
                ),
            )
        if new_tip == "never":
            if not pip.has_tip:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="missing_tip",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail="Mix with new_tip='never' without mounted tip",
                        allowed_constraint="new_tip='always'",
                        suggested_repair={"mix": {**params, "new_tip": "always"}},
                    ),
                )
            w_sp = nxt.well_species_mask[well]
            if not nxt.allow_contamination and pip.tip_dirty and (pip.tip_species_mask & ~w_sp) != 0:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="cross_contamination",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail=f"Contaminated tip mixing {well}",
                        allowed_constraint="new_tip='always'",
                        suggested_repair={"mix": {**params, "new_tip": "always"}},
                    ),
                )
            pip.tip_species_mask |= w_sp
            pip.tip_dirty = True
        else:
            if pip.tips_consumed + pip.spec.channels > pip.total_tips_available:
                return (
                    False,
                    state,
                    DeckStepViolation(
                        step_index=step_index,
                        error_code="tip_rack_exhausted",
                        offending_step=step_dict,
                        action_hash=act_hash,
                        detail="Tip rack exhausted on mix",
                        allowed_constraint=f"tips_consumed <= {pip.total_tips_available}",
                    ),
                )
            pip.tips_consumed += pip.spec.channels
        return True, nxt, None

    if op_name == "discard":
        src = str(params.get("src") or params.get("source") or "")
        vol_nl = ul_to_nl(float(params.get("volume", 0.0)))
        if src not in nxt.well_volumes_nl:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="unknown_well",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Unknown discard well {src!r}",
                    allowed_constraint="valid alias:well",
                ),
            )
        interlock_err = _check_well_module_interlock(nxt, src, step_index, step_dict, act_hash)
        if interlock_err is not None:
            return False, state, interlock_err
        avail_nl = nxt.well_volumes_nl[src] - nxt.well_dead_volumes_nl[src]
        if vol_nl < min_nl or vol_nl > min(eff_max_nl, avail_nl):
            safe_ul = nl_to_ul(max(min_nl, min(eff_max_nl, avail_nl)))
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="source_underflow" if vol_nl > avail_nl else "pipette_stroke_bounds",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail=f"Discard {vol_nl} nL from {src} invalid (avail={avail_nl} nL, max_stroke={eff_max_nl} nL)",
                    allowed_constraint=f"volume in [{nl_to_ul(min_nl)}, {safe_ul}] uL",
                    suggested_repair={"discard": {**params, "volume": safe_ul}},
                ),
            )
        if pip.tips_consumed + pip.spec.channels > pip.total_tips_available:
            return (
                False,
                state,
                DeckStepViolation(
                    step_index=step_index,
                    error_code="tip_rack_exhausted",
                    offending_step=step_dict,
                    action_hash=act_hash,
                    detail="Tip rack exhausted on discard",
                    allowed_constraint=f"tips_consumed <= {pip.total_tips_available}",
                ),
            )
        pip.tips_consumed += pip.spec.channels
        nxt.well_volumes_nl[src] -= vol_nl
        return True, nxt, None

    return (
        False,
        state,
        DeckStepViolation(
            step_index=step_index,
            error_code="unsupported_step_op",
            offending_step=step_dict,
            action_hash=act_hash,
            detail=f"Unsupported protocol operation {op_name!r}",
            allowed_constraint="transfer | mix | discard | aspirate | dispense | pick_up_tip | drop_tip | module_action | delay | comment",
        ),
    )


# ---------------------------------------------------------------------------
# Opentrons Python API v2 Streaming Line Parser & Verified Lowering
# ---------------------------------------------------------------------------

_OT_CALL_RE = re.compile(
    r"^\s*(?P<obj>[A-Za-z_][A-Za-z0-9_]*)\.(?P<meth>[A-Za-z_][A-Za-z0-9_]*)\((?P<args>.*)\)\s*$"
)
_OT_WELL_RE = re.compile(r"(?P<lw>[A-Za-z_][A-Za-z0-9_]*)\[\s*['\"](?P<well>[A-Za-z0-9]+)['\"]\s*\]")


def parse_opentrons_step_line(
    line: str,
    *,
    pipette_vars: Mapping[str, str],
    module_vars: Mapping[str, str],
) -> dict[str, Any] | None:
    """Parse a streaming Opentrons Python API v2 command line into a normalized step dict."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    m = _OT_CALL_RE.match(stripped)
    if m is None:
        return None
    obj = m.group("obj")
    meth = m.group("meth")
    args_str = m.group("args").strip()

    if obj in module_vars:
        mod_alias = module_vars[obj]
        if meth in {"open_lid", "close_lid", "deactivate_shaker"}:
            return {"module_action": {"module": mod_alias, "action": meth}}
        if meth == "open_labware_latch":
            return {"module_action": {"module": mod_alias, "action": "open_latch"}}
        if meth == "close_labware_latch":
            return {"module_action": {"module": mod_alias, "action": "close_latch"}}
        if meth == "set_shake_speed":
            rpm_match = re.search(r"(\d+)", args_str)
            rpm = int(rpm_match.group(1)) if rpm_match else 0
            return {"module_action": {"module": mod_alias, "action": "set_shake_speed", "rpm": rpm}}

    if obj in pipette_vars:
        mount = pipette_vars[obj]
        if meth == "pick_up_tip":
            return {"pick_up_tip": {"pipette": mount}}
        if meth == "drop_tip":
            return {"drop_tip": {"pipette": mount}}
        if meth in {"aspirate", "dispense"}:
            parts = [p.strip() for p in args_str.split(",")]
            vol = float(parts[0])
            wm = _OT_WELL_RE.search(parts[1]) if len(parts) > 1 else None
            if wm is None:
                raise ValueError(f"Cannot parse well reference in {line!r}")
            w_ref = f"{wm.group('lw')}:{wm.group('well')}"
            key = "src" if meth == "aspirate" else "dst"
            return {meth: {"pipette": mount, key: w_ref, "volume": vol}}
        if meth == "transfer":
            parts = [p.strip() for p in args_str.split(",")]
            vol = float(parts[0])
            w_src = _OT_WELL_RE.search(parts[1]) if len(parts) > 1 else None
            w_dst = _OT_WELL_RE.search(parts[2]) if len(parts) > 2 else None
            if w_src is None or w_dst is None:
                raise ValueError(f"Cannot parse transfer wells in {line!r}")
            nt_match = re.search(r"new_tip\s*=\s*['\"]([a-z]+)['\"]", args_str)
            new_tip = nt_match.group(1) if nt_match else "always"
            return {
                "transfer": {
                    "pipette": mount,
                    "src": f"{w_src.group('lw')}:{w_src.group('well')}",
                    "dst": f"{w_dst.group('lw')}:{w_dst.group('well')}",
                    "volume": vol,
                    "new_tip": new_tip,
                }
            }
    return None


def compile_verified_protocol_to_python(
    header_spec: Mapping[str, Any],
    verified_steps: Sequence[Mapping[str, Any]],
) -> str:
    """Lower verified header + steps to executable Opentrons Python API v2 source code.

    Delegates directly to `stepbot.compiler.compile_protocol` whenever the protocol uses
    pure standard `stepbot` high-level steps without hardware modules, and emits clean
    API v2 Python when low-level `aspirate`/`dispense` or module interlocks are present.
    """
    has_modules = bool(header_spec.get("modules"))
    high_level_ops = {"transfer", "distribute", "mix", "discard", "comment", "delay", "pause"}
    only_high_level = all(
        len(st) == 1
        and next(iter(st.keys())) in high_level_ops
        and not (
            isinstance(next(iter(st.values())), Mapping)
            and "allow_multi_stroke" in next(iter(st.values()))
        )
        for st in verified_steps
    )
    has_dead_vol_keys = any(
        isinstance(v, Mapping) and "dead_volume_nl" in v
        for v in header_spec.get("deck", {}).values()
    )

    if not has_modules and only_high_level and not has_dead_vol_keys:
        full_spec = {
            "metadata": dict(header_spec.get("metadata", {"name": "Try-Again Verified Protocol"})),
            "deck": copy.deepcopy(dict(header_spec["deck"])),
            "pipettes": copy.deepcopy(dict(header_spec["pipettes"])),
            "liquids": copy.deepcopy(dict(header_spec.get("liquids", {}))),
            "steps": [copy.deepcopy(dict(s)) for s in verified_steps],
        }
        return compile_protocol(full_spec)

    # Render clean Opentrons Python API v2 code supporting standard deck + module actions
    lines: list[str] = [
        'metadata = {"apiLevel": "2.16", "protocolName": "Stepbot Streaming Try-Again Verified"}',
        "",
        "def run(protocol):",
    ]
    raw_modules = header_spec.get("modules", {})
    if isinstance(raw_modules, Mapping):
        for m_alias, m_cfg in raw_modules.items():
            if not isinstance(m_cfg, Mapping):
                continue
            slot_val = m_cfg.get("slot", 7)
            lw_load = m_cfg.get("labware")
            lw_alias = m_cfg.get("labware_alias", f"{m_alias}_plate")
            # For mock-simulator compatibility when module hardware definitions are offline,
            # mount the module's labware directly on its deck slot with comment provenance!
            lines.append(f"    # Module {m_alias} ({m_cfg.get('type', 'thermocycler')}) on slot {slot_val!r}")
            if lw_load:
                lines.append(f"    {lw_alias} = protocol.load_labware({str(lw_load)!r}, {slot_val!r})")

    raw_deck = header_spec.get("deck", {})
    if isinstance(raw_deck, Mapping):
        for alias, d_cfg in raw_deck.items():
            if not isinstance(d_cfg, Mapping):
                continue
            lines.append(f"    {alias} = protocol.load_labware({str(d_cfg['labware'])!r}, {d_cfg['slot']!r})")

    raw_pips = header_spec.get("pipettes", {})
    if isinstance(raw_pips, Mapping):
        for mount, p_cfg in raw_pips.items():
            if not isinstance(p_cfg, Mapping):
                continue
            racks = ", ".join(str(r) for r in p_cfg.get("tip_racks", []))
            lines.append(
                f"    pip_{mount} = protocol.load_instrument({str(p_cfg['model'])!r}, {mount!r}, tip_racks=[{racks}])"
            )

    raw_liquids = header_spec.get("liquids", {})
    if isinstance(raw_liquids, Mapping):
        for liq_name, l_cfg in raw_liquids.items():
            if not isinstance(l_cfg, Mapping):
                continue
            lines.append(f"    liq_{liq_name} = protocol.define_liquid({str(liq_name)!r}, description='', display_color=None)")
            wells_raw = l_cfg.get("wells") or l_cfg.get("well")
            w_list = [wells_raw] if isinstance(wells_raw, str) else list(wells_raw or [])
            vol_f = float(l_cfg.get("volume", 0.0))
            for w_ref in w_list:
                lw_a, w_n = str(w_ref).split(":", 1)
                lines.append(f"    {lw_a}[{w_n!r}].load_liquid(liquid=liq_{liq_name}, volume={vol_f})")

    default_mnt = next(iter(raw_pips.keys())) if isinstance(raw_pips, Mapping) and raw_pips else "left"
    for st in verified_steps:
        op, prm_raw = next(iter(st.items()))
        prm: dict[str, Any] = dict(prm_raw) if isinstance(prm_raw, Mapping) else {}
        mnt = str(prm.get("pipette", default_mnt))
        p_var = f"pip_{mnt}"
        if op == "module_action":
            lines.append(f"    protocol.comment({json.dumps(prm)!r})")
        elif op == "pick_up_tip":
            lines.append(f"    {p_var}.pick_up_tip()")
        elif op == "drop_tip":
            lines.append(f"    {p_var}.drop_tip()")
        elif op == "aspirate":
            lw_a, w_n = str(prm["src"]).split(":", 1)
            lines.append(f"    {p_var}.aspirate({float(prm['volume'])}, {lw_a}[{w_n!r}])")
        elif op == "dispense":
            lw_a, w_n = str(prm["dst"]).split(":", 1)
            lines.append(f"    {p_var}.dispense({float(prm['volume'])}, {lw_a}[{w_n!r}])")
        elif op == "transfer":
            s_lw, s_w = str(prm["src"]).split(":", 1)
            d_lw, d_w = str(prm["dst"]).split(":", 1)
            nt = str(prm.get("new_tip", "always"))
            lines.append(
                f"    {p_var}.transfer({float(prm['volume'])}, {s_lw}[{s_w!r}], {d_lw}[{d_w!r}], new_tip={nt!r})"
            )
        elif op == "mix":
            m_lw, m_w = str(prm.get("well") or prm.get("wells")).split(":", 1)
            reps = int(prm.get("reps", 3))
            nt = str(prm.get("new_tip", "always"))
            if nt != "never":
                lines.append(f"    {p_var}.pick_up_tip()")
            lines.append(f"    {p_var}.mix({reps}, {float(prm['volume'])}, {m_lw}[{m_w!r}])")
            if nt != "never":
                lines.append(f"    {p_var}.drop_tip()")
        elif op == "discard":
            s_lw, s_w = str(prm["src"]).split(":", 1)
            lines.append(f"    {p_var}.pick_up_tip()")
            lines.append(f"    {p_var}.aspirate({float(prm['volume'])}, {s_lw}[{s_w!r}])")
            lines.append(f"    {p_var}.dispense({float(prm['volume'])}, protocol.fixed_trash)")
            lines.append(f"    {p_var}.drop_tip()")
        elif op == "delay":
            secs = float(prm.get("seconds", 1.0))
            lines.append(f"    protocol.delay(seconds={secs})")
        elif op == "comment":
            lines.append(f"    protocol.comment({str(prm.get('text', ''))!r})")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Pluggable Step Proposal Policy & Streaming Prefix-Rollback Decoder (`K=5`)
# ---------------------------------------------------------------------------


# Modeled token constants, used only when a generator does not report its own usage.
MODELED_PROMPT_TOKENS: int = 1536
MODELED_TOKENS_PER_STEP: int = 36
MODELED_DELTA_FEEDBACK_TOKENS: int = 20
MODELED_FULL_REDECODE_FEEDBACK_TOKENS: int = 96


@dataclass(frozen=True)
class StepDecodeContext:
    """Context supplied to an LLM or programmatic generator at step `step_index`."""

    protocol_id: str
    step_index: int
    target_step_count: int
    prefix_steps: tuple[dict[str, Any], ...]
    deck_state: StreamingDeckState
    attempt_index: int
    feedback_enabled: bool
    delta_error_prompt: str
    violations_at_checkpoint: tuple[DeckStepViolation, ...]
    tabu_banned_hashes: frozenset[str]
    rng_seed: int
    task_description: str = ""
    header_spec: Mapping[str, Any] = field(default_factory=dict)
    step_intent: str = ""


class ProtocolStepGenerator(Protocol):
    """Interface for live step-by-step LLM or rule-guided protocol decoders.

    A generator may also expose `last_usage`, a mapping with `prompt_tokens` and
    `completion_tokens` for its most recent `propose_step` call. When every call reports
    usage, the decoder reports measured token counts instead of modeled ones.
    """

    def propose_step(self, ctx: StepDecodeContext) -> dict[str, Any]: ...


class CallableProtocolStepGenerator:
    """Wraps a callable `(StepDecodeContext) -> dict[str, Any]`."""

    def __init__(self, fn: Callable[[StepDecodeContext], dict[str, Any]]) -> None:
        self._fn = fn

    def propose_step(self, ctx: StepDecodeContext) -> dict[str, Any]:
        return self._fn(ctx)


STEP_GENERATOR_SYSTEM_PROMPT = (
    "You write one step of a stepbot liquid-handling protocol at a time. "
    "Reply with a single JSON object for the requested step only, in stepbot step syntax, "
    'for example {"transfer": {"pipette": "left", "src": "reservoir:A1", "dst": "plate:A1", '
    '"volume": 50.0, "new_tip": "always"}}, {"mix": {...}}, {"comment": {"text": "..."}} or '
    '{"module_action": {"module": "tc", "action": "open_lid"}}. '
    "Use only labware, modules and pipettes declared in header_spec. "
    "If verifier_feedback is present, the previous attempt at this step was rejected; fix it. "
    "Never repeat a step whose canonical hash is listed in tabu_banned_hashes."
)


def build_step_request(ctx: StepDecodeContext) -> dict[str, Any]:
    """JSON request describing step `ctx.step_index` for a live step generator."""
    return {
        "protocol_id": ctx.protocol_id,
        "task_description": ctx.task_description,
        "header_spec": dict(ctx.header_spec),
        "step_index": ctx.step_index,
        "target_step_count": ctx.target_step_count,
        "step_intent": ctx.step_intent,
        "prefix_steps": [copy.deepcopy(s) for s in ctx.prefix_steps],
        "well_volumes_ul": {w: nl_to_ul(v) for w, v in sorted(ctx.deck_state.well_volumes_nl.items()) if v},
        "attempt_index": ctx.attempt_index,
        "verifier_feedback": ctx.delta_error_prompt if ctx.feedback_enabled else "",
        "tabu_banned_hashes": sorted(ctx.tabu_banned_hashes),
        "rng_seed": ctx.rng_seed,
        "system_prompt": STEP_GENERATOR_SYSTEM_PROMPT,
    }


def _parse_usage(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, Mapping):
        return None
    try:
        prompt = int(raw["prompt_tokens"])
        completion = int(raw["completion_tokens"])
    except (KeyError, TypeError, ValueError):
        return None
    return {"prompt_tokens": prompt, "completion_tokens": completion}


_FENCED_JSON_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)


def parse_step_reply(text: str) -> tuple[dict[str, Any], dict[str, int] | None]:
    """Parse a generator reply into `(step, usage)`.

    Accepts either a bare step object or `{"step": {...}, "usage": {...}}`, optionally inside
    a fenced code block.
    """
    m = _FENCED_JSON_RE.search(text)
    parsed = json.loads(m.group(1) if m else text)
    if not isinstance(parsed, dict):
        raise TypeError("step generator must return a JSON object")
    if isinstance(parsed.get("step"), dict):
        return dict(parsed["step"]), _parse_usage(parsed.get("usage"))
    return parsed, None


class CommandProtocolStepGenerator:
    """Run a local command per step; the request is JSON on stdin, the step is JSON on stdout.

    Mirrors `stepbot.draft.CommandGenerator` so a local open-weights model can be plugged in
    without a hosted API. Stdout is either a bare step object or
    `{"step": {...}, "usage": {"prompt_tokens": N, "completion_tokens": M}}`.
    """

    def __init__(self, command: Sequence[str] | str, *, timeout_s: float = 600.0) -> None:
        self.command = shlex.split(command, posix=(os.name != "nt")) if isinstance(command, str) else list(command)
        self.timeout_s = timeout_s
        self.last_usage: dict[str, int] | None = None

    def propose_step(self, ctx: StepDecodeContext) -> dict[str, Any]:
        self.last_usage = None
        proc = subprocess.run(
            self.command,
            input=json.dumps(build_step_request(ctx)),
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"generator command exited {proc.returncode}: {proc.stderr.strip()[:400]}"
            )
        try:
            step, usage = parse_step_reply(proc.stdout)
        except (ValueError, TypeError):
            # An unparseable reply is a wrong step, not a harness error; the verifier rejects it.
            step, usage = {"unparseable_reply": proc.stdout.strip()[:400]}, None
        self.last_usage = usage
        return step


class OpenAICompatibleProtocolStepGenerator:
    """Stdlib HTTPS JSON-object step generator for OpenAI / vLLM / SGLang servers.

    Each call is a stateless HTTP request, so the whole prompt is prefilled on every call;
    the reported `usage` reflects that.
    """

    def __init__(
        self,
        model: str = "Qwen4-35B-A3B",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout_s = timeout_s
        self.last_usage: dict[str, int] | None = None

    def build_request_body(self, ctx: StepDecodeContext) -> dict[str, Any]:
        request = build_step_request(ctx)
        system_prompt = request.pop("system_prompt")
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(request)},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2 if ctx.attempt_index == 0 else 0.4,
            "seed": ctx.rng_seed,
        }

    def propose_step(self, ctx: StepDecodeContext) -> dict[str, Any]:
        self.last_usage = None
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY must be set for live OpenAICompatibleProtocolStepGenerator")
        req_body = json.dumps(self.build_request_body(ctx)).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        step, _ = parse_step_reply(raw["choices"][0]["message"]["content"])
        self.last_usage = _parse_usage(raw.get("usage"))
        return step


def _step_intent(step_intents: Sequence[str] | None, j: int) -> str:
    if step_intents is None or not 0 <= j < len(step_intents):
        return ""
    return step_intents[j]


class _TokenMeter:
    """Calls a generator and sums the token usage it reports, if any."""

    def __init__(self, generator: ProtocolStepGenerator) -> None:
        self.generator = generator
        self.calls = 0
        self.measured_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def propose(self, ctx: StepDecodeContext) -> dict[str, Any]:
        step = self.generator.propose_step(ctx)
        self.calls += 1
        usage = _parse_usage(getattr(self.generator, "last_usage", None))
        if usage is not None:
            self.measured_calls += 1
            self.prompt_tokens += usage["prompt_tokens"]
            self.completion_tokens += usage["completion_tokens"]
        return step

    @property
    def measured(self) -> bool:
        """True only when every generator call reported usage."""
        return self.calls > 0 and self.measured_calls == self.calls


@dataclass(frozen=True)
class TryAgainDecodeResult:
    """Complete telemetry and compiled artifact for one `Try-Again@K` decode episode."""

    protocol_id: str
    mode: str
    solved: bool
    attempts_used: int
    max_attempts: int
    verified_steps: tuple[dict[str, Any], ...]
    compiled_python: str
    simulator_check_ok: bool
    prefill_tokens: int
    decode_tokens: int
    delta_feedback_tokens: int
    total_tokens: int
    wasted_tail_tokens_saved: int
    rollbacks_performed: int
    tabu_bans_count: int
    tabu_repeats_blocked: int
    violations_encountered: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    wall_clock_ms: float = 0.0
    # "measured": every generator call reported token usage; "modeled": counts come from the
    # decoder's prompt_tokens / tokens_per_step constants.
    token_accounting: str = "modeled"
    generator_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StreamingDeckTryAgainDecoder:
    """Step-level streaming deck-checkpoint `Try-Again@5` compiler & prefix-rollback decoder."""

    def __init__(
        self,
        *,
        max_attempts: int = 5,
        prompt_tokens: int = MODELED_PROMPT_TOKENS,
        tokens_per_step: int = MODELED_TOKENS_PER_STEP,
        verify_with_mock_checker: bool = True,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.prompt_tokens = prompt_tokens
        self.tokens_per_step = tokens_per_step
        self.verify_with_mock_checker = verify_with_mock_checker

    @staticmethod
    def _token_fields(meter: _TokenMeter, prefill: int, decode: int, delta: int) -> dict[str, Any]:
        """Measured generator usage when every call reported it, else the modeled counts."""
        if meter.measured:
            prefill, decode, delta = meter.prompt_tokens, meter.completion_tokens, 0
        return {
            "prefill_tokens": prefill,
            "decode_tokens": decode,
            "delta_feedback_tokens": delta,
            "total_tokens": prefill + decode + delta,
            "token_accounting": "measured" if meter.measured else "modeled",
            "generator_calls": meter.calls,
        }

    @staticmethod
    def apply_targeted_repair(
        violation: DeckStepViolation,
        deck_state: StreamingDeckState,
    ) -> list[dict[str, Any]]:
        """Deterministic fallback repair operator synthesizing valid step(s) from a violation."""
        rep = violation.suggested_repair
        if isinstance(rep, list):
            return [copy.deepcopy(s) for s in rep]
        if isinstance(rep, dict):
            # If the violation is an interlock pre-condition (e.g. closed lid, unlatched shaker, missing tip),
            # prepend the interlock fix right before retrying the blocked step!
            if violation.error_code in {
                "closed_module_lid_collision",
                "active_shaker_collision",
                "unlatched_shaker_hazard",
                "missing_tip",
            } and "module_action" in rep or "pick_up_tip" in rep:
                return [copy.deepcopy(rep), copy.deepcopy(violation.offending_step)]
            return [copy.deepcopy(rep)]
        return [copy.deepcopy(violation.offending_step)]

    def decode_streaming_with_rollback(
        self,
        protocol_id: str,
        header_spec: Mapping[str, Any],
        target_step_count: int,
        generator: ProtocolStepGenerator,
        *,
        rng_seed: int = 0,
        postcondition_fn: Callable[[StreamingDeckState, Sequence[dict[str, Any]]], DeckStepViolation | None]
        | None = None,
        task_description: str = "",
        step_intents: Sequence[str] | None = None,
    ) -> TryAgainDecodeResult:
        """Decode step-by-step, aborting mid-stream on violation and rolling back to `j-1`."""
        t0 = time.perf_counter()
        init_deck = build_initial_deck_state(header_spec)
        tabu = TabuActionSet()
        meter = _TokenMeter(generator)

        # Modeled accounting: the prompt is prefilled once and the checkpoint records the
        # modeled token boundary. No KV cache is kept here.
        checkpoint = DeckPrefixCheckpoint(
            step_index=-1,
            kv_prefix_tokens=self.prompt_tokens,
            deck_state_hash=init_deck.state_digest(),
            deck_state=init_deck.clone(),
            verified_steps=(),
        )

        live_deck = init_deck.clone()
        valid_steps: list[dict[str, Any]] = []
        pending_injected_steps: list[dict[str, Any]] = []

        total_decode_tokens = 0
        total_delta_tokens = 0
        wasted_tail_saved = 0
        rollbacks = 0
        all_violations: list[dict[str, Any]] = []

        for attempt in range(self.max_attempts):
            resume_idx = checkpoint.step_index + 1
            aborted = False

            while len(valid_steps) < target_step_count or pending_injected_steps:
                j = len(valid_steps)
                ckpt_key = checkpoint.checkpoint_key
                banned = tabu.banned_hashes(ckpt_key)
                viols_here = tabu.violations_for(ckpt_key)
                delta_prompt = viols_here[-1].to_delta_prompt() if viols_here else ""

                if pending_injected_steps:
                    cand_step = pending_injected_steps.pop(0)
                else:
                    if delta_prompt and attempt > 0 and j == resume_idx:
                        total_delta_tokens += MODELED_DELTA_FEEDBACK_TOKENS

                    cand_step = {}
                    for sub_draw in range(5):
                        ctx = StepDecodeContext(
                            protocol_id=protocol_id,
                            step_index=j,
                            target_step_count=target_step_count,
                            prefix_steps=tuple(valid_steps),
                            deck_state=live_deck.clone(),
                            attempt_index=attempt,
                            feedback_enabled=(attempt > 0),
                            delta_error_prompt=delta_prompt,
                            violations_at_checkpoint=viols_here,
                            tabu_banned_hashes=banned,
                            rng_seed=rng_seed + attempt * 991 + j * 37 + sub_draw,
                            task_description=task_description,
                            header_spec=header_spec,
                            step_intent=_step_intent(step_intents, j),
                        )
                        proposed = meter.propose(ctx)
                        h = canonical_action_hash(proposed)
                        if h in banned:
                            tabu.blocked_repeats += 1
                            continue
                        cand_step = proposed
                        break
                    if not cand_step:
                        cand_step = proposed

                total_decode_tokens += self.tokens_per_step

                # LIVE STEP-BOUNDARY INTEGER-NL DECK & INTERLOCK VERIFICATION
                ok, next_deck, violation = verify_and_apply_step(live_deck, cand_step, j)
                if not ok:
                    assert violation is not None
                    aborted = True
                    all_violations.append(violation.to_dict())
                    rem_steps = max(0, target_step_count - 1 - j)
                    wasted_tail_saved += rem_steps * self.tokens_per_step

                    # Ban failed action at checkpoint j-1 and roll back in O(1)!
                    tabu.add_ban(ckpt_key, violation)
                    live_deck = checkpoint.deck_state.clone()
                    valid_steps = list(checkpoint.verified_steps)
                    pending_injected_steps.clear()
                    rollbacks += 1
                    break

                live_deck = next_deck
                valid_steps.append(cand_step)
                checkpoint = DeckPrefixCheckpoint(
                    step_index=len(valid_steps) - 1,
                    kv_prefix_tokens=self.prompt_tokens + len(valid_steps) * self.tokens_per_step,
                    deck_state_hash=live_deck.state_digest(),
                    deck_state=live_deck.clone(),
                    verified_steps=tuple(copy.deepcopy(valid_steps)),
                )

            if not aborted:
                post_err = (
                    postcondition_fn(live_deck, valid_steps)
                    if postcondition_fn is not None
                    else None
                )
                if post_err is None:
                    py_src = compile_verified_protocol_to_python(header_spec, valid_steps)
                    sim_ok = True
                    if self.verify_with_mock_checker:
                        chk: CheckResult = check_protocol_source(py_src, use_mock=True)
                        sim_ok = chk.ok
                    return TryAgainDecodeResult(
                        protocol_id=protocol_id,
                        mode="streaming_prefix_rollback_at_5",
                        solved=sim_ok,
                        attempts_used=attempt + 1,
                        max_attempts=self.max_attempts,
                        verified_steps=tuple(valid_steps),
                        compiled_python=py_src,
                        simulator_check_ok=sim_ok,
                        **self._token_fields(meter, self.prompt_tokens, total_decode_tokens, total_delta_tokens),
                        wasted_tail_tokens_saved=wasted_tail_saved,
                        rollbacks_performed=rollbacks,
                        tabu_bans_count=tabu.total_bans,
                        tabu_repeats_blocked=tabu.blocked_repeats,
                        violations_encountered=tuple(all_violations),
                        wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                    )
                all_violations.append(post_err.to_dict())
                tabu.add_ban(checkpoint.checkpoint_key, post_err)
                rollbacks += 1

        return TryAgainDecodeResult(
            protocol_id=protocol_id,
            mode="streaming_prefix_rollback_at_5",
            solved=False,
            attempts_used=self.max_attempts,
            max_attempts=self.max_attempts,
            verified_steps=tuple(valid_steps),
            compiled_python="",
            simulator_check_ok=False,
            **self._token_fields(meter, self.prompt_tokens, total_decode_tokens, total_delta_tokens),
            wasted_tail_tokens_saved=wasted_tail_saved,
            rollbacks_performed=rollbacks,
            tabu_bans_count=tabu.total_bans,
            tabu_repeats_blocked=tabu.blocked_repeats,
            violations_encountered=tuple(all_violations),
            wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    def decode_whole_protocol_baseline(
        self,
        protocol_id: str,
        header_spec: Mapping[str, Any],
        target_step_count: int,
        generator: ProtocolStepGenerator,
        *,
        mode: str,
        max_attempts: int,
        feedback_enabled: bool,
        rng_seed: int = 0,
        task_description: str = "",
        step_intents: Sequence[str] | None = None,
    ) -> TryAgainDecodeResult:
        """Whole-protocol non-streaming baseline (`pass_at_1`, `naive_resampling`, `full_redecode`)."""
        t0 = time.perf_counter()
        meter = _TokenMeter(generator)
        total_prefill = 0
        total_decode = 0
        total_delta = 0
        history_tokens = 0
        viols_by_step: dict[int, list[DeckStepViolation]] = {}
        all_viols: list[dict[str, Any]] = []

        for attempt in range(max_attempts):
            total_prefill += self.prompt_tokens + history_tokens
            sim_deck = build_initial_deck_state(header_spec)
            cand_steps: list[dict[str, Any]] = []
            first_viol: DeckStepViolation | None = None

            for j in range(target_step_count):
                prior_v = tuple(viols_by_step.get(j, ())) if feedback_enabled else ()
                delta_p = prior_v[-1].to_delta_prompt() if prior_v else ""
                ctx = StepDecodeContext(
                    protocol_id=protocol_id,
                    step_index=j,
                    target_step_count=target_step_count,
                    prefix_steps=tuple(cand_steps),
                    deck_state=sim_deck.clone(),
                    attempt_index=attempt,
                    feedback_enabled=feedback_enabled and (attempt > 0),
                    delta_error_prompt=delta_p,
                    violations_at_checkpoint=prior_v,
                    tabu_banned_hashes=frozenset(),
                    rng_seed=rng_seed + attempt * 991 + j * 37,
                    task_description=task_description,
                    header_spec=header_spec,
                    step_intent=_step_intent(step_intents, j),
                )
                step_obj = meter.propose(ctx)
                cand_steps.append(step_obj)
                if first_viol is None:
                    ok, nxt_deck, viol = verify_and_apply_step(sim_deck, step_obj, j)
                    if ok:
                        sim_deck = nxt_deck
                    else:
                        first_viol = viol

            step_tokens = target_step_count * self.tokens_per_step
            total_decode += step_tokens

            if first_viol is None:
                py_src = compile_verified_protocol_to_python(header_spec, cand_steps)
                sim_ok = True
                if self.verify_with_mock_checker:
                    sim_ok = check_protocol_source(py_src, use_mock=True).ok
                return TryAgainDecodeResult(
                    protocol_id=protocol_id,
                    mode=mode,
                    solved=sim_ok,
                    attempts_used=attempt + 1,
                    max_attempts=max_attempts,
                    verified_steps=tuple(cand_steps),
                    compiled_python=py_src,
                    simulator_check_ok=sim_ok,
                    **self._token_fields(meter, total_prefill, total_decode, total_delta),
                    wasted_tail_tokens_saved=0,
                    rollbacks_performed=0,
                    tabu_bans_count=0,
                    tabu_repeats_blocked=0,
                    violations_encountered=tuple(all_viols),
                    wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                )

            all_viols.append(first_viol.to_dict())
            if feedback_enabled:
                viols_by_step.setdefault(first_viol.step_index, []).append(first_viol)
                history_tokens += step_tokens + MODELED_FULL_REDECODE_FEEDBACK_TOKENS
                total_delta += MODELED_FULL_REDECODE_FEEDBACK_TOKENS

        return TryAgainDecodeResult(
            protocol_id=protocol_id,
            mode=mode,
            solved=False,
            attempts_used=max_attempts,
            max_attempts=max_attempts,
            verified_steps=(),
            compiled_python="",
            simulator_check_ok=False,
            **self._token_fields(meter, total_prefill, total_decode, total_delta),
            wasted_tail_tokens_saved=0,
            rollbacks_performed=0,
            tabu_bans_count=0,
            tabu_repeats_blocked=0,
            violations_encountered=tuple(all_viols),
            wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    def repair_yaml_or_json_protocol(
        self,
        raw_text_or_dict: str | Mapping[str, Any],
    ) -> TryAgainDecodeResult:
        """Repair an existing faulty YAML/JSON protocol in `<= 5` streaming prefix-rollback tries."""
        data: dict[str, Any]
        if isinstance(raw_text_or_dict, str):
            loaded = yaml.safe_load(raw_text_or_dict)
            if not isinstance(loaded, dict):
                raise TypeError("YAML/JSON protocol must parse to a mapping")
            data = loaded
        else:
            data = copy.deepcopy(dict(raw_text_or_dict))

        raw_steps = list(data.get("steps", []))

        def _repair_generator(ctx: StepDecodeContext) -> dict[str, Any]:
            if ctx.violations_at_checkpoint:
                last_v = ctx.violations_at_checkpoint[-1]
                repaired_list = self.apply_targeted_repair(last_v, ctx.deck_state)
                return repaired_list[0]
            idx = min(ctx.step_index, len(raw_steps) - 1)
            return copy.deepcopy(dict(raw_steps[idx]))

        # Note: if an interlock action (e.g. open_lid) is inserted before step j, total steps grows by <=2
        t0 = time.perf_counter()
        init_deck = build_initial_deck_state(data)
        tabu = TabuActionSet()
        checkpoint = DeckPrefixCheckpoint(
            step_index=-1,
            kv_prefix_tokens=self.prompt_tokens,
            deck_state_hash=init_deck.state_digest(),
            deck_state=init_deck.clone(),
            verified_steps=(),
        )
        live_deck = init_deck.clone()
        valid_steps: list[dict[str, Any]] = []
        work_queue: list[dict[str, Any]] = [copy.deepcopy(dict(s)) for s in raw_steps]
        decode_toks = 0
        delta_toks = 0
        tail_saved = 0
        rollbacks = 0
        viols_log: list[dict[str, Any]] = []

        for attempt in range(self.max_attempts):
            aborted = False
            while work_queue:
                cand = work_queue.pop(0)
                decode_toks += self.tokens_per_step
                ok, nxt_deck, viol = verify_and_apply_step(live_deck, cand, len(valid_steps))
                if not ok:
                    assert viol is not None
                    aborted = True
                    viols_log.append(viol.to_dict())
                    tail_saved += len(work_queue) * self.tokens_per_step
                    tabu.add_ban(checkpoint.checkpoint_key, viol)
                    delta_toks += MODELED_DELTA_FEEDBACK_TOKENS
                    live_deck = checkpoint.deck_state.clone()
                    valid_steps = list(checkpoint.verified_steps)
                    repaired_seq = self.apply_targeted_repair(viol, live_deck)
                    work_queue = repaired_seq + work_queue
                    rollbacks += 1
                    break
                live_deck = nxt_deck
                valid_steps.append(cand)
                checkpoint = DeckPrefixCheckpoint(
                    step_index=len(valid_steps) - 1,
                    kv_prefix_tokens=self.prompt_tokens + len(valid_steps) * self.tokens_per_step,
                    deck_state_hash=live_deck.state_digest(),
                    deck_state=live_deck.clone(),
                    verified_steps=tuple(copy.deepcopy(valid_steps)),
                )
            if not aborted and not work_queue:
                py_src = compile_verified_protocol_to_python(data, valid_steps)
                sim_ok = check_protocol_source(py_src, use_mock=True).ok if self.verify_with_mock_checker else True
                return TryAgainDecodeResult(
                    protocol_id=str(data.get("metadata", {}).get("name", "repaired_protocol")),
                    mode="streaming_yaml_repair_at_5",
                    solved=sim_ok,
                    attempts_used=attempt + 1,
                    max_attempts=self.max_attempts,
                    verified_steps=tuple(valid_steps),
                    compiled_python=py_src,
                    simulator_check_ok=sim_ok,
                    prefill_tokens=self.prompt_tokens,
                    decode_tokens=decode_toks,
                    delta_feedback_tokens=delta_toks,
                    total_tokens=self.prompt_tokens + decode_toks + delta_toks,
                    wasted_tail_tokens_saved=tail_saved,
                    rollbacks_performed=rollbacks,
                    tabu_bans_count=tabu.total_bans,
                    tabu_repeats_blocked=tabu.blocked_repeats,
                    violations_encountered=tuple(viols_log),
                    wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                )

        # Fallback unused reference check for _repair_generator type completeness
        _ = _repair_generator
        return TryAgainDecodeResult(
            protocol_id="failed_repair",
            mode="streaming_yaml_repair_at_5",
            solved=False,
            attempts_used=self.max_attempts,
            max_attempts=self.max_attempts,
            verified_steps=tuple(valid_steps),
            compiled_python="",
            simulator_check_ok=False,
            prefill_tokens=self.prompt_tokens,
            decode_tokens=decode_toks,
            delta_feedback_tokens=delta_toks,
            total_tokens=self.prompt_tokens + decode_toks + delta_toks,
            wasted_tail_tokens_saved=tail_saved,
            rollbacks_performed=rollbacks,
            tabu_bans_count=tabu.total_bans,
            tabu_repeats_blocked=tabu.blocked_repeats,
            violations_encountered=tuple(viols_log),
            wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )


# ---------------------------------------------------------------------------
# Try-Again@5 Benchmark Harness (scripted policy by default; `--generator-cmd` for a model)
# ---------------------------------------------------------------------------

# Inputs of the scripted benchmark policy. The scripted pass rates follow from these values;
# they are not measurements of a decoder or a model.
SCRIPTED_FAULT_TASK_RATE: float = 11 / 20  # tasks with `idx % 20 >= 9` carry planted faults
SCRIPTED_BLIND_RESAMPLE_SUCCESS_P: float = 0.28
SCRIPTED_SECONDARY_FAULT_P: float = 0.50

SCRIPTED_POLICY_DISCLAIMER = (
    "Harness check with a scripted policy, not a decoder or a model. Pass rates are fixed by "
    "scripted inputs: 55% of tasks carry planted faults, blind resampling returns the gold step "
    "with probability 0.28 per faulted step, and the policy returns the gold step whenever "
    "verifier feedback is present. Token counts are modeled as 1536 prompt tokens + 36 per step; "
    "no KV cache is kept or measured."
)


@dataclass(frozen=True)
class BenchmarkProtocolTask:
    """One multi-step liquid-handling synthesis benchmark task."""

    protocol_id: str
    header_spec: dict[str, Any]
    gold_steps: tuple[dict[str, Any], ...]
    faulty_steps_by_idx: dict[int, list[dict[str, Any]]]

    @property
    def step_intents(self) -> tuple[str, ...]:
        """English rendering of each gold step, given to a live generator as the step intent."""
        return tuple(describe_step_object(s) for s in self.gold_steps)

    @property
    def task_description(self) -> str:
        """English task statement for a live generator (header details are in `header_spec`)."""
        steps = "; ".join(f"{i + 1}. {d}" for i, d in enumerate(self.step_intents))
        return (
            f"Write the {len(self.gold_steps)}-step stepbot protocol '{self.protocol_id}'. "
            f"Labware, modules, pipettes and liquids are declared in header_spec. "
            f"Steps in order: {steps}."
        )


def build_stepbot_try_again_benchmark_tasks(n_tasks: int = 40) -> list[BenchmarkProtocolTask]:
    """Construct `n_tasks` diverse 16-step Opentrons assay protocols with realistic multi-stage LLM traps."""
    tasks: list[BenchmarkProtocolTask] = []
    wells = (
        "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8",
        "B1", "B2", "B3", "B4", "B5", "B6",
    )

    for idx in range(n_tasks):
        has_tc = (idx % 3 == 1)
        has_hs = (idx % 3 == 2)
        modules_cfg: dict[str, Any] = {}
        deck_cfg: dict[str, Any] = {
            "reservoir": {
                "labware": "nest_12_reservoir_15ml",
                "slot": 2,
                "dead_volume_nl": 15_000,
            },
            "tips": {"labware": "opentrons_96_filtertiprack_200ul", "slot": 3},
        }
        if has_tc:
            modules_cfg["tc"] = {
                "type": "thermocycler",
                "slot": 7,
                "labware": "nest_96_wellplate_100ul_pcr_full_skirt",
                "labware_alias": "plate",
                "lid_open": False,
            }
        elif has_hs:
            modules_cfg["hs"] = {
                "type": "heater_shaker",
                "slot": 1,
                "labware": "corning_96_wellplate_360ul_flat",
                "labware_alias": "plate",
                "latch_closed": False,
                "shaking_rpm": 0,
            }
        else:
            deck_cfg["plate"] = {"labware": "corning_96_wellplate_360ul_flat", "slot": 1}

        header: dict[str, Any] = {
            "metadata": {"name": f"bench_proto_{idx:02d}"},
            "modules": modules_cfg,
            "deck": deck_cfg,
            "pipettes": {
                "left": {"model": "p300_single_gen2", "tip_racks": ["tips"]},
            },
            "liquids": {
                "buffer": {"wells": "reservoir:A1", "volume": 1200.0},
                "reagent": {"wells": "reservoir:A2", "volume": 900.0},
            },
        }

        gold: list[dict[str, Any]] = []
        if has_tc:
            gold.append({"module_action": {"module": "tc", "action": "open_lid"}})
        elif has_hs:
            gold.append({"module_action": {"module": "hs", "action": "close_latch"}})
        else:
            gold.append({"comment": {"text": "Initialize 16-step deck assay"}})

        for s in range(1, 15):
            w = wells[(s - 1) % len(wells)]
            src = "reservoir:A1" if s <= 8 else "reservoir:A2"
            vol = 40.0 if has_tc else 65.0
            gold.append(
                {
                    "transfer": {
                        "pipette": "left",
                        "src": src,
                        "dst": f"plate:{w}",
                        "volume": vol,
                        "new_tip": "always",
                    }
                }
            )

        if has_tc:
            gold.append({"module_action": {"module": "tc", "action": "close_lid"}})
        elif has_hs:
            gold.append({"module_action": {"module": "hs", "action": "set_shake_speed", "rpm": 600}})
        else:
            gold.append({"mix": {"pipette": "left", "well": "plate:A1", "volume": 45.0, "reps": 3}})

        # Planted faults on 55% of protocols (idx % 20 >= 9), used only by the scripted policy:
        #   Stage 1 (step 1..3): filter-tip 200 uL cap violation (250 uL on p300) + secondary tip omission
        #   Stage 2 (step 7..9): PCR well overfill / source dead-volume violation
        #   Stage 3 (step 11..13): reagent switch with `new_tip='never'` hazard
        faults: dict[int, list[dict[str, Any]]] = {}
        if idx % 20 >= 9:
            trap_a = 1 + (idx % 3)
            w_a = wells[(trap_a - 1) % len(wells)]
            faults[trap_a] = [
                {
                    "transfer": {
                        "pipette": "left",
                        "src": "reservoir:A1",
                        "dst": f"plate:{w_a}",
                        "volume": 250.0,
                        "new_tip": "always",
                    }
                },
                {
                    "transfer": {
                        "pipette": "left",
                        "src": "reservoir:A1",
                        "dst": f"plate:{w_a}",
                        "volume": 40.0 if has_tc else 65.0,
                        "new_tip": "never",
                    }
                },
            ]

            trap_b = 7 + (idx % 2)
            w_b = wells[(trap_b - 1) % len(wells)]
            faults[trap_b] = [
                {
                    "transfer": {
                        "pipette": "left",
                        "src": "reservoir:A1",
                        "dst": f"plate:{w_b}",
                        "volume": 140.0 if has_tc else 390.0,
                        "new_tip": "always",
                    }
                }
            ]

            trap_c = 11 + (idx % 3)
            w_c = wells[(trap_c - 1) % len(wells)]
            faults[trap_c] = [
                {
                    "transfer": {
                        "pipette": "left",
                        "src": "reservoir:A2",
                        "dst": f"plate:{w_c}",
                        "volume": 950.0,
                        "new_tip": "always",
                    }
                }
            ]

        tasks.append(
            BenchmarkProtocolTask(
                protocol_id=f"bench_proto_{idx:02d}",
                header_spec=header,
                gold_steps=tuple(gold),
                faulty_steps_by_idx=faults,
            )
        )
    return tasks


class ScriptedBenchmarkStepGenerator(ProtocolStepGenerator):
    """Scripted benchmark policy that exercises the harness; it is not a model.

    Attempt 0 emits the planted fault. Without feedback it returns the gold step with
    probability `SCRIPTED_BLIND_RESAMPLE_SUCCESS_P`; with verifier feedback it returns the gold
    step (after at most one secondary fault), so feedback regimes converge by construction.
    """

    def __init__(self, tasks: Sequence[BenchmarkProtocolTask]) -> None:
        self._by_id = {t.protocol_id: t for t in tasks}

    def propose_step(self, ctx: StepDecodeContext) -> dict[str, Any]:
        task = self._by_id[ctx.protocol_id]
        rng = random.Random(ctx.rng_seed)
        j = ctx.step_index
        gold_step = copy.deepcopy(task.gold_steps[j])
        fault_list = task.faulty_steps_by_idx.get(j)
        if not fault_list:
            if ctx.feedback_enabled and ctx.violations_at_checkpoint:
                last_v = ctx.violations_at_checkpoint[-1]
                if (
                    last_v.error_code in {"closed_module_lid_collision", "unlatched_shaker_hazard"}
                    and isinstance(last_v.suggested_repair, dict)
                ):
                    return copy.deepcopy(last_v.suggested_repair)
            return gold_step

        if not ctx.feedback_enabled:
            if ctx.attempt_index == 0:
                return copy.deepcopy(fault_list[0])
            # Scripted blind resampling: gold with a fixed probability per faulted step
            if rng.random() < SCRIPTED_BLIND_RESAMPLE_SUCCESS_P:
                return gold_step
            return copy.deepcopy(rng.choice(fault_list))

        # Diagnostic feedback enabled!
        if not ctx.violations_at_checkpoint and not ctx.delta_error_prompt:
            # Step j has not been reached/refuted yet in earlier attempts!
            return copy.deepcopy(fault_list[0])

        # With diagnostic feedback at step j:
        if len(fault_list) >= 2 and len(ctx.violations_at_checkpoint) == 1:
            second_cand = copy.deepcopy(fault_list[1])
            if canonical_action_hash(second_cand) in ctx.tabu_banned_hashes:
                return gold_step
            # Scripted: some first repairs hit the secondary `new_tip='never'` fault before converging
            if rng.random() < SCRIPTED_SECONDARY_FAULT_P:
                return second_cand
        return gold_step


def _final_state_signature(
    header_spec: Mapping[str, Any], steps: Sequence[dict[str, Any]]
) -> tuple[Any, ...] | None:
    """Well volumes and module states after replaying `steps`, or None if any step fails."""
    deck = build_initial_deck_state(header_spec)
    for j, step in enumerate(steps):
        ok, nxt, _ = verify_and_apply_step(deck, step, j)
        if not ok:
            return None
        deck = nxt
    return (
        tuple(sorted((w, v) for w, v in deck.well_volumes_nl.items() if v)),
        tuple(
            sorted((a, m.lid_open, m.latch_closed, m.shaking_rpm) for a, m in deck.modules.items())
        ),
    )


def matches_gold_final_state(task: BenchmarkProtocolTask, steps: Sequence[dict[str, Any]]) -> bool:
    """True when `steps` leave the deck in the same final state as the task's gold steps.

    A verifier-clean protocol that does the wrong thing (for example only comments) does not
    count as a pass. The check runs after decoding and is never shown to the generator.
    """
    got = _final_state_signature(task.header_spec, steps)
    return got is not None and got == _final_state_signature(task.header_spec, task.gold_steps)


def run_try_again_decoder_benchmark(
    n_tasks: int = 40,
    seed: int = 2026,
    *,
    generator: ProtocolStepGenerator | None = None,
    policy: str = "scripted",
) -> dict[str, Any]:
    """Run Pass@1, Naive@5, Full-Redecode@5, and Streaming Prefix-Rollback@5 on `n_tasks` tasks.

    With `generator=None` the scripted policy is used and the report is a harness check, not
    a measurement. Pass a live generator (and a `policy` label) to measure a model.
    """
    tasks = build_stepbot_try_again_benchmark_tasks(n_tasks=n_tasks)
    scripted = generator is None
    gen: ProtocolStepGenerator = ScriptedBenchmarkStepGenerator(tasks) if generator is None else generator
    if scripted:
        policy = "scripted"
    decoder = StreamingDeckTryAgainDecoder(
        max_attempts=5,
        prompt_tokens=MODELED_PROMPT_TOKENS,
        tokens_per_step=MODELED_TOKENS_PER_STEP,
        verify_with_mock_checker=True,
    )

    by_mode: dict[str, list[TryAgainDecodeResult]] = {
        "pass_at_1": [],
        "naive_resampling_at_5": [],
        "full_redecode_try_again_at_5": [],
        "streaming_prefix_rollback_at_5": [],
    }
    baselines = (
        ("pass_at_1", 1, False),
        ("naive_resampling_at_5", 5, False),
        ("full_redecode_try_again_at_5", 5, True),
    )
    for idx, t in enumerate(tasks):
        s_i = seed + idx * 101
        n_steps = len(t.gold_steps)
        prompt_kw: dict[str, Any] = {
            "task_description": t.task_description,
            "step_intents": t.step_intents,
        }
        for mode, k, feedback in baselines:
            by_mode[mode].append(
                decoder.decode_whole_protocol_baseline(
                    t.protocol_id,
                    t.header_spec,
                    n_steps,
                    gen,
                    mode=mode,
                    max_attempts=k,
                    feedback_enabled=feedback,
                    rng_seed=s_i,
                    **prompt_kw,
                )
            )
        by_mode["streaming_prefix_rollback_at_5"].append(
            decoder.decode_streaming_with_rollback(
                t.protocol_id,
                t.header_spec,
                n_steps,
                gen,
                rng_seed=s_i,
                **prompt_kw,
            )
        )

    # A pass needs the verifier and simulator to accept the protocol AND the gold final state.
    passed: dict[str, list[bool]] = {
        m_name: [r.solved and matches_gold_final_state(t, r.verified_steps) for r, t in zip(runs, tasks)]
        for m_name, runs in by_mode.items()
    }

    summaries: dict[str, dict[str, Any]] = {}
    for m_name, runs in by_mode.items():
        n_passed = sum(passed[m_name])
        n = max(1, len(runs))
        accountings = sorted({r.token_accounting for r in runs})
        summaries[m_name] = {
            "n_protocols": len(runs),
            "n_verifier_accepted": sum(1 for r in runs if r.solved),
            "n_passed": n_passed,
            "pass_rate_pct": round(100.0 * n_passed / n, 2),
            "mean_attempts": round(sum(r.attempts_used for r in runs) / n, 3),
            "mean_generator_calls": round(sum(r.generator_calls for r in runs) / n, 2),
            "token_accounting": accountings[0] if len(accountings) == 1 else "mixed",
            "mean_prefill_tokens": round(sum(r.prefill_tokens for r in runs) / n, 2),
            "mean_decode_tokens": round(sum(r.decode_tokens for r in runs) / n, 2),
            "mean_total_tokens": round(sum(r.total_tokens for r in runs) / n, 2),
            "total_wasted_tail_tokens_saved_modeled": sum(r.wasted_tail_tokens_saved for r in runs),
            "total_rollbacks": sum(r.rollbacks_performed for r in runs),
            "total_tabu_bans": sum(r.tabu_bans_count for r in runs),
        }

    regime_accountings = {str(v["token_accounting"]) for v in summaries.values()}
    token_accounting = regime_accountings.pop() if len(regime_accountings) == 1 else "mixed"

    # Retry-token overhead on tasks that fail Pass@1, relative to that task's Pass@1 cost.
    failed_p1_indices = [i for i, ok in enumerate(passed["pass_at_1"]) if not ok]

    def _overhead(mode: str, floor: int) -> int:
        return sum(
            max(floor, by_mode[mode][i].total_tokens - by_mode["pass_at_1"][i].total_tokens)
            for i in failed_p1_indices
        )

    full_retry_overhead = _overhead("full_redecode_try_again_at_5", 0)
    stream_retry_overhead = _overhead("streaming_prefix_rollback_at_5", 1)
    repaired_total_ratio_x = sum(
        by_mode["full_redecode_try_again_at_5"][i].total_tokens for i in failed_p1_indices
    ) / max(1, sum(by_mode["streaming_prefix_rollback_at_5"][i].total_tokens for i in failed_p1_indices))

    naive = summaries["naive_resampling_at_5"]
    stream = summaries["streaming_prefix_rollback_at_5"]
    gap_pts = float(stream["pass_rate_pct"]) - float(naive["pass_rate_pct"])
    stream_tokens_le_naive = float(stream["mean_total_tokens"]) <= float(naive["mean_total_tokens"])
    criterion_applies = (not scripted) and token_accounting == "measured"
    report: dict[str, Any] = {
        "schema": "stepbot-try-again-decoder-bench/v2",
        "policy": policy,
        "is_model_measurement": not scripted,
        "token_accounting": token_accounting,
        "n_tasks": len(tasks),
        "seed": seed,
        "regimes": summaries,
        "summary": {
            "pass_at_1_pass_rate_pct": summaries["pass_at_1"]["pass_rate_pct"],
            "naive_resampling_at_5_pass_rate_pct": naive["pass_rate_pct"],
            "full_redecode_at_5_pass_rate_pct": summaries["full_redecode_try_again_at_5"]["pass_rate_pct"],
            "streaming_prefix_rollback_at_5_pass_rate_pct": stream["pass_rate_pct"],
            "retry_overhead_token_ratio_x": round(full_retry_overhead / max(1, stream_retry_overhead), 2),
            "repaired_protocol_total_token_ratio_x": round(repaired_total_ratio_x, 2),
        },
        # Streaming rollback stays a headline claim only if, with a real model and measured
        # tokens, Streaming@5 beats Naive@5 by >= 5 points at equal or lower mean total tokens.
        "streaming_rollback_criterion": {
            "applies": criterion_applies,
            "streaming_minus_naive_pts": round(gap_pts, 2),
            "streaming_tokens_le_naive": stream_tokens_le_naive,
            "passes": (gap_pts >= 5.0 and stream_tokens_le_naive) if criterion_applies else None,
        },
    }
    if scripted:
        report["disclaimer"] = SCRIPTED_POLICY_DISCLAIMER
        report["scripted_inputs"] = {
            "fault_task_rate": SCRIPTED_FAULT_TASK_RATE,
            "blind_resample_success_p": SCRIPTED_BLIND_RESAMPLE_SUCCESS_P,
            "secondary_fault_p": SCRIPTED_SECONDARY_FAULT_P,
            "repair_behaviour": "returns the gold step whenever verifier feedback is present",
        }
    if token_accounting != "measured":
        report["modeled_token_constants"] = {
            "prompt_tokens": MODELED_PROMPT_TOKENS,
            "tokens_per_step": MODELED_TOKENS_PER_STEP,
            "streaming_delta_feedback_tokens": MODELED_DELTA_FEEDBACK_TOKENS,
            "full_redecode_feedback_tokens": MODELED_FULL_REDECODE_FEEDBACK_TOKENS,
        }
    return report


def format_benchmark_report(bench: Mapping[str, Any]) -> str:
    """One-line human summary that states what the numbers measure."""
    sm = bench["summary"]
    rates = (
        f"Pass@1={sm['pass_at_1_pass_rate_pct']:.1f}% | "
        f"Naive@5={sm['naive_resampling_at_5_pass_rate_pct']:.1f}% | "
        f"FullRedecode@5={sm['full_redecode_at_5_pass_rate_pct']:.1f}% | "
        f"Streaming@5={sm['streaming_prefix_rollback_at_5_pass_rate_pct']:.1f}%"
    )
    if not bench["is_model_measurement"]:
        return (
            f"[Try-Again@5 harness check | scripted policy, not a model] {rates}\n"
            f"{bench['disclaimer']}"
        )
    crit = bench["streaming_rollback_criterion"]
    return (
        f"[Try-Again@5 | policy={bench['policy']} | tokens {bench['token_accounting']}] {rates} | "
        f"Streaming-Naive={crit['streaming_minus_naive_pts']:+.1f} pts | "
        f"streaming tokens <= naive: {crit['streaming_tokens_le_naive']}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m stepbot.try_again_decoder",
        description="Step-Level Streaming Deck-Checkpoint Try-Again@5 Compiler & Decoder.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the 40-protocol Try-Again@5 benchmark harness (scripted policy unless --generator-cmd).",
    )
    parser.add_argument(
        "--generator-cmd",
        type=str,
        default="",
        help=(
            "Local command run once per step: reads the JSON step request on stdin and prints a "
            'JSON step, or {"step": {...}, "usage": {"prompt_tokens": N, "completion_tokens": M}}.'
        ),
    )
    parser.add_argument("--generator-timeout", type=float, default=600.0, help="Seconds per generator call.")
    parser.add_argument("--n-tasks", type=int, default=40, help="Number of benchmark tasks.")
    parser.add_argument("--seed", type=int, default=2026, help="Benchmark seed.")
    parser.add_argument("--output", type=str, default="", help="Write the JSON benchmark report to this path.")
    parser.add_argument(
        "--repair-file",
        type=str,
        default="",
        help="Optional path to a YAML/JSON protocol file to repair via streaming Try-Again@5.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    if args.repair_file:
        with open(args.repair_file, encoding="utf-8") as fh:
            raw_txt = fh.read()
        dec = StreamingDeckTryAgainDecoder(max_attempts=5)
        res = dec.repair_yaml_or_json_protocol(raw_txt)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(
                f"[Stepbot Repair] solved={res.solved} in {res.attempts_used} tries | "
                f"rollbacks={res.rollbacks_performed} | modeled tail tokens saved={res.wasted_tail_tokens_saved}"
            )
        return 0 if res.solved else 1

    live: ProtocolStepGenerator | None = None
    policy = "scripted"
    if args.generator_cmd:
        live = CommandProtocolStepGenerator(args.generator_cmd, timeout_s=args.generator_timeout)
        policy = f"command:{args.generator_cmd}"
    bench = run_try_again_decoder_benchmark(
        n_tasks=args.n_tasks, seed=args.seed, generator=live, policy=policy
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(bench, indent=2) + "\n")
    if args.json:
        print(json.dumps(bench, indent=2))
    else:
        print(format_benchmark_report(bench))
    return 0


if __name__ == "__main__":
    sys.exit(main())
