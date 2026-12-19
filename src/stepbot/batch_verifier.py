"""Vectorized NumPy and PyTorch (CPU/CUDA) batch deck & tip-volume state verifier."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import NDArray

from stepbot.catalog import (
    DEFAULT_API_LEVEL,
    DEFAULT_FLEX_TRASH_SLOT,
    FLEX_DEFAULT_API_LEVEL,
    FLEX_STAGING_SLOTS,
    LIQUID_CLASS_CATALOG,
    build_rheology_spec,
    get_labware_spec,
    get_pipette_spec,
    is_flex_pipette,
    is_tip_rack_compatible,
    is_valid_flex_slot,
    normalize_liquid_class_name,
    parse_api_level,
)
from stepbot.compiler import (
    _DECK_ENTRY_KEYS,
    _LIQUID_ENTRY_KEYS,
    _METADATA_KEYS,
    _MIX_AFTER_KEYS,
    _PIPETTE_ENTRY_KEYS,
    _REQUIREMENTS_KEYS,
    _RHEOLOGY_STEP_KEYS,
    _ROOT_KEYS,
    _STEP_ALLOWED_KEYS,
    _VALID_DISPENSE_POSITION,
    _VALID_NEW_TIP,
    _check_allowed_keys,
    _extract_step,
    _finite_int,
    _finite_number,
    _parse_api_level,
    _parse_bool,
    _parse_dispense_position,
    _parse_duration_params,
    _parse_liquid_class_name,
    _require_identifier,
    _resolve_robot_and_api_level,
)
from stepbot.expect import FinalStateExpectation
from stepbot.models import (
    VOLUME_TOLERANCE,
    DeckItem,
    DeckSlot,
    PipetteConfig,
    RheologySpec,
    ValidationError,
    WellRef,
    plan_distribute_chunks,
    plan_transfer_strokes,
)
from stepbot.wells import resolve_serial_wells, resolve_well_refs

_torch: Any
try:
    import torch as _torch_mod

    _torch = _torch_mod
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    _torch = None
    HAS_TORCH = False

MAX_DECK_SLOTS = 16
MAX_PIPETTE_RACKS = 4
NL_PER_UL = 1_000
# Integer nanoliter comparisons are exact; `int64_nl` is only used for programs whose
# volumes are whole nanoliters (see `_program_is_nl_exact`), otherwise the scalar
# `VOLUME_TOLERANCE` float path is used so verdicts never depend on 1 nL rounding.
NL_TOLERANCE = 0
_NL_EXACT_EPS = 1e-6

# Error codes (0 = valid; first non-zero error freezes protocol transitions)
ERR_OK = 0
ERR_SCHEMA_OR_DECK = 1
ERR_NON_FINITE = 2
ERR_PIPETTE_VOLUME_BOUNDS = 3
ERR_HEADROOM_EXCEEDED = 4
ERR_TIP_EXHAUSTED = 5
ERR_SOURCE_UNDERFLOW = 6
ERR_WELL_OVERFILL = 7
ERR_MIX_UNDERFLOW = 8
ERR_CROSS_CONTAMINATION = 9
ERR_FINAL_STATE_MISMATCH = 10

ERROR_CODE_NAMES: dict[int, str] = {
    ERR_OK: "ok",
    ERR_SCHEMA_OR_DECK: "schema_or_deck",
    ERR_NON_FINITE: "non_finite_number",
    ERR_PIPETTE_VOLUME_BOUNDS: "pipette_volume_bounds",
    ERR_HEADROOM_EXCEEDED: "headroom_exceeded",
    ERR_TIP_EXHAUSTED: "tip_rack_exhausted",
    ERR_SOURCE_UNDERFLOW: "source_underflow",
    ERR_WELL_OVERFILL: "well_overfill",
    ERR_MIX_UNDERFLOW: "mix_underflow",
    ERR_CROSS_CONTAMINATION: "cross_contamination",
    ERR_FINAL_STATE_MISMATCH: "final_state_mismatch",
}

# Micro-op codes executed across all B protocols in lockstep
OP_NOOP = 0
OP_CHECK_BOUNDS = 1
OP_CONSUME_TIPS = 2
OP_DROP_TIP = 3
OP_RESET_TIP_SPECIES = 4
OP_ASPIRATE = 5
OP_DISPENSE = 6
OP_MIX = 7

_MIN_LIQUID_API_LEVEL = (2, 14)


def slot_to_tensor_index(slot: DeckSlot, *, robot_type: str = "OT-2") -> int:
    """Map an OT-2 integer slot (1..12) or Flex coordinate ('A1'..'D4') to `0..15`."""
    if robot_type == "Flex" or isinstance(slot, str):
        s = str(slot)
        row_idx = ord(s[0]) - ord("A")
        col_idx = int(s[1:]) - 1
        return row_idx * 4 + col_idx
    return int(slot) - 1


@dataclass(frozen=True, slots=True)
class _CachedDeckProfile:
    robot_type: str
    trash_slot: str | None
    deck: dict[str, DeckItem]
    pipettes: dict[str, PipetteConfig]
    alias_to_slot_idx: dict[str, int]
    max_wells: int
    capacities_96: NDArray[np.float64]
    capacities_384: NDArray[np.float64] | None
    rack_capacities: NDArray[np.int64]
    pip_min_vol: NDArray[np.float64]
    pip_max_vol: NDArray[np.float64]
    pip_eff_max_vol: NDArray[np.float64]
    pip_channels: NDArray[np.int64]
    pip_racks: NDArray[np.int64]


@dataclass(frozen=True)
class BatchProtocolProgram:
    """Time-major `[T_max, B]` micro-op tape and `[B, N_slots, N_wells]` initial deck tensors."""

    batch_size: int
    n_slots: int
    n_wells: int
    max_steps: int
    init_volumes_ul: NDArray[np.float64]
    well_capacities_ul: NDArray[np.float64]
    init_species_mask: NDArray[np.int64]
    rack_capacities: NDArray[np.int64]
    pip_min_vol_ul: NDArray[np.float64]
    pip_max_vol_ul: NDArray[np.float64]
    pip_eff_max_vol_ul: NDArray[np.float64]
    pip_channels: NDArray[np.int64]
    pip_racks: NDArray[np.int64]
    pre_error_code: NDArray[np.int32]
    op_code: NDArray[np.uint8]
    op_mount: NDArray[np.int64]
    op_slot: NDArray[np.int64]
    op_well: NDArray[np.int64]
    op_lanes: NDArray[np.int64]
    op_mult: NDArray[np.float64]
    op_vol_ul: NDArray[np.float64]
    op_aux_ul: NDArray[np.float64]
    op_disp_ul: NDArray[np.float64]
    op_int_arg: NDArray[np.int64]
    op_flags: NDArray[np.uint8]
    step_ops_present: tuple[int, ...]
    step_max_lanes: tuple[int, ...]
    _device_cache: dict[tuple[str, bool], dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )


@dataclass(frozen=True)
class BatchBucketedProgram:
    """Length-sorted mini-batch programs eliminating tail-step padding across large sweeps."""

    total_size: int
    buckets: tuple[BatchProtocolProgram, ...]
    bucket_orders: tuple[NDArray[np.int64], ...]
    inv_order: NDArray[np.int64]


# Bit flags inside `op_flags[t, b]`
_FLAG_ALLOW_CONTAM = 1 << 0
_FLAG_DISP_TOP = 1 << 1
_FLAG_LATCH_SRC = 1 << 2
_FLAG_CLEAR_TIP_VOL = 1 << 3
_FLAG_IS_DISTRIBUTE = 1 << 4
_FLAG_RESET_TIP_SP = 1 << 5
_FLAG_NEXT_HAS_TIP = 1 << 6
_FLAG_PRECHECK_SRC_FIRST = 1 << 7


@dataclass(frozen=True)
class BatchVerifyResult:
    """Vectorized verification summary across `B` protocols."""

    ok: NDArray[np.bool_]
    error_codes: NDArray[np.int32]
    volumes_ul: NDArray[np.float64]
    volumes_nl: NDArray[np.int64]
    peak_volumes_ul: NDArray[np.float64]
    tip_occupancy: NDArray[np.uint8]
    tips_used_per_mount: NDArray[np.int64]
    well_species_mask: NDArray[np.int64]
    backend: str
    volume_mode: str

    def error_name(self, index: int) -> str:
        """Return canonical symbolic error category for protocol `index`."""
        return ERROR_CODE_NAMES.get(int(self.error_codes[index]), "unknown_error")


def _is_whole_nl(vals_ul: NDArray[np.float64]) -> bool:
    scaled = vals_ul * NL_PER_UL
    fin = np.isfinite(scaled)
    return bool((np.abs(scaled[fin] - np.rint(scaled[fin])) <= _NL_EXACT_EPS).all())


def _program_is_nl_exact(prog: BatchProtocolProgram) -> bool:
    """True when every volume the kernels quantize to `int64` nL is already a whole nL."""
    with np.errstate(invalid="ignore", over="ignore"):
        return (
            _is_whole_nl(prog.init_volumes_ul)
            and _is_whole_nl(prog.well_capacities_ul)
            and _is_whole_nl(prog.op_vol_ul * prog.op_mult)
            and _is_whole_nl(prog.op_disp_ul * prog.op_mult)
        )


def _is_raw_number(val: Any) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float))


def _build_deck_profile(
    raw_deck: Any,
    raw_pipettes: Any,
    *,
    robot_type: str,
    trash_slot: str | None,
) -> _CachedDeckProfile:
    if not isinstance(raw_deck, dict) or not raw_deck:
        raise ValidationError("'deck' must be a non-empty mapping")
    deck: dict[str, DeckItem] = {}
    used_slots: dict[DeckSlot, str] = {}
    eff_trash = (trash_slot or DEFAULT_FLEX_TRASH_SLOT) if robot_type == "Flex" else None
    alias_to_slot_idx: dict[str, int] = {}
    max_wells = 96

    for alias, entry in raw_deck.items():
        _require_identifier(alias, "Deck alias")
        if not isinstance(entry, dict):
            raise ValidationError(f"Deck entry '{alias}' must be a mapping")
        _check_allowed_keys(entry, _DECK_ENTRY_KEYS, f"deck entry '{alias}'")
        load_name = entry.get("labware")
        slot = entry.get("slot")
        if not isinstance(load_name, str) or not load_name:
            raise ValidationError(f"Deck entry '{alias}' missing 'labware'")
        spec = get_labware_spec(load_name)
        if spec is None:
            raise ValidationError(f"Unknown labware '{load_name}'")
        resolved_slot: DeckSlot
        if robot_type == "Flex":
            if not is_valid_flex_slot(slot, allow_staging=True):
                raise ValidationError(f"Invalid Flex slot {slot!r}")
            resolved_slot = str(slot)
            if eff_trash is not None and resolved_slot == eff_trash:
                raise ValidationError(f"Slot '{resolved_slot}' collides with trash")
        else:
            if isinstance(slot, bool) or not isinstance(slot, int) or not (1 <= slot <= 11):
                raise ValidationError(f"Invalid OT-2 slot '{slot}'")
            resolved_slot = slot
        if resolved_slot in used_slots:
            raise ValidationError(f"Duplicate deck slot {resolved_slot}")
        used_slots[resolved_slot] = alias
        deck[alias] = DeckItem(alias=alias, load_name=load_name, slot=resolved_slot, spec=spec)
        alias_to_slot_idx[alias] = slot_to_tensor_index(resolved_slot, robot_type=robot_type)
        if len(spec.wells) > max_wells:
            max_wells = 384

    if not isinstance(raw_pipettes, dict) or not raw_pipettes:
        raise ValidationError("'pipettes' must be a non-empty mapping")
    pipettes: dict[str, PipetteConfig] = {}
    for mount, entry in raw_pipettes.items():
        if mount not in ("left", "right"):
            raise ValidationError(f"Invalid mount '{mount}'")
        if not isinstance(entry, dict):
            raise ValidationError(f"Pipette '{mount}' must be a mapping")
        _check_allowed_keys(entry, _PIPETTE_ENTRY_KEYS, f"pipette '{mount}'")
        model = entry.get("model") or entry.get("name")
        if not isinstance(model, str) or not model:
            raise ValidationError(f"Pipette '{mount}' missing 'model'")
        p_spec = get_pipette_spec(model)
        if p_spec is None or p_spec.channels not in (1, 8):
            raise ValidationError(f"Unsupported pipette '{model}'")
        if robot_type == "Flex" and not is_flex_pipette(model):
            raise ValidationError(f"OT-2 pipette '{model}' incompatible with Flex")
        if robot_type != "Flex" and is_flex_pipette(model):
            raise ValidationError(f"Flex pipette '{model}' requires Flex")
        tip_racks = entry.get("tip_racks")
        if not isinstance(tip_racks, list) or not tip_racks:
            raise ValidationError(f"Pipette '{mount}' requires non-empty 'tip_racks'")
        resolved_racks: list[str] = []
        rack_vols: list[float] = []
        for r_alias in tip_racks:
            if not isinstance(r_alias, str) or r_alias not in deck:
                raise ValidationError(f"Unknown tip rack '{r_alias}'")
            r_item = deck[r_alias]
            if not r_item.spec.is_tiprack:
                raise ValidationError(f"'{r_alias}' is not a tip rack")
            if isinstance(r_item.slot, str) and r_item.slot in FLEX_STAGING_SLOTS:
                raise ValidationError(f"Tip rack '{r_alias}' in staging slot")
            if not is_tip_rack_compatible(p_spec, r_item.spec):
                raise ValidationError(f"Tip rack '{r_alias}' incompatible with '{model}'")
            if r_alias not in resolved_racks:
                resolved_racks.append(r_alias)
                rack_vols.append(r_item.spec.max_volume)
        if len(resolved_racks) > MAX_PIPETTE_RACKS:
            raise ValidationError(f"Too many tip racks ({len(resolved_racks)} > {MAX_PIPETTE_RACKS})")
        pipettes[mount] = PipetteConfig(
            mount=mount,
            model=model,
            tip_racks=tuple(resolved_racks),
            spec=p_spec,
            max_tip_volume=min(rack_vols),
        )

    caps_96 = np.zeros((MAX_DECK_SLOTS, 96), dtype=np.float64)
    caps_384 = np.zeros((MAX_DECK_SLOTS, 384), dtype=np.float64) if max_wells > 96 else None
    rack_caps = np.zeros(MAX_DECK_SLOTS, dtype=np.int64)
    for alias, item in deck.items():
        s_idx = alias_to_slot_idx[alias]
        n_w = len(item.spec.wells)
        if item.spec.is_tiprack:
            rack_caps[s_idx] = n_w
        else:
            if n_w <= 96:
                caps_96[s_idx, :n_w] = item.spec.well_capacities
            if caps_384 is not None:
                caps_384[s_idx, :n_w] = item.spec.well_capacities

    pip_min = np.zeros(2, dtype=np.float64)
    pip_max = np.zeros(2, dtype=np.float64)
    pip_eff = np.zeros(2, dtype=np.float64)
    pip_ch = np.ones(2, dtype=np.int64)
    pip_rk = np.full((2, MAX_PIPETTE_RACKS), -1, dtype=np.int64)
    for m_idx, m_name in enumerate(("left", "right")):
        if m_name in pipettes:
            pc = pipettes[m_name]
            pip_min[m_idx] = pc.spec.min_volume
            pip_max[m_idx] = pc.spec.max_volume
            pip_eff[m_idx] = pc.effective_max_volume
            pip_ch[m_idx] = pc.spec.channels
            for r_i, r_alias in enumerate(pc.tip_racks):
                pip_rk[m_idx, r_i] = alias_to_slot_idx[r_alias]

    return _CachedDeckProfile(
        robot_type=robot_type,
        trash_slot=trash_slot,
        deck=deck,
        pipettes=pipettes,
        alias_to_slot_idx=alias_to_slot_idx,
        max_wells=max_wells,
        capacities_96=caps_96,
        capacities_384=caps_384,
        rack_capacities=rack_caps,
        pip_min_vol=pip_min,
        pip_max_vol=pip_max,
        pip_eff_max_vol=pip_eff,
        pip_channels=pip_ch,
        pip_racks=pip_rk,
    )


def _deck_cache_key(
    robot_type: str,
    trash_slot: str | None,
    raw_deck: Any,
    raw_pipettes: Any,
) -> tuple[Any, ...] | None:
    if not isinstance(raw_deck, dict) or not isinstance(raw_pipettes, dict):
        return None
    d_items: list[tuple[Any, ...]] = []
    for k, v in raw_deck.items():
        if not isinstance(k, str) or not isinstance(v, dict) or len(v) != 2:
            return None
        lw = v.get("labware")
        sl = v.get("slot")
        if not isinstance(lw, str) or isinstance(sl, (dict, list)):
            return None
        d_items.append((k, lw, type(sl), sl))
    p_items: list[tuple[Any, ...]] = []
    for m, pv in raw_pipettes.items():
        if not isinstance(m, str) or not isinstance(pv, dict):
            return None
        if not set(pv.keys()) <= _PIPETTE_ENTRY_KEYS:
            return None
        tr = pv.get("tip_racks")
        if not isinstance(tr, list) or not all(isinstance(x, str) for x in tr):
            return None
        p_items.append((m, pv.get("model"), pv.get("name"), tuple(tr)))
    return (robot_type, trash_slot, tuple(d_items), tuple(p_items))


def _resolve_well_lane_spec(
    ref: WellRef,
    deck: dict[str, DeckItem],
    alias_to_slot_idx: dict[str, int],
    channels: int,
) -> tuple[int, int, int, float]:
    """Return `(slot_idx, base_well_idx, n_lanes, vol_mult)` or raise `ValidationError`."""
    item = deck[ref.labware]
    slot = item.slot
    if isinstance(slot, str) and slot in FLEX_STAGING_SLOTS:
        raise ValidationError(f"Staging slot '{slot}' cannot be accessed")
    spec = item.spec
    s_idx = alias_to_slot_idx[ref.labware]
    w_idx = spec.well_to_idx[ref.well]
    if channels == 1:
        return s_idx, w_idx, 1, 1.0
    row, col = spec.well_grid[ref.well]
    if row != 0:
        raise ValidationError(f"8-channel pipette requires row 'A', got '{ref.key()}'")
    c_indices = spec.col_well_indices[col]
    if len(c_indices) == 1:
        return s_idx, c_indices[0], 1, float(channels)
    if (
        len(c_indices) == channels
        and spec.col_is_contiguous_rows[col]
        and c_indices == tuple(range(c_indices[0], c_indices[0] + channels))
    ):
        return s_idx, c_indices[0], channels, 1.0
    raise ValidationError(f"Incompatible {len(c_indices)}-row labware for {channels}-channel")


def _resolve_rheo_for_batch(
    params: dict[str, Any],
    pip: PipetteConfig,
    volume_ul: float,
    *,
    source_wells: list[WellRef] | None,
    deck: dict[str, DeckItem],
    well_liquid_classes: dict[WellRef, str],
    allow_air_gap: bool = True,
) -> tuple[RheologySpec | None, int]:
    """Return `(rheology_spec, err_code)` where `err_code != 0` flags non-finite/schema faults."""
    explicit_lc = _parse_liquid_class_name(params.get("liquid_class"), "step 'liquid_class'")
    has_override = any(
        params.get(k) is not None for k in _RHEOLOGY_STEP_KEYS if k != "liquid_class"
    )
    inherited_lc: str | None = None
    if explicit_lc is None and source_wells and well_liquid_classes:
        expanded: list[WellRef] = []
        ch = pip.spec.channels
        for s_ref in source_wells:
            if ch == 1:
                expanded.append(s_ref)
            else:
                item = deck[s_ref.labware]
                _, col = item.spec.well_grid[s_ref.well]
                c_wells = item.spec.col_wells[col]
                if len(c_wells) == 1:
                    expanded.append(s_ref)
                else:
                    expanded.extend(item.col_well_refs(col))
        found = {well_liquid_classes[w] for w in expanded if w in well_liquid_classes}
        if len(found) == 1 and expanded and all(w in well_liquid_classes for w in expanded):
            cand = next(iter(found))
            if cand != "aqueous":
                inherited_lc = cand

    resolved_lc = explicit_lc or inherited_lc
    if resolved_lc is None and not has_override:
        return None, ERR_OK
    if resolved_lc is None:
        resolved_lc = "aqueous"

    for r_key in ("flow_rate", "aspirate_flow_rate", "dispense_flow_rate"):
        rv = params.get(r_key)
        if rv is not None:
            if not _is_raw_number(rv):
                raise ValidationError(f"Invalid {r_key}")
            fv = float(rv)
            if not math.isfinite(fv):
                return None, ERR_NON_FINITE
            if fv <= 0.0:
                raise ValidationError(f"{r_key} must be positive")

    shared = float(params["flow_rate"]) if params.get("flow_rate") is not None else None
    asp_r = (
        float(params["aspirate_flow_rate"])
        if params.get("aspirate_flow_rate") is not None
        else shared
    )
    disp_r = (
        float(params["dispense_flow_rate"])
        if params.get("dispense_flow_rate") is not None
        else shared
    )

    ag_val: float | None = None
    if params.get("air_gap") is not None:
        raw_ag = params["air_gap"]
        if not _is_raw_number(raw_ag):
            raise ValidationError("Invalid air_gap")
        ag_val = float(raw_ag)
        if not math.isfinite(ag_val):
            return None, ERR_NON_FINITE
        if ag_val < 0.0 or ag_val >= pip.effective_max_volume - VOLUME_TOLERANCE:
            return None, ERR_HEADROOM_EXCEEDED

    tt_val: bool | None = None
    if params.get("touch_tip") is not None:
        tt_val = _parse_bool(params["touch_tip"], "step 'touch_tip'")

    delay_val: float | None = None
    raw_del = (
        params["aspirate_delay"]
        if params.get("aspirate_delay") is not None
        else params.get("settle_delay")
    )
    if raw_del is not None:
        if not _is_raw_number(raw_del):
            raise ValidationError("Invalid delay")
        delay_val = float(raw_del)
        if not math.isfinite(delay_val):
            return None, ERR_NON_FINITE
        if delay_val < 0.0:
            raise ValidationError("aspirate_delay must be >= 0")

    safe_vol = volume_ul if (math.isfinite(volume_ul) and volume_ul > 0.0) else pip.spec.min_volume
    spec = build_rheology_spec(
        pip,
        safe_vol,
        liquid_class=resolved_lc,
        aspirate_flow_rate=asp_r,
        dispense_flow_rate=disp_r,
        air_gap_ul=ag_val,
        touch_tip=tt_val,
        aspirate_delay_s=delay_val,
        allow_air_gap=allow_air_gap,
    )
    return spec, ERR_OK


# Op tuple: (opcode, mount_idx, slot_idx, well_idx, n_lanes, mult, vol_ul, aux_ul, disp_ul, int_arg, flags)
_MicroOp = tuple[int, int, int, int, int, float, float, float, float, int, int]


class BatchDeckVerifier:
    """Vectorized NumPy & PyTorch (`CPU` / `CUDA`) state-transition verifier for `B` protocols."""

    def __init__(
        self,
        *,
        backend: str = "numpy",
        device: str = "cpu",
        volume_mode: str = "float64_ul",
        check_contamination: bool = True,
        chunk_size: int = 4096,
    ) -> None:
        if backend not in ("numpy", "torch"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'numpy' or 'torch'")
        if backend == "torch" and not HAS_TORCH:
            raise RuntimeError("PyTorch backend requested, but 'torch' is not installed")
        if volume_mode not in ("int64_nl", "float64_ul"):
            raise ValueError(
                f"Unsupported volume_mode {volume_mode!r}; expected 'int64_nl' or 'float64_ul'"
            )
        if isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.backend = backend
        self.device = device
        self.volume_mode = volume_mode
        self.check_contamination = check_contamination
        self.chunk_size = chunk_size
        self._deck_cache: dict[tuple[Any, ...], _CachedDeckProfile] = {}

    def _get_deck_profile(
        self,
        robot_type: str,
        trash_slot: str | None,
        raw_deck: Any,
        raw_pipettes: Any,
    ) -> _CachedDeckProfile:
        key = _deck_cache_key(robot_type, trash_slot, raw_deck, raw_pipettes)
        if key is not None:
            cached = self._deck_cache.get(key)
            if cached is not None:
                return cached
        prof = _build_deck_profile(
            raw_deck, raw_pipettes, robot_type=robot_type, trash_slot=trash_slot
        )
        if key is not None and len(self._deck_cache) < 512:
            self._deck_cache[key] = prof
        return prof

    def _encode_single(
        self,
        data: Mapping[str, Any],
    ) -> tuple[
        _CachedDeckProfile | None,
        list[tuple[int, int, float, int]],
        list[_MicroOp],
        int,
    ]:
        """Compile one protocol dict into `(profile, init_liquids, micro_ops, pre_error)`."""
        if not isinstance(data, Mapping):
            return None, [], [], ERR_SCHEMA_OR_DECK
        data_dict = data if isinstance(data, dict) else dict(data)
        try:
            _check_allowed_keys(data_dict, _ROOT_KEYS, "protocol root")
            proto_allow_contam = _parse_bool(
                data_dict.get("allow_contamination"), "protocol 'allow_contamination'"
            )
            metadata = data_dict.get("metadata") or {}
            if not isinstance(metadata, dict):
                return None, [], [], ERR_SCHEMA_OR_DECK
            _check_allowed_keys(metadata, _METADATA_KEYS, "'metadata'")
            robot_type, api_level, trash_slot = _resolve_robot_and_api_level(data_dict, metadata)
            prof = self._get_deck_profile(
                robot_type, trash_slot, data_dict.get("deck"), data_dict.get("pipettes")
            )
        except ValidationError:
            return None, [], [], ERR_SCHEMA_OR_DECK

        deck = prof.deck
        pipettes = prof.pipettes
        alias_to_slot = prof.alias_to_slot_idx

        # Parse liquids
        init_liqs: list[tuple[int, int, float, int]] = []
        well_liquid_classes: dict[WellRef, str] = {}
        raw_liquids = data_dict.get("liquids")
        if raw_liquids is not None:
            if not isinstance(raw_liquids, dict):
                return prof, [], [], ERR_SCHEMA_OR_DECK
            if raw_liquids and parse_api_level(api_level) < _MIN_LIQUID_API_LEVEL:
                return prof, [], [], ERR_SCHEMA_OR_DECK
            owner: set[WellRef] = set()
            sp_to_bit: dict[str, int] = {}
            next_sp_idx = 1  # bit 0 reserved for '<unlabeled>'
            for name, entry in raw_liquids.items():
                if not isinstance(name, str) or not name or not isinstance(entry, dict):
                    return prof, [], [], ERR_SCHEMA_OR_DECK
                try:
                    _check_allowed_keys(entry, _LIQUID_ENTRY_KEYS, f"liquid '{name}'")
                    well_order = str(entry.get("well_order", "row"))
                    raw_wells = entry.get("wells", entry.get("well"))
                    if raw_wells is None:
                        return prof, [], [], ERR_SCHEMA_OR_DECK
                    wells = resolve_well_refs(raw_wells, deck, well_order=well_order)
                    lc = _parse_liquid_class_name(
                        entry.get("liquid_class"), f"Liquid '{name}' liquid_class"
                    )
                except ValidationError:
                    return prof, [], [], ERR_SCHEMA_OR_DECK

                raw_v = entry.get("volume")
                if not _is_raw_number(raw_v):
                    return prof, [], [], ERR_SCHEMA_OR_DECK
                fv = float(raw_v)
                if not math.isfinite(fv):
                    return prof, [], [], ERR_NON_FINITE
                if fv <= 0.0:
                    return prof, [], [], ERR_SCHEMA_OR_DECK

                bit = sp_to_bit.get(name)
                if bit is None:
                    if next_sp_idx >= 63:
                        raise ValidationError("BatchDeckVerifier supports at most 62 named liquids")
                    bit = 1 << next_sp_idx
                    sp_to_bit[name] = bit
                    next_sp_idx += 1

                for ref in wells:
                    if ref in owner:
                        return prof, [], [], ERR_SCHEMA_OR_DECK
                    owner.add(ref)
                    item = deck[ref.labware]
                    w_idx = item.spec.well_to_idx[ref.well]
                    if fv > item.spec.well_capacities[w_idx] + VOLUME_TOLERANCE:
                        return prof, [], [], ERR_WELL_OVERFILL
                    init_liqs.append((alias_to_slot[ref.labware], w_idx, fv, bit))
                    if lc is not None:
                        well_liquid_classes[ref] = lc

        raw_steps = data_dict.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            return prof, init_liqs, [], ERR_SCHEMA_OR_DECK

        ops: list[_MicroOp] = []
        has_tip: dict[str, bool] = {m: False for m in pipettes}
        tip_budget_ub: dict[str, int] = {
            m: sum(int(prof.rack_capacities[alias_to_slot[r]]) for r in pc.tip_racks)
            for m, pc in pipettes.items()
        }
        halted_early = False

        def _mount_idx(m: str) -> int:
            return 0 if m == "left" else 1

        def _consume_ub(m: str, pickups: int) -> bool:
            nonlocal halted_early
            tip_budget_ub[m] -= pickups * pipettes[m].spec.channels
            if tip_budget_ub[m] < 0:
                halted_early = True
                return True
            return False

        def _ensure_no_tip(m: str) -> None:
            if has_tip[m]:
                ops.append((OP_DROP_TIP, _mount_idx(m), 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))
                has_tip[m] = False

        def _ensure_has_tip(m: str) -> bool:
            if not has_tip[m]:
                ops.append(
                    (
                        OP_CONSUME_TIPS,
                        _mount_idx(m),
                        0,
                        0,
                        1,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        1,
                        _FLAG_RESET_TIP_SP | _FLAG_NEXT_HAS_TIP,
                    )
                )
                has_tip[m] = True
                return _consume_ub(m, 1)
            return False

        def _emit_bounds_fail(
            m_idx: int,
            vol_v: float,
            ag_v: float = 0.0,
            disp_v: float = 0.0,
            *,
            is_dist: bool = False,
        ) -> None:
            fl = _FLAG_IS_DISTRIBUTE if is_dist else 0
            ops.append((OP_CHECK_BOUNDS, m_idx, 0, 0, 1, 1.0, vol_v, ag_v, disp_v, 0, fl))

        def _select_pip(params: dict[str, Any]) -> PipetteConfig:
            m = params.get("pipette")
            if m is None:
                if len(pipettes) == 1:
                    return next(iter(pipettes.values()))
                raise ValidationError("Ambiguous pipette mount")
            if m not in pipettes:
                raise ValidationError(f"Unknown mount '{m}'")
            return pipettes[m]

        def _emit_transfer_op(
            pip: PipetteConfig,
            srcs: list[WellRef],
            dsts: list[WellRef],
            vol: float,
            new_tip: str,
            mix_after: tuple[int, float] | None,
            disp_pos: str,
            air_gap_ul: float,
            allow_contam: bool,
        ) -> None:
            m_idx = _mount_idx(pip.mount)
            ch = pip.spec.channels
            stroke_groups = plan_transfer_strokes(
                vol, pip.spec.max_volume, pip.effective_max_volume, air_gap=air_gap_ul
            )
            for grp in stroke_groups:
                for s_vol in grp:
                    if s_vol < pip.spec.min_volume - VOLUME_TOLERANCE:
                        _emit_bounds_fail(m_idx, s_vol, air_gap_ul)
                        return

            if len(srcs) == 1 and len(dsts) > 1:
                srcs = srcs * len(dsts)
            elif len(dsts) == 1 and len(srcs) > 1:
                dsts = dsts * len(srcs)

            if new_tip == "never":
                if _ensure_has_tip(pip.mount):
                    return
            elif new_tip == "once":
                _ensure_no_tip(pip.mount)
                ops.append(
                    (
                        OP_CONSUME_TIPS,
                        m_idx,
                        0,
                        0,
                        1,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        1,
                        _FLAG_RESET_TIP_SP,
                    )
                )
                if _consume_ub(pip.mount, 1):
                    return
            else:
                _ensure_no_tip(pip.mount)
                req_pickups = len(srcs) * len(stroke_groups)
                ops.append(
                    (
                        OP_CONSUME_TIPS,
                        m_idx,
                        0,
                        0,
                        1,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        req_pickups,
                        _FLAG_RESET_TIP_SP,
                    )
                )
                if _consume_ub(pip.mount, req_pickups):
                    return

            base_flag = _FLAG_ALLOW_CONTAM if allow_contam else 0
            disp_flag = base_flag | (_FLAG_DISP_TOP if disp_pos == "top" else 0)

            for src_ref, dst_ref in zip(srcs, dsts):
                s_slot, s_well, s_lanes, s_mult = _resolve_well_lane_spec(
                    src_ref, deck, alias_to_slot, ch
                )
                d_slot, d_well, d_lanes, d_mult = _resolve_well_lane_spec(
                    dst_ref, deck, alias_to_slot, ch
                )
                first_stroke_of_pair = True
                for grp in stroke_groups:
                    if new_tip == "always":
                        ops.append((OP_RESET_TIP_SPECIES, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))
                    for s_vol in grp:
                        asp_fl = base_flag | (_FLAG_LATCH_SRC if first_stroke_of_pair else 0)
                        first_stroke_of_pair = False
                        ops.append(
                            (
                                OP_ASPIRATE,
                                m_idx,
                                s_slot,
                                s_well,
                                s_lanes,
                                s_mult,
                                s_vol,
                                air_gap_ul,
                                s_vol,
                                0,
                                asp_fl,
                            )
                        )
                        ops.append(
                            (
                                OP_DISPENSE,
                                m_idx,
                                d_slot,
                                d_well,
                                d_lanes,
                                d_mult,
                                s_vol,
                                0.0,
                                0.0,
                                0,
                                disp_flag | _FLAG_CLEAR_TIP_VOL,
                            )
                        )
                        if mix_after is not None:
                            ops.append(
                                (
                                    OP_MIX,
                                    m_idx,
                                    d_slot,
                                    d_well,
                                    d_lanes,
                                    d_mult,
                                    mix_after[1],
                                    0.0,
                                    0.0,
                                    mix_after[0],
                                    base_flag,
                                )
                            )
                    if new_tip == "always":
                        ops.append((OP_RESET_TIP_SPECIES, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))
            if new_tip == "once":
                ops.append((OP_DROP_TIP, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))

        def _emit_distribute_op(
            pip: PipetteConfig,
            src_ref: WellRef,
            dsts: list[WellRef],
            vol: float,
            new_tip: str,
            eff_disp: float,
            disp_pos: str,
            air_gap_ul: float,
            allow_contam: bool,
        ) -> None:
            m_idx = _mount_idx(pip.mount)
            ch = pip.spec.channels
            chunks = plan_distribute_chunks(
                len(dsts), vol, pip.effective_max_volume, eff_disp, air_gap=air_gap_ul
            )
            total_asp = vol * len(dsts) + eff_disp * len(chunks)
            s_slot, s_well, s_lanes, s_mult = _resolve_well_lane_spec(
                src_ref, deck, alias_to_slot, ch
            )

            if new_tip == "never":
                _ensure_has_tip(pip.mount)
            else:
                _ensure_no_tip(pip.mount)
                ops.append(
                    (
                        OP_CONSUME_TIPS,
                        m_idx,
                        0,
                        0,
                        1,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        1,
                        _FLAG_RESET_TIP_SP,
                    )
                )

            base_flag = _FLAG_ALLOW_CONTAM if allow_contam else 0
            disp_flag = base_flag | (_FLAG_DISP_TOP if disp_pos == "top" else 0)
            idx_d = 0
            for c_idx, chunk_len in enumerate(chunks):
                chunk_dsts = dsts[idx_d : idx_d + chunk_len]
                chunk_asp = vol * chunk_len + eff_disp
                req_src = total_asp if c_idx == 0 else chunk_asp
                asp_fl = base_flag | (
                    (_FLAG_LATCH_SRC | _FLAG_PRECHECK_SRC_FIRST) if c_idx == 0 else 0
                )
                ops.append(
                    (
                        OP_ASPIRATE,
                        m_idx,
                        s_slot,
                        s_well,
                        s_lanes,
                        s_mult,
                        chunk_asp,
                        air_gap_ul,
                        req_src,
                        0,
                        asp_fl,
                    )
                )
                for j_d, d_ref in enumerate(chunk_dsts):
                    d_slot, d_well, d_lanes, d_mult = _resolve_well_lane_spec(
                        d_ref, deck, alias_to_slot, ch
                    )
                    last_in_chunk = j_d == len(chunk_dsts) - 1
                    d_fl = disp_flag | (_FLAG_CLEAR_TIP_VOL if last_in_chunk else 0)
                    ops.append(
                        (
                            OP_DISPENSE,
                            m_idx,
                            d_slot,
                            d_well,
                            d_lanes,
                            d_mult,
                            vol,
                            0.0,
                            0.0,
                            0,
                            d_fl,
                        )
                    )
                idx_d += chunk_len
            if new_tip == "once":
                ops.append((OP_DROP_TIP, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))

        def _emit_discard_op(
            pip: PipetteConfig,
            srcs: list[WellRef],
            flat_strokes: tuple[float, ...],
            new_tip: str,
            allow_contam: bool,
        ) -> None:
            m_idx = _mount_idx(pip.mount)
            ch = pip.spec.channels
            base_flag = (_FLAG_ALLOW_CONTAM if allow_contam else 0) | _FLAG_CLEAR_TIP_VOL
            if new_tip == "never":
                _ensure_has_tip(pip.mount)
                for s_ref in srcs:
                    s_slot, s_well, s_lanes, s_mult = _resolve_well_lane_spec(
                        s_ref, deck, alias_to_slot, ch
                    )
                    for sv in flat_strokes:
                        ops.append(
                            (OP_ASPIRATE, m_idx, s_slot, s_well, s_lanes, s_mult, sv, 0.0, sv, 0, base_flag)
                        )
            elif new_tip == "once":
                _ensure_no_tip(pip.mount)
                ops.append(
                    (OP_CONSUME_TIPS, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 1, _FLAG_RESET_TIP_SP)
                )
                for s_ref in srcs:
                    s_slot, s_well, s_lanes, s_mult = _resolve_well_lane_spec(
                        s_ref, deck, alias_to_slot, ch
                    )
                    for sv in flat_strokes:
                        ops.append(
                            (OP_ASPIRATE, m_idx, s_slot, s_well, s_lanes, s_mult, sv, 0.0, sv, 0, base_flag)
                        )
                ops.append((OP_DROP_TIP, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))
            else:
                _ensure_no_tip(pip.mount)
                for s_ref in srcs:
                    s_slot, s_well, s_lanes, s_mult = _resolve_well_lane_spec(
                        s_ref, deck, alias_to_slot, ch
                    )
                    ops.append(
                        (OP_CONSUME_TIPS, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 1, _FLAG_RESET_TIP_SP)
                    )
                    for sv in flat_strokes:
                        ops.append(
                            (OP_ASPIRATE, m_idx, s_slot, s_well, s_lanes, s_mult, sv, 0.0, sv, 0, base_flag)
                        )
                    ops.append((OP_DROP_TIP, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))

        try:
            for idx, raw_step in enumerate(raw_steps, start=1):
                if halted_early:
                    break
                kind, params = _extract_step(raw_step, idx)
                if kind not in _STEP_ALLOWED_KEYS:
                    return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                _check_allowed_keys(params, _STEP_ALLOWED_KEYS[kind], f"Step {idx} ({kind})")
                step_allow_contam = proto_allow_contam or _parse_bool(
                    params.get("allow_contamination"), f"Step {idx} allow_contamination"
                )

                if kind == "comment":
                    continue
                if kind == "delay":
                    for dk in ("seconds", "minutes"):
                        dv = params.get(dk)
                        if dv is not None and _is_raw_number(dv) and not math.isfinite(float(dv)):
                            return prof, init_liqs, ops, ERR_NON_FINITE
                    _parse_duration_params(params, "delay", idx)
                    continue
                if kind == "pause":
                    has_dur = (
                        params.get("seconds") is not None or params.get("minutes") is not None
                    )
                    has_msg = params.get("message") is not None or params.get("msg") is not None
                    if has_dur and has_msg:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    if has_dur:
                        for dk in ("seconds", "minutes"):
                            dv = params.get(dk)
                            if dv is not None and _is_raw_number(dv) and not math.isfinite(float(dv)):
                                return prof, init_liqs, ops, ERR_NON_FINITE
                        _parse_duration_params(params, "pause", idx)
                    continue

                if kind == "transfer":
                    pip = _select_pip(params)
                    m_idx = _mount_idx(pip.mount)
                    well_order = str(params.get("well_order", "row"))
                    multi_asp = _parse_bool(params.get("multi_aspirate"), "multi_aspirate")
                    disp_pos = _parse_dispense_position(
                        params.get("dispense_position"), "dispense_position"
                    )
                    raw_src = params.get("src", params.get("source"))
                    raw_dst = params.get("dst", params.get("dest", params.get("destination")))
                    if raw_src is None or raw_dst is None:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    src = resolve_well_refs(raw_src, deck, well_order=well_order)
                    dst = resolve_well_refs(raw_dst, deck, well_order=well_order)
                    for r_w in src + dst:
                        _resolve_well_lane_spec(r_w, deck, alias_to_slot, pip.spec.channels)
                    if len(src) > 1 and len(dst) > 1 and len(src) != len(dst):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK

                    raw_v = params.get("volume")
                    if not _is_raw_number(raw_v):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    f_vol = float(raw_v)
                    if not math.isfinite(f_vol) or f_vol <= 0.0:
                        _emit_bounds_fail(m_idx, f_vol)
                        break

                    rheo, rheo_err = _resolve_rheo_for_batch(
                        params,
                        pip,
                        f_vol,
                        source_wells=src,
                        deck=deck,
                        well_liquid_classes=well_liquid_classes,
                    )
                    if rheo_err != ERR_OK:
                        if rheo_err == ERR_NON_FINITE:
                            _emit_bounds_fail(m_idx, float("nan"))
                        else:
                            _emit_bounds_fail(m_idx, f_vol, pip.effective_max_volume)
                        break

                    ag_ul = rheo.air_gap_ul if rheo is not None else 0.0
                    if (
                        rheo is not None
                        and params.get("air_gap") is None
                        and not multi_asp
                        and ag_ul > 0.0
                        and f_vol + ag_ul > pip.effective_max_volume + VOLUME_TOLERANCE
                        and f_vol <= pip.effective_max_volume - 1.0
                    ):
                        ag_ul = round(max(1.0, pip.effective_max_volume - f_vol), 2)

                    new_tip = params.get("new_tip", "once")
                    if new_tip not in _VALID_NEW_TIP:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK

                    max_stroke = pip.effective_max_volume - ag_ul
                    if (
                        max_stroke <= 0.0
                        or f_vol < pip.spec.min_volume - VOLUME_TOLERANCE
                        or (not multi_asp and f_vol > max_stroke + VOLUME_TOLERANCE)
                    ):
                        _emit_bounds_fail(m_idx, f_vol, ag_ul)
                        break

                    mix_after: tuple[int, float] | None = None
                    if params.get("mix_after") is not None:
                        ma = params["mix_after"]
                        if isinstance(ma, dict):
                            _check_allowed_keys(ma, _MIX_AFTER_KEYS, "mix_after")
                            reps_raw = ma.get("reps", ma.get("repetitions"))
                            mv_raw = ma.get("volume")
                        elif isinstance(ma, (list, tuple)) and len(ma) == 2:
                            reps_raw, mv_raw = ma
                        else:
                            return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                        if isinstance(reps_raw, float) and not math.isfinite(reps_raw):
                            _emit_bounds_fail(m_idx, float("nan"))
                            break
                        reps = _finite_int(reps_raw, "mix_after reps", min_value=1)
                        if not _is_raw_number(mv_raw):
                            return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                        mv_f = float(mv_raw)
                        if (
                            not math.isfinite(mv_f)
                            or mv_f < pip.spec.min_volume - VOLUME_TOLERANCE
                            or mv_f > pip.effective_max_volume + VOLUME_TOLERANCE
                        ):
                            _emit_bounds_fail(m_idx, mv_f)
                            break
                        mix_after = (reps, mv_f)

                    _emit_transfer_op(
                        pip,
                        src,
                        dst,
                        f_vol,
                        new_tip,
                        mix_after,
                        disp_pos,
                        ag_ul,
                        step_allow_contam,
                    )

                elif kind == "distribute":
                    pip = _select_pip(params)
                    m_idx = _mount_idx(pip.mount)
                    well_order = str(params.get("well_order", "row"))
                    disp_pos = _parse_dispense_position(
                        params.get("dispense_position"), "dispense_position"
                    )
                    raw_src = params.get("src", params.get("source"))
                    raw_dst = params.get("dst", params.get("dest", params.get("destination")))
                    if raw_src is None or raw_dst is None:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    src = resolve_well_refs(raw_src, deck, well_order=well_order)
                    if len(src) != 1:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    dst = resolve_well_refs(raw_dst, deck, well_order=well_order)
                    for r_w in src + dst:
                        _resolve_well_lane_spec(r_w, deck, alias_to_slot, pip.spec.channels)

                    raw_v = params.get("volume")
                    if not _is_raw_number(raw_v):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    f_vol = float(raw_v)
                    if (
                        not math.isfinite(f_vol)
                        or f_vol < pip.spec.min_volume - VOLUME_TOLERANCE
                        or f_vol > pip.effective_max_volume + VOLUME_TOLERANCE
                    ):
                        _emit_bounds_fail(m_idx, f_vol, is_dist=True)
                        break

                    new_tip = params.get("new_tip", "once")
                    if new_tip not in ("once", "never"):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK

                    eff_disp = pip.spec.min_volume
                    if params.get("disposal_volume") is not None:
                        raw_dv = params["disposal_volume"]
                        if not _is_raw_number(raw_dv):
                            return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                        eff_disp = float(raw_dv)
                        if not math.isfinite(eff_disp) or eff_disp < 0.0:
                            _emit_bounds_fail(m_idx, f_vol, 0.0, eff_disp, is_dist=True)
                            break

                    rheo, rheo_err = _resolve_rheo_for_batch(
                        params,
                        pip,
                        f_vol,
                        source_wells=src,
                        deck=deck,
                        well_liquid_classes=well_liquid_classes,
                    )
                    if rheo_err != ERR_OK:
                        _emit_bounds_fail(
                            m_idx,
                            float("nan") if rheo_err == ERR_NON_FINITE else f_vol,
                            pip.effective_max_volume,
                            eff_disp,
                            is_dist=True,
                        )
                        break
                    ag_ul = rheo.air_gap_ul if rheo is not None else 0.0
                    if (
                        rheo is not None
                        and params.get("air_gap") is None
                        and ag_ul > 0.0
                        and f_vol + eff_disp + ag_ul > pip.effective_max_volume + VOLUME_TOLERANCE
                        and f_vol + eff_disp <= pip.effective_max_volume - 1.0
                    ):
                        ag_ul = round(max(1.0, pip.effective_max_volume - f_vol - eff_disp), 2)

                    if f_vol + eff_disp + ag_ul > pip.effective_max_volume + VOLUME_TOLERANCE:
                        _emit_bounds_fail(m_idx, f_vol, ag_ul, eff_disp, is_dist=True)
                        break

                    _emit_distribute_op(
                        pip,
                        src[0],
                        dst,
                        f_vol,
                        new_tip,
                        eff_disp,
                        disp_pos,
                        ag_ul,
                        step_allow_contam,
                    )

                elif kind == "mix":
                    pip = _select_pip(params)
                    m_idx = _mount_idx(pip.mount)
                    well_order = str(params.get("well_order", "row"))
                    raw_w = params.get("well", params.get("wells"))
                    if raw_w is None:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    wells = resolve_well_refs(raw_w, deck, well_order=well_order)
                    for r_w in wells:
                        _resolve_well_lane_spec(r_w, deck, alias_to_slot, pip.spec.channels)
                    raw_v = params.get("volume")
                    if not _is_raw_number(raw_v):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    f_vol = float(raw_v)
                    if (
                        not math.isfinite(f_vol)
                        or f_vol < pip.spec.min_volume - VOLUME_TOLERANCE
                        or f_vol > pip.effective_max_volume + VOLUME_TOLERANCE
                    ):
                        _emit_bounds_fail(m_idx, f_vol)
                        break
                    reps_raw = params.get("reps", params.get("repetitions"))
                    if isinstance(reps_raw, float) and not math.isfinite(reps_raw):
                        _emit_bounds_fail(m_idx, float("nan"))
                        break
                    reps = _finite_int(reps_raw, "mix 'reps'", min_value=1)
                    new_tip = params.get("new_tip", "once")
                    if new_tip not in _VALID_NEW_TIP:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    _, rheo_err = _resolve_rheo_for_batch(
                        params,
                        pip,
                        f_vol,
                        source_wells=wells,
                        deck=deck,
                        well_liquid_classes=well_liquid_classes,
                        allow_air_gap=False,
                    )
                    if rheo_err != ERR_OK:
                        _emit_bounds_fail(
                            m_idx,
                            float("nan") if rheo_err == ERR_NON_FINITE else f_vol,
                            pip.effective_max_volume,
                        )
                        break

                    base_flag = _FLAG_ALLOW_CONTAM if step_allow_contam else 0
                    if new_tip == "never":
                        _ensure_has_tip(pip.mount)
                        for w_ref in wells:
                            ws, ww, wl, wm = _resolve_well_lane_spec(
                                w_ref, deck, alias_to_slot, pip.spec.channels
                            )
                            ops.append((OP_MIX, m_idx, ws, ww, wl, wm, f_vol, 0.0, 0.0, reps, base_flag))
                    elif new_tip == "once":
                        _ensure_no_tip(pip.mount)
                        ops.append(
                            (OP_CONSUME_TIPS, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 1, _FLAG_RESET_TIP_SP)
                        )
                        for w_ref in wells:
                            ws, ww, wl, wm = _resolve_well_lane_spec(
                                w_ref, deck, alias_to_slot, pip.spec.channels
                            )
                            ops.append((OP_MIX, m_idx, ws, ww, wl, wm, f_vol, 0.0, 0.0, reps, base_flag))
                        ops.append((OP_DROP_TIP, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))
                    else:
                        _ensure_no_tip(pip.mount)
                        for w_ref in wells:
                            ws, ww, wl, wm = _resolve_well_lane_spec(
                                w_ref, deck, alias_to_slot, pip.spec.channels
                            )
                            ops.append(
                                (OP_CONSUME_TIPS, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 1, _FLAG_RESET_TIP_SP)
                            )
                            ops.append((OP_MIX, m_idx, ws, ww, wl, wm, f_vol, 0.0, 0.0, reps, base_flag))
                            ops.append((OP_DROP_TIP, m_idx, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0))

                elif kind == "discard":
                    pip = _select_pip(params)
                    m_idx = _mount_idx(pip.mount)
                    well_order = str(params.get("well_order", "row"))
                    multi_asp = _parse_bool(params.get("multi_aspirate"), "multi_aspirate")
                    raw_src = params.get("src", params.get("source"))
                    if raw_src is None:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    srcs = resolve_well_refs(raw_src, deck, well_order=well_order)
                    for r_w in srcs:
                        _resolve_well_lane_spec(r_w, deck, alias_to_slot, pip.spec.channels)
                    raw_v = params.get("volume")
                    if not _is_raw_number(raw_v):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    f_vol = float(raw_v)
                    if (
                        not math.isfinite(f_vol)
                        or f_vol < pip.spec.min_volume - VOLUME_TOLERANCE
                        or (not multi_asp and f_vol > pip.effective_max_volume + VOLUME_TOLERANCE)
                    ):
                        _emit_bounds_fail(m_idx, f_vol)
                        break
                    d_groups = plan_transfer_strokes(
                        f_vol, pip.spec.max_volume, pip.effective_max_volume
                    )
                    flat_strokes = tuple(sv for g in d_groups for sv in g)
                    if any(sv < pip.spec.min_volume - VOLUME_TOLERANCE for sv in flat_strokes):
                        bad_sv = min(flat_strokes)
                        _emit_bounds_fail(m_idx, bad_sv)
                        break
                    new_tip = params.get("new_tip", "once")
                    if new_tip not in _VALID_NEW_TIP:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    _emit_discard_op(pip, srcs, flat_strokes, new_tip, step_allow_contam)

                elif kind == "dilution_series":
                    pip = _select_pip(params)
                    m_idx = _mount_idx(pip.mount)
                    multi_asp = _parse_bool(params.get("multi_aspirate"), "multi_aspirate")
                    raw_source = params.get("source", params.get("src"))
                    raw_diluent = params.get("diluent")
                    raw_first = params.get("first_well")
                    count_raw = params.get("n", params.get("count", params.get("wells")))
                    factor_raw = params.get("factor")
                    final_vol_raw = params.get("final_volume")
                    direction = params.get("direction", "row")
                    mix_reps_raw = params.get("mix_reps", 3)
                    precision_raw = params.get("precision", 2)

                    if raw_source is None or raw_diluent is None or raw_first is None:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    for maybe_num in (count_raw, factor_raw, final_vol_raw, mix_reps_raw, precision_raw):
                        if isinstance(maybe_num, float) and not math.isfinite(maybe_num):
                            _emit_bounds_fail(m_idx, float("nan"))
                            return prof, init_liqs, ops, ERR_OK
                    count = _finite_int(count_raw, "n", min_value=2)
                    factor = _finite_number(factor_raw, "factor")
                    if factor <= 1.0:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    mix_reps = _finite_int(mix_reps_raw, "mix_reps", min_value=1)
                    precision = _finite_int(precision_raw, "precision")
                    if not (0 <= precision <= 4):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK

                    src_refs = resolve_well_refs(raw_source, deck)
                    dil_refs = resolve_well_refs(raw_diluent, deck)
                    if len(src_refs) != 1 or len(dil_refs) != 1:
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    series_wells = resolve_serial_wells(
                        raw_first, count, deck, direction=str(direction)
                    )
                    for r_w in src_refs + dil_refs + series_wells:
                        _resolve_well_lane_spec(r_w, deck, alias_to_slot, pip.spec.channels)
                    if (
                        src_refs[0] == dil_refs[0]
                        or src_refs[0] in series_wells
                        or dil_refs[0] in series_wells
                    ):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK

                    if not _is_raw_number(final_vol_raw):
                        return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK
                    final_vol = float(final_vol_raw)
                    if (
                        not math.isfinite(final_vol)
                        or final_vol < pip.spec.min_volume - VOLUME_TOLERANCE
                        or final_vol > pip.effective_max_volume + VOLUME_TOLERANCE
                    ):
                        _emit_bounds_fail(m_idx, final_vol)
                        break
                    if final_vol + pip.spec.min_volume > pip.effective_max_volume + VOLUME_TOLERANCE:
                        _emit_bounds_fail(
                            m_idx, final_vol, 0.0, pip.spec.min_volume, is_dist=True
                        )
                        break

                    transfer_vol = round(final_vol / (factor - 1.0), precision)
                    initial_vol = round(final_vol + transfer_vol, precision)
                    _, rheo_err = _resolve_rheo_for_batch(
                        params,
                        pip,
                        transfer_vol if transfer_vol > 0 else final_vol,
                        source_wells=src_refs,
                        deck=deck,
                        well_liquid_classes=well_liquid_classes,
                        allow_air_gap=False,
                    )
                    if rheo_err != ERR_OK:
                        _emit_bounds_fail(
                            m_idx,
                            float("nan") if rheo_err == ERR_NON_FINITE else final_vol,
                            pip.effective_max_volume,
                        )
                        break

                    for check_v in (transfer_vol, initial_vol):
                        if (
                            check_v <= 0.0
                            or check_v < pip.spec.min_volume - VOLUME_TOLERANCE
                            or (not multi_asp and check_v > pip.effective_max_volume + VOLUME_TOLERANCE)
                        ):
                            _emit_bounds_fail(m_idx, check_v)
                            return prof, init_liqs, ops, ERR_OK
                        g_chk = plan_transfer_strokes(
                            check_v, pip.spec.max_volume, pip.effective_max_volume
                        )
                        flat_chk = [sv for g in g_chk for sv in g]
                        if any(sv < pip.spec.min_volume - VOLUME_TOLERANCE for sv in flat_chk):
                            _emit_bounds_fail(m_idx, min(flat_chk))
                            return prof, init_liqs, ops, ERR_OK

                    # Check initial_vol against series well capacities
                    for sw in series_wells:
                        sw_item = deck[sw.labware]
                        if pip.spec.channels == 1:
                            if initial_vol > sw_item.spec.max_volume_for(sw.well) + VOLUME_TOLERANCE:
                                return prof, init_liqs, ops, ERR_WELL_OVERFILL
                        else:
                            _, col = sw_item.spec.well_grid[sw.well]
                            for cw in sw_item.spec.col_wells[col]:
                                mult_c = pip.spec.channels if len(sw_item.spec.col_wells[col]) == 1 else 1
                                if initial_vol * mult_c > sw_item.spec.max_volume_for(cw) + VOLUME_TOLERANCE:
                                    return prof, init_liqs, ops, ERR_WELL_OVERFILL

                    discard_groups = plan_transfer_strokes(
                        transfer_vol, pip.spec.max_volume, pip.effective_max_volume
                    )
                    discard_flat = tuple(sv for g in discard_groups for sv in g)
                    mix_vol = max(pip.spec.min_volume, min(final_vol, pip.effective_max_volume))

                    _emit_distribute_op(
                        pip,
                        dil_refs[0],
                        series_wells[1:],
                        final_vol,
                        "once",
                        pip.spec.min_volume,
                        "bottom",
                        0.0,
                        step_allow_contam,
                    )
                    _emit_transfer_op(
                        pip,
                        [src_refs[0]],
                        [series_wells[0]],
                        initial_vol,
                        "once",
                        None,
                        "bottom",
                        0.0,
                        step_allow_contam,
                    )
                    if len(discard_flat) == 1:
                        _ensure_no_tip(pip.mount)
                        ops.append(
                            (
                                OP_CONSUME_TIPS,
                                m_idx,
                                0,
                                0,
                                1,
                                1.0,
                                0.0,
                                0.0,
                                0.0,
                                1,
                                _FLAG_RESET_TIP_SP | _FLAG_NEXT_HAS_TIP,
                            )
                        )
                        has_tip[pip.mount] = True
                        for s_i in range(len(series_wells) - 1):
                            _emit_transfer_op(
                                pip,
                                [series_wells[s_i]],
                                [series_wells[s_i + 1]],
                                transfer_vol,
                                "never",
                                (mix_reps, mix_vol),
                                "bottom",
                                0.0,
                                step_allow_contam,
                            )
                        _emit_discard_op(
                            pip, [series_wells[-1]], discard_flat, "never", step_allow_contam
                        )
                        _ensure_no_tip(pip.mount)
                    else:
                        for s_i in range(len(series_wells) - 1):
                            _emit_transfer_op(
                                pip,
                                [series_wells[s_i]],
                                [series_wells[s_i + 1]],
                                transfer_vol,
                                "always",
                                (mix_reps, mix_vol),
                                "bottom",
                                0.0,
                                step_allow_contam,
                            )
                        _emit_discard_op(
                            pip, [series_wells[-1]], discard_flat, "once", step_allow_contam
                        )

            if not halted_early:
                for m_name in sorted(pipettes):
                    _ensure_no_tip(m_name)
        except ValidationError:
            return prof, init_liqs, ops, ERR_SCHEMA_OR_DECK

        return prof, init_liqs, ops, ERR_OK

    def _pack_encoded(
        self,
        encoded: Sequence[
            tuple[
                _CachedDeckProfile | None,
                list[tuple[int, int, float, int]],
                list[_MicroOp],
                int,
            ]
        ],
    ) -> BatchProtocolProgram:
        b_size = len(encoded)
        n_wells = 96
        max_t = 0
        for prof, _, ops, pre_err in encoded:
            if prof is not None and prof.max_wells > n_wells:
                n_wells = 384
            if pre_err == ERR_OK and len(ops) > max_t:
                max_t = len(ops)

        init_vols = np.zeros((b_size, MAX_DECK_SLOTS, n_wells), dtype=np.float64)
        well_caps = np.zeros((b_size, MAX_DECK_SLOTS, n_wells), dtype=np.float64)
        init_sp = np.zeros((b_size, MAX_DECK_SLOTS, n_wells), dtype=np.int64)
        rack_caps = np.zeros((b_size, MAX_DECK_SLOTS), dtype=np.int64)
        pip_min = np.zeros((b_size, 2), dtype=np.float64)
        pip_max = np.zeros((b_size, 2), dtype=np.float64)
        pip_eff = np.zeros((b_size, 2), dtype=np.float64)
        pip_ch = np.ones((b_size, 2), dtype=np.int64)
        pip_rk = np.full((b_size, 2, MAX_PIPETTE_RACKS), -1, dtype=np.int64)
        pre_err_arr = np.zeros(b_size, dtype=np.int32)

        _noop_tuple: _MicroOp = (0, 0, 0, 0, 1, 1.0, 0.0, 0.0, 0.0, 0, 0)
        padded_ops: list[list[_MicroOp]] = []

        for b_idx, (prof, init_liqs, ops, pre_err) in enumerate(encoded):
            pre_err_arr[b_idx] = pre_err
            if prof is not None:
                if n_wells == 96:
                    well_caps[b_idx] = prof.capacities_96
                elif prof.capacities_384 is not None:
                    well_caps[b_idx] = prof.capacities_384
                else:
                    well_caps[b_idx, :, :96] = prof.capacities_96

                rack_caps[b_idx] = prof.rack_capacities
                pip_min[b_idx] = prof.pip_min_vol
                pip_max[b_idx] = prof.pip_max_vol
                pip_eff[b_idx] = prof.pip_eff_max_vol
                pip_ch[b_idx] = prof.pip_channels
                pip_rk[b_idx] = prof.pip_racks

                for s_i, w_i, v_f, sp_bit in init_liqs:
                    init_vols[b_idx, s_i, w_i] = v_f
                    init_sp[b_idx, s_i, w_i] = sp_bit

            if pre_err != ERR_OK or not ops:
                if max_t > 0:
                    padded_ops.append([_noop_tuple] * max_t)
            else:
                rem_pad = max_t - len(ops)
                padded_ops.append(ops + ([_noop_tuple] * rem_pad) if rem_pad > 0 else ops)

        step_present = [0] * max_t
        step_lanes = [1] * max_t
        if max_t > 0:
            packed = np.array(padded_ops, dtype=np.float64).transpose(1, 0, 2)
            op_code = np.ascontiguousarray(packed[:, :, 0], dtype=np.uint8)
            op_mount = np.ascontiguousarray(packed[:, :, 1], dtype=np.int64)
            op_slot = np.ascontiguousarray(packed[:, :, 2], dtype=np.int64)
            op_well = np.ascontiguousarray(packed[:, :, 3], dtype=np.int64)
            op_lanes = np.ascontiguousarray(packed[:, :, 4], dtype=np.int64)
            op_mult = np.ascontiguousarray(packed[:, :, 5], dtype=np.float64)
            op_vol = np.ascontiguousarray(packed[:, :, 6], dtype=np.float64)
            op_aux = np.ascontiguousarray(packed[:, :, 7], dtype=np.float64)
            op_disp = np.ascontiguousarray(packed[:, :, 8], dtype=np.float64)
            op_iarg = np.ascontiguousarray(packed[:, :, 9], dtype=np.int64)
            op_flags = np.ascontiguousarray(packed[:, :, 10], dtype=np.uint8)
            for t_idx in range(max_t):
                codes_row = op_code[t_idx]
                p_mask = 0
                for c_val in range(1, 8):
                    if np.any(codes_row == c_val):
                        p_mask |= 1 << c_val
                step_present[t_idx] = p_mask
                step_lanes[t_idx] = int(op_lanes[t_idx].max())
        else:
            op_code = np.zeros((0, b_size), dtype=np.uint8)
            op_mount = np.zeros((0, b_size), dtype=np.int64)
            op_slot = np.zeros((0, b_size), dtype=np.int64)
            op_well = np.zeros((0, b_size), dtype=np.int64)
            op_lanes = np.ones((0, b_size), dtype=np.int64)
            op_mult = np.ones((0, b_size), dtype=np.float64)
            op_vol = np.zeros((0, b_size), dtype=np.float64)
            op_aux = np.zeros((0, b_size), dtype=np.float64)
            op_disp = np.zeros((0, b_size), dtype=np.float64)
            op_iarg = np.zeros((0, b_size), dtype=np.int64)
            op_flags = np.zeros((0, b_size), dtype=np.uint8)

        return BatchProtocolProgram(
            batch_size=b_size,
            n_slots=MAX_DECK_SLOTS,
            n_wells=n_wells,
            max_steps=max_t,
            init_volumes_ul=init_vols,
            well_capacities_ul=well_caps,
            init_species_mask=init_sp,
            rack_capacities=rack_caps,
            pip_min_vol_ul=pip_min,
            pip_max_vol_ul=pip_max,
            pip_eff_max_vol_ul=pip_eff,
            pip_channels=pip_ch,
            pip_racks=pip_rk,
            pre_error_code=pre_err_arr,
            op_code=op_code,
            op_mount=op_mount,
            op_slot=op_slot,
            op_well=op_well,
            op_lanes=op_lanes,
            op_mult=op_mult,
            op_vol_ul=op_vol,
            op_aux_ul=op_aux,
            op_disp_ul=op_disp,
            op_int_arg=op_iarg,
            op_flags=op_flags,
            step_ops_present=tuple(step_present),
            step_max_lanes=tuple(step_lanes),
        )

    def encode(self, protocols: Sequence[Mapping[str, Any]]) -> BatchProtocolProgram:
        """Pack `B` declarative protocols into contiguous `[T_max, B]` and `[B, N_slots, N_wells]` arrays."""
        if not protocols:
            raise ValueError("protocols batch must be non-empty")
        encoded = [self._encode_single(p) for p in protocols]
        return self._pack_encoded(encoded)

    def encode_bucketed(
        self,
        protocols: Sequence[Mapping[str, Any]],
        *,
        bucket_size: int | None = None,
    ) -> BatchBucketedProgram:
        """Length-sort and pack `B` protocols into tight mini-batch buckets (zero tail-padding waste)."""
        n_total = len(protocols)
        if n_total == 0:
            raise ValueError("protocols batch must be non-empty")
        eff_bucket = min(self.chunk_size, 1024) if bucket_size is None else max(1, bucket_size)
        encoded = [self._encode_single(p) for p in protocols]
        lengths = np.array(
            [len(ops) if pre_err == ERR_OK else 0 for _, _, ops, pre_err in encoded],
            dtype=np.int64,
        )
        order = np.argsort(lengths, kind="stable")
        inv_order = np.empty(n_total, dtype=np.int64)
        inv_order[order] = np.arange(n_total, dtype=np.int64)

        buckets: list[BatchProtocolProgram] = []
        b_orders: list[NDArray[np.int64]] = []
        for start in range(0, n_total, eff_bucket):
            sub_idx = order[start : start + eff_bucket]
            b_orders.append(sub_idx)
            buckets.append(self._pack_encoded([encoded[int(i)] for i in sub_idx]))
        return BatchBucketedProgram(
            total_size=n_total,
            buckets=tuple(buckets),
            bucket_orders=tuple(b_orders),
            inv_order=inv_order,
        )

    def verify_program(
        self, program: BatchProtocolProgram, *, verdicts_only: bool = False
    ) -> BatchVerifyResult:
        """Execute vectorized state transitions on a pre-encoded `BatchProtocolProgram`."""
        if self.backend == "torch":
            return self._exec_torch(program, verdicts_only=verdicts_only)
        return self._exec_numpy(program, verdicts_only=verdicts_only)

    def verify_bucketed(
        self, bucketed: BatchBucketedProgram, *, verdicts_only: bool = False
    ) -> BatchVerifyResult:
        """Execute all length-sorted buckets and scatter results back to original protocol order."""
        n_tot = bucketed.total_size
        if verdicts_only:
            out_ok = np.empty(n_tot, dtype=np.bool_)
            out_err = np.empty(n_tot, dtype=np.int32)
            out_tips = np.empty((n_tot, 2), dtype=np.int64)
            b_label = "numpy"
            for b_prog, b_ord in zip(bucketed.buckets, bucketed.bucket_orders):
                r_sub = self.verify_program(b_prog, verdicts_only=True)
                b_label = r_sub.backend
                out_ok[b_ord] = r_sub.ok
                out_err[b_ord] = r_sub.error_codes
                out_tips[b_ord] = r_sub.tips_used_per_mount
            empty_f = np.empty((0, 0, 0), dtype=np.float64)
            empty_i = np.empty((0, 0, 0), dtype=np.int64)
            empty_u = np.empty((0, 0, 0), dtype=np.uint8)
            return BatchVerifyResult(
                ok=out_ok,
                error_codes=out_err,
                volumes_ul=empty_f,
                volumes_nl=empty_i,
                peak_volumes_ul=empty_f,
                tip_occupancy=empty_u,
                tips_used_per_mount=out_tips,
                well_species_mask=empty_i,
                backend=b_label,
                volume_mode=self.volume_mode,
            )

        max_w = max((bp.n_wells for bp in bucketed.buckets), default=96)
        out_ok = np.empty(n_tot, dtype=np.bool_)
        out_err = np.empty(n_tot, dtype=np.int32)
        out_tips = np.empty((n_tot, 2), dtype=np.int64)
        out_vul = np.zeros((n_tot, MAX_DECK_SLOTS, max_w), dtype=np.float64)
        out_vnl = np.zeros((n_tot, MAX_DECK_SLOTS, max_w), dtype=np.int64)
        out_pul = np.zeros((n_tot, MAX_DECK_SLOTS, max_w), dtype=np.float64)
        out_tocc = np.zeros((n_tot, MAX_DECK_SLOTS, max_w), dtype=np.uint8)
        out_sp = np.zeros((n_tot, MAX_DECK_SLOTS, max_w), dtype=np.int64)
        b_label = "numpy"

        for b_prog, b_ord in zip(bucketed.buckets, bucketed.bucket_orders):
            r_sub = self.verify_program(b_prog, verdicts_only=False)
            b_label = r_sub.backend
            w_sub = r_sub.volumes_ul.shape[2]
            out_ok[b_ord] = r_sub.ok
            out_err[b_ord] = r_sub.error_codes
            out_tips[b_ord] = r_sub.tips_used_per_mount
            out_vul[b_ord, :, :w_sub] = r_sub.volumes_ul
            out_vnl[b_ord, :, :w_sub] = r_sub.volumes_nl
            out_pul[b_ord, :, :w_sub] = r_sub.peak_volumes_ul
            out_tocc[b_ord, :, :w_sub] = r_sub.tip_occupancy
            out_sp[b_ord, :, :w_sub] = r_sub.well_species_mask

        return BatchVerifyResult(
            ok=out_ok,
            error_codes=out_err,
            volumes_ul=out_vul,
            volumes_nl=out_vnl,
            peak_volumes_ul=out_pul,
            tip_occupancy=out_tocc,
            tips_used_per_mount=out_tips,
            well_species_mask=out_sp,
            backend=b_label,
            volume_mode=self.volume_mode,
        )

    def verify_batch(
        self,
        protocols: Sequence[Mapping[str, Any]],
        *,
        verdicts_only: bool = False,
        expectations: Sequence[FinalStateExpectation | None] | None = None,
    ) -> BatchVerifyResult:
        """Encode and verify `B` protocols using length-sorted cache-friendly buckets.

        `expectations[b]` is an environment-owned final-state expectation for protocol `b`
        (or None). Protocols that pass every other check but end in a different final state
        are marked `final_state_mismatch`, mirroring `compile_protocol(..., expect=...)`.
        """
        n_total = len(protocols)
        if n_total == 0:
            raise ValueError("protocols batch must be non-empty")
        if expectations is not None and len(expectations) != n_total:
            raise ValueError("expectations must have one entry (or None) per protocol")
        need_state = verdicts_only and expectations is not None
        if n_total <= 256:
            result = self.verify_program(
                self.encode(protocols), verdicts_only=verdicts_only and not need_state
            )
        else:
            result = self.verify_bucketed(
                self.encode_bucketed(protocols), verdicts_only=verdicts_only and not need_state
            )
        if expectations is None:
            return result
        return self.apply_final_state_expectations(protocols, result, expectations)

    def apply_final_state_expectations(
        self,
        protocols: Sequence[Mapping[str, Any]],
        result: BatchVerifyResult,
        expectations: Sequence[FinalStateExpectation | None],
    ) -> BatchVerifyResult:
        """Deny protocols whose final `[slot, well]` volumes or species differ from `expect`."""
        ok = result.ok.copy()
        err = result.error_codes.copy()
        for b, expect in enumerate(expectations):
            if expect is None or not ok[b]:
                continue
            if not self._final_state_matches(protocols[b], result, b, expect):
                ok[b] = False
                err[b] = ERR_FINAL_STATE_MISMATCH
        return replace(result, ok=ok, error_codes=err)

    def _final_state_matches(
        self,
        data: Mapping[str, Any],
        result: BatchVerifyResult,
        b: int,
        expect: FinalStateExpectation,
    ) -> bool:
        data_dict = data if isinstance(data, dict) else dict(data)
        robot_type, _api, trash_slot = _resolve_robot_and_api_level(
            data_dict, data_dict.get("metadata") or {}
        )
        prof = self._get_deck_profile(
            robot_type, trash_slot, data_dict.get("deck"), data_dict.get("pipettes")
        )
        for alias, load_name in expect.labware.items():
            item = prof.deck.get(alias)
            if item is None or item.load_name != load_name:
                return False
        # Species bit `i` is the i-th distinct liquid name (bit 0 = '<unlabeled>'), as in encode.
        names = ["<unlabeled>"]
        for name in data_dict.get("liquids") or {}:
            if name not in names:
                names.append(name)

        def decode(mask: int) -> frozenset[str]:
            return frozenset(n for i, n in enumerate(names) if mask & (1 << i))

        vols = result.volumes_ul[b]
        masks = result.well_species_mask[b]
        seen: set[tuple[int, int]] = set()
        for key, want in expect.wells.items():
            alias, _, well = key.partition(":")
            item = prof.deck.get(alias)
            if item is None or item.spec.is_tiprack or well not in item.spec.well_to_idx:
                return False
            s_idx, w_idx = prof.alias_to_slot_idx[alias], item.spec.well_to_idx[well]
            seen.add((s_idx, w_idx))
            if abs(float(vols[s_idx, w_idx]) - want.volume_ul) > VOLUME_TOLERANCE:
                return False
            if decode(int(masks[s_idx, w_idx])) != want.species:
                return False
        if expect.mode == "full":
            for alias, item in prof.deck.items():
                if item.spec.is_tiprack:
                    continue
                s_idx = prof.alias_to_slot_idx[alias]
                for w_idx in range(len(item.spec.wells)):
                    if (s_idx, w_idx) in seen:
                        continue
                    if float(vols[s_idx, w_idx]) > VOLUME_TOLERANCE or int(masks[s_idx, w_idx]):
                        return False
        return True

    def _exec_numpy(
        self, prog: BatchProtocolProgram, *, verdicts_only: bool = False
    ) -> BatchVerifyResult:
        B = prog.batch_size
        S = prog.n_slots
        W = prog.n_wells
        SW = S * W
        use_nl = self.volume_mode == "int64_nl" and _program_is_nl_exact(prog)
        check_contam = self.check_contamination

        err_code: NDArray[np.int32] = prog.pre_error_code.copy()
        vols_nl_1d: NDArray[np.int64] = (
            np.rint(prog.init_volumes_ul * NL_PER_UL).astype(np.int64).reshape(-1)
            if use_nl
            else np.empty(0, dtype=np.int64)
        )
        caps_nl_1d: NDArray[np.int64] = (
            np.rint(prog.well_capacities_ul * NL_PER_UL).astype(np.int64).reshape(-1)
            if use_nl
            else np.empty(0, dtype=np.int64)
        )
        peaks_nl_1d: NDArray[np.int64] = vols_nl_1d.copy() if use_nl else np.empty(0, dtype=np.int64)

        vols_f_1d: NDArray[np.float64] = (
            prog.init_volumes_ul.copy().reshape(-1)
            if not use_nl
            else np.empty(0, dtype=np.float64)
        )
        caps_f_1d: NDArray[np.float64] = (
            prog.well_capacities_ul.reshape(-1)
            if not use_nl
            else np.empty(0, dtype=np.float64)
        )
        peaks_f_1d: NDArray[np.float64] = (
            vols_f_1d.copy() if not use_nl else np.empty(0, dtype=np.float64)
        )

        sp_1d: NDArray[np.int64] = prog.init_species_mask.copy().reshape(-1)
        tip_sp = np.zeros((B, 2), dtype=np.int64)
        latched_src_sp = np.zeros(B, dtype=np.int64)

        rack_rem = prog.rack_capacities.copy()
        pip_tips_used = np.zeros((B, 2), dtype=np.int64)
        pip_has_tip = np.zeros((B, 2), dtype=np.bool_)
        pip_in_tip_ul = np.zeros((B, 2), dtype=np.float64)

        for t in range(prog.max_steps):
            present = prog.step_ops_present[t]
            if present == 0:
                continue
            codes_t = prog.op_code[t]
            mounts_t = prog.op_mount[t]
            flags_t = prog.op_flags[t]
            alive = err_code == ERR_OK
            if not alive.any():
                break

            # 1. OP_CHECK_BOUNDS (sparse active compaction)
            if (present >> OP_CHECK_BOUNDS) & 1:
                idx = np.flatnonzero(alive & (codes_t == OP_CHECK_BOUNDS))
                if idx.size > 0:
                    m_sub = mounts_t[idx]
                    vol_t = prog.op_vol_ul[t, idx]
                    ag_t = prog.op_aux_ul[t, idx]
                    disp_t = prog.op_disp_ul[t, idx]
                    is_dist = (flags_t[idx] & _FLAG_IS_DISTRIBUTE) != 0
                    min_v = prog.pip_min_vol_ul[idx, m_sub]
                    eff_v = prog.pip_eff_max_vol_ul[idx, m_sub]

                    sub_err = np.zeros(idx.size, dtype=np.int32)
                    bad_nan = ~np.isfinite(vol_t) | ~np.isfinite(ag_t) | ~np.isfinite(disp_t)
                    sub_err = np.where(bad_nan, ERR_NON_FINITE, sub_err)

                    bad_hr_early = (sub_err == 0) & (
                        (ag_t < 0.0)
                        | (disp_t < 0.0)
                        | ((ag_t > 0.0) & (ag_t >= eff_v - VOLUME_TOLERANCE))
                    )
                    sub_err = np.where(bad_hr_early, ERR_HEADROOM_EXCEEDED, sub_err)

                    bad_bounds = (sub_err == 0) & (
                        (vol_t <= 0.0)
                        | (vol_t < min_v - VOLUME_TOLERANCE)
                        | (is_dist & (vol_t > eff_v + VOLUME_TOLERANCE))
                        | ((~is_dist) & (vol_t + ag_t > eff_v + VOLUME_TOLERANCE))
                    )
                    sub_err = np.where(bad_bounds, ERR_PIPETTE_VOLUME_BOUNDS, sub_err)

                    bad_dist_hr = (
                        (sub_err == 0) & is_dist & (vol_t + disp_t + ag_t > eff_v + VOLUME_TOLERANCE)
                    )
                    sub_err = np.where(bad_dist_hr, ERR_HEADROOM_EXCEEDED, sub_err)
                    err_code[idx] = sub_err
                    alive = err_code == ERR_OK

            # 2. OP_CONSUME_TIPS (sparse active compaction)
            if (present >> OP_CONSUME_TIPS) & 1:
                idx = np.flatnonzero(alive & (codes_t == OP_CONSUME_TIPS))
                if idx.size > 0:
                    m_sub = mounts_t[idx]
                    fl_sub = flags_t[idx]
                    ch = prog.pip_channels[idx, m_sub]
                    physical = prog.op_int_arg[t, idx] * ch
                    needed = physical.copy()
                    for r_i in range(MAX_PIPETTE_RACKS):
                        r_slot = prog.pip_racks[idx, m_sub, r_i]
                        valid_r = (r_slot >= 0) & (needed > 0)
                        if not valid_r.any():
                            continue
                        v_idx = idx[valid_r]
                        v_slot = r_slot[valid_r]
                        v_ch = ch[valid_r]
                        avail = rack_rem[v_idx, v_slot]
                        usable = np.where(v_ch > 1, (avail // v_ch) * v_ch, avail)
                        take = np.minimum(needed[valid_r], usable)
                        rack_rem[v_idx, v_slot] = avail - take
                        needed[valid_r] -= take
                    exhausted = needed > 0
                    if exhausted.any():
                        err_code[idx[exhausted]] = ERR_TIP_EXHAUSTED
                    ok_mask = ~exhausted
                    if ok_mask.any():
                        ok_idx = idx[ok_mask]
                        ok_m = m_sub[ok_mask]
                        ok_fl = fl_sub[ok_mask]
                        pip_tips_used[ok_idx, ok_m] += physical[ok_mask]
                        pip_has_tip[ok_idx, ok_m] = (ok_fl & _FLAG_NEXT_HAS_TIP) != 0
                        rst = (ok_fl & _FLAG_RESET_TIP_SP) != 0
                        if rst.any():
                            r_idx = ok_idx[rst]
                            r_m = ok_m[rst]
                            tip_sp[r_idx, r_m] = 0
                            pip_in_tip_ul[r_idx, r_m] = 0.0
                    alive = err_code == ERR_OK

            # 3. OP_DROP_TIP
            if (present >> OP_DROP_TIP) & 1:
                idx = np.flatnonzero(alive & (codes_t == OP_DROP_TIP))
                if idx.size > 0:
                    m_sub = mounts_t[idx]
                    pip_has_tip[idx, m_sub] = False
                    tip_sp[idx, m_sub] = 0
                    pip_in_tip_ul[idx, m_sub] = 0.0

            # 4. OP_RESET_TIP_SPECIES
            if (present >> OP_RESET_TIP_SPECIES) & 1:
                idx = np.flatnonzero(alive & (codes_t == OP_RESET_TIP_SPECIES))
                if idx.size > 0:
                    m_sub = mounts_t[idx]
                    tip_sp[idx, m_sub] = 0
                    pip_in_tip_ul[idx, m_sub] = 0.0

            # 5. OP_ASPIRATE
            if (present >> OP_ASPIRATE) & 1:
                idx = np.flatnonzero(alive & (codes_t == OP_ASPIRATE))
                if idx.size > 0:
                    m_sub = mounts_t[idx]
                    vol_t = prog.op_vol_ul[t, idx]
                    ag_t = prog.op_aux_ul[t, idx]
                    bad_nan = ~np.isfinite(vol_t) | ~np.isfinite(ag_t)
                    if bad_nan.any():
                        err_code[idx[bad_nan]] = ERR_NON_FINITE
                        keep = ~bad_nan
                        idx, m_sub, vol_t, ag_t = idx[keep], m_sub[keep], vol_t[keep], ag_t[keep]

                if idx.size > 0:
                    eff_v = prog.pip_eff_max_vol_ul[idx, m_sub]
                    cur_tv = pip_in_tip_ul[idx, m_sub]
                    bad_cap = cur_tv + vol_t + ag_t > eff_v + VOLUME_TOLERANCE
                    if bad_cap.any():
                        err_code[idx[bad_cap]] = ERR_HEADROOM_EXCEEDED
                        keep = ~bad_cap
                        idx, m_sub, vol_t, cur_tv = idx[keep], m_sub[keep], vol_t[keep], cur_tv[keep]

                if idx.size > 0:
                    fl_sub = flags_t[idx]
                    slot_s = prog.op_slot[t, idx]
                    well_s = prog.op_well[t, idx]
                    lanes_s = prog.op_lanes[t, idx]
                    mult_s = prog.op_mult[t, idx]
                    req_src_s = prog.op_disp_ul[t, idx]
                    allow_c = (fl_sub & _FLAG_ALLOW_CONTAM) != 0
                    latch_s = (fl_sub & _FLAG_LATCH_SRC) != 0
                    pre_src = (fl_sub & _FLAG_PRECHECK_SRC_FIRST) != 0
                    clr_tip = (fl_sub & _FLAG_CLEAR_TIP_VOL) != 0
                    max_l = int(lanes_s.max())
                    base_w = idx * SW + slot_s * W + well_s

                    if latch_s.any():
                        l_sel = latch_s
                        bw_l = base_w[l_sel]
                        ln_l = lanes_s[l_sel]
                        u_sp = np.zeros(bw_l.size, dtype=np.int64)
                        for ln in range(max_l):
                            ok_ln = ln < ln_l
                            u_sp |= np.where(ok_ln, sp_1d[bw_l + np.where(ok_ln, ln, 0)], 0)
                        latched_src_sp[idx[l_sel]] = u_sp

                    sub_err = np.zeros(idx.size, dtype=np.int32)
                    if pre_src.any():
                        req_d = req_src_s * mult_s
                        req_d_nl = np.rint(req_d * NL_PER_UL).astype(np.int64) if use_nl else None
                        for ln in range(max_l):
                            ln_ok = pre_src & (sub_err == 0) & (ln < lanes_s)
                            f_i = base_w + np.where(ln_ok, ln, 0)
                            if use_nl:
                                assert req_d_nl is not None
                                uf = ln_ok & (req_d_nl > vols_nl_1d[f_i] + NL_TOLERANCE)
                            else:
                                uf = ln_ok & (req_d > vols_f_1d[f_i] + VOLUME_TOLERANCE)
                            sub_err = np.where(uf, ERR_SOURCE_UNDERFLOW, sub_err)

                    s_delta = vol_t * mult_s
                    s_delta_nl = np.rint(s_delta * NL_PER_UL).astype(np.int64) if use_nl else None
                    cur_tsp = tip_sp[idx, m_sub]
                    for ln in range(max_l):
                        ln_ok = (sub_err == 0) & (ln < lanes_s)
                        if not ln_ok.any():
                            continue
                        f_i = base_w + np.where(ln_ok, ln, 0)
                        if check_contam:
                            src_sp = sp_1d[f_i]
                            bad_c = ln_ok & (~allow_c) & (cur_tsp != 0) & ((cur_tsp & ~src_sp) != 0)
                            sub_err = np.where(bad_c, ERR_CROSS_CONTAMINATION, sub_err)
                            ln_ok = (sub_err == 0) & (ln < lanes_s)
                            cur_tsp = np.where(ln_ok, cur_tsp | src_sp, cur_tsp)
                        if use_nl:
                            assert s_delta_nl is not None
                            cw_nl = vols_nl_1d[f_i]
                            uf = ln_ok & (s_delta_nl > cw_nl + NL_TOLERANCE)
                            sub_err = np.where(uf, ERR_SOURCE_UNDERFLOW, sub_err)
                            ln_ok = (sub_err == 0) & (ln < lanes_s)
                            vols_nl_1d[f_i] = np.where(
                                ln_ok, np.maximum(0, cw_nl - s_delta_nl), cw_nl
                            )
                        else:
                            cw_f = vols_f_1d[f_i]
                            uf = ln_ok & (s_delta > cw_f + VOLUME_TOLERANCE)
                            sub_err = np.where(uf, ERR_SOURCE_UNDERFLOW, sub_err)
                            ln_ok = (sub_err == 0) & (ln < lanes_s)
                            vols_f_1d[f_i] = np.where(
                                ln_ok, np.maximum(0.0, cw_f - s_delta), cw_f
                            )

                    tip_sp[idx, m_sub] = cur_tsp
                    failed = sub_err != 0
                    if failed.any():
                        err_code[idx[failed]] = sub_err[failed]
                    ok_m = ~failed
                    if ok_m.any():
                        pip_in_tip_ul[idx[ok_m], m_sub[ok_m]] = np.where(
                            clr_tip[ok_m], 0.0, cur_tv[ok_m] + vol_t[ok_m]
                        )
                    alive = err_code == ERR_OK

            # 6. OP_DISPENSE
            if (present >> OP_DISPENSE) & 1:
                idx = np.flatnonzero(alive & (codes_t == OP_DISPENSE))
                if idx.size > 0:
                    m_sub = mounts_t[idx]
                    fl_sub = flags_t[idx]
                    vol_t = prog.op_vol_ul[t, idx]
                    mult_s = prog.op_mult[t, idx]
                    slot_s = prog.op_slot[t, idx]
                    well_s = prog.op_well[t, idx]
                    lanes_s = prog.op_lanes[t, idx]
                    allow_c = (fl_sub & _FLAG_ALLOW_CONTAM) != 0
                    is_top = (fl_sub & _FLAG_DISP_TOP) != 0
                    clr_tip = (fl_sub & _FLAG_CLEAR_TIP_VOL) != 0
                    max_l = int(lanes_s.max())
                    base_w = idx * SW + slot_s * W + well_s
                    l_src = latched_src_sp[idx]

                    d_delta = vol_t * mult_s
                    d_delta_nl = np.rint(d_delta * NL_PER_UL).astype(np.int64) if use_nl else None
                    cur_tsp = tip_sp[idx, m_sub]
                    sub_err = np.zeros(idx.size, dtype=np.int32)

                    for ln in range(max_l):
                        ln_ok = (sub_err == 0) & (ln < lanes_s)
                        if not ln_ok.any():
                            continue
                        f_i = base_w + np.where(ln_ok, ln, 0)
                        if check_contam:
                            dst_sp = sp_1d[f_i]
                            allowed_sp = l_src | dst_sp
                            bad_c = (
                                ln_ok
                                & (~allow_c)
                                & (cur_tsp != 0)
                                & ((cur_tsp & ~allowed_sp) != 0)
                            )
                            sub_err = np.where(bad_c, ERR_CROSS_CONTAMINATION, sub_err)
                            ln_ok = (sub_err == 0) & (ln < lanes_s)
                            was_ne = (
                                (vols_nl_1d[f_i] > NL_TOLERANCE)
                                if use_nl
                                else (vols_f_1d[f_i] > VOLUME_TOLERANCE)
                            )
                            sp_1d[f_i] = np.where(
                                ln_ok & (cur_tsp != 0), dst_sp | cur_tsp, dst_sp
                            )
                            contact_sp = np.where(dst_sp != 0, dst_sp, 1)
                            cur_tsp = np.where(
                                ln_ok & (~is_top) & was_ne, cur_tsp | contact_sp, cur_tsp
                            )

                        if use_nl:
                            assert d_delta_nl is not None
                            cw_nl = vols_nl_1d[f_i]
                            nw_nl = cw_nl + d_delta_nl
                            of = ln_ok & (nw_nl > caps_nl_1d[f_i] + NL_TOLERANCE)
                            sub_err = np.where(of, ERR_WELL_OVERFILL, sub_err)
                            ln_ok = (sub_err == 0) & (ln < lanes_s)
                            vols_nl_1d[f_i] = np.where(ln_ok, nw_nl, cw_nl)
                            peaks_nl_1d[f_i] = np.where(
                                ln_ok, np.maximum(peaks_nl_1d[f_i], nw_nl), peaks_nl_1d[f_i]
                            )
                        else:
                            cw_f = vols_f_1d[f_i]
                            nw_f = cw_f + d_delta
                            of = ln_ok & (nw_f > caps_f_1d[f_i] + VOLUME_TOLERANCE)
                            sub_err = np.where(of, ERR_WELL_OVERFILL, sub_err)
                            ln_ok = (sub_err == 0) & (ln < lanes_s)
                            vols_f_1d[f_i] = np.where(ln_ok, nw_f, cw_f)
                            peaks_f_1d[f_i] = np.where(
                                ln_ok, np.maximum(peaks_f_1d[f_i], nw_f), peaks_f_1d[f_i]
                            )

                    tip_sp[idx, m_sub] = cur_tsp
                    failed = sub_err != 0
                    if failed.any():
                        err_code[idx[failed]] = sub_err[failed]
                    ok_m = ~failed
                    if ok_m.any():
                        ok_i = idx[ok_m]
                        ok_mt = m_sub[ok_m]
                        cur_tv = pip_in_tip_ul[ok_i, ok_mt]
                        pip_in_tip_ul[ok_i, ok_mt] = np.where(
                            clr_tip[ok_m], 0.0, np.maximum(0.0, cur_tv - vol_t[ok_m])
                        )
                    alive = err_code == ERR_OK

            # 7. OP_MIX
            if (present >> OP_MIX) & 1:
                idx = np.flatnonzero(alive & (codes_t == OP_MIX))
                if idx.size > 0:
                    m_sub = mounts_t[idx]
                    fl_sub = flags_t[idx]
                    vol_t = prog.op_vol_ul[t, idx]
                    mult_s = prog.op_mult[t, idx]
                    slot_s = prog.op_slot[t, idx]
                    well_s = prog.op_well[t, idx]
                    lanes_s = prog.op_lanes[t, idx]
                    allow_c = (fl_sub & _FLAG_ALLOW_CONTAM) != 0
                    max_l = int(lanes_s.max())
                    base_w = idx * SW + slot_s * W + well_s

                    m_delta = vol_t * mult_s
                    m_delta_nl = np.rint(m_delta * NL_PER_UL).astype(np.int64) if use_nl else None
                    cur_tsp = tip_sp[idx, m_sub]
                    sub_err = np.zeros(idx.size, dtype=np.int32)

                    for ln in range(max_l):
                        ln_ok = (sub_err == 0) & (ln < lanes_s)
                        if not ln_ok.any():
                            continue
                        f_i = base_w + np.where(ln_ok, ln, 0)
                        if use_nl:
                            assert m_delta_nl is not None
                            mf = ln_ok & (m_delta_nl > vols_nl_1d[f_i] + NL_TOLERANCE)
                        else:
                            mf = ln_ok & (m_delta > vols_f_1d[f_i] + VOLUME_TOLERANCE)
                        sub_err = np.where(mf, ERR_MIX_UNDERFLOW, sub_err)
                        ln_ok = (sub_err == 0) & (ln < lanes_s)
                        if check_contam:
                            w_sp = sp_1d[f_i]
                            bad_c = ln_ok & (~allow_c) & (cur_tsp != 0) & ((cur_tsp & ~w_sp) != 0)
                            sub_err = np.where(bad_c, ERR_CROSS_CONTAMINATION, sub_err)
                            ln_ok = (sub_err == 0) & (ln < lanes_s)
                            merged = cur_tsp | w_sp
                            cur_tsp = np.where(ln_ok, merged, cur_tsp)
                            sp_1d[f_i] = np.where(ln_ok & (merged != 0), merged, w_sp)

                    tip_sp[idx, m_sub] = cur_tsp
                    failed = sub_err != 0
                    if failed.any():
                        err_code[idx[failed]] = sub_err[failed]

        if verdicts_only:
            empty_f = np.empty((0, 0, 0), dtype=np.float64)
            empty_i = np.empty((0, 0, 0), dtype=np.int64)
            empty_u = np.empty((0, 0, 0), dtype=np.uint8)
            return BatchVerifyResult(
                ok=(err_code == ERR_OK),
                error_codes=err_code,
                volumes_ul=empty_f,
                volumes_nl=empty_i,
                peak_volumes_ul=empty_f,
                tip_occupancy=empty_u,
                tips_used_per_mount=pip_tips_used,
                well_species_mask=empty_i,
                backend="numpy",
                volume_mode=self.volume_mode,
            )

        if use_nl:
            vols_nl_3d: NDArray[np.int64] = vols_nl_1d.reshape(B, S, W)
            vols_ul_3d: NDArray[np.float64] = vols_nl_3d.astype(np.float64) / NL_PER_UL
            peaks_ul_3d: NDArray[np.float64] = peaks_nl_1d.reshape(B, S, W).astype(np.float64) / NL_PER_UL
        else:
            vols_ul_3d = vols_f_1d.reshape(B, S, W)
            vols_nl_3d = np.rint(vols_ul_3d * NL_PER_UL).astype(np.int64)
            peaks_ul_3d = peaks_f_1d.reshape(B, S, W)

        rack_used = prog.rack_capacities - rack_rem
        w_arange = np.arange(W, dtype=np.int64)[None, None, :]
        is_rack = prog.rack_capacities[:, :, None] > 0
        tip_occ = (
            is_rack
            & (w_arange >= rack_used[:, :, None])
            & (w_arange < prog.rack_capacities[:, :, None])
        ).astype(np.uint8)

        return BatchVerifyResult(
            ok=(err_code == ERR_OK),
            error_codes=err_code,
            volumes_ul=vols_ul_3d,
            volumes_nl=vols_nl_3d,
            peak_volumes_ul=peaks_ul_3d,
            tip_occupancy=tip_occ,
            tips_used_per_mount=pip_tips_used,
            well_species_mask=sp_1d.reshape(B, S, W),
            backend="numpy",
            volume_mode=self.volume_mode,
        )

    def _get_torch_cached(self, prog: BatchProtocolProgram, dev: Any, use_nl: bool) -> dict[str, Any]:
        assert _torch is not None
        torch = _torch
        key = (str(dev), use_nl)
        cached = prog._device_cache.get(key)
        if cached is not None:
            return cached
        B = prog.batch_size
        SW = prog.n_slots * prog.n_wells
        if use_nl:
            init_v = torch.as_tensor(
                np.rint(prog.init_volumes_ul * NL_PER_UL).astype(np.int64),
                device=dev,
                dtype=torch.int64,
            ).reshape(B, SW)
            caps_v = torch.as_tensor(
                np.rint(prog.well_capacities_ul * NL_PER_UL).astype(np.int64),
                device=dev,
                dtype=torch.int64,
            ).reshape(B, SW)
        else:
            init_v = torch.as_tensor(
                prog.init_volumes_ul, device=dev, dtype=torch.float64
            ).reshape(B, SW)
            caps_v = torch.as_tensor(
                prog.well_capacities_ul, device=dev, dtype=torch.float64
            ).reshape(B, SW)

        cached = {
            "b_arange": torch.arange(B, device=dev, dtype=torch.int64),
            "pre_err": torch.as_tensor(prog.pre_error_code, device=dev, dtype=torch.int32),
            "init_v": init_v,
            "caps_v": caps_v,
            "init_sp": torch.as_tensor(
                prog.init_species_mask, device=dev, dtype=torch.int64
            ).reshape(B, SW),
            "rack_caps": torch.as_tensor(prog.rack_capacities, device=dev, dtype=torch.int64),
            "pip_min": torch.as_tensor(prog.pip_min_vol_ul, device=dev, dtype=torch.float64),
            "pip_eff": torch.as_tensor(prog.pip_eff_max_vol_ul, device=dev, dtype=torch.float64),
            "pip_ch": torch.as_tensor(prog.pip_channels, device=dev, dtype=torch.int64),
            "pip_rk": torch.as_tensor(prog.pip_racks, device=dev, dtype=torch.int64),
            "op_code": torch.as_tensor(prog.op_code, device=dev, dtype=torch.uint8),
            "op_mount": torch.as_tensor(prog.op_mount, device=dev, dtype=torch.int64),
            "op_slot": torch.as_tensor(prog.op_slot, device=dev, dtype=torch.int64),
            "op_well": torch.as_tensor(prog.op_well, device=dev, dtype=torch.int64),
            "op_lanes": torch.as_tensor(prog.op_lanes, device=dev, dtype=torch.int64),
            "op_mult": torch.as_tensor(prog.op_mult, device=dev, dtype=torch.float64),
            "op_vol": torch.as_tensor(prog.op_vol_ul, device=dev, dtype=torch.float64),
            "op_aux": torch.as_tensor(prog.op_aux_ul, device=dev, dtype=torch.float64),
            "op_disp": torch.as_tensor(prog.op_disp_ul, device=dev, dtype=torch.float64),
            "op_iarg": torch.as_tensor(prog.op_int_arg, device=dev, dtype=torch.int64),
            "op_flags": torch.as_tensor(prog.op_flags, device=dev, dtype=torch.uint8),
            "zero_i32": torch.tensor(0, device=dev, dtype=torch.int32),
            "zero_i64": torch.tensor(0, device=dev, dtype=torch.int64),
            "one_i64": torch.tensor(1, device=dev, dtype=torch.int64),
            "zero_f64": torch.tensor(0.0, device=dev, dtype=torch.float64),
        }
        prog._device_cache[key] = cached
        return cached

    def _exec_torch(
        self, prog: BatchProtocolProgram, *, verdicts_only: bool = False
    ) -> BatchVerifyResult:
        assert _torch is not None
        torch = _torch
        dev = torch.device(self.device)
        B = prog.batch_size
        S = prog.n_slots
        W = prog.n_wells
        use_nl = self.volume_mode == "int64_nl" and _program_is_nl_exact(prog)
        check_contam = self.check_contamination

        with torch.no_grad():
            tc = self._get_torch_cached(prog, dev, use_nl)
            b_arange = tc["b_arange"]
            err_code = tc["pre_err"].clone()
            vols_2d = tc["init_v"].clone()
            caps_2d = tc["caps_v"]
            peaks_2d = vols_2d.clone()
            sp_2d = tc["init_sp"].clone()
            tip_sp = torch.zeros((B, 2), device=dev, dtype=torch.int64)
            latched_src_sp = torch.zeros(B, device=dev, dtype=torch.int64)

            rack_rem = tc["rack_caps"].clone()
            pip_min_t = tc["pip_min"]
            pip_eff_t = tc["pip_eff"]
            pip_ch_t = tc["pip_ch"]
            pip_rk_t = tc["pip_rk"]

            pip_tips_used = torch.zeros((B, 2), device=dev, dtype=torch.int64)
            pip_has_tip = torch.zeros((B, 2), device=dev, dtype=torch.bool)
            pip_in_tip_ul = torch.zeros((B, 2), device=dev, dtype=torch.float64)

            op_code_all = tc["op_code"]
            op_mount_all = tc["op_mount"]
            op_slot_all = tc["op_slot"]
            op_well_all = tc["op_well"]
            op_lanes_all = tc["op_lanes"]
            op_mult_all = tc["op_mult"]
            op_vol_all = tc["op_vol"]
            op_aux_all = tc["op_aux"]
            op_disp_all = tc["op_disp"]
            op_iarg_all = tc["op_iarg"]
            op_flags_all = tc["op_flags"]

            zero_i32 = tc["zero_i32"]
            zero_i64 = tc["zero_i64"]
            one_i64 = tc["one_i64"]
            zero_f64 = tc["zero_f64"]

            # Pure asynchronous kernel enqueue across t = 0..T_max-1 (zero .item()/.any() syncs!)
            for t in range(prog.max_steps):
                present = prog.step_ops_present[t]
                if present == 0:
                    continue
                codes_t = op_code_all[t]
                mounts_t = op_mount_all[t]
                mounts_col = mounts_t.unsqueeze(1)
                flags_t = op_flags_all[t]
                alive = err_code == 0

                if (present >> OP_CHECK_BOUNDS) & 1:
                    act = alive & (codes_t == OP_CHECK_BOUNDS)
                    vol_t = op_vol_all[t]
                    ag_t = op_aux_all[t]
                    disp_t = op_disp_all[t]
                    is_dist = (flags_t & _FLAG_IS_DISTRIBUTE) != 0
                    min_v = pip_min_t.gather(1, mounts_col).squeeze(1)
                    eff_v = pip_eff_t.gather(1, mounts_col).squeeze(1)

                    bad_nan = act & (
                        ~torch.isfinite(vol_t) | ~torch.isfinite(ag_t) | ~torch.isfinite(disp_t)
                    )
                    err_code = torch.where(bad_nan & (err_code == 0), ERR_NON_FINITE, err_code)

                    rem_act = (err_code == 0) & act
                    bad_hr = rem_act & (
                        (ag_t < 0.0)
                        | (disp_t < 0.0)
                        | ((ag_t > 0.0) & (ag_t >= eff_v - VOLUME_TOLERANCE))
                    )
                    err_code = torch.where(bad_hr & (err_code == 0), ERR_HEADROOM_EXCEEDED, err_code)

                    rem_act = (err_code == 0) & act
                    bad_b = rem_act & (
                        (vol_t <= 0.0)
                        | (vol_t < min_v - VOLUME_TOLERANCE)
                        | (is_dist & (vol_t > eff_v + VOLUME_TOLERANCE))
                        | ((~is_dist) & (vol_t + ag_t > eff_v + VOLUME_TOLERANCE))
                    )
                    err_code = torch.where(
                        bad_b & (err_code == 0), ERR_PIPETTE_VOLUME_BOUNDS, err_code
                    )

                    rem_act = (err_code == 0) & act & is_dist
                    bad_dhr = rem_act & (vol_t + disp_t + ag_t > eff_v + VOLUME_TOLERANCE)
                    err_code = torch.where(
                        bad_dhr & (err_code == 0), ERR_HEADROOM_EXCEEDED, err_code
                    )
                    alive = err_code == 0

                if (present >> OP_CONSUME_TIPS) & 1:
                    act = alive & (codes_t == OP_CONSUME_TIPS)
                    ch = pip_ch_t.gather(1, mounts_col).squeeze(1)
                    physical = torch.where(act, op_iarg_all[t] * ch, zero_i64)
                    needed = physical.clone()
                    for r_i in range(MAX_PIPETTE_RACKS):
                        r_slot = pip_rk_t[b_arange, mounts_t, r_i]
                        valid_r = act & (r_slot >= 0) & (needed > 0)
                        safe_slot = torch.where(valid_r, r_slot, zero_i64).unsqueeze(1)
                        avail = torch.where(
                            valid_r, rack_rem.gather(1, safe_slot).squeeze(1), zero_i64
                        )
                        usable = torch.where(
                            ch > 1, torch.div(avail, ch, rounding_mode="floor") * ch, avail
                        )
                        take = torch.minimum(needed, usable)
                        cur_rk = rack_rem.gather(1, safe_slot).squeeze(1)
                        rack_rem.scatter_(
                            1,
                            safe_slot,
                            (cur_rk - torch.where(valid_r, take, zero_i64)).unsqueeze(1),
                        )
                        needed = needed - take
                    exhausted = act & (needed > 0)
                    err_code = torch.where(exhausted & (err_code == 0), ERR_TIP_EXHAUSTED, err_code)
                    ok_tip = act & (~exhausted)
                    cur_used = pip_tips_used.gather(1, mounts_col).squeeze(1)
                    pip_tips_used.scatter_(
                        1,
                        mounts_col,
                        (cur_used + torch.where(ok_tip, physical, zero_i64)).unsqueeze(1),
                    )
                    next_ht = (flags_t & _FLAG_NEXT_HAS_TIP) != 0
                    cur_ht = pip_has_tip.gather(1, mounts_col).squeeze(1)
                    pip_has_tip.scatter_(
                        1, mounts_col, torch.where(ok_tip, next_ht, cur_ht).unsqueeze(1)
                    )
                    rst_sp = ok_tip & ((flags_t & _FLAG_RESET_TIP_SP) != 0)
                    cur_tsp = tip_sp.gather(1, mounts_col).squeeze(1)
                    tip_sp.scatter_(
                        1, mounts_col, torch.where(rst_sp, zero_i64, cur_tsp).unsqueeze(1)
                    )
                    cur_tv = pip_in_tip_ul.gather(1, mounts_col).squeeze(1)
                    pip_in_tip_ul.scatter_(
                        1, mounts_col, torch.where(rst_sp, zero_f64, cur_tv).unsqueeze(1)
                    )
                    alive = err_code == 0

                if (present >> OP_DROP_TIP) & 1:
                    act = alive & (codes_t == OP_DROP_TIP)
                    cur_ht = pip_has_tip.gather(1, mounts_col).squeeze(1)
                    pip_has_tip.scatter_(
                        1,
                        mounts_col,
                        torch.where(
                            act, torch.zeros_like(cur_ht), cur_ht
                        ).unsqueeze(1),
                    )
                    cur_tsp = tip_sp.gather(1, mounts_col).squeeze(1)
                    tip_sp.scatter_(
                        1, mounts_col, torch.where(act, zero_i64, cur_tsp).unsqueeze(1)
                    )
                    cur_tv = pip_in_tip_ul.gather(1, mounts_col).squeeze(1)
                    pip_in_tip_ul.scatter_(
                        1, mounts_col, torch.where(act, zero_f64, cur_tv).unsqueeze(1)
                    )

                if (present >> OP_RESET_TIP_SPECIES) & 1:
                    act = alive & (codes_t == OP_RESET_TIP_SPECIES)
                    cur_tsp = tip_sp.gather(1, mounts_col).squeeze(1)
                    tip_sp.scatter_(
                        1, mounts_col, torch.where(act, zero_i64, cur_tsp).unsqueeze(1)
                    )
                    cur_tv = pip_in_tip_ul.gather(1, mounts_col).squeeze(1)
                    pip_in_tip_ul.scatter_(
                        1, mounts_col, torch.where(act, zero_f64, cur_tv).unsqueeze(1)
                    )

                max_lanes_t = prog.step_max_lanes[t]

                if (present >> OP_ASPIRATE) & 1:
                    act = alive & (codes_t == OP_ASPIRATE)
                    vol_t = op_vol_all[t]
                    ag_t = op_aux_all[t]
                    req_src_t = op_disp_all[t]
                    mult_t = op_mult_all[t]
                    slot_t = op_slot_all[t]
                    well_t = op_well_all[t]
                    lanes_t = op_lanes_all[t]
                    allow_c = (flags_t & _FLAG_ALLOW_CONTAM) != 0
                    latch_s = (flags_t & _FLAG_LATCH_SRC) != 0
                    pre_src = (flags_t & _FLAG_PRECHECK_SRC_FIRST) != 0
                    clr_tip = (flags_t & _FLAG_CLEAR_TIP_VOL) != 0

                    bad_nan = act & (~torch.isfinite(vol_t) | ~torch.isfinite(ag_t))
                    err_code = torch.where(bad_nan & (err_code == 0), ERR_NON_FINITE, err_code)
                    act = (err_code == 0) & (codes_t == OP_ASPIRATE)

                    eff_v = pip_eff_t.gather(1, mounts_col).squeeze(1)
                    cur_tv = pip_in_tip_ul.gather(1, mounts_col).squeeze(1)
                    bad_cap = act & (cur_tv + vol_t + ag_t > eff_v + VOLUME_TOLERANCE)
                    err_code = torch.where(bad_cap & (err_code == 0), ERR_HEADROOM_EXCEEDED, err_code)
                    act = (err_code == 0) & (codes_t == OP_ASPIRATE)

                    latch_act = act & latch_s
                    union_sp = torch.zeros(B, device=dev, dtype=torch.int64)
                    for ln in range(max_lanes_t):
                        ln_ok = latch_act & (ln < lanes_t)
                        w_col = (slot_t * W + well_t + torch.where(ln_ok, ln, 0)).unsqueeze(1)
                        union_sp = union_sp | torch.where(
                            ln_ok, sp_2d.gather(1, w_col).squeeze(1), zero_i64
                        )
                    latched_src_sp = torch.where(latch_act, union_sp, latched_src_sp)

                    pre_act = act & pre_src
                    req_delta = req_src_t * mult_t
                    req_nl = (
                        torch.round(req_delta * NL_PER_UL).to(torch.int64) if use_nl else None
                    )
                    for ln in range(max_lanes_t):
                        ln_ok = pre_act & (err_code == 0) & (ln < lanes_t)
                        w_col = (slot_t * W + well_t + torch.where(ln_ok, ln, 0)).unsqueeze(1)
                        cur_w = vols_2d.gather(1, w_col).squeeze(1)
                        if use_nl:
                            assert req_nl is not None
                            uf = ln_ok & (req_nl > cur_w + NL_TOLERANCE)
                        else:
                            uf = ln_ok & (req_delta > cur_w + VOLUME_TOLERANCE)
                        err_code = torch.where(uf & (err_code == 0), ERR_SOURCE_UNDERFLOW, err_code)
                    act = (err_code == 0) & (codes_t == OP_ASPIRATE)

                    s_delta = vol_t * mult_t
                    s_delta_nl = (
                        torch.round(s_delta * NL_PER_UL).to(torch.int64) if use_nl else None
                    )
                    for ln in range(max_lanes_t):
                        ln_ok = act & (err_code == 0) & (ln < lanes_t)
                        w_col = (slot_t * W + well_t + torch.where(ln_ok, ln, 0)).unsqueeze(1)
                        if check_contam:
                            src_sp = sp_2d.gather(1, w_col).squeeze(1)
                            cur_tsp = tip_sp.gather(1, mounts_col).squeeze(1)
                            bad_c = (
                                ln_ok
                                & (~allow_c)
                                & (cur_tsp != 0)
                                & ((cur_tsp & ~src_sp) != 0)
                            )
                            err_code = torch.where(
                                bad_c & (err_code == 0), ERR_CROSS_CONTAMINATION, err_code
                            )
                            ln_ok = ln_ok & (err_code == 0)
                            tip_sp.scatter_(
                                1,
                                mounts_col,
                                torch.where(ln_ok, cur_tsp | src_sp, cur_tsp).unsqueeze(1),
                            )

                        cur_w = vols_2d.gather(1, w_col).squeeze(1)
                        if use_nl:
                            assert s_delta_nl is not None
                            uf = ln_ok & (s_delta_nl > cur_w + NL_TOLERANCE)
                            err_code = torch.where(
                                uf & (err_code == 0), ERR_SOURCE_UNDERFLOW, err_code
                            )
                            ln_ok = ln_ok & (err_code == 0)
                            new_w_nl = torch.clamp(cur_w - s_delta_nl, min=0)
                            vols_2d.scatter_(
                                1, w_col, torch.where(ln_ok, new_w_nl, cur_w).unsqueeze(1)
                            )
                        else:
                            uf = ln_ok & (s_delta > cur_w + VOLUME_TOLERANCE)
                            err_code = torch.where(
                                uf & (err_code == 0), ERR_SOURCE_UNDERFLOW, err_code
                            )
                            ln_ok = ln_ok & (err_code == 0)
                            new_w_f = torch.clamp(cur_w - s_delta, min=0.0)
                            vols_2d.scatter_(
                                1, w_col, torch.where(ln_ok, new_w_f, cur_w).unsqueeze(1)
                            )

                    ok_after = act & (err_code == 0)
                    next_tv = torch.where(clr_tip, zero_f64, cur_tv + vol_t)
                    pip_in_tip_ul.scatter_(
                        1, mounts_col, torch.where(ok_after, next_tv, cur_tv).unsqueeze(1)
                    )
                    alive = err_code == 0

                if (present >> OP_DISPENSE) & 1:
                    act = alive & (codes_t == OP_DISPENSE)
                    vol_t = op_vol_all[t]
                    mult_t = op_mult_all[t]
                    slot_t = op_slot_all[t]
                    well_t = op_well_all[t]
                    lanes_t = op_lanes_all[t]
                    allow_c = (flags_t & _FLAG_ALLOW_CONTAM) != 0
                    is_top = (flags_t & _FLAG_DISP_TOP) != 0
                    clr_tip = (flags_t & _FLAG_CLEAR_TIP_VOL) != 0

                    d_delta = vol_t * mult_t
                    d_delta_nl = (
                        torch.round(d_delta * NL_PER_UL).to(torch.int64) if use_nl else None
                    )
                    for ln in range(max_lanes_t):
                        ln_ok = act & (err_code == 0) & (ln < lanes_t)
                        w_col = (slot_t * W + well_t + torch.where(ln_ok, ln, 0)).unsqueeze(1)
                        cur_w = vols_2d.gather(1, w_col).squeeze(1)
                        cap_w = caps_2d.gather(1, w_col).squeeze(1)

                        if check_contam:
                            dst_sp = sp_2d.gather(1, w_col).squeeze(1)
                            cur_tsp = tip_sp.gather(1, mounts_col).squeeze(1)
                            allowed_sp = latched_src_sp | dst_sp
                            bad_c = (
                                ln_ok
                                & (~allow_c)
                                & (cur_tsp != 0)
                                & ((cur_tsp & ~allowed_sp) != 0)
                            )
                            err_code = torch.where(
                                bad_c & (err_code == 0), ERR_CROSS_CONTAMINATION, err_code
                            )
                            ln_ok = ln_ok & (err_code == 0)
                            was_nonempty = (
                                (cur_w > NL_TOLERANCE) if use_nl else (cur_w > VOLUME_TOLERANCE)
                            )
                            sp_2d.scatter_(
                                1,
                                w_col,
                                torch.where(
                                    ln_ok & (cur_tsp != 0), dst_sp | cur_tsp, dst_sp
                                ).unsqueeze(1),
                            )
                            contact_sp = torch.where(dst_sp != 0, dst_sp, one_i64)
                            touch_dst = ln_ok & (~is_top) & was_nonempty
                            tip_sp.scatter_(
                                1,
                                mounts_col,
                                torch.where(touch_dst, cur_tsp | contact_sp, cur_tsp).unsqueeze(1),
                            )

                        if use_nl:
                            assert d_delta_nl is not None
                            new_w_nl = cur_w + d_delta_nl
                            of = ln_ok & (new_w_nl > cap_w + NL_TOLERANCE)
                            err_code = torch.where(of & (err_code == 0), ERR_WELL_OVERFILL, err_code)
                            ln_ok = ln_ok & (err_code == 0)
                            vols_2d.scatter_(
                                1, w_col, torch.where(ln_ok, new_w_nl, cur_w).unsqueeze(1)
                            )
                            cur_pk = peaks_2d.gather(1, w_col).squeeze(1)
                            peaks_2d.scatter_(
                                1,
                                w_col,
                                torch.where(
                                    ln_ok, torch.maximum(cur_pk, new_w_nl), cur_pk
                                ).unsqueeze(1),
                            )
                        else:
                            new_w_f = cur_w + d_delta
                            of = ln_ok & (new_w_f > cap_w + VOLUME_TOLERANCE)
                            err_code = torch.where(of & (err_code == 0), ERR_WELL_OVERFILL, err_code)
                            ln_ok = ln_ok & (err_code == 0)
                            vols_2d.scatter_(
                                1, w_col, torch.where(ln_ok, new_w_f, cur_w).unsqueeze(1)
                            )
                            cur_pk = peaks_2d.gather(1, w_col).squeeze(1)
                            peaks_2d.scatter_(
                                1,
                                w_col,
                                torch.where(
                                    ln_ok, torch.maximum(cur_pk, new_w_f), cur_pk
                                ).unsqueeze(1),
                            )

                    ok_after = act & (err_code == 0)
                    cur_tv = pip_in_tip_ul.gather(1, mounts_col).squeeze(1)
                    next_tv = torch.where(clr_tip, zero_f64, torch.clamp(cur_tv - vol_t, min=0.0))
                    pip_in_tip_ul.scatter_(
                        1, mounts_col, torch.where(ok_after, next_tv, cur_tv).unsqueeze(1)
                    )
                    alive = err_code == 0

                if (present >> OP_MIX) & 1:
                    act = alive & (codes_t == OP_MIX)
                    vol_t = op_vol_all[t]
                    mult_t = op_mult_all[t]
                    slot_t = op_slot_all[t]
                    well_t = op_well_all[t]
                    lanes_t = op_lanes_all[t]
                    allow_c = (flags_t & _FLAG_ALLOW_CONTAM) != 0

                    m_delta = vol_t * mult_t
                    m_delta_nl = (
                        torch.round(m_delta * NL_PER_UL).to(torch.int64) if use_nl else None
                    )
                    for ln in range(max_lanes_t):
                        ln_ok = act & (err_code == 0) & (ln < lanes_t)
                        w_col = (slot_t * W + well_t + torch.where(ln_ok, ln, 0)).unsqueeze(1)
                        cur_w = vols_2d.gather(1, w_col).squeeze(1)
                        if use_nl:
                            assert m_delta_nl is not None
                            mf = ln_ok & (m_delta_nl > cur_w + NL_TOLERANCE)
                        else:
                            mf = ln_ok & (m_delta > cur_w + VOLUME_TOLERANCE)
                        err_code = torch.where(mf & (err_code == 0), ERR_MIX_UNDERFLOW, err_code)
                        ln_ok = ln_ok & (err_code == 0)
                        if check_contam:
                            w_sp = sp_2d.gather(1, w_col).squeeze(1)
                            cur_tsp = tip_sp.gather(1, mounts_col).squeeze(1)
                            bad_c = (
                                ln_ok
                                & (~allow_c)
                                & (cur_tsp != 0)
                                & ((cur_tsp & ~w_sp) != 0)
                            )
                            err_code = torch.where(
                                bad_c & (err_code == 0), ERR_CROSS_CONTAMINATION, err_code
                            )
                            ln_ok = ln_ok & (err_code == 0)
                            merged = cur_tsp | w_sp
                            tip_sp.scatter_(
                                1,
                                mounts_col,
                                torch.where(ln_ok, merged, cur_tsp).unsqueeze(1),
                            )
                            sp_2d.scatter_(
                                1,
                                w_col,
                                torch.where(ln_ok & (merged != 0), merged, w_sp).unsqueeze(1),
                            )

            err_np: NDArray[np.int32] = err_code.cpu().numpy().astype(np.int32)
            tips_used_np: NDArray[np.int64] = pip_tips_used.cpu().numpy()
            _ = zero_i32
            if verdicts_only:
                empty_f = np.empty((0, 0, 0), dtype=np.float64)
                empty_i = np.empty((0, 0, 0), dtype=np.int64)
                empty_u = np.empty((0, 0, 0), dtype=np.uint8)
                return BatchVerifyResult(
                    ok=(err_np == ERR_OK),
                    error_codes=err_np,
                    volumes_ul=empty_f,
                    volumes_nl=empty_i,
                    peak_volumes_ul=empty_f,
                    tip_occupancy=empty_u,
                    tips_used_per_mount=tips_used_np,
                    well_species_mask=empty_i,
                    backend=f"torch:{dev}",
                    volume_mode=self.volume_mode,
                )

            vols_raw_np = vols_2d.reshape(B, S, W).cpu().numpy()
            peaks_raw_np = peaks_2d.reshape(B, S, W).cpu().numpy()
            if use_nl:
                vols_nl_3d: NDArray[np.int64] = vols_raw_np.astype(np.int64)
                vols_ul_3d: NDArray[np.float64] = vols_nl_3d.astype(np.float64) / NL_PER_UL
                peaks_ul_3d: NDArray[np.float64] = peaks_raw_np.astype(np.float64) / NL_PER_UL
            else:
                vols_ul_3d = vols_raw_np.astype(np.float64)
                vols_nl_3d = np.rint(vols_ul_3d * NL_PER_UL).astype(np.int64)
                peaks_ul_3d = peaks_raw_np.astype(np.float64)

            rack_rem_np: NDArray[np.int64] = rack_rem.cpu().numpy()
            rack_used = prog.rack_capacities - rack_rem_np
            w_arange = np.arange(W, dtype=np.int64)[None, None, :]
            is_rack = prog.rack_capacities[:, :, None] > 0
            tip_occ = (
                is_rack
                & (w_arange >= rack_used[:, :, None])
                & (w_arange < prog.rack_capacities[:, :, None])
            ).astype(np.uint8)

            sp_np: NDArray[np.int64] = sp_2d.reshape(B, S, W).cpu().numpy()

        return BatchVerifyResult(
            ok=(err_np == ERR_OK),
            error_codes=err_np,
            volumes_ul=vols_ul_3d,
            volumes_nl=vols_nl_3d,
            peak_volumes_ul=peaks_ul_3d,
            tip_occupancy=tip_occ,
            tips_used_per_mount=tips_used_np,
            well_species_mask=sp_np,
            backend=f"torch:{dev}",
            volume_mode=self.volume_mode,
        )


def verify_protocols_batch(
    protocols: Sequence[Mapping[str, Any]],
    *,
    backend: str = "numpy",
    device: str = "cpu",
    volume_mode: str = "float64_ul",
    check_contamination: bool = True,
    expectations: Sequence[FinalStateExpectation | None] | None = None,
) -> BatchVerifyResult:
    """Convenience entry point to batch-verify `B` protocol mappings via `BatchDeckVerifier`."""
    verifier = BatchDeckVerifier(
        backend=backend,
        device=device,
        volume_mode=volume_mode,
        check_contamination=check_contamination,
    )
    return verifier.verify_batch(protocols, expectations=expectations)
