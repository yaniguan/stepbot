"""Liquid-handling robot execution runlog data pipeline.

Ingests three public execution-log schemas into verified nanoliter trajectories:
1. Opentrons HTTP v3 ``/runs/{id}/commands`` (and JSON v6-v8) command runlogs.
2. ``opentrons.simulate`` hierarchical ``level`` + ``payload.text`` command trees.
3. ``PlateShuttle`` (``10.5281/zenodo.15357369``, MIT) workcell transfer logs.

Stages:
1. Schema Auto-Detection & Fail-Closed Provenance/License Gate.
2. Nanoliter Deck-State & Tip-Lifecycle Reconstructor (integer ``nL``, ``1 uL = 1000 nL``).
3. Execution Anomaly & Fault Detector (failed commands, missing tips, tip reuse
   cross-contamination, well underflow/overflow, and stalled hardware commands).
4. Canonical Trajectory & ``run_id`` Group-Split JSONL Exporter (zero step leakage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from stepbot.catalog import get_labware_spec, get_pipette_spec
from stepbot.robot_http import normalize_hardware_pipette_model

NL_PER_UL: int = 1_000
DEFAULT_STALL_THRESHOLD_MS: float = 120_000.0

SchemaFamily = Literal[
    "opentrons_http_v3",
    "opentrons_simulate_tree",
    "plateshuttle_workcell",
]
SplitName = Literal["train", "val", "test"]
_SPLIT_ORDER: tuple[SplitName, ...] = ("train", "val", "test")

ALLOWED_OPEN_LICENSES: frozenset[str] = frozenset(
    {
        "APACHE-2.0",
        "MIT",
        "BSD-2-CLAUSE",
        "BSD-3-CLAUSE",
        "CC0-1.0",
        "CC-BY-4.0",
        "USER-OWNED",
    }
)

REJECTED_LICENSE_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "UNASSERTED",
        "NOASSERTION",
        "NONE",
        "UNKNOWN",
        "PROPRIETARY",
        "ALL-RIGHTS-RESERVED",
    }
)

BLOCKED_SOURCE_PATTERNS: tuple[str, ...] = (
    "opentrons/protocols",
    "protocols.opentrons.com",
    "opentrons-protocols",
    "/protobuilds/",
)

_CAPACITY_TOKEN_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>uL|ul|\u03bcL|\u03bcl|\u00b5L|\u00b5l|mL|ml)\b"
)

_SIM_PICK_UP_RE = re.compile(
    r"^(?:Picking up tip|Pick up tip) from (?P<well>[A-Z]+\d+) of (?P<lw>.+?) on (?:slot )?(?P<slot>[A-Za-z0-9_-]+)(?:\s+at\s+.+)?$"
)
_SIM_DROP_TRASH_RE = re.compile(
    r"^Dropping tip into (?P<trash>Trash.*?|Fixed Trash.*?)(?: on (?:slot )?(?P<slot>[A-Za-z0-9_-]+))?$"
)
_SIM_DROP_WELL_RE = re.compile(
    r"^(?:Dropping|Returning) tip into (?P<well>[A-Z]+\d+) of (?P<lw>.+?) on (?:slot )?(?P<slot>[A-Za-z0-9_-]+)$"
)
_SIM_ASPIRATE_RE = re.compile(
    r"^Aspirating (?P<vol>[0-9.]+) (?P<unit>uL|ul|\u03bcL|\u00b5L) from (?P<well>[A-Z]+\d+) of (?P<lw>.+?) on (?:slot )?(?P<slot>[A-Za-z0-9_-]+)(?:\s+at\s+.+)?$"
)
_SIM_DISPENSE_WELL_RE = re.compile(
    r"^Dispensing (?P<vol>[0-9.]+) (?P<unit>uL|ul|\u03bcL|\u00b5L) into (?P<well>[A-Z]+\d+) of (?P<lw>.+?) on (?:slot )?(?P<slot>[A-Za-z0-9_-]+)(?:\s+at\s+.+)?$"
)
_SIM_DISPENSE_TRASH_RE = re.compile(
    r"^Dispensing (?P<vol>[0-9.]+) (?P<unit>uL|ul|\u03bcL|\u00b5L) into (?P<trash>Trash.*?|Fixed Trash.*?)(?: on (?:slot )?(?P<slot>[A-Za-z0-9_-]+))?(?:\s+at\s+.+)?$"
)
_SIM_AIR_GAP_RE = re.compile(
    r"^Air gap(?: of)? (?P<vol>[0-9.]+) (?P<unit>uL|ul|\u03bcL|\u00b5L)$"
)
_SIM_BLOW_OUT_WELL_RE = re.compile(
    r"^Blowing out(?: into| at)? (?P<well>[A-Z]+\d+) of (?P<lw>.+?) on (?:slot )?(?P<slot>[A-Za-z0-9_-]+)$"
)
_SIM_BLOW_OUT_TRASH_RE = re.compile(
    r"^Blowing out(?: into| at)? (?P<trash>Trash.*?|Fixed Trash.*?)(?: on (?:slot )?(?P<slot>[A-Za-z0-9_-]+))?$"
)
_SIM_DELAY_MIN_SEC_RE = re.compile(
    r"^Delaying for (?P<mins>\d+) minutes? and (?P<secs>[0-9.]+) seconds?$"
)
_SIM_DELAY_SEC_RE = re.compile(r"^Delaying for (?P<secs>[0-9.]+) seconds?$")
_SIM_COMPOSITE_HEADER_RE = re.compile(
    r"^(?:Transferring|Distributing|Consolidating|Mixing)\b", re.IGNORECASE
)


class RunlogLicenseError(PermissionError):
    """Raised when a runlog source fails SPDX license or provenance verification."""


class RunlogSchemaError(ValueError):
    """Raised when an execution log payload does not match any supported schema."""


def ul_to_nl(volume_ul: float) -> int:
    """Convert microliters to exact integer nanoliters (``1 uL = 1000 nL``)."""
    if isinstance(volume_ul, bool) or not isinstance(volume_ul, (int, float)):
        raise TypeError(f"Volume must be a finite number, got {volume_ul!r}")
    val = float(volume_ul)
    if not math.isfinite(val):
        raise ValueError(f"Volume must be finite, got {volume_ul!r}")
    return round(val * NL_PER_UL)


def _parse_iso_timestamp_s(raw: Any) -> float | None:
    """Parse an ISO-8601 timestamp or numeric epoch seconds into float seconds."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            num = float(text)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return dt.timestamp()


def _infer_capacity_nl_from_name(name: str) -> tuple[int | None, bool, bool]:
    """Infer ``(max_volume_nl, is_tiprack, is_trash)`` from a labware load or display name."""
    lower = name.lower()
    is_trash = "trash" in lower or "waste" in lower
    is_tiprack = "tiprack" in lower or "tip rack" in lower or "filtertiprack" in lower
    spec = get_labware_spec(name.strip())
    if spec is not None:
        return ul_to_nl(spec.max_volume), spec.is_tiprack, is_trash
    matches = list(_CAPACITY_TOKEN_RE.finditer(name))
    if not matches:
        # Handle compact loadName tokens like '300ul', '15ml', '2ml' without whitespace
        compact = re.findall(r"(\d+(?:\.\d+)?)(ul|ml)\b", lower)
        if not compact:
            return None, is_tiprack, is_trash
        val_s, unit_s = compact[-1]
        vol_ul = float(val_s) * (1000.0 if unit_s == "ml" else 1.0)
        return ul_to_nl(vol_ul), is_tiprack, is_trash
    last = matches[-1]
    val = float(last.group("val"))
    unit_low = last.group("unit").lower()
    vol_ul = val * 1000.0 if unit_low == "ml" else val
    return ul_to_nl(vol_ul), is_tiprack, is_trash


@dataclass(frozen=True)
class RunlogProvenance:
    """Verified provenance and SPDX license metadata for an execution runlog."""

    source_repo: str
    spdx_license: str
    doi: str | None = None
    source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_repo": self.source_repo,
            "spdx_license": self.spdx_license,
        }
        if self.doi is not None:
            out["doi"] = self.doi
        if self.source_url is not None:
            out["source_url"] = self.source_url
        return out


@dataclass(frozen=True)
class TipStateSnapshot:
    """Immutable snapshot of a pipette's tip lifecycle state."""

    has_tip: bool
    tip_origin: str | None
    reuse_count: int
    held_volume_nl: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_tip": self.has_tip,
            "tip_origin": self.tip_origin,
            "reuse_count": self.reuse_count,
            "held_volume_nl": self.held_volume_nl,
        }


@dataclass(frozen=True)
class TrajectoryStep:
    """Canonical step-level state-action-outcome trajectory record."""

    run_id: str
    split: SplitName
    schema_family: SchemaFamily
    step_index: int
    command_id: str
    command_type: str
    status: str
    pipette_or_device: str | None
    well_key: str | None
    source_well: str | None
    dest_well: str | None
    volume_before_nl: int
    delta_nl: int
    volume_after_nl: int
    max_volume_nl: int | None
    has_tip_before: bool
    has_tip: bool
    tip_origin: str | None
    reuse_count: int
    duration_ms: float | None
    dispatch_latency_ms: float | None
    anomalies: tuple[str, ...]
    error_detail: str | None
    provenance: RunlogProvenance

    @property
    def is_anomalous(self) -> bool:
        """Return True if any execution fault or safety anomaly was flagged on this step."""
        return len(self.anomalies) > 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-safe trajectory dictionary."""
        return {
            "run_id": self.run_id,
            "split": self.split,
            "schema_family": self.schema_family,
            "step_index": self.step_index,
            "command_id": self.command_id,
            "command_type": self.command_type,
            "status": self.status,
            "pipette_or_device": self.pipette_or_device,
            "well_key": self.well_key,
            "source_well": self.source_well,
            "dest_well": self.dest_well,
            "volume_before_nl": self.volume_before_nl,
            "delta_nl": self.delta_nl,
            "volume_after_nl": self.volume_after_nl,
            "max_volume_nl": self.max_volume_nl,
            "has_tip": self.has_tip,
            "tip_origin": self.tip_origin,
            "reuse_count": self.reuse_count,
            "duration_ms": self.duration_ms,
            "dispatch_latency_ms": self.dispatch_latency_ms,
            "anomalies": list(self.anomalies),
            "is_anomalous": self.is_anomalous,
            "error_detail": self.error_detail,
            "state_before": {
                "well_key": self.well_key,
                "volume_before_nl": self.volume_before_nl,
                "max_volume_nl": self.max_volume_nl,
                "has_tip": self.has_tip_before,
            },
            "action": {
                "command_type": self.command_type,
                "pipette_or_device": self.pipette_or_device,
                "source_well": self.source_well,
                "dest_well": self.dest_well,
                "delta_nl": self.delta_nl,
            },
            "outcome": {
                "status": self.status,
                "volume_after_nl": self.volume_after_nl,
                "has_tip": self.has_tip,
                "tip_origin": self.tip_origin,
                "reuse_count": self.reuse_count,
                "duration_ms": self.duration_ms,
                "dispatch_latency_ms": self.dispatch_latency_ms,
                "anomalies": list(self.anomalies),
                "error_detail": self.error_detail,
            },
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class ReconstructedRun:
    """Full reconstructed trajectory and final deck/tip state for one physical or simulated run."""

    run_id: str
    schema_family: SchemaFamily
    provenance: RunlogProvenance
    steps: tuple[TrajectoryStep, ...]
    final_well_volumes_nl: dict[str, int]
    final_tip_states: dict[str, TipStateSnapshot]
    anomaly_counts: dict[str, int]
    total_duration_ms: float

    @property
    def has_anomalies(self) -> bool:
        """Return True if any step in this run recorded an execution anomaly."""
        return bool(self.anomaly_counts)


@dataclass
class _MutableLabware:
    labware_id: str
    load_name: str
    slot: str
    max_volume_nl: int | None
    is_tiprack: bool = False
    is_trash: bool = False
    is_wash_station: bool = False
    well_capacities_nl: dict[str, int] = field(default_factory=dict)
    single_row_multi_nozzle: bool = False

    def capacity_for(self, well_name: str) -> int | None:
        if well_name in self.well_capacities_nl:
            return self.well_capacities_nl[well_name]
        return self.max_volume_nl


@dataclass
class _MutableTipTracker:
    has_tip: bool = False
    tip_origin: str | None = None
    reuse_count: int = 0
    held_volume_nl: int = 0
    air_gap_nl: int = 0
    contacted_wells: list[str] = field(default_factory=list)
    dest_liquid_wells: list[str] = field(default_factory=list)
    clean_dispensed_wells: set[str] = field(default_factory=set)
    washed_since_contact: bool = True

    def clear_contacts(self) -> None:
        self.contacted_wells.clear()
        self.dest_liquid_wells.clear()
        self.clean_dispensed_wells.clear()

    def is_cross_contaminated_for(self, well_key: str) -> bool:
        if self.washed_since_contact:
            return False
        if well_key in self.clean_dispensed_wells and not self.dest_liquid_wells:
            return False
        return any(prev != well_key for prev in self.contacted_wells)

    def snapshot(self) -> TipStateSnapshot:
        return TipStateSnapshot(
            has_tip=self.has_tip,
            tip_origin=self.tip_origin,
            reuse_count=self.reuse_count,
            held_volume_nl=self.held_volume_nl,
        )


def verify_runlog_provenance(
    provenance: RunlogProvenance | Mapping[str, Any] | None,
    *,
    payload: Any = None,
    require_commercial_ok: bool = True,
) -> RunlogProvenance:
    """Fail-closed provenance and SPDX license gate.

    Blocks ``UNASSERTED`` licenses, non-commercial licenses (when ``require_commercial_ok``),
    and unlicensed ``Opentrons/Protocols`` community scrapes while accepting ``Apache-2.0``
    ``Opentrons/opentrons``, ``MIT`` ``PlateShuttle`` (``10.5281/zenodo.15357369``), and
    explicitly licensed user robot logs.
    """
    raw_repo = ""
    raw_license = ""
    raw_doi: str | None = None
    raw_url: str | None = None

    if isinstance(provenance, RunlogProvenance):
        raw_repo = provenance.source_repo
        raw_license = provenance.spdx_license
        raw_doi = provenance.doi
        raw_url = provenance.source_url
    elif isinstance(provenance, Mapping):
        raw_repo = str(provenance.get("source_repo") or provenance.get("source") or "")
        raw_license = str(
            provenance.get("spdx_license") or provenance.get("license") or ""
        )
        if provenance.get("doi") is not None:
            raw_doi = str(provenance["doi"]).strip() or None
        if provenance.get("source_url") is not None:
            raw_url = str(provenance["source_url"]).strip() or None

    if isinstance(payload, Mapping):
        inner_prov = payload.get("provenance")
        if isinstance(inner_prov, Mapping):
            if not raw_repo:
                raw_repo = str(
                    inner_prov.get("source_repo") or inner_prov.get("source") or ""
                )
            if not raw_license:
                raw_license = str(
                    inner_prov.get("spdx_license") or inner_prov.get("license") or ""
                )
            if raw_doi is None and inner_prov.get("doi") is not None:
                raw_doi = str(inner_prov["doi"]).strip() or None
            if raw_url is None and inner_prov.get("source_url") is not None:
                raw_url = str(inner_prov["source_url"]).strip() or None
        if not raw_repo:
            raw_repo = str(payload.get("source_repo") or payload.get("repo") or "")
        if not raw_license:
            raw_license = str(payload.get("spdx_license") or payload.get("license") or "")
        if raw_doi is None and payload.get("doi") is not None:
            raw_doi = str(payload["doi"]).strip() or None
        if raw_url is None and payload.get("source_url") is not None:
            raw_url = str(payload["source_url"]).strip() or None

    repo_clean = raw_repo.strip()
    lic_clean = raw_license.strip()
    lic_upper = lic_clean.upper()

    combined_loc = f"{repo_clean} {raw_url or ''}".lower()
    for blocked in BLOCKED_SOURCE_PATTERNS:
        if blocked in combined_loc:
            raise RunlogLicenseError(
                f"Blocked unlicensed source {repo_clean or raw_url!r}: "
                "'Opentrons/Protocols' lacks a repository-wide open-source license (UNASSERTED)"
            )

    if not repo_clean:
        raise RunlogLicenseError(
            "Missing runlog provenance 'source_repo'; fail-closed license gate rejected input"
        )

    if lic_upper in REJECTED_LICENSE_TOKENS:
        raise RunlogLicenseError(
            f"Rejected runlog license {lic_clean or 'UNASSERTED'!r} for source {repo_clean!r}"
        )

    if require_commercial_ok and ("-NC" in lic_upper or "NON-COMMERCIAL" in lic_upper or "NONCOMMERCIAL" in lic_upper):
        raise RunlogLicenseError(
            f"Non-commercial license {lic_clean!r} for {repo_clean!r} blocked from pipeline"
        )

    if lic_upper not in ALLOWED_OPEN_LICENSES:
        raise RunlogLicenseError(
            f"Unsupported or unverified SPDX license {lic_clean!r} for {repo_clean!r}; "
            f"expected one of {sorted(ALLOWED_OPEN_LICENSES)}"
        )

    return RunlogProvenance(
        source_repo=repo_clean,
        spdx_license=lic_clean,
        doi=raw_doi,
        source_url=raw_url,
    )


def detect_runlog_schema(payload: Any) -> SchemaFamily:
    """Auto-detect which of the 3 supported execution-log schemas ``payload`` follows."""
    if isinstance(payload, Mapping):
        # 1. Opentrons HTTP v3 /runs/{id}/commands or JSON v6-v8 protocol command list
        cmds_candidate: Any = None
        if isinstance(payload.get("commands"), Sequence) and not isinstance(
            payload.get("commands"), (str, bytes)
        ):
            cmds_candidate = payload["commands"]
        elif isinstance(payload.get("data"), Sequence) and not isinstance(
            payload.get("data"), (str, bytes)
        ):
            cmds_candidate = payload["data"]
        elif isinstance(payload.get("data"), Mapping):
            data_map = payload["data"]
            if isinstance(data_map.get("commands"), Sequence) and not isinstance(
                data_map.get("commands"), (str, bytes)
            ):
                cmds_candidate = data_map["commands"]

        if isinstance(cmds_candidate, Sequence):
            for entry in cmds_candidate:
                if isinstance(entry, Mapping) and "commandType" in entry:
                    return "opentrons_http_v3"
            if cmds_candidate == [] and (
                "$otSharedSchema" in payload
                or "schemaVersion" in payload
                or "links" in payload
                or isinstance(payload.get("data"), Mapping)
            ):
                return "opentrons_http_v3"

        # 2. opentrons.simulate hierarchical command tree
        for tree_key in ("runlog", "logs", "command_tree"):
            tree_val = payload.get(tree_key)
            if isinstance(tree_val, Sequence) and not isinstance(tree_val, (str, bytes)):
                for entry in tree_val:
                    if isinstance(entry, Mapping) and isinstance(entry.get("payload"), Mapping):
                        return "opentrons_simulate_tree"

        # 3. PlateShuttle workcell transfer logs
        for ps_key in ("operations", "transfers", "records", "logs", "events"):
            ps_val = payload.get(ps_key)
            if isinstance(ps_val, Sequence) and not isinstance(ps_val, (str, bytes)):
                for entry in ps_val:
                    if (
                        isinstance(entry, Mapping)
                        and "operation" in entry
                        and (
                            "source_slot" in entry
                            or "dest_slot" in entry
                            or "plate_id" in entry
                            or "device" in entry
                        )
                    ):
                        return "plateshuttle_workcell"

    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        for entry in payload:
            if not isinstance(entry, Mapping):
                continue
            if "commandType" in entry:
                return "opentrons_http_v3"
            if isinstance(entry.get("payload"), Mapping) and (
                "text" in entry["payload"] or "level" in entry
            ):
                return "opentrons_simulate_tree"
            if "operation" in entry and (
                "source_slot" in entry
                or "dest_slot" in entry
                or "plate_id" in entry
                or "device" in entry
            ):
                return "plateshuttle_workcell"

    raise RunlogSchemaError(
        "Unable to auto-detect runlog schema; expected Opentrons HTTP v3 commands, "
        "opentrons.simulate command tree, or PlateShuttle workcell transfer operations"
    )


def assign_run_split(
    run_id: str,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> SplitName:
    """Deterministically map a ``run_id`` to ``('train', 'val', 'test')`` via SHA-256."""
    clean_id = run_id.strip()
    if not clean_id:
        raise ValueError("run_id must be a non-empty string")
    r_train, r_val, r_test = ratios
    total = r_train + r_val + r_test
    if r_train < 0 or r_val < 0 or r_test < 0 or abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must be non-negative and sum to 1.0, got {ratios!r}")
    digest = hashlib.sha256(clean_id.encode("utf-8")).digest()
    unit_val = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if unit_val < r_train:
        return "train"
    if unit_val < r_train + r_val:
        return "val"
    return "test"


def verify_zero_run_leakage(records: Sequence[Mapping[str, Any]]) -> None:
    """Verify that no ``run_id`` appears in more than one dataset split."""
    splits_by_run: dict[str, set[str]] = {}
    for rec in records:
        rid = str(rec.get("run_id") or "").strip()
        sp = str(rec.get("split") or "").strip()
        if not rid or not sp:
            raise ValueError(f"Trajectory record missing run_id or split: {rec!r}")
        splits_by_run.setdefault(rid, set()).add(sp)
    leaked = {rid: sorted(sps) for rid, sps in splits_by_run.items() if len(sps) > 1}
    if leaked:
        raise ValueError(f"Cross-split run_id leakage detected: {leaked}")


def _extract_error_detail(cmd: Mapping[str, Any]) -> str | None:
    err = cmd.get("error")
    if err is None:
        return None
    if isinstance(err, str):
        return err.strip() or None
    if isinstance(err, Mapping):
        detail = err.get("detail") or err.get("message") or err.get("errorType") or err.get("errorCode")
        if detail is not None:
            return str(detail)
        return json.dumps(dict(err), sort_keys=True)
    return str(err)


def _is_failed_status(status: str, error_detail: str | None) -> bool:
    low = status.strip().lower()
    if low in {"failed", "aborted", "stopped", "error", "timeout", "cancelled", "canceled"}:
        return True
    return error_detail is not None


class RobotRunlogPipeline:
    """Four-stage pipeline reconstructing canonical nanoliter trajectories from robot runlogs."""

    def __init__(
        self,
        *,
        stall_threshold_ms: float = DEFAULT_STALL_THRESHOLD_MS,
        require_commercial_ok: bool = True,
        split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    ) -> None:
        if isinstance(stall_threshold_ms, bool) or stall_threshold_ms <= 0 or not math.isfinite(stall_threshold_ms):
            raise ValueError(f"stall_threshold_ms must be > 0, got {stall_threshold_ms!r}")
        r_sum = sum(split_ratios)
        if len(split_ratios) != 3 or any(r < 0 for r in split_ratios) or abs(r_sum - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must be 3 non-negative floats summing to 1.0, got {split_ratios!r}")
        self.stall_threshold_ms = float(stall_threshold_ms)
        self.require_commercial_ok = bool(require_commercial_ok)
        self.split_ratios = split_ratios

    def process_run(
        self,
        payload: Any,
        *,
        provenance: RunlogProvenance | Mapping[str, Any] | None = None,
        run_id: str | None = None,
        initial_volumes_nl: Mapping[str, int] | None = None,
        well_capacities_nl: Mapping[str, int] | None = None,
    ) -> ReconstructedRun:
        """Execute Stages 1-3 on a single execution runlog payload."""
        verified_prov = verify_runlog_provenance(
            provenance,
            payload=payload,
            require_commercial_ok=self.require_commercial_ok,
        )
        schema_family = detect_runlog_schema(payload)
        resolved_run_id = self._resolve_run_id(payload, run_id)
        split = assign_run_split(resolved_run_id, self.split_ratios)

        seed_vols = dict(initial_volumes_nl) if initial_volumes_nl is not None else {}
        seed_caps = dict(well_capacities_nl) if well_capacities_nl is not None else {}
        if isinstance(payload, Mapping):
            raw_init = payload.get("initial_volumes_nl")
            if isinstance(raw_init, Mapping):
                for k, v in raw_init.items():
                    if not isinstance(v, bool) and isinstance(v, (int, float)):
                        seed_vols.setdefault(str(k), round(float(v)))
            raw_init_ul = payload.get("initial_volumes_ul")
            if isinstance(raw_init_ul, Mapping):
                for k, v in raw_init_ul.items():
                    if not isinstance(v, bool) and isinstance(v, (int, float)):
                        seed_vols.setdefault(str(k), ul_to_nl(float(v)))
            raw_caps = payload.get("well_capacities_nl")
            if isinstance(raw_caps, Mapping):
                for k, v in raw_caps.items():
                    if not isinstance(v, bool) and isinstance(v, (int, float)):
                        seed_caps.setdefault(str(k), round(float(v)))

        if schema_family == "opentrons_http_v3":
            return self._reconstruct_opentrons_http(
                payload,
                run_id=resolved_run_id,
                split=split,
                provenance=verified_prov,
                seed_volumes_nl=seed_vols,
                seed_capacities_nl=seed_caps,
            )
        if schema_family == "opentrons_simulate_tree":
            return self._reconstruct_opentrons_sim(
                payload,
                run_id=resolved_run_id,
                split=split,
                provenance=verified_prov,
                seed_volumes_nl=seed_vols,
                seed_capacities_nl=seed_caps,
            )
        return self._reconstruct_plateshuttle(
            payload,
            run_id=resolved_run_id,
            split=split,
            provenance=verified_prov,
            seed_volumes_nl=seed_vols,
            seed_capacities_nl=seed_caps,
        )

    def process_many(
        self,
        items: Sequence[tuple[Any, RunlogProvenance | Mapping[str, Any] | None]],
    ) -> list[ReconstructedRun]:
        """Process multiple ``(payload, provenance)`` items into ``ReconstructedRun`` objects."""
        return [self.process_run(payload, provenance=prov) for payload, prov in items]

    def group_split_runs(
        self,
        runs: Sequence[ReconstructedRun],
    ) -> dict[SplitName, list[TrajectoryStep]]:
        """Group trajectory steps strictly by ``run_id`` so physical runs never leak across splits."""
        buckets: dict[SplitName, list[TrajectoryStep]] = {
            "train": [],
            "val": [],
            "test": [],
        }
        seen_split_by_run: dict[str, SplitName] = {}
        for run in runs:
            sp = assign_run_split(run.run_id, self.split_ratios)
            prev = seen_split_by_run.get(run.run_id)
            if prev is not None and prev != sp:
                raise ValueError(f"Inconsistent split assignment for run_id={run.run_id!r}")
            seen_split_by_run[run.run_id] = sp
            for step in run.steps:
                if step.split != sp:
                    step = TrajectoryStep(
                        run_id=step.run_id,
                        split=sp,
                        schema_family=step.schema_family,
                        step_index=step.step_index,
                        command_id=step.command_id,
                        command_type=step.command_type,
                        status=step.status,
                        pipette_or_device=step.pipette_or_device,
                        well_key=step.well_key,
                        source_well=step.source_well,
                        dest_well=step.dest_well,
                        volume_before_nl=step.volume_before_nl,
                        delta_nl=step.delta_nl,
                        volume_after_nl=step.volume_after_nl,
                        max_volume_nl=step.max_volume_nl,
                        has_tip_before=step.has_tip_before,
                        has_tip=step.has_tip,
                        tip_origin=step.tip_origin,
                        reuse_count=step.reuse_count,
                        duration_ms=step.duration_ms,
                        dispatch_latency_ms=step.dispatch_latency_ms,
                        anomalies=step.anomalies,
                        error_detail=step.error_detail,
                        provenance=step.provenance,
                    )
                buckets[sp].append(step)

        all_dicts = [s.to_dict() for group in buckets.values() for s in group]
        verify_zero_run_leakage(all_dicts)
        return buckets

    def export_jsonl(
        self,
        runs: Sequence[ReconstructedRun],
        output_path: Path | str,
        *,
        split_filter: SplitName | Literal["all"] = "all",
    ) -> dict[str, Any]:
        """Export canonical ``.jsonl`` trajectories grouped by ``run_id`` with leakage verification."""
        grouped = self.group_split_runs(runs)
        selected_steps: list[TrajectoryStep] = []
        if split_filter == "all":
            for sp in _SPLIT_ORDER:
                selected_steps.extend(grouped[sp])
        else:
            selected_steps.extend(grouped[split_filter])

        serialized_dicts = [step.to_dict() for step in selected_steps]
        verify_zero_run_leakage(serialized_dicts)

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(item, sort_keys=False) for item in serialized_dicts]
        payload = ("\n".join(lines) + "\n") if lines else ""
        out_file.write_text(payload, encoding="utf-8", newline="\n")

        run_counts_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
        unique_runs_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        for sp in _SPLIT_ORDER:
            for step in grouped[sp]:
                unique_runs_by_split[sp].add(step.run_id)
            run_counts_by_split[sp] = len(unique_runs_by_split[sp])

        anomaly_totals: dict[str, int] = {}
        for run in runs:
            for code, cnt in run.anomaly_counts.items():
                anomaly_totals[code] = anomaly_totals.get(code, 0) + cnt

        return {
            "output_path": str(out_file),
            "total_runs": len({r.run_id for r in runs}),
            "exported_steps": len(serialized_dicts),
            "runs_per_split": run_counts_by_split,
            "steps_per_split": {sp: len(grouped[sp]) for sp in _SPLIT_ORDER},
            "anomaly_counts": anomaly_totals,
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        }

    @staticmethod
    def _resolve_run_id(payload: Any, explicit_run_id: str | None) -> str:
        if explicit_run_id is not None and explicit_run_id.strip():
            return explicit_run_id.strip()
        if isinstance(payload, Mapping):
            for key in ("run_id", "runId", "id"):
                val = payload.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            data_obj = payload.get("data")
            if isinstance(data_obj, Mapping):
                for key in ("run_id", "runId", "id"):
                    val = data_obj.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            meta_obj = payload.get("metadata")
            if isinstance(meta_obj, Mapping):
                pname = meta_obj.get("protocolName") or meta_obj.get("name")
                if isinstance(pname, str) and pname.strip():
                    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", pname.strip()).strip("_")
                    if slug:
                        return f"run_{slug}"
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            for item in payload:
                if isinstance(item, Mapping):
                    rid = item.get("run_id") or item.get("runId")
                    if isinstance(rid, str) and rid.strip():
                        return rid.strip()
        canonical_bytes = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return f"run_{hashlib.sha256(canonical_bytes).hexdigest()[:12]}"

    def _compute_timing(
        self,
        *,
        created_at: Any,
        started_at: Any,
        completed_at: Any,
        prev_completed_s: float | None,
        planned_wait_ms: float = 0.0,
        status: str = "succeeded",
    ) -> tuple[float | None, float | None, float | None, bool]:
        """Return ``(duration_ms, dispatch_latency_ms, completed_s, is_stalled)``."""
        t_created = _parse_iso_timestamp_s(created_at)
        t_started = _parse_iso_timestamp_s(started_at)
        t_completed = _parse_iso_timestamp_s(completed_at)

        duration_ms: float | None = None
        if t_started is not None and t_completed is not None:
            duration_ms = round(max(0.0, (t_completed - t_started) * 1000.0), 3)

        dispatch_ms: float | None = None
        if t_started is not None and prev_completed_s is not None:
            dispatch_ms = round(max(0.0, (t_started - prev_completed_s) * 1000.0), 3)
        elif t_started is not None and t_created is not None:
            dispatch_ms = round(max(0.0, (t_started - t_created) * 1000.0), 3)

        exceeded_budget = (
            duration_ms is not None
            and duration_ms > (planned_wait_ms + self.stall_threshold_ms)
        )
        hung_active = (
            t_started is not None
            and t_completed is None
            and status.strip().lower() in {"running", "stalled", "timeout"}
        )
        is_stalled = exceeded_budget or hung_active

        next_prev = t_completed if t_completed is not None else prev_completed_s
        return duration_ms, dispatch_ms, next_prev, is_stalled

    def _reconstruct_opentrons_http(
        self,
        payload: Any,
        *,
        run_id: str,
        split: SplitName,
        provenance: RunlogProvenance,
        seed_volumes_nl: dict[str, int],
        seed_capacities_nl: dict[str, int],
    ) -> ReconstructedRun:
        commands: Sequence[Any]
        top_lw_defs: Mapping[str, Any] = {}
        top_lw_meta: Mapping[str, Any] = {}
        top_pipettes: Mapping[str, Any] = {}

        if isinstance(payload, Mapping):
            if isinstance(payload.get("labwareDefinitions"), Mapping):
                top_lw_defs = payload["labwareDefinitions"]
            if isinstance(payload.get("labware"), Mapping):
                top_lw_meta = payload["labware"]
            if isinstance(payload.get("pipettes"), Mapping):
                top_pipettes = payload["pipettes"]

            if isinstance(payload.get("commands"), Sequence) and not isinstance(
                payload.get("commands"), (str, bytes)
            ):
                commands = payload["commands"]
            elif isinstance(payload.get("data"), Sequence) and not isinstance(
                payload.get("data"), (str, bytes)
            ):
                commands = payload["data"]
            elif isinstance(payload.get("data"), Mapping) and isinstance(
                payload["data"].get("commands"), Sequence
            ):
                commands = payload["data"]["commands"]
            else:
                commands = ()
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            commands = payload
        else:
            raise RunlogSchemaError("Invalid Opentrons HTTP v3 runlog structure")

        module_slots: dict[str, str] = {}
        labwares: dict[str, _MutableLabware] = {}
        pipette_channels: dict[str, int] = {}
        pipette_mounts: dict[str, str] = {}
        tips: dict[str, _MutableTipTracker] = {}
        last_moved_well: dict[str, tuple[str, str]] = {}

        well_volumes_nl: dict[str, int] = dict(seed_volumes_nl)
        well_caps_override_nl: dict[str, int] = dict(seed_capacities_nl)

        def _parse_lw_def(defn: Mapping[str, Any], fallback_name: str) -> tuple[str, int | None, dict[str, int], bool, bool, bool]:
            params_d = defn.get("parameters")
            load_n = fallback_name
            is_tip = False
            is_tr = False
            if isinstance(params_d, Mapping):
                if isinstance(params_d.get("loadName"), str) and params_d["loadName"].strip():
                    load_n = params_d["loadName"].strip()
                is_tip = bool(params_d.get("isTiprack", False))
                quirks = params_d.get("quirks")
                if isinstance(quirks, Sequence) and "fixedTrash" in quirks:
                    is_tr = True
                if params_d.get("format") == "trash":
                    is_tr = True
            meta_d = defn.get("metadata")
            if isinstance(meta_d, Mapping) and meta_d.get("displayCategory") == "trash":
                is_tr = True

            w_caps: dict[str, int] = {}
            wells_d = defn.get("wells")
            if isinstance(wells_d, Mapping):
                for w_k, w_v in wells_d.items():
                    if isinstance(w_v, Mapping):
                        tlv = w_v.get("totalLiquidVolume")
                        if not isinstance(tlv, bool) and isinstance(tlv, (int, float)):
                            w_caps[str(w_k)] = ul_to_nl(float(tlv))

            ordering = defn.get("ordering")
            single_row = False
            if isinstance(ordering, Sequence) and ordering and not is_tip and not is_tr:
                first_col = ordering[0]
                if isinstance(first_col, Sequence) and len(first_col) == 1:
                    single_row = True

            max_cap = max(w_caps.values()) if w_caps else None
            if max_cap is None:
                inferred_cap, inf_tip, inf_tr = _infer_capacity_nl_from_name(load_n)
                max_cap = inferred_cap
                is_tip = is_tip or inf_tip
                is_tr = is_tr or inf_tr
            return load_n, max_cap, w_caps, is_tip, is_tr, single_row

        def _ensure_labware(lw_id: str, params_map: Mapping[str, Any], result_map: Mapping[str, Any]) -> _MutableLabware:
            existing = labwares.get(lw_id)
            if existing is not None:
                return existing

            loc = params_map.get("location")
            slot_s = "unknown"
            if isinstance(loc, Mapping):
                if loc.get("slotName") is not None:
                    slot_s = str(loc["slotName"])
                elif loc.get("addressableAreaName") is not None:
                    slot_s = str(loc["addressableAreaName"])
                elif loc.get("moduleId") is not None:
                    mod_id = str(loc["moduleId"])
                    slot_s = module_slots.get(mod_id, mod_id)
            elif isinstance(loc, (str, int)):
                slot_s = str(loc)

            load_name = str(params_map.get("loadName") or lw_id)
            defn_obj: Mapping[str, Any] | None = None
            if isinstance(result_map.get("definition"), Mapping):
                defn_obj = result_map["definition"]
            elif lw_id in top_lw_meta and isinstance(top_lw_meta[lw_id], Mapping):
                def_id = str(top_lw_meta[lw_id].get("definitionId") or "")
                if def_id in top_lw_defs and isinstance(top_lw_defs[def_id], Mapping):
                    defn_obj = top_lw_defs[def_id]
                elif "/" in def_id:
                    parts = def_id.split("/")
                    if len(parts) >= 2:
                        load_name = parts[1]

            if defn_obj is not None:
                load_name, max_cap, w_caps, is_tip, is_tr, single_row = _parse_lw_def(defn_obj, load_name)
            else:
                cat_spec = get_labware_spec(load_name)
                if cat_spec is not None:
                    max_cap = ul_to_nl(cat_spec.max_volume)
                    w_caps = {w: ul_to_nl(cat_spec.max_volume_for(w)) for w in cat_spec.wells}
                    is_tip = cat_spec.is_tiprack
                    is_tr = "trash" in load_name.lower()
                    single_row = cat_spec.max_row == 0 and not is_tip
                else:
                    max_cap, is_tip, is_tr = _infer_capacity_nl_from_name(load_name)
                    w_caps = {}
                    single_row = "reservoir" in load_name.lower()

            if "trash" in lw_id.lower():
                is_tr = True
                if slot_s == "unknown":
                    slot_s = "12"
            disp_name = str(params_map.get("displayName") or "")
            is_wash = any(
                tok in f"{lw_id} {load_name} {disp_name}".lower()
                for tok in ("wash", "rinse", "bleach")
            )

            info = _MutableLabware(
                labware_id=lw_id,
                load_name=load_name,
                slot=slot_s,
                max_volume_nl=max_cap,
                is_tiprack=is_tip,
                is_trash=is_tr,
                is_wash_station=is_wash,
                well_capacities_nl=w_caps,
                single_row_multi_nozzle=single_row,
            )
            labwares[lw_id] = info
            return info

        def _canonical_well_key(lw: _MutableLabware, well_name: str) -> str:
            if lw.is_trash:
                return "TRASH"
            w_norm = well_name.strip().upper() or "A1"
            # Match seeded volume keys flexibly ('lw_id:A1', 'slot:lw_id:A1', 'slot:A1')
            full_key = f"{lw.slot}:{lw.labware_id}:{w_norm}"
            if full_key not in well_volumes_nl:
                for alt in (f"{lw.labware_id}:{w_norm}", f"{lw.slot}:{w_norm}", f"slot_{lw.slot}:{w_norm}"):
                    if alt in well_volumes_nl:
                        well_volumes_nl[full_key] = well_volumes_nl.pop(alt)
                        break
            if full_key not in well_caps_override_nl:
                for alt in (f"{lw.labware_id}:{w_norm}", f"{lw.slot}:{w_norm}", f"slot_{lw.slot}:{w_norm}"):
                    if alt in well_caps_override_nl:
                        well_caps_override_nl[full_key] = well_caps_override_nl.pop(alt)
                        break
            return full_key

        def _well_max_nl(lw: _MutableLabware, well_name: str, w_key: str) -> int | None:
            if w_key in well_caps_override_nl:
                return well_caps_override_nl[w_key]
            return lw.capacity_for(well_name.strip().upper() or "A1")

        steps: list[TrajectoryStep] = []
        anomaly_counts: dict[str, int] = {}
        prev_completed_s: float | None = None
        total_duration_ms = 0.0

        for idx, raw_cmd in enumerate(commands):
            if not isinstance(raw_cmd, Mapping):
                continue
            ctype = str(raw_cmd.get("commandType") or "unknown")
            cmd_id = str(raw_cmd.get("id") or raw_cmd.get("key") or f"cmd_{idx:04d}")
            status = str(raw_cmd.get("status") or "succeeded")
            raw_params = raw_cmd.get("params")
            params: Mapping[str, Any] = raw_params if isinstance(raw_params, Mapping) else {}
            raw_result = raw_cmd.get("result")
            result: Mapping[str, Any] = raw_result if isinstance(raw_result, Mapping) else {}
            err_detail = _extract_error_detail(raw_cmd)

            planned_wait_ms = 0.0
            if ctype in ("waitForDuration", "delay"):
                sec_val = float(params.get("seconds") or 0.0)
                min_val = float(params.get("minutes") or 0.0)
                planned_wait_ms = max(0.0, (sec_val + min_val * 60.0) * 1000.0)

            dur_ms, disp_ms, prev_completed_s, is_stalled = self._compute_timing(
                created_at=raw_cmd.get("createdAt"),
                started_at=raw_cmd.get("startedAt"),
                completed_at=raw_cmd.get("completedAt"),
                prev_completed_s=prev_completed_s,
                planned_wait_ms=planned_wait_ms,
                status=status,
            )
            if dur_ms is not None:
                total_duration_ms += dur_ms

            anomalies: list[str] = []
            failed = _is_failed_status(status, err_detail)
            if failed:
                anomalies.append("command_failed")
            if is_stalled:
                anomalies.append("stalled_hardware_command")

            pip_id_raw = params.get("pipetteId") or params.get("mount")
            mod_id_raw = params.get("moduleId")
            actor: str | None = None
            if pip_id_raw is not None:
                actor = str(pip_id_raw)
            elif mod_id_raw is not None:
                actor = str(mod_id_raw)

            tip_tracker = tips.setdefault(actor or "_default", _MutableTipTracker())
            has_tip_before = tip_tracker.has_tip

            well_key: str | None = None
            src_well: str | None = None
            dst_well: str | None = None
            vol_before = 0
            delta_nl = 0
            vol_after = 0
            max_vol_nl: int | None = None

            if ctype == "loadModule":
                m_id = str(params.get("moduleId") or f"module_{idx}")
                loc = params.get("location")
                if isinstance(loc, Mapping) and loc.get("slotName") is not None:
                    module_slots[m_id] = str(loc["slotName"])
                actor = m_id

            elif ctype == "loadLabware":
                lw_id = str(result.get("labwareId") or params.get("labwareId") or f"labware_{idx}")
                lw_info = _ensure_labware(lw_id, params, result)
                well_key = f"{lw_info.slot}:{lw_info.labware_id}"
                max_vol_nl = lw_info.max_volume_nl

            elif ctype == "loadPipette":
                p_id = str(result.get("pipetteId") or params.get("pipetteId") or f"pipette_{idx}")
                mount = str(params.get("mount") or "left")
                raw_name = params.get("pipetteName")
                if raw_name is None and p_id in top_pipettes and isinstance(top_pipettes[p_id], Mapping):
                    raw_name = top_pipettes[p_id].get("name")
                canon_model = normalize_hardware_pipette_model(
                    str(raw_name) if raw_name is not None else None
                )
                p_spec = get_pipette_spec(canon_model) if canon_model is not None else None
                pipette_channels[p_id] = p_spec.channels if p_spec is not None else 1
                pipette_mounts[p_id] = mount
                tips.setdefault(p_id, _MutableTipTracker())
                actor = p_id

            elif ctype == "loadLiquid":
                lw_id = str(params.get("labwareId") or "labware")
                lw_info = _ensure_labware(lw_id, params, result)
                vol_by_well = params.get("volumeByWell")
                if isinstance(vol_by_well, Mapping):
                    last_wk: str | None = None
                    total_seeded = 0
                    for w_name, v_raw in vol_by_well.items():
                        if not isinstance(v_raw, bool) and isinstance(v_raw, (int, float)):
                            wk = _canonical_well_key(lw_info, str(w_name))
                            add_nl = ul_to_nl(float(v_raw))
                            well_volumes_nl[wk] = well_volumes_nl.get(wk, 0) + add_nl
                            last_wk = wk
                            total_seeded += add_nl
                    if last_wk is not None:
                        well_key = last_wk
                        vol_after = well_volumes_nl[last_wk]
                        delta_nl = total_seeded
                        vol_before = max(0, vol_after - delta_nl)
                        max_vol_nl = _well_max_nl(lw_info, last_wk.rsplit(":", 1)[-1], last_wk)
                elif params.get("wellName") is not None and params.get("volume") is not None:
                    w_name = str(params["wellName"])
                    wk = _canonical_well_key(lw_info, w_name)
                    vol_before = well_volumes_nl.get(wk, 0)
                    delta_nl = ul_to_nl(float(params["volume"]))
                    vol_after = vol_before + delta_nl
                    well_volumes_nl[wk] = vol_after
                    well_key = wk
                    max_vol_nl = _well_max_nl(lw_info, w_name, wk)

            elif ctype == "pickUpTip":
                lw_id = str(params.get("labwareId") or "tiprack")
                w_name = str(params.get("wellName") or "A1")
                lw_info = _ensure_labware(lw_id, params, result)
                origin = f"{lw_info.slot}:{lw_info.labware_id}:{w_name.upper()}"
                well_key = origin
                if tip_tracker.has_tip:
                    anomalies.append("double_pick_up_tip")
                if not failed:
                    tip_tracker.has_tip = True
                    tip_tracker.tip_origin = origin
                    tip_tracker.reuse_count = 0
                    tip_tracker.held_volume_nl = 0
                    tip_tracker.air_gap_nl = 0
                    tip_tracker.clear_contacts()
                    tip_tracker.washed_since_contact = True

            elif ctype in ("dropTip", "dropTipInPlace"):
                if not tip_tracker.has_tip:
                    anomalies.append("drop_tip_without_tip")
                if not failed:
                    tip_tracker.has_tip = False
                    tip_tracker.tip_origin = None
                    tip_tracker.reuse_count = 0
                    tip_tracker.held_volume_nl = 0
                    tip_tracker.air_gap_nl = 0
                    tip_tracker.clear_contacts()
                    tip_tracker.washed_since_contact = True

            elif ctype == "moveToWell":
                lw_id = str(params.get("labwareId") or "")
                w_name = str(params.get("wellName") or "A1")
                if lw_id and actor is not None:
                    last_moved_well[actor] = (lw_id, w_name)
                    lw_info = _ensure_labware(lw_id, params, result)
                    well_key = _canonical_well_key(lw_info, w_name)
                    vol_before = well_volumes_nl.get(well_key, 0)
                    vol_after = vol_before
                    max_vol_nl = _well_max_nl(lw_info, w_name, well_key)

            elif ctype in ("aspirate", "aspirateInPlace"):
                if ctype == "aspirateInPlace" and actor in last_moved_well:
                    lw_id, w_name = last_moved_well[actor]
                else:
                    lw_id = str(params.get("labwareId") or "source")
                    w_name = str(params.get("wellName") or "A1")
                lw_info = _ensure_labware(lw_id, params, result)
                wk = _canonical_well_key(lw_info, w_name)
                well_key = wk
                src_well = wk
                max_vol_nl = _well_max_nl(lw_info, w_name, wk)
                vol_nl = ul_to_nl(float(params.get("volume") or 0.0))
                channels = pipette_channels.get(actor or "", 1)
                mult = channels if (channels > 1 and lw_info.single_row_multi_nozzle) else 1

                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_aspirate")
                elif not lw_info.is_wash_station and tip_tracker.is_cross_contaminated_for(wk):
                    tip_tracker.reuse_count += 1
                    anomalies.append("cross_contamination_tip_reuse")

                vol_before = well_volumes_nl.get(wk, 0)
                attempted_after = vol_before - (vol_nl * mult)
                if attempted_after < 0:
                    anomalies.append("well_underflow")

                if not failed:
                    delta_nl = -(vol_nl * mult)
                    vol_after = attempted_after
                    well_volumes_nl[wk] = vol_after
                    if tip_tracker.has_tip:
                        tip_tracker.held_volume_nl += vol_nl
                        if lw_info.is_wash_station:
                            tip_tracker.washed_since_contact = True
                            tip_tracker.clear_contacts()
                        else:
                            tip_tracker.washed_since_contact = False
                            if wk not in tip_tracker.contacted_wells:
                                tip_tracker.contacted_wells.append(wk)
                else:
                    delta_nl = 0
                    vol_after = vol_before

            elif ctype == "airGap":
                ag_nl = ul_to_nl(float(params.get("volume") or 0.0))
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_aspirate")
                elif not failed:
                    tip_tracker.air_gap_nl += ag_nl
                    tip_tracker.held_volume_nl += ag_nl

            elif ctype in ("dispense", "dispenseInPlace"):
                if ctype == "dispenseInPlace" and actor in last_moved_well:
                    lw_id, w_name = last_moved_well[actor]
                else:
                    lw_id = str(params.get("labwareId") or "dest")
                    w_name = str(params.get("wellName") or "A1")
                lw_info = _ensure_labware(lw_id, params, result)
                wk = _canonical_well_key(lw_info, w_name)
                well_key = wk
                dst_well = wk
                vol_nl = ul_to_nl(float(params.get("volume") or 0.0))
                channels = pipette_channels.get(actor or "", 1)
                mult = channels if (channels > 1 and lw_info.single_row_multi_nozzle) else 1

                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")

                air_expelled = min(tip_tracker.air_gap_nl, vol_nl)
                liq_nl = max(0, vol_nl - air_expelled)

                if wk == "TRASH" or lw_info.is_trash:
                    vol_before = 0
                    delta_nl = 0
                    vol_after = 0
                    max_vol_nl = None
                    if not failed and tip_tracker.has_tip:
                        tip_tracker.air_gap_nl = max(0, tip_tracker.air_gap_nl - air_expelled)
                        tip_tracker.held_volume_nl = max(0, tip_tracker.held_volume_nl - vol_nl)
                else:
                    max_vol_nl = _well_max_nl(lw_info, w_name, wk)
                    vol_before = well_volumes_nl.get(wk, 0)
                    well_loc = params.get("wellLocation")
                    origin_str = (
                        str(well_loc.get("origin") or "bottom").lower()
                        if isinstance(well_loc, Mapping)
                        else "bottom"
                    )
                    if (
                        tip_tracker.has_tip
                        and vol_before > 0
                        and origin_str != "top"
                        and not lw_info.is_wash_station
                        and any(prev_d != wk for prev_d in tip_tracker.dest_liquid_wells)
                    ):
                        tip_tracker.reuse_count += 1
                        anomalies.append("cross_contamination_tip_reuse")

                    attempted_after = vol_before + (liq_nl * mult)
                    if max_vol_nl is not None and attempted_after > max_vol_nl:
                        anomalies.append("well_overflow")

                    if not failed:
                        delta_nl = liq_nl * mult
                        vol_after = attempted_after
                        well_volumes_nl[wk] = vol_after
                        if tip_tracker.has_tip:
                            tip_tracker.air_gap_nl = max(0, tip_tracker.air_gap_nl - air_expelled)
                            tip_tracker.held_volume_nl = max(0, tip_tracker.held_volume_nl - vol_nl)
                            if lw_info.is_wash_station:
                                tip_tracker.washed_since_contact = True
                                tip_tracker.clear_contacts()
                            elif vol_before == 0:
                                tip_tracker.clean_dispensed_wells.add(wk)
                            elif origin_str != "top":
                                tip_tracker.washed_since_contact = False
                                if wk not in tip_tracker.contacted_wells:
                                    tip_tracker.contacted_wells.append(wk)
                                if wk not in tip_tracker.dest_liquid_wells:
                                    tip_tracker.dest_liquid_wells.append(wk)
                    else:
                        delta_nl = 0
                        vol_after = vol_before

            elif ctype == "mix":
                lw_id = str(params.get("labwareId") or "plate")
                w_name = str(params.get("wellName") or "A1")
                lw_info = _ensure_labware(lw_id, params, result)
                wk = _canonical_well_key(lw_info, w_name)
                well_key = wk
                src_well = wk
                dst_well = wk
                max_vol_nl = _well_max_nl(lw_info, w_name, wk)
                mix_vol_nl = ul_to_nl(float(params.get("volume") or 0.0))
                vol_before = well_volumes_nl.get(wk, 0)
                vol_after = vol_before

                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_aspirate")
                elif not lw_info.is_wash_station and tip_tracker.is_cross_contaminated_for(wk):
                    tip_tracker.reuse_count += 1
                    anomalies.append("cross_contamination_tip_reuse")

                if mix_vol_nl > vol_before:
                    anomalies.append("well_underflow")
                if max_vol_nl is not None and vol_before > max_vol_nl:
                    anomalies.append("well_overflow")

                if not failed and tip_tracker.has_tip:
                    if lw_info.is_wash_station:
                        tip_tracker.washed_since_contact = True
                        tip_tracker.clear_contacts()
                    else:
                        tip_tracker.washed_since_contact = False
                        if wk not in tip_tracker.contacted_wells:
                            tip_tracker.contacted_wells.append(wk)
                        if wk not in tip_tracker.clean_dispensed_wells and wk not in tip_tracker.dest_liquid_wells:
                            tip_tracker.dest_liquid_wells.append(wk)

            elif ctype in ("blowOut", "blowout", "blowOutInPlace"):
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")
                elif not failed:
                    tip_tracker.held_volume_nl = 0
                    tip_tracker.air_gap_nl = 0
                if params.get("labwareId") is not None:
                    lw_info = _ensure_labware(str(params["labwareId"]), params, result)
                    w_name = str(params.get("wellName") or "A1")
                    wk = _canonical_well_key(lw_info, w_name)
                    well_key = wk
                    dst_well = wk
                    if wk != "TRASH":
                        vol_before = well_volumes_nl.get(wk, 0)
                        vol_after = vol_before
                        max_vol_nl = _well_max_nl(lw_info, w_name, wk)

            elif ctype == "touchTip":
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")
                if params.get("labwareId") is not None:
                    lw_info = _ensure_labware(str(params["labwareId"]), params, result)
                    w_name = str(params.get("wellName") or "A1")
                    wk = _canonical_well_key(lw_info, w_name)
                    well_key = wk
                    vol_before = well_volumes_nl.get(wk, 0)
                    vol_after = vol_before
                    max_vol_nl = _well_max_nl(lw_info, w_name, wk)

            dedup_anomalies = tuple(dict.fromkeys(anomalies))
            for code in dedup_anomalies:
                anomaly_counts[code] = anomaly_counts.get(code, 0) + 1

            steps.append(
                TrajectoryStep(
                    run_id=run_id,
                    split=split,
                    schema_family="opentrons_http_v3",
                    step_index=len(steps),
                    command_id=cmd_id,
                    command_type=ctype,
                    status=status,
                    pipette_or_device=actor,
                    well_key=well_key,
                    source_well=src_well,
                    dest_well=dst_well,
                    volume_before_nl=vol_before,
                    delta_nl=delta_nl,
                    volume_after_nl=vol_after,
                    max_volume_nl=max_vol_nl,
                    has_tip_before=has_tip_before,
                    has_tip=tip_tracker.has_tip,
                    tip_origin=tip_tracker.tip_origin,
                    reuse_count=tip_tracker.reuse_count,
                    duration_ms=dur_ms,
                    dispatch_latency_ms=disp_ms,
                    anomalies=dedup_anomalies,
                    error_detail=err_detail,
                    provenance=provenance,
                )
            )

        final_tips = {
            k: v.snapshot()
            for k, v in tips.items()
            if k != "_default" or v.has_tip or v.reuse_count > 0
        }
        return ReconstructedRun(
            run_id=run_id,
            schema_family="opentrons_http_v3",
            provenance=provenance,
            steps=tuple(steps),
            final_well_volumes_nl=dict(well_volumes_nl),
            final_tip_states=final_tips,
            anomaly_counts=anomaly_counts,
            total_duration_ms=round(total_duration_ms, 3),
        )

    def _reconstruct_opentrons_sim(
        self,
        payload: Any,
        *,
        run_id: str,
        split: SplitName,
        provenance: RunlogProvenance,
        seed_volumes_nl: dict[str, int],
        seed_capacities_nl: dict[str, int],
    ) -> ReconstructedRun:
        nodes: Sequence[Any]
        if isinstance(payload, Mapping):
            raw_tree = payload.get("runlog") or payload.get("logs") or payload.get("command_tree") or ()
            nodes = raw_tree if isinstance(raw_tree, Sequence) else ()
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            nodes = payload
        else:
            raise RunlogSchemaError("Invalid opentrons.simulate command tree")

        flat_nodes: list[Mapping[str, Any]] = []

        def _flatten(seq: Sequence[Any]) -> None:
            for item in seq:
                if not isinstance(item, Mapping):
                    continue
                flat_nodes.append(item)
                children = item.get("logs")
                if isinstance(children, Sequence) and not isinstance(children, (str, bytes)):
                    _flatten(children)

        _flatten(nodes)

        leaf_entries: list[Mapping[str, Any]] = []
        skip_above_level: int | None = None
        total_n = len(flat_nodes)
        for i, node in enumerate(flat_nodes):
            raw_lvl = node.get("level")
            lvl = raw_lvl if isinstance(raw_lvl, int) and not isinstance(raw_lvl, bool) else 0
            if skip_above_level is not None:
                if lvl > skip_above_level:
                    continue
                skip_above_level = None

            pl = node.get("payload")
            text = str(pl.get("text") or "").strip() if isinstance(pl, Mapping) else ""
            if not text:
                continue

            # Air gap in opentrons.simulate emits a sub-aspirate at level + 1; keep only the air_gap node.
            if _SIM_AIR_GAP_RE.match(text):
                leaf_entries.append(node)
                skip_above_level = lvl
                continue

            # Skip composite parent header ('Transferring...', 'Mixing...', 'Distributing...') if children follow.
            if _SIM_COMPOSITE_HEADER_RE.match(text) and i + 1 < total_n:
                nxt_lvl_raw = flat_nodes[i + 1].get("level")
                nxt_lvl = (
                    nxt_lvl_raw
                    if isinstance(nxt_lvl_raw, int) and not isinstance(nxt_lvl_raw, bool)
                    else 0
                )
                if nxt_lvl > lvl:
                    continue

            leaf_entries.append(node)

        well_volumes_nl: dict[str, int] = dict(seed_volumes_nl)
        well_caps_nl: dict[str, int] = dict(seed_capacities_nl)
        tips: dict[str, _MutableTipTracker] = {}
        steps: list[TrajectoryStep] = []
        anomaly_counts: dict[str, int] = {}
        prev_completed_s: float | None = None
        total_duration_ms = 0.0

        def _resolve_sim_well(slot: str, lw_title: str, well: str) -> tuple[str, int | None, bool]:
            w_up = well.strip().upper()
            slug = re.sub(r"[^A-Za-z0-9_]+", "_", lw_title.strip()).strip("_").lower()
            wk = f"{slot}:{slug}:{w_up}"
            if wk not in well_volumes_nl:
                for alt in (f"{slot}:{w_up}", f"slot_{slot}:{w_up}", f"{lw_title}:{w_up}"):
                    if alt in well_volumes_nl:
                        well_volumes_nl[wk] = well_volumes_nl.pop(alt)
                        break
            cap_nl = well_caps_nl.get(wk)
            is_wash = any(t in lw_title.lower() for t in ("wash", "rinse", "bleach"))
            if cap_nl is None:
                for alt in (f"{slot}:{w_up}", f"slot_{slot}:{w_up}", f"{lw_title}:{w_up}"):
                    if alt in well_caps_nl:
                        cap_nl = well_caps_nl[alt]
                        break
            if cap_nl is None:
                cap_nl, _, _ = _infer_capacity_nl_from_name(lw_title)
            return wk, cap_nl, is_wash

        for idx, node in enumerate(leaf_entries):
            pl = node.get("payload")
            pl_map: Mapping[str, Any] = pl if isinstance(pl, Mapping) else {}
            text = str(pl_map.get("text") or "").strip()
            inst_raw = pl_map.get("instrument") or node.get("pipette") or "default_pipette"
            actor = str(inst_raw)
            status = str(node.get("status") or "succeeded")
            err_detail = _extract_error_detail(node)

            tip_tracker = tips.setdefault(actor, _MutableTipTracker())
            has_tip_before = tip_tracker.has_tip
            anomalies: list[str] = []
            failed = _is_failed_status(status, err_detail)
            if failed:
                anomalies.append("command_failed")

            ctype = "comment"
            well_key: str | None = None
            src_well: str | None = None
            dst_well: str | None = None
            vol_before = 0
            delta_nl = 0
            vol_after = 0
            max_vol_nl: int | None = None
            planned_wait_ms = 0.0

            m = _SIM_PICK_UP_RE.match(text)
            if m is not None:
                ctype = "pickUpTip"
                origin = f"{m.group('slot')}:{m.group('lw').strip()}:{m.group('well').upper()}"
                well_key = origin
                if tip_tracker.has_tip:
                    anomalies.append("double_pick_up_tip")
                if not failed:
                    tip_tracker.has_tip = True
                    tip_tracker.tip_origin = origin
                    tip_tracker.reuse_count = 0
                    tip_tracker.held_volume_nl = 0
                    tip_tracker.air_gap_nl = 0
                    tip_tracker.clear_contacts()
                    tip_tracker.washed_since_contact = True
            elif (m := _SIM_DROP_TRASH_RE.match(text)) is not None or (
                m := _SIM_DROP_WELL_RE.match(text)
            ) is not None:
                ctype = "dropTip"
                well_key = "TRASH"
                if not tip_tracker.has_tip:
                    anomalies.append("drop_tip_without_tip")
                if not failed:
                    tip_tracker.has_tip = False
                    tip_tracker.tip_origin = None
                    tip_tracker.reuse_count = 0
                    tip_tracker.held_volume_nl = 0
                    tip_tracker.air_gap_nl = 0
                    tip_tracker.clear_contacts()
                    tip_tracker.washed_since_contact = True
            elif (m := _SIM_ASPIRATE_RE.match(text)) is not None:
                ctype = "aspirate"
                vol_nl = ul_to_nl(float(m.group("vol")))
                wk, max_vol_nl, is_wash = _resolve_sim_well(
                    m.group("slot"), m.group("lw"), m.group("well")
                )
                well_key = wk
                src_well = wk
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_aspirate")
                elif not is_wash and tip_tracker.is_cross_contaminated_for(wk):
                    tip_tracker.reuse_count += 1
                    anomalies.append("cross_contamination_tip_reuse")

                vol_before = well_volumes_nl.get(wk, 0)
                attempted_after = vol_before - vol_nl
                if attempted_after < 0:
                    anomalies.append("well_underflow")
                if not failed:
                    delta_nl = -vol_nl
                    vol_after = attempted_after
                    well_volumes_nl[wk] = vol_after
                    if tip_tracker.has_tip:
                        tip_tracker.held_volume_nl += vol_nl
                        if is_wash:
                            tip_tracker.washed_since_contact = True
                            tip_tracker.clear_contacts()
                        else:
                            tip_tracker.washed_since_contact = False
                            if wk not in tip_tracker.contacted_wells:
                                tip_tracker.contacted_wells.append(wk)
                else:
                    vol_after = vol_before
            elif (m := _SIM_AIR_GAP_RE.match(text)) is not None:
                ctype = "airGap"
                ag_nl = ul_to_nl(float(m.group("vol")))
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_aspirate")
                elif not failed:
                    tip_tracker.air_gap_nl += ag_nl
                    tip_tracker.held_volume_nl += ag_nl
            elif (m := _SIM_DISPENSE_TRASH_RE.match(text)) is not None:
                ctype = "dispense"
                vol_nl = ul_to_nl(float(m.group("vol")))
                well_key = "TRASH"
                dst_well = "TRASH"
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")
                elif not failed:
                    air_expelled = min(tip_tracker.air_gap_nl, vol_nl)
                    tip_tracker.air_gap_nl = max(0, tip_tracker.air_gap_nl - air_expelled)
                    tip_tracker.held_volume_nl = max(0, tip_tracker.held_volume_nl - vol_nl)
            elif (m := _SIM_DISPENSE_WELL_RE.match(text)) is not None:
                ctype = "dispense"
                vol_nl = ul_to_nl(float(m.group("vol")))
                wk, max_vol_nl, is_wash = _resolve_sim_well(
                    m.group("slot"), m.group("lw"), m.group("well")
                )
                well_key = wk
                dst_well = wk
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")
                air_expelled = min(tip_tracker.air_gap_nl, vol_nl)
                liq_nl = max(0, vol_nl - air_expelled)
                vol_before = well_volumes_nl.get(wk, 0)
                if (
                    tip_tracker.has_tip
                    and vol_before > 0
                    and not is_wash
                    and any(prev_d != wk for prev_d in tip_tracker.dest_liquid_wells)
                ):
                    tip_tracker.reuse_count += 1
                    anomalies.append("cross_contamination_tip_reuse")
                attempted_after = vol_before + liq_nl
                if max_vol_nl is not None and attempted_after > max_vol_nl:
                    anomalies.append("well_overflow")
                if not failed:
                    delta_nl = liq_nl
                    vol_after = attempted_after
                    well_volumes_nl[wk] = vol_after
                    if tip_tracker.has_tip:
                        tip_tracker.air_gap_nl = max(0, tip_tracker.air_gap_nl - air_expelled)
                        tip_tracker.held_volume_nl = max(0, tip_tracker.held_volume_nl - vol_nl)
                        if is_wash:
                            tip_tracker.washed_since_contact = True
                            tip_tracker.clear_contacts()
                        elif vol_before == 0:
                            tip_tracker.clean_dispensed_wells.add(wk)
                        else:
                            tip_tracker.washed_since_contact = False
                            if wk not in tip_tracker.contacted_wells:
                                tip_tracker.contacted_wells.append(wk)
                            if wk not in tip_tracker.dest_liquid_wells:
                                tip_tracker.dest_liquid_wells.append(wk)
                else:
                    vol_after = vol_before
            elif (m := _SIM_BLOW_OUT_TRASH_RE.match(text)) is not None:
                ctype = "blowOut"
                well_key = "TRASH"
                dst_well = "TRASH"
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")
                elif not failed:
                    tip_tracker.held_volume_nl = 0
                    tip_tracker.air_gap_nl = 0
            elif (m := _SIM_BLOW_OUT_WELL_RE.match(text)) is not None:
                ctype = "blowOut"
                wk, max_vol_nl, _ = _resolve_sim_well(
                    m.group("slot"), m.group("lw"), m.group("well")
                )
                well_key = wk
                dst_well = wk
                vol_before = well_volumes_nl.get(wk, 0)
                vol_after = vol_before
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")
                elif not failed:
                    tip_tracker.held_volume_nl = 0
                    tip_tracker.air_gap_nl = 0
            elif text.startswith("Touching tip"):
                ctype = "touchTip"
                if not tip_tracker.has_tip:
                    anomalies.append("tip_missing_dispense")
            elif (m := _SIM_DELAY_MIN_SEC_RE.match(text)) is not None:
                ctype = "waitForDuration"
                secs_total = float(m.group("mins")) * 60.0 + float(m.group("secs"))
                planned_wait_ms = secs_total * 1000.0
            elif (m := _SIM_DELAY_SEC_RE.match(text)) is not None:
                ctype = "waitForDuration"
                planned_wait_ms = float(m.group("secs")) * 1000.0
            elif "thermocycler" in text.lower():
                ctype = "thermocycler/action"
            elif "heater-shaker" in text.lower() or "heatershaker" in text.lower():
                ctype = "heaterShaker/action"

            dur_ms, disp_ms, prev_completed_s, is_stalled = self._compute_timing(
                created_at=node.get("createdAt"),
                started_at=node.get("startedAt"),
                completed_at=node.get("completedAt"),
                prev_completed_s=prev_completed_s,
                planned_wait_ms=planned_wait_ms,
                status=status,
            )
            if dur_ms is None and planned_wait_ms > 0.0:
                dur_ms = round(planned_wait_ms, 3)
            if dur_ms is not None:
                total_duration_ms += dur_ms
            if is_stalled:
                anomalies.append("stalled_hardware_command")

            dedup_anomalies = tuple(dict.fromkeys(anomalies))
            for code in dedup_anomalies:
                anomaly_counts[code] = anomaly_counts.get(code, 0) + 1

            steps.append(
                TrajectoryStep(
                    run_id=run_id,
                    split=split,
                    schema_family="opentrons_simulate_tree",
                    step_index=len(steps),
                    command_id=str(node.get("id") or f"sim_{idx:04d}"),
                    command_type=ctype,
                    status=status,
                    pipette_or_device=actor,
                    well_key=well_key,
                    source_well=src_well,
                    dest_well=dst_well,
                    volume_before_nl=vol_before,
                    delta_nl=delta_nl,
                    volume_after_nl=vol_after,
                    max_volume_nl=max_vol_nl,
                    has_tip_before=has_tip_before,
                    has_tip=tip_tracker.has_tip,
                    tip_origin=tip_tracker.tip_origin,
                    reuse_count=tip_tracker.reuse_count,
                    duration_ms=dur_ms,
                    dispatch_latency_ms=disp_ms,
                    anomalies=dedup_anomalies,
                    error_detail=err_detail,
                    provenance=provenance,
                )
            )

        return ReconstructedRun(
            run_id=run_id,
            schema_family="opentrons_simulate_tree",
            provenance=provenance,
            steps=tuple(steps),
            final_well_volumes_nl=dict(well_volumes_nl),
            final_tip_states={k: v.snapshot() for k, v in tips.items()},
            anomaly_counts=anomaly_counts,
            total_duration_ms=round(total_duration_ms, 3),
        )

    def _reconstruct_plateshuttle(
        self,
        payload: Any,
        *,
        run_id: str,
        split: SplitName,
        provenance: RunlogProvenance,
        seed_volumes_nl: dict[str, int],
        seed_capacities_nl: dict[str, int],
    ) -> ReconstructedRun:
        ops: Sequence[Any]
        if isinstance(payload, Mapping):
            raw_ops = (
                payload.get("operations")
                or payload.get("transfers")
                or payload.get("records")
                or payload.get("logs")
                or payload.get("events")
                or ()
            )
            ops = raw_ops if isinstance(raw_ops, Sequence) else ()
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            ops = payload
        else:
            raise RunlogSchemaError("Invalid PlateShuttle workcell transfer log")

        plate_volumes_nl: dict[str, int] = dict(seed_volumes_nl)
        plate_caps_nl: dict[str, int] = dict(seed_capacities_nl)
        slot_occupancy: dict[str, str] = {}
        steps: list[TrajectoryStep] = []
        anomaly_counts: dict[str, int] = {}
        prev_end_s: float | None = None
        total_duration_ms = 0.0

        for idx, raw_op in enumerate(ops):
            if not isinstance(raw_op, Mapping):
                continue
            device = str(raw_op.get("device") or "plateshuttle")
            operation = str(raw_op.get("operation") or "transfer_plate")
            src_slot = str(raw_op.get("source_slot") or "").strip() or None
            dst_slot = str(raw_op.get("dest_slot") or "").strip() or None
            plate_id = str(raw_op.get("plate_id") or f"plate_{idx}")
            status = str(raw_op.get("status") or "succeeded")
            err_detail = _extract_error_detail(raw_op)

            raw_dur_s = raw_op.get("duration_s")
            dur_ms: float | None = None
            if not isinstance(raw_dur_s, bool) and isinstance(raw_dur_s, (int, float)):
                dur_val = float(raw_dur_s)
                if math.isfinite(dur_val) and dur_val >= 0.0:
                    dur_ms = round(dur_val * 1000.0, 3)

            ts_s = _parse_iso_timestamp_s(raw_op.get("timestamp"))
            disp_ms: float | None = None
            if ts_s is not None and prev_end_s is not None:
                disp_ms = round(max(0.0, (ts_s - prev_end_s) * 1000.0), 3)
            if ts_s is not None:
                prev_end_s = ts_s + ((dur_ms / 1000.0) if dur_ms is not None else 0.0)
            if dur_ms is not None:
                total_duration_ms += dur_ms

            anomalies: list[str] = []
            low_status = status.strip().lower()
            failed = low_status not in {"ok", "succeeded", "completed", "success"} or err_detail is not None
            if failed:
                anomalies.append("command_failed")
            if dur_ms is not None and dur_ms > self.stall_threshold_ms:
                anomalies.append("stalled_hardware_command")

            # Track workcell slot occupancy & optional nanoliter reagent additions on dispenser stations
            if src_slot is not None:
                occupant = slot_occupancy.get(src_slot)
                if occupant is not None and occupant != plate_id:
                    anomalies.append("slot_source_mismatch")
                elif not failed:
                    slot_occupancy.pop(src_slot, None)

            if dst_slot is not None and not failed:
                dest_occ = slot_occupancy.get(dst_slot)
                if dest_occ is not None and dest_occ != plate_id:
                    anomalies.append("slot_collision")
                slot_occupancy[dst_slot] = plate_id

            vol_before = plate_volumes_nl.get(plate_id, 0)
            raw_delta_nl = raw_op.get("delta_nl")
            raw_delta_ul = raw_op.get("delta_ul")
            step_delta_nl = 0
            if not isinstance(raw_delta_nl, bool) and isinstance(raw_delta_nl, (int, float)):
                step_delta_nl = round(float(raw_delta_nl))
            elif not isinstance(raw_delta_ul, bool) and isinstance(raw_delta_ul, (int, float)):
                step_delta_nl = ul_to_nl(float(raw_delta_ul))

            max_vol_nl = plate_caps_nl.get(plate_id)
            if max_vol_nl is None and not isinstance(raw_op.get("max_volume_nl"), bool) and isinstance(
                raw_op.get("max_volume_nl"), (int, float)
            ):
                max_vol_nl = round(float(raw_op["max_volume_nl"]))

            attempted_after = vol_before + step_delta_nl
            if attempted_after < 0:
                anomalies.append("well_underflow")
            if max_vol_nl is not None and attempted_after > max_vol_nl:
                anomalies.append("well_overflow")

            if not failed:
                delta_nl = step_delta_nl
                vol_after = attempted_after
                plate_volumes_nl[plate_id] = vol_after
            else:
                delta_nl = 0
                vol_after = vol_before

            dedup_anomalies = tuple(dict.fromkeys(anomalies))
            for code in dedup_anomalies:
                anomaly_counts[code] = anomaly_counts.get(code, 0) + 1

            steps.append(
                TrajectoryStep(
                    run_id=run_id,
                    split=split,
                    schema_family="plateshuttle_workcell",
                    step_index=len(steps),
                    command_id=str(raw_op.get("id") or f"ps_{idx:04d}"),
                    command_type=operation,
                    status=status,
                    pipette_or_device=device,
                    well_key=plate_id,
                    source_well=src_slot,
                    dest_well=dst_slot,
                    volume_before_nl=vol_before,
                    delta_nl=delta_nl,
                    volume_after_nl=vol_after,
                    max_volume_nl=max_vol_nl,
                    has_tip_before=False,
                    has_tip=False,
                    tip_origin=None,
                    reuse_count=0,
                    duration_ms=dur_ms,
                    dispatch_latency_ms=disp_ms,
                    anomalies=dedup_anomalies,
                    error_detail=err_detail,
                    provenance=provenance,
                )
            )

        return ReconstructedRun(
            run_id=run_id,
            schema_family="plateshuttle_workcell",
            provenance=provenance,
            steps=tuple(steps),
            final_well_volumes_nl=dict(plate_volumes_nl),
            final_tip_states={},
            anomaly_counts=anomaly_counts,
            total_duration_ms=round(total_duration_ms, 3),
        )


def _discover_runlog_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p
            for p in target.rglob("*.json")
            if p.name != "manifest.json" and not p.name.endswith(".summary.json")
        )
    raise FileNotFoundError(f"Runlog input path does not exist: {target}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m stepbot.log_pipeline``."""
    parser = argparse.ArgumentParser(
        prog="python -m stepbot.log_pipeline",
        description="Reconstruct nanoliter execution trajectories from robot runlogs.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input JSON runlog file or directory of JSON runlogs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .jsonl trajectory dataset path.",
    )
    parser.add_argument(
        "--source-repo",
        type=str,
        default="",
        help="Fallback provenance source_repo when not embedded in input JSON.",
    )
    parser.add_argument(
        "--license",
        dest="spdx_license",
        type=str,
        default="",
        help="Fallback SPDX license identifier (e.g., Apache-2.0, MIT, USER-OWNED).",
    )
    parser.add_argument(
        "--doi",
        type=str,
        default=None,
        help="Optional dataset DOI (e.g., 10.5281/zenodo.15357369).",
    )
    parser.add_argument(
        "--stall-threshold-ms",
        type=float,
        default=DEFAULT_STALL_THRESHOLD_MS,
        help="Maximum non-wait command execution time (ms) before flagging stalled hardware.",
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "val", "test"),
        default="all",
        help="Export all splits or filter to a single run_id-disjoint split.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write export summary metadata JSON.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    files = _discover_runlog_files(args.input)
    if not files:
        raise SystemExit(f"No JSON runlog files found under {args.input}")

    fallback_prov: dict[str, Any] | None = None
    if args.source_repo or args.spdx_license or args.doi:
        fallback_prov = {
            "source_repo": args.source_repo,
            "spdx_license": args.spdx_license,
            "doi": args.doi,
        }

    pipeline = RobotRunlogPipeline(stall_threshold_ms=args.stall_threshold_ms)
    runs: list[ReconstructedRun] = []
    for file_path in files:
        raw_data = json.loads(file_path.read_text(encoding="utf-8"))
        runs.append(
            pipeline.process_run(
                raw_data,
                provenance=fallback_prov,
                run_id=file_path.stem if isinstance(raw_data, list) else None,
            )
        )

    split_choice: SplitName | Literal["all"] = args.split
    summary = pipeline.export_jsonl(runs, args.output, split_filter=split_choice)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
