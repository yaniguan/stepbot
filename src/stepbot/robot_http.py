"""Zero-dependency Opentrons Robot Server HTTP Run API v2 hardware adapter & pre-flight gate (`:31950`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import math
import threading
import time
from typing import Any, Protocol, runtime_checkable
import urllib.error
import urllib.parse
import urllib.request
import uuid

from stepbot.catalog import get_pipette_spec, is_flex_pipette
from stepbot.models import McpSecurityViolation, ProtocolSpec

OPENTRONS_HTTP_API_VERSION = "3"

# Physical OT-2 / Flex calibration & offset safety envelopes
MIN_SAFE_LABWARE_Z_OFFSET_MM = -5.0
MAX_SAFE_LABWARE_Z_OFFSET_MM = 20.0
MAX_SAFE_LABWARE_XY_OFFSET_MM = 15.0
MIN_SAFE_TIP_LENGTH_MM = 15.0
MAX_SAFE_TIP_LENGTH_MM = 120.0
MIN_SAFE_INSTRUMENT_Z_OFFSET_MM = -5.0
MAX_SAFE_INSTRUMENT_OFFSET_MM = 20.0

_ACTIVE_RUN_STATUSES: frozenset[str] = frozenset(
    {"running", "paused", "finishing", "awaiting-recovery", "awaiting-recovery-paused"}
)
_TERMINAL_RUN_STATUSES: frozenset[str] = frozenset(
    {"succeeded", "failed", "stopped", "blocked-by-open-door"}
)
_VALID_RUN_ACTIONS: frozenset[str] = frozenset({"play", "pause", "stop"})
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_GENESIS_CHAIN_HASH = "0" * 64

# Versioned OT-2 hardware model prefixes -> canonical stepbot pipette names
_HW_MODEL_ALIASES: dict[str, str] = {
    "p10_single_v1": "p10_single",
    "p10_multi_v1": "p10_multi",
    "p20_single_v2": "p20_single_gen2",
    "p20_multi_v2": "p20_multi_gen2",
    "p50_single_v1": "p50_single",
    "p50_multi_v1": "p50_multi",
    "p300_single_v1": "p300_single",
    "p300_multi_v1": "p300_multi",
    "p300_single_v2": "p300_single_gen2",
    "p300_multi_v2": "p300_multi_gen2",
    "p1000_single_v1": "p1000_single",
    "p1000_single_v2": "p1000_single_gen2",
    "p50_single_flex": "flex_1channel_50",
    "p1000_single_flex": "flex_1channel_1000",
    "p50_multi_flex": "flex_8channel_50",
    "p1000_multi_flex": "flex_8channel_1000",
}


def _finite_coord(raw: Any, label: str, rule: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise McpSecurityViolation(rule, f"{label} must be a finite number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise McpSecurityViolation(rule, f"{label} must be a finite number, got {raw!r}")
    return val


def normalize_hardware_pipette_model(
    instrument_name: str | None,
    instrument_model: str | None = None,
) -> str | None:
    """Resolve an Opentrons `/instruments` name or versioned model string to canonical `stepbot` model."""
    for candidate in (instrument_name, instrument_model):
        if isinstance(candidate, str) and candidate.strip():
            tok = candidate.strip()
            if get_pipette_spec(tok) is not None:
                return tok
            # Strip minor hardware revision suffix such as 'p300_single_v2.1' -> 'p300_single_v2'
            dot_idx = tok.find(".")
            prefix = tok[:dot_idx] if dot_idx > 0 else tok
            if prefix in _HW_MODEL_ALIASES:
                return _HW_MODEL_ALIASES[prefix]
            for hw_prefix, canonical in _HW_MODEL_ALIASES.items():
                if tok.startswith(hw_prefix):
                    return canonical
    return None


def _classify_robot_family(robot_model: str) -> str | None:
    """Classify a `/health` `robot_model` string into `'OT-2'`, `'Flex'`, or `None` if unknown."""
    upper = robot_model.strip().upper()
    if not upper:
        return None
    if "OT-3" in upper or "FLEX" in upper:
        return "Flex"
    if "OT-2" in upper or "OT2" in upper:
        return "OT-2"
    return None


def validate_labware_offsets(
    offsets: Sequence[Mapping[str, Any]],
    *,
    min_z_mm: float = MIN_SAFE_LABWARE_Z_OFFSET_MM,
    max_z_mm: float = MAX_SAFE_LABWARE_Z_OFFSET_MM,
    max_xy_mm: float = MAX_SAFE_LABWARE_XY_OFFSET_MM,
) -> list[dict[str, Any]]:
    """Validate Opentrons `labwareOffsets` vectors, rejecting `z < -5.0 mm` deck-crash hazards."""
    validated: list[dict[str, Any]] = []
    for idx, entry in enumerate(offsets):
        if not isinstance(entry, Mapping):
            raise McpSecurityViolation(
                "mcp_unsafe_labware_offset",
                f"labwareOffsets[{idx}] must be a mapping",
            )
        uri = str(entry.get("definitionUri", f"<offset_{idx}>")).strip()
        if not uri:
            raise McpSecurityViolation(
                "mcp_unsafe_labware_offset",
                f"labwareOffsets[{idx}] missing non-empty 'definitionUri'",
            )
        vec = entry.get("vector")
        if not isinstance(vec, Mapping):
            raise McpSecurityViolation(
                "mcp_unsafe_labware_offset",
                f"labwareOffsets[{idx}] ('{uri}') missing 'vector' mapping",
            )
        dx = _finite_coord(vec.get("x"), f"labwareOffsets[{idx}].vector.x", "mcp_unsafe_labware_offset")
        dy = _finite_coord(vec.get("y"), f"labwareOffsets[{idx}].vector.y", "mcp_unsafe_labware_offset")
        dz = _finite_coord(vec.get("z"), f"labwareOffsets[{idx}].vector.z", "mcp_unsafe_labware_offset")

        if dz < min_z_mm:
            raise McpSecurityViolation(
                "mcp_unsafe_labware_offset",
                f"Labware offset '{uri}' z-offset ({dz:.3f} mm) is below safe floor "
                f"({min_z_mm:.3f} mm) and risks crashing the pipette nozzle into the deck",
            )
        if dz > max_z_mm:
            raise McpSecurityViolation(
                "mcp_unsafe_labware_offset",
                f"Labware offset '{uri}' z-offset ({dz:.3f} mm) exceeds safe ceiling ({max_z_mm:.3f} mm)",
            )
        if abs(dx) > max_xy_mm or abs(dy) > max_xy_mm:
            raise McpSecurityViolation(
                "mcp_unsafe_labware_offset",
                f"Labware offset '{uri}' lateral offset (x={dx:.3f}, y={dy:.3f} mm) "
                f"exceeds +/-{max_xy_mm:.3f} mm well-wall clearance bound",
            )
        loc = entry.get("location")
        loc_dict = dict(loc) if isinstance(loc, Mapping) else {"slotName": str(loc or "")}
        validated.append(
            {
                "definitionUri": uri,
                "location": loc_dict,
                "vector": {"x": dx, "y": dy, "z": dz},
            }
        )
    return validated


@dataclass(frozen=True)
class HardwarePreflightReport:
    """Verified physical OT-2 / Flex calibration, health, pipette, and offset pre-flight summary."""

    ok: bool
    robot_name: str
    robot_model: str
    robot_serial: str
    api_version: str
    deck_calibration_status: str
    attached_pipettes: dict[str, str]
    verified_tip_lengths_mm: dict[str, float]
    validated_labware_offsets: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "robot_name": self.robot_name,
            "robot_model": self.robot_model,
            "robot_serial": self.robot_serial,
            "api_version": self.api_version,
            "deck_calibration_status": self.deck_calibration_status,
            "attached_pipettes": dict(self.attached_pipettes),
            "verified_tip_lengths_mm": dict(self.verified_tip_lengths_mm),
            "validated_labware_offsets": self.validated_labware_offsets,
        }


@dataclass(frozen=True)
class HardwareRunResult:
    """Terminal execution summary returned by an Opentrons Robot Server HTTP v2 run."""

    ok: bool
    protocol_id: str
    run_id: str
    run_status: str
    robot_name: str
    robot_model: str
    api_version: str
    command_count: int = 0
    errors: tuple[str, ...] = ()


@runtime_checkable
class HardwareRunAdapter(Protocol):
    """Transport interface for hardware-in-the-loop Opentrons protocol execution."""

    def preflight_check(self) -> dict[str, Any]:
        """Verify robot health and ensure no active run is currently executing."""

    def upload_and_create_run(
        self,
        python_code: str,
        *,
        expected_sha256: str,
        filename: str = "stepbot_protocol.py",
    ) -> tuple[str, str]:
        """Upload LF-normalized protocol bytes and create an idle run `(protocol_id, run_id)`."""

    def play_and_wait(
        self,
        protocol_id: str,
        run_id: str,
        health: Mapping[str, Any],
    ) -> HardwareRunResult:
        """Start physical execution (`play`) and poll until a terminal run state is reached."""


def _encode_multipart_protocol(
    field_name: str, filename: str, file_bytes: bytes
) -> tuple[bytes, str]:
    boundary = f"stepbotBoundary{uuid.uuid4().hex}"
    header_lines = [
        f"--{boundary}".encode("ascii"),
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"'.encode(
            "ascii"
        ),
        b"Content-Type: text/x-python; charset=utf-8",
        b"",
        file_bytes,
        f"--{boundary}--".encode("ascii"),
        b"",
    ]
    body = b"\r\n".join(header_lines)
    content_type = f"multipart/form-data; boundary={boundary}"
    return body, content_type


class OpentronsHttpRunAdapter:
    """Stdlib `urllib.request` client for the Opentrons Robot Server HTTP Run API v2 (`:31950`).

    Supports both basic health/busy pre-flight and strict physical OT-2 pre-flight gating
    (`verify_hardware_preflight`: `/health`, `/calibration/status`, `/instruments`,
    `/calibration/tip_length`, and `z >= -5.0 mm` labware offset validation) plus live
    run control (`play`, `pause`, `emergency_stop`).
    """

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 300.0,
        poll_interval_s: float = 0.5,
        *,
        request_timeout_s: float = 15.0,
        protocol_spec: ProtocolSpec | None = None,
        strict_calibration: bool = False,
        labware_offsets: Sequence[Mapping[str, Any]] | None = None,
        min_z_offset_mm: float = MIN_SAFE_LABWARE_Z_OFFSET_MM,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty HTTP(S) URL")
        parsed = urllib.parse.urlsplit(base_url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(
                f"Invalid robot base_url {base_url!r}: expected 'http://<host>:31950' or 'https://...'"
            )
        if isinstance(timeout_s, bool) or timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if isinstance(poll_interval_s, bool) or poll_interval_s < 0:
            raise ValueError("poll_interval_s must be >= 0")
        if isinstance(request_timeout_s, bool) or request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be > 0")
        if isinstance(min_z_offset_mm, bool) or not math.isfinite(float(min_z_offset_mm)):
            raise ValueError("min_z_offset_mm must be a finite number")

        self.base_url: str = base_url.strip().rstrip("/")
        self.timeout_s: float = float(timeout_s)
        self.poll_interval_s: float = float(poll_interval_s)
        self.request_timeout_s: float = float(request_timeout_s)
        self.protocol_spec: ProtocolSpec | None = protocol_spec
        self.strict_calibration: bool = bool(strict_calibration)
        self.min_z_offset_mm: float = float(min_z_offset_mm)
        self.labware_offsets: tuple[dict[str, Any], ...] = (
            tuple(validate_labware_offsets(labware_offsets, min_z_mm=self.min_z_offset_mm))
            if labware_offsets is not None
            else ()
        )
        self.last_preflight_report: HardwarePreflightReport | None = None

        if parsed.hostname.lower() in _LOOPBACK_HOSTS:
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {
            "Opentrons-Version": OPENTRONS_HTTP_API_VERSION,
            "Accept": "application/json",
        }
        if content_type is not None:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.request_timeout_s) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()
            except OSError:
                detail = ""
            suffix = f" ({detail})" if detail else ""
            raise McpSecurityViolation(
                "mcp_hardware_http_error",
                f"Opentrons HTTP {method} {path} failed with status {exc.code}{suffix}",
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise McpSecurityViolation(
                "mcp_hardware_unreachable",
                f"Cannot reach Opentrons Robot Server at {url}: {exc}",
            ) from exc

        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                f"Non-JSON response from Opentrons {method} {path}: {exc}",
            ) from exc
        if not isinstance(decoded, dict):
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                f"Expected JSON object from Opentrons {method} {path}",
            )
        result: dict[str, Any] = {str(k): v for k, v in decoded.items()}
        return result

    def _check_health_and_idle(self) -> dict[str, str]:
        health = self._request_json("GET", "/health")
        raw_status = health.get("status")
        if raw_status is not None and str(raw_status).lower() not in ("ok", "healthy", "ready"):
            raise McpSecurityViolation(
                "mcp_hardware_unhealthy",
                f"Opentrons /health reported degraded status {raw_status!r}",
            )

        runs_payload = self._request_json("GET", "/runs")
        raw_runs = runs_payload.get("data", [])
        if not isinstance(raw_runs, list):
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                "Expected 'data' list in Opentrons GET /runs response",
            )
        for entry in raw_runs:
            if isinstance(entry, Mapping):
                status = str(entry.get("status", ""))
                if status in _ACTIVE_RUN_STATUSES:
                    active_id = str(entry.get("id", "<unknown>"))
                    raise McpSecurityViolation(
                        "mcp_hardware_busy",
                        f"Robot server already has an active run '{active_id}' in state {status!r}",
                    )
        return {
            "name": str(health.get("name", "opentrons-robot")),
            "api_version": str(health.get("api_version", "")),
            "robot_model": str(health.get("robot_model", health.get("robot_serial", "OT-2"))),
            "robot_serial": str(health.get("robot_serial", "")),
        }

    def verify_hardware_preflight(
        self,
        protocol_spec: ProtocolSpec | None = None,
        *,
        labware_offsets: Sequence[Mapping[str, Any]] | None = None,
        require_tip_length: bool = True,
    ) -> HardwarePreflightReport:
        """Enforce strict physical OT-2 / Flex health, calibration, mount, tip-length, and z-offset gates."""
        spec = protocol_spec if protocol_spec is not None else self.protocol_spec
        health = self._check_health_and_idle()

        if not health["api_version"].strip():
            raise McpSecurityViolation(
                "mcp_hardware_unhealthy",
                "Opentrons /health missing non-empty 'api_version'",
            )

        if spec is not None:
            hw_family = _classify_robot_family(health["robot_model"])
            if hw_family is None or hw_family != spec.robot_type:
                raise McpSecurityViolation(
                    "mcp_hardware_model_mismatch",
                    f"Protocol targets {spec.robot_type!r}, but robot /health reports "
                    f"robot_model={health['robot_model']!r}",
                )

        # 1. Deck calibration gate (/calibration/status)
        cal_payload = self._request_json("GET", "/calibration/status")
        deck_cal = cal_payload.get("deckCalibration")
        if not isinstance(deck_cal, Mapping):
            raise McpSecurityViolation(
                "mcp_deck_uncalibrated",
                "Opentrons /calibration/status missing 'deckCalibration' object",
            )
        deck_cal_status = str(deck_cal.get("status", "")).strip()
        if deck_cal_status != "OK":
            raise McpSecurityViolation(
                "mcp_deck_uncalibrated",
                f"Physical deck calibration status is {deck_cal_status!r} (expected 'OK'); "
                "calibrate the OT-2 deck before running protocols",
            )
        cal_data = deck_cal.get("data")
        if isinstance(cal_data, Mapping) and "matrix" in cal_data:
            matrix = cal_data["matrix"]
            if not isinstance(matrix, list) or len(matrix) not in (3, 4):
                raise McpSecurityViolation(
                    "mcp_deck_uncalibrated",
                    "Invalid deckCalibration transformation matrix dimensions",
                )
            for r_i, row in enumerate(matrix):
                if not isinstance(row, list) or len(row) != len(matrix):
                    raise McpSecurityViolation(
                        "mcp_deck_uncalibrated",
                        f"Malformed row {r_i} in deckCalibration matrix",
                    )
                for c_i, cell in enumerate(row):
                    _finite_coord(
                        cell,
                        f"deckCalibration.matrix[{r_i}][{c_i}]",
                        "mcp_deck_uncalibrated",
                    )
            if float(matrix[2][2]) <= 0.0:
                raise McpSecurityViolation(
                    "mcp_deck_uncalibrated",
                    f"Non-positive z-axis scale ({matrix[2][2]}) in deckCalibration matrix",
                )

        # 2. Attached pipettes gate (/instruments)
        inst_payload = self._request_json("GET", "/instruments")
        raw_insts = inst_payload.get("data")
        if not isinstance(raw_insts, list):
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                "Expected 'data' list in Opentrons GET /instruments response",
            )
        attached_by_mount: dict[str, str] = {}
        serial_by_mount: dict[str, str] = {}
        channels_by_mount: dict[str, int] = {}

        for item in raw_insts:
            if not isinstance(item, Mapping):
                continue
            if str(item.get("instrumentType", "pipette")) != "pipette":
                continue
            if item.get("ok") is False:
                raise McpSecurityViolation(
                    "mcp_pipette_mismatch",
                    f"Attached pipette on mount {item.get('mount')!r} reported ok=False",
                )
            mount = str(item.get("mount", "")).strip()
            if mount not in ("left", "right"):
                continue
            raw_name = item.get("instrumentName")
            raw_model = item.get("instrumentModel")
            canonical = normalize_hardware_pipette_model(
                str(raw_name) if raw_name is not None else None,
                str(raw_model) if raw_model is not None else None,
            )
            if canonical is None:
                raise McpSecurityViolation(
                    "mcp_pipette_mismatch",
                    f"Unrecognized pipette on mount '{mount}': "
                    f"instrumentName={raw_name!r}, instrumentModel={raw_model!r}",
                )
            attached_by_mount[mount] = canonical
            serial_by_mount[mount] = str(item.get("serialNumber", "")).strip()
            inst_data = item.get("data")
            p_spec = get_pipette_spec(canonical)
            assert p_spec is not None
            rep_channels = p_spec.channels
            if isinstance(inst_data, Mapping):
                if "channels" in inst_data and not isinstance(inst_data["channels"], bool):
                    rep_channels = int(inst_data["channels"])
                cal_off = inst_data.get("calibratedOffset")
                if isinstance(cal_off, Mapping) and isinstance(cal_off.get("offset"), Mapping):
                    off_vec = cal_off["offset"]
                    ox = _finite_coord(
                        off_vec.get("x", 0.0),
                        f"instruments[{mount}].offset.x",
                        "mcp_unsafe_calibration_offset",
                    )
                    oy = _finite_coord(
                        off_vec.get("y", 0.0),
                        f"instruments[{mount}].offset.y",
                        "mcp_unsafe_calibration_offset",
                    )
                    oz = _finite_coord(
                        off_vec.get("z", 0.0),
                        f"instruments[{mount}].offset.z",
                        "mcp_unsafe_calibration_offset",
                    )
                    if oz < MIN_SAFE_INSTRUMENT_Z_OFFSET_MM or max(abs(ox), abs(oy), abs(oz)) > MAX_SAFE_INSTRUMENT_OFFSET_MM:
                        raise McpSecurityViolation(
                            "mcp_unsafe_calibration_offset",
                            f"Pipette '{canonical}' on mount '{mount}' has unsafe calibration "
                            f"offset (x={ox:.3f}, y={oy:.3f}, z={oz:.3f} mm)",
                        )
            channels_by_mount[mount] = rep_channels

        if spec is not None:
            for req_mount, req_pip in sorted(spec.pipettes.items()):
                actual_model = attached_by_mount.get(req_mount)
                if actual_model is None:
                    raise McpSecurityViolation(
                        "mcp_pipette_mismatch",
                        f"Compiled protocol requires pipette '{req_pip.model}' on mount "
                        f"'{req_mount}', but no pipette is attached on '{req_mount}'",
                    )
                if actual_model != req_pip.model:
                    raise McpSecurityViolation(
                        "mcp_pipette_mismatch",
                        f"Mount '{req_mount}' pipette mismatch: protocol compiled for "
                        f"'{req_pip.model}', but physical robot has '{actual_model}'",
                    )
                if channels_by_mount.get(req_mount) != req_pip.spec.channels:
                    raise McpSecurityViolation(
                        "mcp_pipette_mismatch",
                        f"Mount '{req_mount}' channel mismatch: expected {req_pip.spec.channels}, "
                        f"robot reported {channels_by_mount.get(req_mount)}",
                    )

        # 3. Tip-length calibration sanity gate (/calibration/tip_length)
        verified_tips: dict[str, float] = {}
        tip_payload = self._request_json("GET", "/calibration/tip_length")
        raw_tips = tip_payload.get("data")
        if not isinstance(raw_tips, list):
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                "Expected 'data' list in Opentrons GET /calibration/tip_length response",
            )

        # Index valid tip-length records by (pipette_serial, load_name) and load_name
        tip_by_serial_and_rack: dict[tuple[str, str], float] = {}
        tip_by_rack: dict[str, float] = {}
        for idx, t_entry in enumerate(raw_tips):
            if not isinstance(t_entry, Mapping):
                continue
            status_obj = t_entry.get("status")
            if isinstance(status_obj, Mapping) and status_obj.get("markedBad") is True:
                raise McpSecurityViolation(
                    "mcp_unsafe_tip_length",
                    f"Tip-length calibration record [{idx}] ({t_entry.get('uri')!r}) is markedBad=True",
                )
            t_len = _finite_coord(
                t_entry.get("tipLength"),
                f"tip_length[{idx}].tipLength",
                "mcp_unsafe_tip_length",
            )
            if t_len < MIN_SAFE_TIP_LENGTH_MM or t_len > MAX_SAFE_TIP_LENGTH_MM:
                raise McpSecurityViolation(
                    "mcp_unsafe_tip_length",
                    f"Tip-length calibration ({t_len:.2f} mm) for {t_entry.get('uri')!r} is outside "
                    f"physical safety bounds [{MIN_SAFE_TIP_LENGTH_MM:.1f}, {MAX_SAFE_TIP_LENGTH_MM:.1f}] mm",
                )
            uri_s = str(t_entry.get("uri", t_entry.get("tiprack", ""))).strip()
            parts = uri_s.split("/")
            load_name = parts[1] if len(parts) >= 2 else uri_s
            p_ser = str(t_entry.get("pipette", "")).strip()
            if p_ser and load_name:
                tip_by_serial_and_rack[(p_ser, load_name)] = t_len
            if load_name:
                tip_by_rack[load_name] = t_len

        if spec is not None and require_tip_length and not is_flex_pipette(
            next(iter(spec.pipettes.values())).model
        ):
            for req_mount, req_pip in sorted(spec.pipettes.items()):
                p_serial = serial_by_mount.get(req_mount, "")
                for rack_alias in req_pip.tip_racks:
                    rack_lw = spec.deck[rack_alias].load_name
                    matched_len = tip_by_serial_and_rack.get((p_serial, rack_lw))
                    if matched_len is None and not p_serial:
                        matched_len = tip_by_rack.get(rack_lw)
                    if matched_len is None:
                        raise McpSecurityViolation(
                            "mcp_unsafe_tip_length",
                            f"Missing tip-length calibration for mount '{req_mount}' "
                            f"(pipette '{req_pip.model}', serial {p_serial!r}) with tip rack '{rack_lw}'",
                        )
                    verified_tips[f"{req_mount}:{rack_lw}"] = matched_len

        # 4. Labware offset z-floor sanity gate (z >= -5.0 mm)
        eff_offsets: Sequence[Mapping[str, Any]] = (
            labware_offsets if labware_offsets is not None else self.labware_offsets
        )
        validated_offsets = validate_labware_offsets(
            eff_offsets, min_z_mm=self.min_z_offset_mm
        )

        report = HardwarePreflightReport(
            ok=True,
            robot_name=health["name"],
            robot_model=health["robot_model"],
            robot_serial=health["robot_serial"],
            api_version=health["api_version"],
            deck_calibration_status=deck_cal_status,
            attached_pipettes=attached_by_mount,
            verified_tip_lengths_mm=verified_tips,
            validated_labware_offsets=len(validated_offsets),
        )
        self.last_preflight_report = report
        return report

    def preflight_check(self) -> dict[str, Any]:
        if self.strict_calibration or self.protocol_spec is not None:
            report = self.verify_hardware_preflight()
            return {
                "name": report.robot_name,
                "api_version": report.api_version,
                "robot_model": report.robot_model,
                "robot_serial": report.robot_serial,
                "deck_calibration_status": report.deck_calibration_status,
                "attached_pipettes": dict(report.attached_pipettes),
            }
        if self.labware_offsets:
            validate_labware_offsets(self.labware_offsets, min_z_mm=self.min_z_offset_mm)
        return self._check_health_and_idle()

    def upload_and_create_run(
        self,
        python_code: str,
        *,
        expected_sha256: str,
        filename: str = "stepbot_protocol.py",
        labware_offsets: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[str, str]:
        normalized_bytes = python_code.replace("\r\n", "\n").encode("utf-8")
        actual_sha = hashlib.sha256(normalized_bytes).hexdigest()
        if actual_sha.lower() != expected_sha256.lower():
            raise McpSecurityViolation(
                "mcp_payload_binding",
                f"Protocol upload bytes SHA-256 ({actual_sha}) != verified envelope ({expected_sha256})",
            )

        eff_offsets: Sequence[Mapping[str, Any]] = (
            labware_offsets if labware_offsets is not None else self.labware_offsets
        )
        checked_offsets = validate_labware_offsets(
            eff_offsets, min_z_mm=self.min_z_offset_mm
        )

        multipart_body, content_type = _encode_multipart_protocol(
            "files", filename, normalized_bytes
        )
        proto_resp = self._request_json(
            "POST",
            "/protocols",
            body=multipart_body,
            content_type=content_type,
        )
        proto_data = proto_resp.get("data")
        if not isinstance(proto_data, Mapping) or not str(proto_data.get("id", "")).strip():
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                "Opentrons POST /protocols response missing data.id",
            )
        protocol_id = str(proto_data["id"])

        run_data_req: dict[str, Any] = {"protocolId": protocol_id}
        if checked_offsets:
            run_data_req["labwareOffsets"] = checked_offsets
        run_req_bytes = json.dumps({"data": run_data_req}, allow_nan=False).encode("utf-8")
        run_resp = self._request_json(
            "POST",
            "/runs",
            body=run_req_bytes,
            content_type="application/json",
        )
        run_data = run_resp.get("data")
        if not isinstance(run_data, Mapping) or not str(run_data.get("id", "")).strip():
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                "Opentrons POST /runs response missing data.id",
            )
        run_id = str(run_data["id"])
        return protocol_id, run_id

    def post_run_action(self, run_id: str, action_type: str) -> dict[str, Any]:
        """Issue an Opentrons run control action (`'play'`, `'pause'`, or `'stop'` E-STOP)."""
        if action_type not in _VALID_RUN_ACTIONS:
            raise ValueError(
                f"Unsupported Opentrons run action {action_type!r}; expected one of {sorted(_VALID_RUN_ACTIONS)}"
            )
        payload = json.dumps({"data": {"actionType": action_type}}).encode("utf-8")
        return self._request_json(
            "POST",
            f"/runs/{urllib.parse.quote(run_id, safe='')}/actions",
            body=payload,
            content_type="application/json",
        )

    def _post_run_action(self, run_id: str, action_type: str) -> None:
        self.post_run_action(run_id, action_type)

    def play_run(self, run_id: str) -> dict[str, Any]:
        """Start or resume physical execution (`actionType: 'play'`)."""
        return self.post_run_action(run_id, "play")

    def pause_run(self, run_id: str) -> dict[str, Any]:
        """Pause active physical execution (`actionType: 'pause'`)."""
        return self.post_run_action(run_id, "pause")

    def emergency_stop(self, run_id: str) -> dict[str, Any]:
        """Immediately halt gantry/pipette motion (`actionType: 'stop'` E-STOP)."""
        return self.post_run_action(run_id, "stop")

    def _safe_stop_run(self, run_id: str) -> None:
        try:
            self.post_run_action(run_id, "stop")
        except McpSecurityViolation:
            return

    def get_run_state(self, run_id: str) -> dict[str, Any]:
        """Fetch current `/runs/{id}` data dictionary."""
        quoted = urllib.parse.quote(run_id, safe="")
        resp = self._request_json("GET", f"/runs/{quoted}")
        run_data = resp.get("data")
        if not isinstance(run_data, Mapping):
            raise McpSecurityViolation(
                "mcp_hardware_protocol_error",
                f"Opentrons GET /runs/{run_id} missing data object",
            )
        return dict(run_data)

    def play_and_wait(
        self,
        protocol_id: str,
        run_id: str,
        health: Mapping[str, Any],
    ) -> HardwareRunResult:
        self.post_run_action(run_id, "play")
        deadline = time.monotonic() + self.timeout_s
        quoted_run = urllib.parse.quote(run_id, safe="")

        while True:
            poll_resp = self._request_json("GET", f"/runs/{quoted_run}")
            run_data = poll_resp.get("data")
            if not isinstance(run_data, Mapping):
                raise McpSecurityViolation(
                    "mcp_hardware_protocol_error",
                    f"Opentrons GET /runs/{run_id} missing data object",
                )
            status = str(run_data.get("status", ""))
            raw_errors = run_data.get("errors", [])
            err_msgs: list[str] = []
            if isinstance(raw_errors, list):
                for item in raw_errors:
                    if isinstance(item, Mapping):
                        err_msgs.append(
                            str(item.get("detail") or item.get("errorType") or item)
                        )
                    else:
                        err_msgs.append(str(item))
            cmd_summary = run_data.get("commands", [])
            cmd_count = (
                len(cmd_summary)
                if isinstance(cmd_summary, list)
                else int(
                    run_data.get("commandCount", 0)
                    if isinstance(run_data.get("commandCount"), int)
                    else 0
                )
            )

            if status in _TERMINAL_RUN_STATUSES:
                if status == "blocked-by-open-door":
                    self._safe_stop_run(run_id)
                return HardwareRunResult(
                    ok=(status == "succeeded"),
                    protocol_id=protocol_id,
                    run_id=run_id,
                    run_status=status,
                    robot_name=str(health.get("name", "opentrons-robot")),
                    robot_model=str(health.get("robot_model", "OT-2")),
                    api_version=str(health.get("api_version", "")),
                    command_count=cmd_count,
                    errors=tuple(err_msgs),
                )

            now = time.monotonic()
            if now >= deadline:
                self._safe_stop_run(run_id)
                return HardwareRunResult(
                    ok=False,
                    protocol_id=protocol_id,
                    run_id=run_id,
                    run_status="timeout",
                    robot_name=str(health.get("name", "opentrons-robot")),
                    robot_model=str(health.get("robot_model", "OT-2")),
                    api_version=str(health.get("api_version", "")),
                    command_count=cmd_count,
                    errors=(
                        *err_msgs,
                        f"Opentrons run '{run_id}' exceeded timeout_s={self.timeout_s:g}s; stop action issued",
                    ),
                )

            if self.poll_interval_s > 0:
                time.sleep(min(self.poll_interval_s, max(0.0, deadline - now)))


@dataclass(frozen=True)
class HttpAuditFrame:
    """Tamper-evident SHA-256 log frame recorded by `DryRunAuditTransport`."""

    seq: int
    method: str
    path: str
    opentrons_version: str
    action_type: str | None
    request_sha256: str
    response_status: int
    response_sha256: str
    prev_chain_sha256: str
    frame_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "method": self.method,
            "path": self.path,
            "opentrons_version": self.opentrons_version,
            "action_type": self.action_type,
            "request_sha256": self.request_sha256,
            "response_status": self.response_status,
            "response_sha256": self.response_sha256,
            "prev_chain_sha256": self.prev_chain_sha256,
            "frame_sha256": self.frame_sha256,
        }


def _compute_frame_chain_hash(
    *,
    seq: int,
    method: str,
    path: str,
    opentrons_version: str,
    action_type: str | None,
    request_sha256: str,
    response_status: int,
    response_sha256: str,
    prev_chain_sha256: str,
) -> str:
    canonical = json.dumps(
        {
            "action_type": action_type,
            "method": method,
            "opentrons_version": opentrons_version,
            "path": path,
            "prev_chain_sha256": prev_chain_sha256,
            "request_sha256": request_sha256,
            "response_sha256": response_sha256,
            "response_status": response_status,
            "seq": seq,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass
class _SimulatedRunRecord:
    run_id: str
    protocol_id: str
    status: str = "idle"
    labware_offsets: list[dict[str, Any]] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    polls_while_running: int = 0
    command_count: int = 12
    errors: list[dict[str, str]] = field(default_factory=list)


class DryRunAuditTransport:
    """Deterministic loopback `Opentrons-Version: 3` HTTP mock server + SHA-256 frame log.

    Exercises `OpentronsHttpRunAdapter` over real loopback TCP sockets (`GET /health`,
    `GET /calibration/status`, `GET /instruments`, `GET /calibration/tip_length`,
    `POST /protocols`, `POST /runs`, `POST /runs/{id}/actions` for `play`/`pause`/`stop`
    E-STOP) before connecting physical OT-2 motors.
    """

    def __init__(
        self,
        *,
        robot_name: str = "ot2-dryrun-bench",
        robot_model: str = "OT-2 Standard",
        robot_serial: str = "OT2CEP20261129A01",
        api_version: str = "7.3.0",
        health_status: str = "ok",
        deck_calibration_status: str = "OK",
        deck_matrix: list[list[float]] | None = None,
        instruments: Sequence[Mapping[str, Any]] | None = None,
        tip_lengths: Sequence[Mapping[str, Any]] | None = None,
        terminal_status: str = "succeeded",
        polls_before_terminal: int = 1,
    ) -> None:
        self.robot_name = robot_name
        self.robot_model = robot_model
        self.robot_serial = robot_serial
        self.api_version = api_version
        self.health_status = health_status
        self.deck_calibration_status = deck_calibration_status
        self.deck_matrix = (
            deck_matrix
            if deck_matrix is not None
            else [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.instruments: list[dict[str, Any]] = (
            [dict(x) for x in instruments]
            if instruments is not None
            else [
                {
                    "mount": "left",
                    "instrumentType": "pipette",
                    "instrumentName": "p300_single_gen2",
                    "instrumentModel": "p300_single_v2.1",
                    "serialNumber": "P3HSV21202611",
                    "ok": True,
                    "data": {
                        "channels": 1,
                        "min_volume": 20.0,
                        "max_volume": 300.0,
                        "calibratedOffset": {"offset": {"x": 0.0, "y": 0.0, "z": 0.0}},
                    },
                }
            ]
        )
        self.tip_lengths: list[dict[str, Any]] = (
            [dict(x) for x in tip_lengths]
            if tip_lengths is not None
            else [
                {
                    "id": "tipcal-1",
                    "tipLength": 51.8,
                    "pipette": "P3HSV21202611",
                    "uri": "opentrons/opentrons_96_tiprack_300ul/1",
                    "status": {"markedBad": False},
                }
            ]
        )
        self.terminal_status = terminal_status
        self.polls_before_terminal = max(0, int(polls_before_terminal))

        self._lock = threading.Lock()
        self._frames: list[HttpAuditFrame] = []
        self._chain_head: str = _GENESIS_CHAIN_HASH
        self._protocols: dict[str, bytes] = {}
        self._protocol_sha256: dict[str, str] = {}
        self._runs: dict[str, _SimulatedRunRecord] = {}
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    @classmethod
    def from_protocol_spec(
        cls,
        spec: ProtocolSpec,
        *,
        deck_calibration_status: str = "OK",
        terminal_status: str = "succeeded",
        polls_before_terminal: int = 1,
    ) -> DryRunAuditTransport:
        """Build a pre-calibrated `DryRunAuditTransport` matching `spec.pipettes` and `spec.deck`."""
        robot_model = "OT-3 Standard" if spec.robot_type == "Flex" else "OT-2 Standard"
        insts: list[dict[str, Any]] = []
        tips: list[dict[str, Any]] = []
        for mount, pip in sorted(spec.pipettes.items()):
            serial = f"SIM-{mount.upper()}-{pip.model.upper()}"
            insts.append(
                {
                    "mount": mount,
                    "instrumentType": "pipette",
                    "instrumentName": pip.model,
                    "instrumentModel": pip.model,
                    "serialNumber": serial,
                    "ok": True,
                    "data": {
                        "channels": pip.spec.channels,
                        "min_volume": pip.spec.min_volume,
                        "max_volume": pip.spec.max_volume,
                        "calibratedOffset": {"offset": {"x": 0.05, "y": -0.05, "z": 0.10}},
                    },
                }
            )
            for rack_alias in pip.tip_racks:
                rack_lw = spec.deck[rack_alias].load_name
                tips.append(
                    {
                        "id": f"cal-{mount}-{rack_alias}",
                        "tipLength": 51.8 if pip.spec.max_volume <= 300.0 else 78.3,
                        "pipette": serial,
                        "uri": f"opentrons/{rack_lw}/1",
                        "status": {"markedBad": False},
                    }
                )
        return cls(
            robot_model=robot_model,
            deck_calibration_status=deck_calibration_status,
            instruments=insts,
            tip_lengths=tips,
            terminal_status=terminal_status,
            polls_before_terminal=polls_before_terminal,
        )

    def start(self) -> str:
        """Start background loopback HTTP v2 mock server and return `base_url`."""
        if self._httpd is not None:
            return self.base_url
        outer = self

        class _AuditHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _respond(
                self,
                status_code: int,
                payload: dict[str, Any],
                *,
                req_bytes: bytes,
                action_type: str | None = None,
            ) -> None:
                resp_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
                ver = str(self.headers.get("Opentrons-Version", ""))
                outer._record_frame(
                    method=self.command,
                    path=self.path,
                    opentrons_version=ver,
                    action_type=action_type,
                    req_bytes=req_bytes,
                    response_status=status_code,
                    resp_bytes=resp_bytes,
                )
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

            def _check_version_header(self, req_bytes: bytes) -> bool:
                ver = self.headers.get("Opentrons-Version", "")
                if ver != OPENTRONS_HTTP_API_VERSION:
                    self._respond(
                        400,
                        {
                            "errors": [
                                {
                                    "detail": (
                                        f"Missing or unsupported Opentrons-Version header {ver!r}; "
                                        f"expected {OPENTRONS_HTTP_API_VERSION!r}"
                                    )
                                }
                            ]
                        },
                        req_bytes=req_bytes,
                    )
                    return False
                return True

            def do_GET(self) -> None:  # noqa: N802
                if not self._check_version_header(b""):
                    return
                if self.path == "/health":
                    self._respond(
                        200,
                        {
                            "name": outer.robot_name,
                            "api_version": outer.api_version,
                            "robot_model": outer.robot_model,
                            "robot_serial": outer.robot_serial,
                            "status": outer.health_status,
                        },
                        req_bytes=b"",
                    )
                    return
                if self.path == "/calibration/status":
                    self._respond(
                        200,
                        {
                            "deckCalibration": {
                                "status": outer.deck_calibration_status,
                                "data": {
                                    "type": "affine",
                                    "matrix": outer.deck_matrix,
                                },
                            },
                            "instrumentOffset": {},
                        },
                        req_bytes=b"",
                    )
                    return
                if self.path == "/instruments":
                    self._respond(200, {"data": outer.instruments}, req_bytes=b"")
                    return
                if self.path == "/calibration/tip_length":
                    self._respond(200, {"data": outer.tip_lengths}, req_bytes=b"")
                    return
                if self.path == "/runs":
                    with outer._lock:
                        runs_list = [
                            {
                                "id": r.run_id,
                                "protocolId": r.protocol_id,
                                "status": r.status,
                                "labwareOffsets": list(r.labware_offsets),
                            }
                            for r in outer._runs.values()
                        ]
                    self._respond(200, {"data": runs_list}, req_bytes=b"")
                    return
                if self.path.startswith("/runs/"):
                    run_id = urllib.parse.unquote(self.path[len("/runs/") :])
                    with outer._lock:
                        rec = outer._runs.get(run_id)
                        if rec is None:
                            self._respond(404, {"error": "run not found"}, req_bytes=b"")
                            return
                        if rec.status == "running":
                            rec.polls_while_running += 1
                            if rec.polls_while_running > outer.polls_before_terminal:
                                rec.status = outer.terminal_status
                                if rec.status != "succeeded" and not rec.errors:
                                    rec.errors.append(
                                        {
                                            "errorType": "SimulatedHardwareFault",
                                            "detail": f"Simulated terminal status {rec.status!r}",
                                        }
                                    )
                        payload_run = {
                            "id": rec.run_id,
                            "protocolId": rec.protocol_id,
                            "status": rec.status,
                            "commandCount": rec.command_count,
                            "actions": list(rec.actions),
                            "labwareOffsets": list(rec.labware_offsets),
                            "errors": list(rec.errors),
                        }
                    self._respond(200, {"data": payload_run}, req_bytes=b"")
                    return
                self._respond(404, {"error": f"unknown path {self.path}"}, req_bytes=b"")

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_bytes = self.rfile.read(length)
                if not self._check_version_header(req_bytes):
                    return
                if self.path == "/protocols":
                    extracted = outer._extract_multipart_script(
                        req_bytes, str(self.headers.get("Content-Type", ""))
                    )
                    if extracted is None:
                        self._respond(
                            400,
                            {"error": "invalid multipart protocol upload"},
                            req_bytes=req_bytes,
                        )
                        return
                    with outer._lock:
                        proto_id = f"proto-dryrun-{len(outer._protocols) + 1}"
                        outer._protocols[proto_id] = extracted
                        outer._protocol_sha256[proto_id] = hashlib.sha256(extracted).hexdigest()
                    self._respond(
                        201,
                        {
                            "data": {
                                "id": proto_id,
                                "protocolType": "python",
                                "sha256": outer._protocol_sha256[proto_id],
                            }
                        },
                        req_bytes=req_bytes,
                    )
                    return

                if self.path == "/runs":
                    try:
                        parsed_body = json.loads(req_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._respond(400, {"error": "invalid JSON"}, req_bytes=req_bytes)
                        return
                    data_in = parsed_body.get("data") if isinstance(parsed_body, Mapping) else None
                    if not isinstance(data_in, Mapping):
                        self._respond(400, {"error": "missing data"}, req_bytes=req_bytes)
                        return
                    p_id = str(data_in.get("protocolId", "")).strip()
                    raw_offs = data_in.get("labwareOffsets", [])
                    with outer._lock:
                        if p_id not in outer._protocols:
                            self._respond(
                                404,
                                {"error": f"protocolId {p_id!r} not found"},
                                req_bytes=req_bytes,
                            )
                            return
                        run_id = f"run-dryrun-{len(outer._runs) + 1}"
                        rec = _SimulatedRunRecord(
                            run_id=run_id,
                            protocol_id=p_id,
                            status="idle",
                            labware_offsets=list(raw_offs) if isinstance(raw_offs, list) else [],
                        )
                        outer._runs[run_id] = rec
                    self._respond(
                        201,
                        {
                            "data": {
                                "id": run_id,
                                "protocolId": p_id,
                                "status": "idle",
                                "labwareOffsets": rec.labware_offsets,
                            }
                        },
                        req_bytes=req_bytes,
                    )
                    return

                if self.path.startswith("/runs/") and self.path.endswith("/actions"):
                    mid = self.path[len("/runs/") : -len("/actions")]
                    run_id = urllib.parse.unquote(mid)
                    try:
                        parsed_act = json.loads(req_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._respond(400, {"error": "invalid JSON"}, req_bytes=req_bytes)
                        return
                    act_data = parsed_act.get("data") if isinstance(parsed_act, Mapping) else None
                    act_type = (
                        str(act_data.get("actionType", ""))
                        if isinstance(act_data, Mapping)
                        else ""
                    )
                    if act_type not in _VALID_RUN_ACTIONS:
                        self._respond(
                            400,
                            {"error": f"unsupported actionType {act_type!r}"},
                            req_bytes=req_bytes,
                        )
                        return
                    with outer._lock:
                        rec_act = outer._runs.get(run_id)
                        if rec_act is None:
                            self._respond(
                                404,
                                {"error": f"run {run_id!r} not found"},
                                req_bytes=req_bytes,
                                action_type=act_type,
                            )
                            return
                        rec_act.actions.append(act_type)
                        if act_type == "play":
                            if rec_act.status in ("idle", "paused"):
                                rec_act.status = (
                                    outer.terminal_status
                                    if outer.polls_before_terminal == 0
                                    else "running"
                                )
                        elif act_type == "pause":
                            if rec_act.status == "running":
                                rec_act.status = "paused"
                        elif act_type == "stop":
                            rec_act.status = "stopped"
                        act_id = f"act-{len(rec_act.actions)}"
                        new_status = rec_act.status
                    self._respond(
                        201,
                        {
                            "data": {
                                "id": act_id,
                                "actionType": act_type,
                                "runStatus": new_status,
                            }
                        },
                        req_bytes=req_bytes,
                        action_type=act_type,
                    )
                    return

                self._respond(404, {"error": f"unknown POST path {self.path}"}, req_bytes=req_bytes)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _AuditHandler)
        port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def close(self) -> None:
        """Shut down loopback HTTP server cleanly."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> DryRunAuditTransport:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @staticmethod
    def _extract_multipart_script(raw_body: bytes, content_type: str) -> bytes | None:
        marker = "boundary="
        b_pos = content_type.find(marker)
        if b_pos < 0:
            return None
        boundary = content_type[b_pos + len(marker) :].strip().strip('"').encode("ascii")
        sep = b"\r\n\r\n"
        hdr_end = raw_body.find(sep)
        if hdr_end < 0:
            return None
        closing = b"\r\n--" + boundary + b"--"
        end_idx = raw_body.rfind(closing)
        if end_idx < hdr_end + len(sep):
            return None
        return raw_body[hdr_end + len(sep) : end_idx]

    def _record_frame(
        self,
        *,
        method: str,
        path: str,
        opentrons_version: str,
        action_type: str | None,
        req_bytes: bytes,
        response_status: int,
        resp_bytes: bytes,
    ) -> None:
        req_sha = hashlib.sha256(req_bytes).hexdigest()
        resp_sha = hashlib.sha256(resp_bytes).hexdigest()
        with self._lock:
            seq = len(self._frames) + 1
            prev_hash = self._chain_head
            frame_hash = _compute_frame_chain_hash(
                seq=seq,
                method=method,
                path=path,
                opentrons_version=opentrons_version,
                action_type=action_type,
                request_sha256=req_sha,
                response_status=response_status,
                response_sha256=resp_sha,
                prev_chain_sha256=prev_hash,
            )
            self._frames.append(
                HttpAuditFrame(
                    seq=seq,
                    method=method,
                    path=path,
                    opentrons_version=opentrons_version,
                    action_type=action_type,
                    request_sha256=req_sha,
                    response_status=response_status,
                    response_sha256=resp_sha,
                    prev_chain_sha256=prev_hash,
                    frame_sha256=frame_hash,
                )
            )
            self._chain_head = frame_hash

    @property
    def audit_frames(self) -> tuple[HttpAuditFrame, ...]:
        with self._lock:
            return tuple(self._frames)

    @property
    def chain_sha256(self) -> str:
        with self._lock:
            return self._chain_head

    def uploaded_protocol_sha256(self, protocol_id: str) -> str | None:
        with self._lock:
            return self._protocol_sha256.get(protocol_id)

    def verify_audit_chain(self) -> bool:
        """Recompute and verify every SHA-256 frame link from genesis."""
        with self._lock:
            frames = list(self._frames)
            expected_head = self._chain_head
        prev = _GENESIS_CHAIN_HASH
        for idx, frame in enumerate(frames, start=1):
            if frame.seq != idx or frame.prev_chain_sha256 != prev:
                return False
            recomputed = _compute_frame_chain_hash(
                seq=frame.seq,
                method=frame.method,
                path=frame.path,
                opentrons_version=frame.opentrons_version,
                action_type=frame.action_type,
                request_sha256=frame.request_sha256,
                response_status=frame.response_status,
                response_sha256=frame.response_sha256,
                prev_chain_sha256=frame.prev_chain_sha256,
            )
            if recomputed != frame.frame_sha256:
                return False
            prev = recomputed
        return prev == expected_head

    def make_adapter(
        self,
        *,
        protocol_spec: ProtocolSpec | None = None,
        strict_calibration: bool = True,
        labware_offsets: Sequence[Mapping[str, Any]] | None = None,
        timeout_s: float = 5.0,
        poll_interval_s: float = 0.01,
    ) -> OpentronsHttpRunAdapter:
        """Create an `OpentronsHttpRunAdapter` bound to this loopback audit server."""
        if not self.base_url:
            self.start()
        return OpentronsHttpRunAdapter(
            self.base_url,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            protocol_spec=protocol_spec,
            strict_calibration=strict_calibration,
            labware_offsets=labware_offsets,
        )

    def export_audit_log(self) -> dict[str, Any]:
        """Serialize the complete SHA-256 HTTP command frame audit log."""
        frames = self.audit_frames
        out = {
            "base_url": self.base_url,
            "robot_name": self.robot_name,
            "robot_model": self.robot_model,
            "frame_count": len(frames),
            "chain_sha256": self.chain_sha256,
            "chain_valid": self.verify_audit_chain(),
            "frames": [f.to_dict() for f in frames],
        }
        json.dumps(out, allow_nan=False)
        return out
