"""Environment-owned final-state expectations and the differential final-state check.

A wrong-target protocol (destinations shifted by one column, source and destination swapped)
is usually physically valid: every volume, tip and lineage check passes because nothing
overflows or runs dry. What is wrong is *where the liquid ends up*. This module closes that
gap with a differential check against an expected final deck state.

The expectation is owned by the verification environment, never by the candidate:

* It is derived by simulating a trusted *reference* protocol (`derive_expectation`), and is
  stored next to the episode or benchmark record (`FinalStateExpectation.to_dict`).
* It is passed to the gate as a separate argument (`compile_protocol(..., expect=...)`,
  `stepbot compile --expect FILE`, `draft_protocol(..., expect=...)`).
* A candidate protocol that contains an ``expect`` key is rejected at parse time
  (`EXPECT_KEY`), so a candidate cannot supply, weaken or override its own expectation.

Two modes are supported:

* ``full`` (default): closed world over every non-tip-rack well. Every well the reference
  touched must end with the same volume (within `VOLUME_TOLERANCE`) and the same species set;
  every other well must end empty with no species. Deck aliases must keep their labware.
* ``dest``: only the reference's destination wells (initial 0 uL, final > 0 uL) are checked.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

from stepbot.models import VOLUME_TOLERANCE, ProtocolSpec, ValidationError

EXPECT_SCHEMA = "stepbot-expect/v1"
EXPECT_KEY = "expect"
EXPECT_MODES = ("full", "dest")
_MAX_REPORTED_MISMATCHES = 8


@dataclass(frozen=True)
class WellExpectation:
    """Expected final volume (uL) and species set of one well."""

    volume_ul: float
    species: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FinalStateMismatch:
    """One well (or deck alias) whose final state differs from the expectation."""

    key: str
    field: str
    expected: Any
    actual: Any

    def describe(self) -> str:
        return f"{self.key}: expected {self.field} {self.expected}, got {self.actual}"


@dataclass(frozen=True)
class FinalStateExpectation:
    """Immutable expected final deck state derived from a reference protocol."""

    mode: str
    wells: Mapping[str, WellExpectation]
    labware: Mapping[str, str]
    reference_sha256: str = ""

    def __post_init__(self) -> None:
        if self.mode not in EXPECT_MODES:
            raise ValidationError(f"expectation mode must be one of {EXPECT_MODES}, got {self.mode!r}")
        # Freeze the mappings so a caller holding a reference cannot edit them afterwards.
        object.__setattr__(self, "wells", MappingProxyType(dict(sorted(self.wells.items()))))
        object.__setattr__(self, "labware", MappingProxyType(dict(sorted(self.labware.items()))))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form, stored with the episode or benchmark record."""
        return {
            "schema": EXPECT_SCHEMA,
            "mode": self.mode,
            "reference_sha256": self.reference_sha256,
            "labware": dict(self.labware),
            "final": {
                key: {"volume": w.volume_ul, "species": sorted(w.species)}
                for key, w in self.wells.items()
            },
        }

    def sha256(self) -> str:
        """Digest of the canonical JSON form (for receipts)."""
        text = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Any) -> FinalStateExpectation:
        """Parse the `to_dict` form, rejecting unknown keys and non-finite volumes."""
        if not isinstance(data, Mapping):
            raise ValidationError("expectation must be a mapping")
        unknown = set(data) - {"schema", "mode", "reference_sha256", "labware", "final"}
        if unknown:
            raise ValidationError(f"Unknown key(s) {sorted(unknown)} in expectation")
        schema = data.get("schema", EXPECT_SCHEMA)
        if schema != EXPECT_SCHEMA:
            raise ValidationError(f"unsupported expectation schema {schema!r}")
        final = data.get("final")
        if not isinstance(final, Mapping):
            raise ValidationError("expectation 'final' must be a mapping of well -> state")
        wells: dict[str, WellExpectation] = {}
        for key, entry in final.items():
            if not isinstance(key, str) or ":" not in key:
                raise ValidationError(f"expectation well key {key!r} must look like 'alias:A1'")
            if not isinstance(entry, Mapping) or set(entry) - {"volume", "species"}:
                raise ValidationError(f"expectation for {key} must have only 'volume'/'species'")
            vol = entry.get("volume")
            if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not math.isfinite(vol):
                raise ValidationError(f"expectation volume for {key} must be a finite number")
            if vol < 0:
                raise ValidationError(f"expectation volume for {key} must be >= 0")
            species = entry.get("species", [])
            if not isinstance(species, list) or not all(isinstance(s, str) for s in species):
                raise ValidationError(f"expectation species for {key} must be a list of names")
            wells[key] = WellExpectation(float(vol), frozenset(species))
        labware = data.get("labware", {})
        if not isinstance(labware, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in labware.items()
        ):
            raise ValidationError("expectation 'labware' must map alias -> load name")
        return cls(
            mode=str(data.get("mode", "full")),
            wells=wells,
            labware=dict(labware),
            reference_sha256=str(data.get("reference_sha256", "")),
        )


def load_expectation(path: Path | str) -> FinalStateExpectation:
    """Read an expectation JSON file written by `FinalStateExpectation.to_dict`."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError(f"Cannot read expectation file {path}: {exc}") from exc
    return FinalStateExpectation.from_dict(data)


def reference_sha256(reference: Mapping[str, Any]) -> str:
    """Digest of a reference protocol dict (canonical JSON)."""
    text = json.dumps(reference, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def expectation_from_spec(
    spec: ProtocolSpec, *, mode: str = "full", ref_sha256: str = ""
) -> FinalStateExpectation:
    """Build the expectation from an already simulated reference `ProtocolSpec`."""
    if mode not in EXPECT_MODES:
        raise ValidationError(f"expectation mode must be one of {EXPECT_MODES}, got {mode!r}")
    wells: dict[str, WellExpectation] = {}
    for key, ws in spec.well_summaries.items():
        if mode == "dest" and not (ws.initial_ul <= VOLUME_TOLERANCE < ws.final_ul):
            continue
        wells[key] = WellExpectation(ws.final_ul, frozenset(ws.species))
    labware = {alias: item.load_name for alias, item in spec.deck.items()}
    return FinalStateExpectation(mode, wells, labware, ref_sha256)


def derive_expectation(reference: Mapping[str, Any], *, mode: str = "full") -> FinalStateExpectation:
    """Simulate a trusted reference protocol and record its final per-well state."""
    from stepbot.compiler import parse_and_validate

    spec = parse_and_validate(dict(reference))
    return expectation_from_spec(spec, mode=mode, ref_sha256=reference_sha256(reference))


def diff_final_state(
    spec: ProtocolSpec, expect: FinalStateExpectation
) -> list[FinalStateMismatch]:
    """Compare a candidate's simulated final state against the expectation."""
    out: list[FinalStateMismatch] = []
    for alias, load_name in expect.labware.items():
        item = spec.deck.get(alias)
        actual = item.load_name if item is not None else None
        if actual != load_name:
            out.append(FinalStateMismatch(f"deck alias '{alias}'", "labware", load_name, actual))
    summaries = spec.well_summaries
    for key, want in expect.wells.items():
        ws = summaries.get(key)
        got_vol = ws.final_ul if ws is not None else 0.0
        got_species = frozenset(ws.species) if ws is not None else frozenset()
        if abs(got_vol - want.volume_ul) > VOLUME_TOLERANCE:
            out.append(
                FinalStateMismatch(key, "final volume", _fmt_ul(want.volume_ul), _fmt_ul(got_vol))
            )
        if got_species != want.species:
            out.append(
                FinalStateMismatch(
                    key, "species", sorted(want.species) or "none", sorted(got_species) or "none"
                )
            )
    if expect.mode == "full":
        for key, ws in summaries.items():
            if key in expect.wells:
                continue
            if ws.final_ul > VOLUME_TOLERANCE:
                out.append(FinalStateMismatch(key, "final volume", _fmt_ul(0.0), _fmt_ul(ws.final_ul)))
            elif ws.species:
                out.append(FinalStateMismatch(key, "species", "none", sorted(ws.species)))
    return out


def check_final_state(spec: ProtocolSpec, expect: FinalStateExpectation) -> None:
    """Raise `ValidationError` naming the wells whose final state differs from `expect`."""
    mismatches = diff_final_state(spec, expect)
    if not mismatches:
        return
    shown = "; ".join(m.describe() for m in mismatches[:_MAX_REPORTED_MISMATCHES])
    more = len(mismatches) - _MAX_REPORTED_MISMATCHES
    suffix = f"; and {more} more" if more > 0 else ""
    raise ValidationError(
        f"Final deck state does not match the expected final state ({expect.mode}): "
        f"{len(mismatches)} mismatch(es): {shown}{suffix}"
    )


def reject_candidate_expect(data: Mapping[str, Any]) -> None:
    """Deny a candidate protocol that tries to carry its own expectation."""
    if EXPECT_KEY in data:
        raise ValidationError(
            f"'{EXPECT_KEY}' is set by the verification environment and cannot appear in a "
            "protocol; remove it from the candidate"
        )


def _fmt_ul(value: float) -> str:
    return f"{round(value, 4):g} uL"
