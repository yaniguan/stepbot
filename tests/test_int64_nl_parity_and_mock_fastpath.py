"""Regression tests for sub-nL verdict parity in `BatchDeckVerifier` and the mock fast path."""

from __future__ import annotations

import ast
import copy
from typing import Any

import pytest

from stepbot import (
    BatchDeckVerifier,
    ValidationError,
    check_protocol_source,
    check_protocols_batch,
    compile_protocol,
)
from stepbot.batch_verifier import (
    ERR_OK,
    ERR_SOURCE_UNDERFLOW,
    ERR_WELL_OVERFILL,
    HAS_TORCH,
)
from stepbot.checker import _CANON_DELAY_RE, _try_run_canonical_protocol

BACKENDS = [
    "numpy",
    pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="no torch")),
]


def _proto(steps: list[dict[str, Any]], *, src_labware: str, src_volume: float) -> dict[str, Any]:
    return {
        "metadata": {"name": "NL Boundary", "apiLevel": "2.16"},
        "deck": {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "src": {"labware": src_labware, "slot": 2},
            "tips": {"labware": "opentrons_96_filtertiprack_200ul", "slot": 3},
        },
        "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
        "liquids": {"a": {"wells": "src:A1", "volume": src_volume}},
        "steps": steps,
    }


BOUNDARY_CASES: list[tuple[str, dict[str, Any], int]] = [
    (
        "aspirate_100_0005_from_100",
        _proto(
            [{"transfer": {"src": "src:A1", "dst": "plate:A1", "volume": 100.0005}}],
            src_labware="corning_96_wellplate_360ul_flat",
            src_volume=100.0,
        ),
        ERR_SOURCE_UNDERFLOW,
    ),
    (
        "aspirate_100_001_from_100",
        _proto(
            [{"transfer": {"src": "src:A1", "dst": "plate:A1", "volume": 100.001}}],
            src_labware="corning_96_wellplate_360ul_flat",
            src_volume=100.0,
        ),
        ERR_SOURCE_UNDERFLOW,
    ),
    (
        "overfill_360_0005",
        _proto(
            [
                {"transfer": {"src": "src:A1", "dst": "plate:A1", "volume": 180.0}},
                {"transfer": {"src": "src:A1", "dst": "plate:A1", "volume": 180.0005}},
            ],
            src_labware="nest_12_reservoir_15ml",
            src_volume=1000.0,
        ),
        ERR_WELL_OVERFILL,
    ),
    (
        "fill_exactly_360",
        _proto(
            [
                {"transfer": {"src": "src:A1", "dst": "plate:A1", "volume": 180.0}},
                {"transfer": {"src": "src:A1", "dst": "plate:A1", "volume": 180.0}},
            ],
            src_labware="nest_12_reservoir_15ml",
            src_volume=1000.0,
        ),
        ERR_OK,
    ),
    (
        "exact_drain_sub_nl",
        _proto(
            [{"transfer": {"src": "src:A1", "dst": "plate:A1-A4", "volume": 25.0006}}],
            src_labware="corning_96_wellplate_360ul_flat",
            src_volume=100.0024,
        ),
        ERR_OK,
    ),
]


def _scalar_ok(proto: dict[str, Any]) -> bool:
    try:
        source = compile_protocol(copy.deepcopy(proto))
    except ValidationError:
        return False
    return check_protocol_source(source, use_mock=True).ok


@pytest.mark.parametrize("volume_mode", ["int64_nl", "float64_ul"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("name", "proto", "expected"), BOUNDARY_CASES, ids=[c[0] for c in BOUNDARY_CASES]
)
def test_boundary_verdicts_match_scalar(
    name: str, proto: dict[str, Any], expected: int, backend: str, volume_mode: str
) -> None:
    scalar_ok = _scalar_ok(proto)
    assert scalar_ok == (expected == ERR_OK), name
    res = BatchDeckVerifier(backend=backend, volume_mode=volume_mode).verify_batch([proto])
    assert bool(res.ok[0]) == scalar_ok, f"{name}: {res.error_name(0)}"
    assert int(res.error_codes[0]) == expected


@pytest.mark.parametrize("volume_mode", ["int64_nl", "float64_ul"])
def test_boundary_verdicts_match_scalar_in_one_batch(volume_mode: str) -> None:
    protos = [c[1] for c in BOUNDARY_CASES]
    res = BatchDeckVerifier(volume_mode=volume_mode).verify_batch(protos)
    assert [int(e) for e in res.error_codes] == [c[2] for c in BOUNDARY_CASES]


def test_float64_ul_is_default_volume_mode() -> None:
    assert BatchDeckVerifier().volume_mode == "float64_ul"
    res = check_protocols_batch([BOUNDARY_CASES[0][1]])
    assert res.volume_mode == "float64_ul"


_HEADER = 'metadata = {\n    "apiLevel": "2.16",\n}\n\n\ndef run(protocol):\n'
BAD_SYNTAX_SOURCES = [
    pytest.param(_HEADER, id="empty_run_body"),
    pytest.param(_HEADER + "    protocol.delay(minutes=1seconds=2)\n", id="delay_missing_comma"),
    pytest.param(_HEADER + "    protocol.delay(, seconds=2)\n", id="delay_leading_comma"),
]


@pytest.mark.parametrize("source", BAD_SYNTAX_SOURCES)
def test_mock_check_rejects_invalid_python(source: str) -> None:
    with pytest.raises(SyntaxError):
        ast.parse(source)
    assert _try_run_canonical_protocol(source) is None
    res = check_protocol_source(source, use_mock=True)
    assert res.ok is False
    assert res.errors


@pytest.mark.parametrize(
    ("stmt", "expected"),
    [
        ("protocol.delay(minutes=1, seconds=2)", ("1", "2", None)),
        ("protocol.delay(minutes=1.5)", ("1.5", None, None)),
        ("protocol.delay(seconds=2)", (None, None, "2")),
    ],
)
def test_canonical_delay_regex_accepts_codegen_forms(
    stmt: str, expected: tuple[str | None, ...]
) -> None:
    m = _CANON_DELAY_RE.match(stmt)
    assert m is not None
    assert m.groups() == expected


@pytest.mark.parametrize(
    "stmt",
    [
        "protocol.delay()",
        "protocol.delay(, seconds=2)",
        "protocol.delay(minutes=1seconds=2)",
        "protocol.delay(minutes=1, )",
        "protocol.delay(seconds=2, minutes=1)",
    ],
)
def test_canonical_delay_regex_rejects_malformed(stmt: str) -> None:
    assert _CANON_DELAY_RE.match(stmt) is None


def test_fast_path_still_handles_compiled_delay() -> None:
    proto = _proto(
        [
            {"transfer": {"src": "src:A1", "dst": "plate:A1", "volume": 50.0}},
            {"delay": {"minutes": 1, "seconds": 30}},
            {"delay": {"seconds": 5}},
        ],
        src_labware="corning_96_wellplate_360ul_flat",
        src_volume=200.0,
    )
    source = compile_protocol(proto)
    fast = _try_run_canonical_protocol(source)
    assert fast is not None
    assert fast.ok
    assert fast == check_protocol_source(source, use_mock=True)
