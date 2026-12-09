"""Tests for the seeded-fault (mutation) benchmark in `benchmarks/seeded_faults.py` (issue #48)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import seeded_faults as sf  # noqa: E402

from stepbot import check_protocol_source, compile_protocol  # noqa: E402

SMALL = ["example_plate_fill", "example_reservoir_mix", "elisa_01_1ch_2col"]


@pytest.fixture(scope="module")
def mutants() -> list[sf.Mutant]:
    return sf.build_mutants(seed=48, protocol_ids=SMALL)


def test_base_set_is_36_public_assays_plus_3_examples() -> None:
    ids = [pid for pid, _ in sf.load_base_protocols()]
    assert len(ids) == 39
    assert sum(1 for i in ids if i.startswith("example_")) == 3


def test_operator_catalog_covers_required_fault_classes() -> None:
    classes = {cls for cls, _fn in sf.OPERATORS.values()}
    assert {"volume", "lineage", "tip", "non_finite"} <= classes


def test_mutant_set_is_deterministic(mutants: list[sf.Mutant]) -> None:
    again = sf.build_mutants(seed=48, protocol_ids=SMALL)
    assert [m.sha256 for m in mutants] == [m.sha256 for m in again]
    assert [m.raw_python for m in mutants] == [m.raw_python for m in again]
    assert len({m.mutant_id for m in mutants}) == len(mutants)


def test_every_operator_applies_to_plate_fill(mutants: list[sf.Mutant]) -> None:
    ops = {m.operator for m in mutants if m.protocol_id == "example_plate_fill"}
    assert ops == set(sf.OPERATORS)


def test_mutants_differ_from_clean_protocol(mutants: list[sf.Mutant]) -> None:
    base = dict(sf.load_base_protocols())
    for m in mutants:
        assert m.protocol != base[m.protocol_id], m.mutant_id


@pytest.mark.parametrize(
    "operator,expected_class",
    [
        ("well_overfill", "volume"),
        ("aspirate_underfilled_source", "volume"),
        ("aspirate_empty_source", "volume"),
        ("new_tip_never_across_liquids", "lineage"),
        ("tip_rack_exhaustion", "tip"),
        ("incompatible_tip_rack", "tip"),
        ("nan_volume", "non_finite"),
        ("inf_volume", "non_finite"),
    ],
)
def test_stepbot_mock_denies_fault_with_matching_reason(
    mutants: list[sf.Mutant], operator: str, expected_class: str
) -> None:
    m = next(m for m in mutants if m.mutant_id == f"example_plate_fill::{operator}")
    verdict = sf.stepbot_verdict(m.protocol, use_mock=True)
    assert verdict.detected is True, (m.description, verdict)
    assert sf.classify_reason(verdict.reason) == expected_class, verdict.reason


def test_unchecked_emission_keeps_volume_fault_in_python(mutants: list[sf.Mutant]) -> None:
    m = next(m for m in mutants if m.mutant_id == "example_plate_fill::well_overfill")
    assert m.raw_python is not None
    # The faulty script is emitted even though `compile_protocol` would reject the YAML.
    assert "pipette_left.transfer(" in m.raw_python
    with pytest.raises(sf.ValidationError):
        compile_protocol(m.protocol)


def test_non_finite_patch_reaches_mock_finiteness_guard(mutants: list[sf.Mutant]) -> None:
    for op in ("nan_volume", "inf_volume"):
        m = next(m for m in mutants if m.mutant_id == f"example_plate_fill::{op}")
        assert m.raw_python is not None
        res = check_protocol_source(m.raw_python, use_mock=True)
        assert not res.ok
        assert "finite" in "; ".join(res.errors)


def test_clean_protocols_are_not_denied_by_mock() -> None:
    for pid, proto in sf.load_base_protocols():
        if pid in SMALL:
            assert sf.stepbot_verdict(proto, use_mock=True).detected is False, pid


def test_equivalent_mutant_filter_uses_canonical_trace() -> None:
    proto = dict(sf.load_base_protocols())["example_plate_fill"]
    clean = compile_protocol(proto)
    assert sf._signature(clean) == sf._signature(clean)
    edited = clean.replace("pipette_left.mix(3, 100,", "pipette_left.mix(3, 90,", 1)
    assert edited != clean
    assert sf._signature(edited) != sf._signature(clean)


def test_run_benchmark_report_shape_without_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sf, "_load_simulate", lambda: None)
    report = sf.run_benchmark(seed=48, protocol_ids=["example_plate_fill"])
    assert report["opentrons_version"] is None
    assert report["clean_false_positives"]["stepbot_check_mock"] == {"denied": 0, "evaluated": 1}
    row = report["matrix"]["well_overfill"]
    assert row["stepbot_check_mock"]["detected"] == 1
    assert row["raw_simulate"]["evaluated"] == 0
    assert "| `well_overfill` | volume |" in sf.format_matrix(report)
    json.dumps(report, allow_nan=False)


def test_export_mutants_roundtrip(tmp_path: Path, mutants: list[sf.Mutant]) -> None:
    out = tmp_path / "mutants.json"
    sf.export_mutants(mutants, out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [d["sha256"] for d in data] == [m.sha256 for m in mutants]


def test_run_with_timeout_records_hang_as_not_detected() -> None:
    if "fork" not in sf.multiprocessing.get_all_start_methods():
        pytest.skip("fork start method unavailable")

    def hang() -> sf.Verdict:
        while True:
            pass

    verdict = sf.run_with_timeout(hang, timeout_s=0.5)
    assert verdict.detected is False
    assert verdict.stage == "timeout"


def test_raw_simulate_misses_overfill_that_stepbot_catches(mutants: list[sf.Mutant]) -> None:
    ot_simulate = pytest.importorskip("opentrons.simulate")
    m = next(m for m in mutants if m.mutant_id == "example_plate_fill::well_overfill")
    assert m.raw_python is not None
    assert sf.raw_simulate(m.raw_python, ot_simulate, timeout_s=120).detected is False
    assert sf.stepbot_verdict(m.protocol, use_mock=True).detected is True
