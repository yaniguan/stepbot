"""Tests for environment-owned final-state expectations (`stepbot.expect`, issue #53)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import yaml

from stepbot import (
    FinalStateExpectation,
    ValidationError,
    compile_protocol,
    derive_expectation,
    diff_final_state,
    load_protocol_data,
    parse_and_validate,
)
from stepbot.batch_verifier import ERR_FINAL_STATE_MISMATCH, BatchDeckVerifier
from stepbot.cli import main as cli_main
from stepbot.draft import DraftRequest, CallableGenerator, ScriptedGenerator, draft_protocol, gate_yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import seeded_faults as sf  # noqa: E402

PLATE_FILL = ROOT / "examples" / "plate_fill.yaml"
GOLD = load_protocol_data(PLATE_FILL)
WRONG_TARGET_OPS = ["dispense_wrong_well_range", "swap_src_dst"]
SMALL = ["example_plate_fill", "example_reservoir_mix", "elisa_01_1ch_2col"]


def _shifted() -> dict[str, Any]:
    """Dye lands in A2-A5 instead of A1-A4: physically valid, wrong target."""
    bad = copy.deepcopy(GOLD)
    for step in bad["steps"]:
        if "transfer" in step and step["transfer"]["dst"] == "plate:A1-A4":
            step["transfer"]["dst"] = "plate:A2-A5"
    assert bad != GOLD
    return bad


@pytest.fixture(scope="module")
def wrong_target_mutants() -> list[sf.Mutant]:
    return sf.build_mutants(seed=48, operators=WRONG_TARGET_OPS)


# --- core check ------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["full", "dest"])
def test_clean_reference_matches_its_own_expectation(mode: str) -> None:
    expect = derive_expectation(GOLD, mode=mode)
    assert compile_protocol(GOLD, expect=expect) == compile_protocol(GOLD)


def test_wrong_target_passes_without_expect_and_fails_with_it() -> None:
    bad = _shifted()
    compile_protocol(bad)  # every physical check passes
    with pytest.raises(ValidationError, match=r"plate:A1: expected final volume 200 uL, got 150 uL"):
        compile_protocol(bad, expect=derive_expectation(GOLD))


def test_dest_mode_ignores_sources_but_full_mode_does_not() -> None:
    dest = derive_expectation(GOLD, mode="dest")
    full = derive_expectation(GOLD, mode="full")
    assert all(k.startswith("plate:") for k in dest.wells)
    assert "reservoir:A1" in full.wells and "reservoir:A1" not in dest.wells
    # Loading 1 uL more buffer changes only a source well's final volume.
    extra = copy.deepcopy(GOLD)
    extra["liquids"]["buffer"]["volume"] = 5001
    assert diff_final_state(parse_and_validate(extra), dest) == []
    assert [m.key for m in diff_final_state(parse_and_validate(extra), full)] == ["reservoir:A1"]


def test_full_mode_denies_liquid_in_a_well_the_reference_never_touched() -> None:
    bad = copy.deepcopy(GOLD)
    bad["steps"].append({"transfer": {"src": "reservoir:A3", "dst": "plate:H12", "volume": 30}})
    mismatches = diff_final_state(parse_and_validate(bad), derive_expectation(GOLD))
    assert any(m.key == "plate:H12" for m in mismatches)


def test_species_mismatch_is_reported_even_at_equal_volume() -> None:
    swapped = copy.deepcopy(GOLD)
    for step in swapped["steps"]:
        if "transfer" in step and step["transfer"]["src"] == "reservoir:A2":
            step["transfer"]["src"] = "reservoir:A3"
    mismatches = diff_final_state(parse_and_validate(swapped), derive_expectation(GOLD, mode="dest"))
    assert {m.field for m in mismatches} == {"species"}


def test_labware_change_is_a_mismatch() -> None:
    other = copy.deepcopy(GOLD)
    other["deck"]["plate"]["labware"] = "nest_96_wellplate_200ul_flat"
    mismatches = diff_final_state(parse_and_validate(other), derive_expectation(GOLD))
    assert any(m.field == "labware" for m in mismatches)


# --- the candidate cannot supply or override the expectation -------------------------------


def _with_candidate_expect(proto: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(proto)
    out["expect"] = derive_expectation(proto).to_dict()
    return out


def test_candidate_expect_key_is_rejected_at_parse() -> None:
    with pytest.raises(ValidationError, match="set by the verification environment"):
        parse_and_validate(_with_candidate_expect(GOLD))


def test_candidate_expect_cannot_override_environment_expect() -> None:
    # The candidate carries an expectation matching its own wrong final state; the gate must
    # still reject it (and never consult the embedded block).
    bad = _with_candidate_expect(_shifted())
    with pytest.raises(ValidationError, match="set by the verification environment"):
        compile_protocol(bad, expect=derive_expectation(GOLD))
    with pytest.raises(ValidationError, match="set by the verification environment"):
        compile_protocol(bad)


def test_candidate_expect_key_rejected_by_draft_gate_and_batch_verifier() -> None:
    text = yaml.safe_dump(_with_candidate_expect(GOLD), sort_keys=False)
    gate = gate_yaml(text, expect=derive_expectation(GOLD))
    assert not gate.ok and gate.stage == "compile"
    assert "verification environment" in gate.errors[0]
    res = BatchDeckVerifier().verify_batch([_with_candidate_expect(GOLD), GOLD])
    assert not res.ok[0] and res.ok[1]


def test_mutators_never_touch_the_expectation(wrong_target_mutants: list[sf.Mutant]) -> None:
    base = dict(sf.load_base_protocols())
    for m in wrong_target_mutants:
        assert "expect" not in m.protocol, m.mutant_id
        for mode, e in m.expect.items():
            assert e == derive_expectation(base[m.protocol_id], mode=mode), m.mutant_id


def test_expectation_is_frozen_and_round_trips() -> None:
    expect = derive_expectation(GOLD)
    with pytest.raises(TypeError):
        expect.wells["plate:A1"] = expect.wells["plate:A2"]  # type: ignore[index]
    with pytest.raises(AttributeError):
        expect.mode = "dest"  # type: ignore[misc]
    again = FinalStateExpectation.from_dict(json.loads(json.dumps(expect.to_dict())))
    assert again == expect and again.sha256() == expect.sha256()


@pytest.mark.parametrize(
    "patch",
    [
        {"extra": 1},
        {"mode": "nothing"},
        {"final": {"plate:A1": {"volume": float("nan")}}},
        {"final": {"plate:A1": {"volume": -1}}},
        {"final": {"A1": {"volume": 1}}},
        {"final": {"plate:A1": {"volume": 1, "tolerance": 50}}},
    ],
)
def test_malformed_expectation_is_rejected(patch: dict[str, Any]) -> None:
    data = {**derive_expectation(GOLD).to_dict(), **patch}
    with pytest.raises(ValidationError):
        FinalStateExpectation.from_dict(data)


# --- seeded wrong-target faults and clean protocols ----------------------------------------


def test_full_expect_catches_every_wrong_target_mutant(wrong_target_mutants: list[sf.Mutant]) -> None:
    assert len(wrong_target_mutants) == 62
    missed = [
        m.mutant_id
        for m in wrong_target_mutants
        if not sf.stepbot_verdict(m.protocol, use_mock=True, expect=m.expect["full"]).detected
    ]
    assert missed == []


def test_expect_has_no_false_denies_on_clean_protocols_or_valid_rewrites() -> None:
    for pid, proto in sf.load_base_protocols():
        expectations = sf.clean_expectations(proto)
        for mode, e in expectations.items():
            assert sf.stepbot_verdict(proto, use_mock=True, expect=e).detected is False, (pid, mode)
        for name, rw in sf.equivalent_rewrites(proto).items():
            if sf.stepbot_verdict(rw, use_mock=True).detected:
                continue
            for mode, e in expectations.items():
                v = sf.stepbot_verdict(rw, use_mock=True, expect=e)
                assert v.detected is False, (pid, name, mode, v.reason)


def test_benchmark_report_has_expect_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sf, "_load_simulate", lambda: None)
    report = sf.run_benchmark(seed=48, protocol_ids=SMALL, operators=WRONG_TARGET_OPS)
    assert report["expect_modes"] == ["dest", "full"]
    col = sf.expect_verifier("full")
    row = report["by_fault_class"]["wrong_target"]
    assert row[col]["detected"] == row[col]["evaluated"] == row["n"] > 0
    assert report["clean_false_positives"][col] == {"denied": 0, "evaluated": len(SMALL)}
    assert "--mock + expect full" in sf.format_matrix(report)
    none = sf.run_benchmark(
        seed=48, protocol_ids=SMALL, operators=WRONG_TARGET_OPS, expect_modes=()
    )
    assert col not in none["totals"]


# --- batch verifier parity -------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["full", "dest"])
def test_batch_verifier_matches_scalar_final_state_check(
    wrong_target_mutants: list[sf.Mutant], mode: str
) -> None:
    base = dict(sf.load_base_protocols())
    protos: list[dict[str, Any]] = []
    expects: list[FinalStateExpectation | None] = []
    for pid in sorted({m.protocol_id for m in wrong_target_mutants}):
        e = derive_expectation(base[pid], mode=mode)
        protos.append(base[pid])
        expects.append(e)
    for m in wrong_target_mutants:
        protos.append(m.protocol)
        expects.append(m.expect[mode])
    res = BatchDeckVerifier().verify_batch(protos, expectations=expects)
    fast = BatchDeckVerifier().verify_batch(protos, expectations=expects, verdicts_only=True)
    for b, (proto, e) in enumerate(zip(protos, expects, strict=True)):
        scalar_ok = not sf.stepbot_verdict(proto, use_mock=True, expect=e).detected
        assert bool(res.ok[b]) == scalar_ok, b
        assert bool(fast.ok[b]) == scalar_ok, b
        if not scalar_ok and res.error_codes[b] == ERR_FINAL_STATE_MISMATCH:
            assert res.error_name(b) == "final_state_mismatch"
    assert int((res.error_codes == ERR_FINAL_STATE_MISMATCH).sum()) > 0


def test_batch_verifier_rejects_expectation_length_mismatch() -> None:
    with pytest.raises(ValueError):
        BatchDeckVerifier().verify_batch([GOLD], expectations=[None, None])


# --- draft loop and CLI ----------------------------------------------------------------------


def test_draft_loop_repairs_wrong_target_only_with_expect() -> None:
    bad_yaml = yaml.safe_dump(_shifted(), sort_keys=False)
    gold_yaml = yaml.safe_dump(GOLD, sort_keys=False)
    without = draft_protocol("fill", ScriptedGenerator([bad_yaml, gold_yaml]))
    assert without.ok and without.rounds == 1  # accepted the wrong-target draft
    expect = derive_expectation(GOLD)
    gen = ScriptedGenerator([bad_yaml, gold_yaml])
    with_expect = draft_protocol("fill", gen, expect=expect)
    assert with_expect.ok and with_expect.rounds == 2
    assert any("expected final state" in f for f in gen.requests[1].feedback)
    assert with_expect.receipt["expect_sha256"] == expect.sha256()


def test_generator_echoing_a_weaker_expect_is_still_rejected() -> None:
    expect = derive_expectation(GOLD)

    def fn(req: DraftRequest) -> str:
        assert req.as_dict()["expect"] == expect.to_dict()
        weaker = _shifted()
        weaker["expect"] = {"final": {}}
        return yaml.safe_dump(weaker, sort_keys=False)

    result = draft_protocol("fill", CallableGenerator(fn), max_rounds=2, expect=expect)
    assert not result.ok and result.python is None


def test_cli_expect_then_compile(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exp = tmp_path / "expect.json"
    assert cli_main(["expect", str(PLATE_FILL), "--mode", "full", "-o", str(exp)]) == 0
    assert json.loads(exp.read_text())["schema"] == "stepbot-expect/v1"
    assert cli_main(["compile", str(PLATE_FILL), "--expect", str(exp)]) == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(_shifted(), sort_keys=False))
    capsys.readouterr()
    assert cli_main(["compile", str(bad), "--expect", str(exp)]) == 1
    assert "expected final state" in capsys.readouterr().err
