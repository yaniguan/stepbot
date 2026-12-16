"""Tests for Lean 4 FuzzyLiquidIR transpiler, Pi/N verifier, and certified Opentrons lowering."""

from __future__ import annotations

import itertools
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from stepbot import (
    CARGO_MAX_SHEAR_S_INV,
    FUZZY_LIQUID_LEXICON,
    FuzzyLiquidProgram,
    FuzzyLiquidWellSpec,
    FuzzyPipetteStep,
    FuzzyQuantity,
    compile_fuzzy_liquid_ir,
    emit_stepbot_lean_module,
    protocol_dict_to_fuzzy_liquid_ir,
    render_opentrons_python_commands,
    run_fuzzy_liquid_at_alpha,
)
from stepbot.fuzzy_lean_ir import distribute_total_aspirated

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
CJK_RE = re.compile(r"[\u2e80-\u2eff\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _find_lean_exe() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
    if elan_lean.is_file():
        return str(elan_lean)
    return shutil.which("lean")


def test_alpha_cut_antitone_nesting_and_defuzz_core() -> None:
    q = FuzzyQuantity(supp_lo=95_000, core_lo=99_000, core_hi=101_000, supp_hi=108_000, label="vol")
    assert q.is_well_formed()
    cuts = [q.alpha_cut(alpha) for alpha in (0, 250, 500, 750, 1000)]
    assert cuts[0] == q.support_interval()
    assert cuts[-1] == q.core_interval()
    for lo_cut, hi_cut in itertools.pairwise(cuts):
        assert hi_cut.is_subset_of(lo_cut)
    core_mid = q.defuzz_core()
    assert q.core_interval().contains(core_mid)
    assert q.support_interval().contains(core_mid)


def test_safe_fragile_cell_plating_verifies_and_lowers() -> None:
    prog = FuzzyLiquidProgram(
        name="Safe_Gentle_Cell_Plating",
        eff_tip_cap_nl=300_000,
        wells=(
            FuzzyLiquidWellSpec(0, "reservoir:A1", 1_200_000, 150_000, 2_000_000, "fragile_genomic_or_cell"),
            FuzzyLiquidWellSpec(1, "plate:A1", 50_000, 10_000, 360_000, "fragile_genomic_or_cell"),
            FuzzyLiquidWellSpec(2, "plate:A2", 50_000, 10_000, 360_000, "fragile_genomic_or_cell"),
            FuzzyLiquidWellSpec(3, "plate:A3", 50_000, 10_000, 360_000, "fragile_genomic_or_cell"),
        ),
        steps=(
            FuzzyPipetteStep.distribute(
                0,
                (1, 2, 3),
                FuzzyQuantity.with_tol(100_000, 2_000),
                FuzzyQuantity.crisp(20_000),
                pip_tol_nl=1_500,
            ),
            FuzzyPipetteStep.aspirate(
                0,
                FuzzyQuantity.crisp(80_000),
                pip_tol_nl=1_000,
                shear_rate=FUZZY_LIQUID_LEXICON["~gently"],
            ),
            FuzzyPipetteStep.dispense(
                1,
                FuzzyQuantity.crisp(75_000),
                pip_tol_nl=1_000,
                shear_rate=FUZZY_LIQUID_LEXICON["~gently"],
            ),
            FuzzyPipetteStep.mix(
                1,
                FuzzyQuantity.crisp(100_000),
                shear_rate=FUZZY_LIQUID_LEXICON["~gently"],
                strokes=FUZZY_LIQUID_LEXICON["~standardStrokes"],
            ),
        ),
    )
    res = compile_fuzzy_liquid_ir(prog)
    assert res.status == "necessarily_safe"
    assert len(res.commands) == 4
    py_cmds = render_opentrons_python_commands(prog, res)
    assert len(py_cmds) == 4
    assert "pipette.distribute(100.0" in py_cmds[0]
    assert "pipette.aspirate(80.0" in py_cmds[1]
    assert "pipette.dispense(75.0" in py_cmds[2]
    assert "pipette.mix(5, 100.0" in py_cmds[3]


def test_fragile_shear_denied_on_vigorous_mix_and_aspirate() -> None:
    assert CARGO_MAX_SHEAR_S_INV["fragile_genomic_or_cell"] == 350
    prog = FuzzyLiquidProgram(
        name="Vigorous_Genomic_Shear_Fault",
        eff_tip_cap_nl=300_000,
        wells=(
            FuzzyLiquidWellSpec(0, "plate:A1", 200_000, 20_000, 360_000, "fragile_genomic_or_cell"),
        ),
        steps=(
            FuzzyPipetteStep.mix(
                0,
                FuzzyQuantity.crisp(100_000),
                shear_rate=FUZZY_LIQUID_LEXICON["~vigorously"],
                strokes=FUZZY_LIQUID_LEXICON["~standardStrokes"],
            ),
        ),
    )
    res = compile_fuzzy_liquid_ir(prog)
    assert res.status == "necessarily_unsafe"
    assert "shear damage" in res.diagnostic
    with pytest.raises(ValueError, match="Cannot lower unsafe"):
        render_opentrons_python_commands(prog, res)


def test_distribute_tail_disposal_underflow_auto_narrows_to_core() -> None:
    prog = FuzzyLiquidProgram(
        name="Tail_Disposal_Underflow_Needs_Narrowing",
        eff_tip_cap_nl=300_000,
        wells=(
            FuzzyLiquidWellSpec(0, "reservoir:A1", 500_000, 120_000, 1_500_000),
            FuzzyLiquidWellSpec(1, "plate:A1", 0, 0, 360_000),
            FuzzyLiquidWellSpec(2, "plate:A2", 0, 0, 360_000),
            FuzzyLiquidWellSpec(3, "plate:A3", 0, 0, 360_000),
        ),
        steps=(
            FuzzyPipetteStep.distribute(
                0,
                (1, 2, 3),
                FuzzyQuantity.crisp(100_000),
                FuzzyQuantity(10_000, 15_000, 20_000, 80_000, label="generous_blowout_reserve"),
                pip_tol_nl=1_500,
            ),
        ),
    )
    res = compile_fuzzy_liquid_ir(prog)
    assert res.status == "core_safe_needs_narrowing"
    assert "distribute dead-volume underflow" in res.diagnostic
    assert res.narrowed_program is not None
    assert len(res.commands) == 1
    assert res.commands[0].vol_nl == 100_000
    assert res.commands[0].disp_vol_nl == 17_500

    # Verify concrete realizations inside narrowed 1-cut core + +-1500 nL pipTol stay >= deadVol
    st_nar, err_nar = run_fuzzy_liquid_at_alpha(0, res.narrowed_program)
    assert err_nar is None and st_nar is not None
    for delta_pip in (-1_500, 0, 1_500):
        for d_act in (15_000, 17_500, 20_000):
            tot_asp = distribute_total_aspirated(300_000, 100_000 + delta_pip, d_act, 3)
            rem = 500_000 - tot_asp
            assert rem >= 120_000
            assert st_nar.wells[0].vol_nl.contains(rem)


def test_pipette_tolerance_triggers_extra_distribute_chunk_underflow() -> None:
    """3 x 140 uL + 18 uL disposal on 300 uL tip:
    Crisp (pipTol=0) uses batch=2 -> 2 chunks -> 3*140 + 2*18 = 456 uL (passes 470 uL usable).
    With +-3 uL pipTol, worst-case stroke is 143 uL -> 2*143 + 18 = 304 > 300 -> batch=1 -> 3 chunks!
    3*143 + 3*18 = 483 uL > 470 uL usable -> rejected!
    """
    wells = (
        FuzzyLiquidWellSpec(0, "reservoir:A1", 570_000, 100_000, 1_500_000),
        FuzzyLiquidWellSpec(1, "plate:A1", 0, 0, 360_000),
        FuzzyLiquidWellSpec(2, "plate:A2", 0, 0, 360_000),
        FuzzyLiquidWellSpec(3, "plate:A3", 0, 0, 360_000),
    )
    crisp_prog = FuzzyLiquidProgram(
        name="Crisp_Passes",
        eff_tip_cap_nl=300_000,
        wells=wells,
        steps=(
            FuzzyPipetteStep.distribute(
                0, (1, 2, 3), FuzzyQuantity.crisp(140_000), FuzzyQuantity.crisp(18_000), pip_tol_nl=0
            ),
        ),
    )
    tol_prog = FuzzyLiquidProgram(
        name="PipTol_Chunk_Jump_Fails",
        eff_tip_cap_nl=300_000,
        wells=wells,
        steps=(
            FuzzyPipetteStep.distribute(
                0,
                (1, 2, 3),
                FuzzyQuantity.crisp(140_000),
                FuzzyQuantity.crisp(18_000),
                pip_tol_nl=3_000,
            ),
        ),
    )
    assert compile_fuzzy_liquid_ir(crisp_prog).status == "necessarily_safe"
    tol_res = compile_fuzzy_liquid_ir(tol_prog)
    assert tol_res.status == "necessarily_unsafe"
    assert "distribute dead-volume underflow" in tol_res.diagnostic


def test_transpile_stepbot_protocol_dict_to_lean_dsl_and_verify(tmp_path: Path) -> None:
    raw: dict[str, Any] = {
        "metadata": {"name": "Fuzzy Transpiled Assay", "apiLevel": "2.16"},
        "deck": {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "reservoir": {"labware": "nest_12_reservoir_15ml", "slot": 2},
            "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
        },
        "pipettes": {
            "left": {"model": "p300_single_gen2", "tip_racks": ["tips"]},
        },
        "liquids": {
            "cells": {
                "wells": "reservoir:A1",
                "volume": 2000.0,
                "liquid_class": "fragile_cells",
            },
        },
        "steps": [
            {"distribute": {"src": "reservoir:A1", "dst": "plate:A1-A3", "volume": 80.0}},
            {"transfer": {"src": "reservoir:A1", "dst": "plate:A4", "volume": 100.0}},
            {"mix": {"wells": "plate:A4", "volume": 60.0, "reps": 4}},
        ],
    }
    prog = protocol_dict_to_fuzzy_liquid_ir(raw, rel_pipette_tol=0.015)
    res = compile_fuzzy_liquid_ir(prog)
    assert res.status == "necessarily_safe"
    lean_code = emit_stepbot_lean_module(prog, def_name="transpiledAssay")
    assert 'stepbot_protocol "Fuzzy Transpiled Assay" tip_cap 300000' in lean_code
    assert "distribute_well 0 to [1, 2, 3]" in lean_code
    assert "aspirate_well 0" in lean_code
    assert "dispense_well 4" in lean_code
    assert "mix_well 4" in lean_code
    assert "#guard match compileFuzzyLiquidIR transpiledAssay with | .necessarilySafe" in lean_code

    lean_exe = _find_lean_exe()
    if lean_exe is not None:
        olean_path = tmp_path / "StepbotLean.olean"
        build_lib = subprocess.run(
            [lean_exe, str(LEAN_DIR / "StepbotLean.lean"), "-o", str(olean_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert build_lib.returncode == 0, f"StepbotLean build failed:\n{build_lib.stderr}"
        proto_path = tmp_path / "TranspiledAssay.lean"
        proto_path.write_text(lean_code, encoding="utf-8")
        env = dict(os.environ)
        env["LEAN_PATH"] = str(tmp_path)
        proc = subprocess.run(
            [lean_exe, str(proto_path)],
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"


def test_zero_cjk_in_fuzzy_liquid_ir_files() -> None:
    for rel in (
        "lean/StepbotLean.lean",
        "lean/README.md",
        "src/stepbot/fuzzy_lean_ir.py",
        "docs/LEAN_FUZZY_LIQUID_IR.md",
        "tests/test_fuzzy_lean_ir.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert CJK_RE.search(text) is None, f"Unexpected CJK character in {rel}"
