"""Tests for Step-Level Streaming Deck-Checkpoint `Try-Again@5` Compiler & Decoder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from stepbot.checker import check_protocol_source
from stepbot.try_again_decoder import (
    CallableProtocolStepGenerator,
    StepDecodeContext,
    StreamingDeckTryAgainDecoder,
    build_initial_deck_state,
    canonical_action_hash,
    nl_to_ul,
    parse_opentrons_step_line,
    run_try_again_decoder_benchmark,
    ul_to_nl,
    verify_and_apply_step,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _base_header(
    *,
    tip_labware: str = "opentrons_96_filtertiprack_200ul",
    with_thermocycler: bool = False,
    with_heater_shaker: bool = False,
) -> dict[str, Any]:
    modules: dict[str, Any] = {}
    deck: dict[str, Any] = {
        "reservoir": {
            "labware": "nest_12_reservoir_15ml",
            "slot": 2,
            "dead_volume_nl": 20_000,
        },
        "tips": {"labware": tip_labware, "slot": 3},
    }
    if with_thermocycler:
        modules["tc"] = {
            "type": "thermocycler",
            "slot": 7,
            "labware": "nest_96_wellplate_100ul_pcr_full_skirt",
            "labware_alias": "plate",
            "lid_open": False,
        }
    elif with_heater_shaker:
        modules["hs"] = {
            "type": "heater_shaker",
            "slot": 1,
            "labware": "corning_96_wellplate_360ul_flat",
            "labware_alias": "plate",
            "latch_closed": False,
            "shaking_rpm": 0,
        }
    else:
        deck["plate"] = {"labware": "corning_96_wellplate_360ul_flat", "slot": 1}

    return {
        "metadata": {"name": "unit_test_protocol"},
        "modules": modules,
        "deck": deck,
        "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
        "liquids": {
            "buffer": {"wells": "reservoir:A1", "volume": 300.0},
            "dye": {"wells": "reservoir:A2", "volume": 250.0},
        },
    }


def test_integer_nanoliter_volume_bounds_and_filter_tip_stroke_limits() -> None:
    assert ul_to_nl(12.345) == 12_345
    assert nl_to_ul(12_345) == 12.345

    state = build_initial_deck_state(_base_header())
    assert state.well_volumes_nl["reservoir:A1"] == 300_000
    assert state.pipettes["left"].effective_max_nl == 200_000

    # 1. Exceeds 200 uL filter tip stroke ceiling on p300_single_gen2
    ok, _, viol = verify_and_apply_step(
        state,
        {"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 240.0}},
        0,
    )
    assert not ok
    assert viol is not None and viol.error_code == "pipette_stroke_bounds"

    # 2. Exceeds available volume above 20 uL (20_000 nL) dead volume (300 - 20 = 280 uL max)
    ok_a, state_after_150, _ = verify_and_apply_step(
        state,
        {"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 150.0}},
        0,
    )
    assert ok_a
    assert state_after_150.well_volumes_nl["reservoir:A1"] == 150_000
    assert state_after_150.well_volumes_nl["plate:A1"] == 150_000

    ok_u, _, viol_u = verify_and_apply_step(
        state_after_150,
        {"transfer": {"src": "reservoir:A1", "dst": "plate:A2", "volume": 140.0}},
        1,
    )
    assert not ok_u
    assert viol_u is not None and viol_u.error_code == "source_underflow"

    # 3. Destination well overfill (> 360_000 nL capacity on corning_96_wellplate_360ul_flat)
    ok_b, state_300, _ = verify_and_apply_step(
        state_after_150,
        {"transfer": {"src": "reservoir:A2", "dst": "plate:A1", "volume": 150.0}},
        1,
    )
    assert ok_b
    ok_ov, _, viol_ov = verify_and_apply_step(
        state_300,
        {"transfer": {"src": "reservoir:A2", "dst": "plate:A1", "volume": 80.0}},
        2,
    )
    assert not ok_ov
    assert viol_ov is not None and viol_ov.error_code == "well_overfill"


def test_tip_lifecycle_and_species_cross_contamination_detection() -> None:
    state = build_initial_deck_state(_base_header())

    # Aspirating without picking up a tip fails immediately
    ok_nt, _, v_nt = verify_and_apply_step(
        state,
        {"aspirate": {"src": "reservoir:A1", "volume": 50.0}},
        0,
    )
    assert not ok_nt and v_nt is not None and v_nt.error_code == "missing_tip"

    ok1, s1, _ = verify_and_apply_step(state, {"pick_up_tip": {"pipette": "left"}}, 0)
    assert ok1
    # Double pick_up_tip rejected
    ok_dp, _, v_dp = verify_and_apply_step(s1, {"pick_up_tip": {"pipette": "left"}}, 1)
    assert not ok_dp and v_dp is not None and v_dp.error_code == "double_pick_up_tip"

    ok2, s2, _ = verify_and_apply_step(s1, {"aspirate": {"src": "reservoir:A1", "volume": 50.0}}, 1)
    assert ok2
    # Dropping tip while holding 50_000 nL liquid is rejected
    ok_dl, _, v_dl = verify_and_apply_step(s2, {"drop_tip": {"pipette": "left"}}, 2)
    assert not ok_dl and v_dl is not None and v_dl.error_code == "drop_tip_with_held_liquid"

    ok3, s3, _ = verify_and_apply_step(s2, {"dispense": {"dst": "plate:A1", "volume": 50.0}}, 2)
    assert ok3

    # Dipping same buffer-contaminated tip into dye reservoir:A2 without drop_tip -> cross_contamination!
    ok_cc, _, v_cc = verify_and_apply_step(
        s3,
        {"aspirate": {"src": "reservoir:A2", "volume": 50.0}},
        3,
    )
    assert not ok_cc and v_cc is not None and v_cc.error_code == "cross_contamination"


def test_thermocycler_lid_and_heater_shaker_latch_interlocks() -> None:
    tc_state = build_initial_deck_state(_base_header(with_thermocycler=True))
    ok_tc, _, v_tc = verify_and_apply_step(
        tc_state,
        {"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 40.0}},
        0,
    )
    assert not ok_tc and v_tc is not None and v_tc.error_code == "closed_module_lid_collision"

    ok_open, tc_open, _ = verify_and_apply_step(
        tc_state,
        {"module_action": {"module": "tc", "action": "open_lid"}},
        0,
    )
    assert ok_open
    ok_tc2, _, _ = verify_and_apply_step(
        tc_open,
        {"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 40.0}},
        1,
    )
    assert ok_tc2

    hs_state = build_initial_deck_state(_base_header(with_heater_shaker=True))
    # Shaking with open latch fails
    ok_sh, _, v_sh = verify_and_apply_step(
        hs_state,
        {"module_action": {"module": "hs", "action": "set_shake_speed", "rpm": 800}},
        0,
    )
    assert not ok_sh and v_sh is not None and v_sh.error_code == "unlatched_shaker_hazard"

    # Closing latch then shaking blocks pipetting until deactivated
    _, hs_latched, _ = verify_and_apply_step(
        hs_state,
        {"module_action": {"module": "hs", "action": "close_latch"}},
        0,
    )
    _, hs_shaking, _ = verify_and_apply_step(
        hs_latched,
        {"module_action": {"module": "hs", "action": "set_shake_speed", "rpm": 800}},
        1,
    )
    ok_pip_sh, _, v_pip_sh = verify_and_apply_step(
        hs_shaking,
        {"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 50.0}},
        2,
    )
    assert not ok_pip_sh and v_pip_sh is not None and v_pip_sh.error_code == "active_shaker_collision"


def test_opentrons_python_v2_line_parser() -> None:
    pip_map = {"pip": "left"}
    mod_map = {"tc": "tc_mod", "hs": "hs_mod"}

    assert parse_opentrons_step_line("tc.open_lid()", pipette_vars=pip_map, module_vars=mod_map) == {
        "module_action": {"module": "tc_mod", "action": "open_lid"}
    }
    assert parse_opentrons_step_line(
        "hs.set_shake_speed(rpm=750)", pipette_vars=pip_map, module_vars=mod_map
    ) == {"module_action": {"module": "hs_mod", "action": "set_shake_speed", "rpm": 750}}
    assert parse_opentrons_step_line(
        'pip.aspirate(45.0, reservoir["A1"])', pipette_vars=pip_map, module_vars=mod_map
    ) == {"aspirate": {"pipette": "left", "src": "reservoir:A1", "volume": 45.0}}
    assert parse_opentrons_step_line(
        'pip.transfer(50, reservoir["A1"], plate["B2"], new_tip="always")',
        pipette_vars=pip_map,
        module_vars=mod_map,
    ) == {
        "transfer": {
            "pipette": "left",
            "src": "reservoir:A1",
            "dst": "plate:B2",
            "volume": 50.0,
            "new_tip": "always",
        }
    }


def test_streaming_rollback_aborts_early_and_saves_tokens_with_tabu_mask() -> None:
    header = _base_header()
    decoder = StreamingDeckTryAgainDecoder(
        max_attempts=5,
        prompt_tokens=1536,
        tokens_per_step=36,
    )

    def _step_policy(ctx: StepDecodeContext) -> dict[str, Any]:
        j = ctx.step_index
        if j == 2:
            bad_stroke = {
                "transfer": {
                    "src": "reservoir:A1",
                    "dst": "plate:A3",
                    "volume": 260.0,
                    "new_tip": "always",
                }
            }
            bad_tip = {
                "transfer": {
                    "src": "reservoir:A1",
                    "dst": "plate:A3",
                    "volume": 60.0,
                    "new_tip": "never",
                }
            }
            if not ctx.feedback_enabled:
                return bad_stroke
            if canonical_action_hash(bad_tip) not in ctx.tabu_banned_hashes:
                return bad_tip
        return {
            "transfer": {
                "src": "reservoir:A1" if j < 4 else "reservoir:A2",
                "dst": f"plate:A{j + 1}",
                "volume": 40.0,
                "new_tip": "always",
            }
        }

    res = decoder.decode_streaming_with_rollback(
        "rollback_unit_8step",
        header,
        8,
        CallableProtocolStepGenerator(_step_policy),
        rng_seed=42,
    )
    assert res.solved is True
    assert res.simulator_check_ok is True
    assert res.attempts_used == 3
    assert res.rollbacks_performed == 2
    assert res.tabu_bans_count == 2
    # Aborted twice at step 2 out of 8 -> saved 2 * 5 * 36 = 360 wasted tail tokens, and paid 1536 prefill ONCE!
    assert res.prefill_tokens == 1536
    assert res.wasted_tail_tokens_saved == 360


def test_yaml_protocol_multi_fault_streaming_repair(tmp_path: Path) -> None:
    faulty_yaml_dict = _base_header(with_thermocycler=True)
    faulty_yaml_dict["steps"] = [
        # Fault 1: forgot open_lid on closed thermocycler!
        # Fault 2: volume 240 uL > 200 uL filter tip cap (and > 100 uL PCR well cap if not clamped)!
        {"transfer": {"src": "reservoir:A1", "dst": "plate:A1", "volume": 80.0, "new_tip": "always"}},
        # Fault 3: new_tip='never' without mounted tip!
        {"transfer": {"src": "reservoir:A2", "dst": "plate:A2", "volume": 60.0, "new_tip": "never"}},
        {"module_action": {"module": "tc", "action": "close_lid"}},
    ]
    yaml_path = tmp_path / "faulty_tc.yaml"
    yaml_path.write_text(yaml.safe_dump(faulty_yaml_dict), encoding="utf-8")

    decoder = StreamingDeckTryAgainDecoder(max_attempts=5)
    repaired = decoder.repair_yaml_or_json_protocol(yaml_path.read_text(encoding="utf-8"))
    assert repaired.solved is True
    assert repaired.attempts_used <= 5
    assert repaired.rollbacks_performed >= 2
    assert check_protocol_source(repaired.compiled_python, use_mock=True).ok is True

    # Verify CLI --repair-file entrypoint
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "stepbot.try_again_decoder",
            "--repair-file",
            str(yaml_path),
            "--json",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["solved"] is True


def test_benchmark_exceeds_50pct_solve_gain_and_5x_token_savings() -> None:
    bench = run_try_again_decoder_benchmark(n_tasks=40, seed=2026)
    hl = bench["headline"]
    assert hl["pass_at_1_solve_rate_pct"] == pytest.approx(45.0, abs=1.0)
    assert hl["streaming_prefix_rollback_at_5_solve_rate_pct"] >= 95.0
    assert hl["relative_solve_rate_gain_pct"] > 50.0
    assert hl["repaired_protocol_total_token_savings_x"] > 5.0
    assert hl["retry_overhead_token_savings_x"] > 5.0
