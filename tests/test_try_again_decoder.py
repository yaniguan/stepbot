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


def test_scripted_benchmark_is_labelled_as_harness_check_not_model() -> None:
    bench = run_try_again_decoder_benchmark(n_tasks=40, seed=2026)
    assert bench["policy"] == "scripted"
    assert bench["is_model_measurement"] is False
    assert bench["token_accounting"] == "modeled"
    assert "scripted policy, not a decoder or a model" in bench["disclaimer"]
    assert bench["scripted_inputs"]["fault_task_rate"] == pytest.approx(0.55)
    assert bench["scripted_inputs"]["blind_resample_success_p"] == pytest.approx(0.28)
    assert bench["modeled_token_constants"] == {
        "prompt_tokens": 1536,
        "tokens_per_step": 36,
        "streaming_delta_feedback_tokens": 20,
        "full_redecode_feedback_tokens": 96,
    }
    # No relative "solve-rate gain" headline is reported for a scripted policy.
    assert "headline" not in bench
    assert "relative_solve_rate_gain_pct" not in json.dumps(bench)
    crit = bench["streaming_rollback_criterion"]
    assert crit["applies"] is False and crit["passes"] is None

    # The scripted pass rates follow from the scripted inputs; pin them as a harness regression.
    sm = bench["summary"]
    assert sm["pass_at_1_pass_rate_pct"] == pytest.approx(45.0)
    assert sm["naive_resampling_at_5_pass_rate_pct"] == pytest.approx(52.5)
    assert sm["streaming_prefix_rollback_at_5_pass_rate_pct"] == pytest.approx(100.0)
    assert sm["retry_overhead_token_ratio_x"] == pytest.approx(72.91)
    assert sm["repaired_protocol_total_token_ratio_x"] == pytest.approx(7.25)
    for regime in bench["regimes"].values():
        assert regime["token_accounting"] == "modeled"


def test_benchmark_cli_text_states_scripted_policy() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "stepbot.try_again_decoder", "--benchmark", "--n-tasks", "4"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "scripted policy, not a model" in proc.stdout
    assert "1536 prompt tokens + 36 per step" in proc.stdout
    assert "solve-rate gain" not in proc.stdout


def test_doc_does_not_present_scripted_numbers_as_solve_rates() -> None:
    doc = (REPO_ROOT / "docs" / "FAST_DECODE_TRY_AGAIN.md").read_text(encoding="utf-8")
    assert "Verified Solve Rate" not in doc
    assert "+122.22%" not in doc
    assert "72.91x" not in doc
    assert "scripted policy" in doc
    assert "inputs, not results" in doc
    assert "--generator-cmd" in doc


def _bench_task() -> Any:
    from stepbot.try_again_decoder import build_stepbot_try_again_benchmark_tasks

    return build_stepbot_try_again_benchmark_tasks(n_tasks=2)[1]


def test_step_request_carries_task_header_intent_and_prefix() -> None:
    from stepbot.try_again_decoder import OpenAICompatibleProtocolStepGenerator, build_step_request

    task = _bench_task()
    deck = build_initial_deck_state(task.header_spec)
    ctx = StepDecodeContext(
        protocol_id=task.protocol_id,
        step_index=1,
        target_step_count=len(task.gold_steps),
        prefix_steps=(task.gold_steps[0],),
        deck_state=deck,
        attempt_index=1,
        feedback_enabled=True,
        delta_error_prompt="[ABORT step=1 code=x] too much",
        violations_at_checkpoint=(),
        tabu_banned_hashes=frozenset({"abc"}),
        rng_seed=7,
        task_description=task.task_description,
        header_spec=task.header_spec,
        step_intent=task.step_intents[1],
    )
    req = build_step_request(ctx)
    assert req["task_description"].startswith("Write the 16-step stepbot protocol 'bench_proto_01'")
    assert req["header_spec"]["modules"]["tc"]["type"] == "thermocycler"
    assert req["step_intent"] == "transfer 40 uL from reservoir:A1 to plate:A1 with the left pipette (new tip always)"
    assert req["prefix_steps"] == [task.gold_steps[0]]
    assert req["verifier_feedback"] == "[ABORT step=1 code=x] too much"
    assert req["tabu_banned_hashes"] == ["abc"]
    assert req["well_volumes_ul"]["reservoir:A1"] == pytest.approx(1200.0)

    body = OpenAICompatibleProtocolStepGenerator(api_key="unused").build_request_body(ctx)
    user_msg = json.loads(body["messages"][1]["content"])
    assert user_msg["step_intent"] == req["step_intent"]
    assert user_msg["task_description"] == req["task_description"]
    assert user_msg["header_spec"] == req["header_spec"]
    assert "header_spec" in body["messages"][0]["content"]


def test_describe_step_matches_nl_draft_benchmark_rendering() -> None:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    import nl_draft_eval as ev

    from stepbot.describe import describe_step, describe_step_object

    params = {"pipette": "left", "src": "reservoir:A1", "dst": "plate:A2", "volume": 65.0, "new_tip": "always"}
    assert ev._describe_step("transfer", params) == describe_step("transfer", params)
    assert describe_step_object({"transfer": params}) == (
        "transfer 65 uL from reservoir:A1 to plate:A2 with the left pipette (new tip always)"
    )
    assert describe_step_object({"module_action": {"module": "hs", "action": "close_latch"}}) == (
        "module_action (module hs; action close_latch)"
    )


def test_parse_step_reply_accepts_bare_wrapped_and_fenced() -> None:
    from stepbot.try_again_decoder import parse_step_reply

    step = {"comment": {"text": "hi"}}
    assert parse_step_reply(json.dumps(step)) == (step, None)
    wrapped = json.dumps({"step": step, "usage": {"prompt_tokens": 10, "completion_tokens": 3}})
    assert parse_step_reply(wrapped) == (step, {"prompt_tokens": 10, "completion_tokens": 3})
    assert parse_step_reply("```json\n" + json.dumps(step) + "\n```") == (step, None)


_GOLD_ECHO_SCRIPT = """
import json, re, sys
req = json.load(sys.stdin)
log = {log!r}
if log:
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(req) + "\\n")
intent = req["step_intent"]
m = re.match(r"transfer ([0-9.]+) uL from (\\S+) to (\\S+) with the (\\w+) pipette", intent)
if m:
    step = {{"transfer": {{"pipette": m.group(4), "src": m.group(2), "dst": m.group(3),
                          "volume": float(m.group(1)), "new_tip": "always"}}}}
elif intent.startswith("module_action"):
    kv = dict(p.split(" ", 1) for p in intent[len("module_action ("):-1].split("; "))
    step = {{"module_action": kv}}
elif intent.startswith("mix"):
    step = {{"mix": {{"pipette": "left", "well": "plate:A1", "volume": 45.0, "reps": 3}}}}
else:
    step = {{"comment": {{"text": "Initialize 16-step deck assay"}}}}
mode = {mode!r}
if mode == "garbage":
    print("not json")
elif mode == "no_usage":
    print(json.dumps(step))
else:
    print(json.dumps({{"step": step, "usage": {{"prompt_tokens": 100, "completion_tokens": 7}}}}))
"""


def _write_step_script(tmp_path: Path, mode: str, log: str = "") -> str:
    script = tmp_path / f"step_{mode}.py"
    script.write_text(_GOLD_ECHO_SCRIPT.format(log=log, mode=mode), encoding="utf-8")
    return f"{sys.executable} {script}"


def test_command_generator_measured_tokens_and_request_context(tmp_path: Path) -> None:
    from stepbot.try_again_decoder import CommandProtocolStepGenerator

    task = _bench_task()
    log = tmp_path / "requests.jsonl"
    gen = CommandProtocolStepGenerator(_write_step_script(tmp_path, "usage", str(log)))
    res = StreamingDeckTryAgainDecoder(max_attempts=5).decode_streaming_with_rollback(
        task.protocol_id,
        task.header_spec,
        len(task.gold_steps),
        gen,
        task_description=task.task_description,
        step_intents=task.step_intents,
    )
    assert res.solved is True
    assert res.token_accounting == "measured"
    assert res.generator_calls == 16
    assert res.prefill_tokens == 16 * 100
    assert res.decode_tokens == 16 * 7
    assert res.total_tokens == 16 * 107
    requests = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(requests) == 16
    assert all(r["task_description"] == task.task_description for r in requests)
    assert [r["step_intent"] for r in requests] == list(task.step_intents)
    assert requests[3]["prefix_steps"] == [dict(s) for s in task.gold_steps[:3]]
    assert requests[0]["header_spec"] == task.header_spec


def test_command_generator_without_usage_falls_back_to_modeled(tmp_path: Path) -> None:
    from stepbot.try_again_decoder import CommandProtocolStepGenerator

    task = _bench_task()
    gen = CommandProtocolStepGenerator(_write_step_script(tmp_path, "no_usage"))
    res = StreamingDeckTryAgainDecoder(max_attempts=5).decode_whole_protocol_baseline(
        task.protocol_id,
        task.header_spec,
        len(task.gold_steps),
        gen,
        mode="pass_at_1",
        max_attempts=1,
        feedback_enabled=False,
        step_intents=task.step_intents,
    )
    assert res.solved is True
    assert res.token_accounting == "modeled"
    assert res.total_tokens == 1536 + 16 * 36


def test_partial_usage_reports_modeled_tokens() -> None:
    calls = {"n": 0}

    class HalfUsage:
        last_usage: dict[str, int] | None = None

        def propose_step(self, ctx: StepDecodeContext) -> dict[str, Any]:
            calls["n"] += 1
            self.last_usage = {"prompt_tokens": 5, "completion_tokens": 1} if calls["n"] % 2 else None
            return {"comment": {"text": "x"}}

    res = StreamingDeckTryAgainDecoder(max_attempts=1).decode_streaming_with_rollback(
        "p", _base_header(), 4, HalfUsage()
    )
    assert res.token_accounting == "modeled"
    assert res.total_tokens == 1536 + 4 * 36


def test_command_generator_unparseable_reply_is_rejected_not_crash(tmp_path: Path) -> None:
    from stepbot.try_again_decoder import CommandProtocolStepGenerator

    task = _bench_task()
    gen = CommandProtocolStepGenerator(_write_step_script(tmp_path, "garbage"))
    res = StreamingDeckTryAgainDecoder(max_attempts=2).decode_streaming_with_rollback(
        task.protocol_id, task.header_spec, len(task.gold_steps), gen
    )
    assert res.solved is False
    assert res.violations_encountered


def test_wrong_but_verifier_clean_protocol_does_not_pass() -> None:
    from stepbot.try_again_decoder import matches_gold_final_state

    task = _bench_task()
    assert matches_gold_final_state(task, task.gold_steps) is True
    comments = [{"comment": {"text": "noop"}} for _ in task.gold_steps]
    assert matches_gold_final_state(task, comments) is False

    bench = run_try_again_decoder_benchmark(
        n_tasks=2,
        generator=CallableProtocolStepGenerator(lambda ctx: {"comment": {"text": "noop"}}),
        policy="comments",
    )
    for regime in bench["regimes"].values():
        assert regime["n_verifier_accepted"] == 2
        assert regime["n_passed"] == 0


def test_benchmark_cli_generator_cmd_writes_measured_report(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    cmd = _write_step_script(tmp_path, "usage")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable, "-m", "stepbot.try_again_decoder", "--benchmark",
            "--generator-cmd", cmd, "--n-tasks", "2", "--output", str(out),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["policy"] == f"command:{cmd}"
    assert report["is_model_measurement"] is True
    assert report["token_accounting"] == "measured"
    assert "disclaimer" not in report and "modeled_token_constants" not in report
    assert report["summary"]["pass_at_1_pass_rate_pct"] == pytest.approx(100.0)
    assert report["regimes"]["pass_at_1"]["mean_total_tokens"] == pytest.approx(16 * 107)
    assert report["streaming_rollback_criterion"]["applies"] is True
    # Equal pass rates: streaming is not 5 points above naive, so the criterion fails.
    assert report["streaming_rollback_criterion"]["passes"] is False
    assert "tokens measured" in proc.stdout
