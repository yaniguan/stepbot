"""Unit and differential parity tests for `BatchDeckVerifier` (`NumPy` & `PyTorch`)."""

from __future__ import annotations

import copy
from pathlib import Path
import random
import sys
from typing import Any
import warnings

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from public_protocols_eval import build_public_assay_suite  # noqa: E402
from stepbot import (  # noqa: E402
    BatchDeckVerifier,
    ValidationError,
    check_protocol_source,
    check_protocols_batch,
    compile_protocol,
    parse_and_validate,
)
from stepbot.batch_verifier import (  # noqa: E402
    ERR_CROSS_CONTAMINATION,
    ERR_HEADROOM_EXCEEDED,
    ERR_MIX_UNDERFLOW,
    ERR_NON_FINITE,
    ERR_OK,
    ERR_PIPETTE_VOLUME_BOUNDS,
    ERR_SCHEMA_OR_DECK,
    ERR_SOURCE_UNDERFLOW,
    ERR_TIP_EXHAUSTED,
    ERR_WELL_OVERFILL,
    HAS_TORCH,
    slot_to_tensor_index,
)
from test_sim_differential import _generate_random_protocol  # noqa: E402


def _base_proto(steps: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    proto: dict[str, Any] = {
        "metadata": {"name": "Batch Unit", "apiLevel": "2.16"},
        "deck": {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "res": {"labware": "nest_12_reservoir_15ml", "slot": 2},
            "tips": {"labware": "opentrons_96_filtertiprack_200ul", "slot": 3},
        },
        "pipettes": {
            "left": {"model": "p300_single_gen2", "tip_racks": ["tips"]},
        },
        "liquids": {
            "reagent_a": {"wells": "res:A1", "volume": 1000.0},
            "reagent_b": {"wells": "res:A2", "volume": 1000.0},
        },
        "steps": steps,
    }
    proto.update(overrides)
    return proto


@pytest.mark.parametrize("volume_mode", ["int64_nl", "float64_ul"])
@pytest.mark.parametrize(
    "backend",
    ["numpy", pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="no torch"))],
)
def test_batch_verifier_catches_all_error_categories_simultaneously(
    backend: str, volume_mode: str
) -> None:
    cases: list[tuple[str, dict[str, Any], int]] = [
        (
            "valid_multi_step",
            _base_proto(
                [
                    {"distribute": {"src": "res:A1", "dst": "plate:A1-A3", "volume": 60.0}},
                    {
                        "transfer": {
                            "src": "res:A2",
                            "dst": "plate:A1-A3",
                            "volume": 40.0,
                            "dispense_position": "top",
                        }
                    },
                ]
            ),
            ERR_OK,
        ),
        (
            "schema_bad_slot",
            _base_proto(
                [{"transfer": {"src": "res:A1", "dst": "plate:A1", "volume": 50.0}}],
                deck={
                    "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 99},
                    "res": {"labware": "nest_12_reservoir_15ml", "slot": 2},
                    "tips": {"labware": "opentrons_96_filtertiprack_200ul", "slot": 3},
                },
            ),
            ERR_SCHEMA_OR_DECK,
        ),
        (
            "nan_transfer_volume",
            _base_proto(
                [{"transfer": {"src": "res:A1", "dst": "plate:A1", "volume": float("nan")}}]
            ),
            ERR_NON_FINITE,
        ),
        (
            "inf_disposal_volume",
            _base_proto(
                [
                    {
                        "distribute": {
                            "src": "res:A1",
                            "dst": "plate:A1-A2",
                            "volume": 50.0,
                            "disposal_volume": float("inf"),
                        }
                    }
                ]
            ),
            ERR_NON_FINITE,
        ),
        (
            "multi_aspirate_stroke_below_min_vol",
            # p300 (min 20) + 200 uL filter tips: 210 uL splits into [200, 10] -> 10 < 20!
            _base_proto(
                [
                    {
                        "transfer": {
                            "src": "res:A1",
                            "dst": "plate:A1",
                            "volume": 210.0,
                            "multi_aspirate": True,
                        }
                    }
                ]
            ),
            ERR_PIPETTE_VOLUME_BOUNDS,
        ),
        (
            "distribute_disposal_headroom_overflow",
            # 190 uL + 20 uL disposal = 210 > 200 uL filter tip capacity
            _base_proto(
                [{"distribute": {"src": "res:A1", "dst": "plate:A1-A2", "volume": 190.0}}]
            ),
            ERR_HEADROOM_EXCEEDED,
        ),
        (
            "tip_rack_exhaustion",
            _base_proto(
                [
                    {
                        "transfer": {
                            "src": "res:A1",
                            "dst": "plate:A1-H12",
                            "volume": 450.0,
                            "multi_aspirate": True,
                            "new_tip": "always",
                        }
                    }
                ],
                liquids={"reagent_a": {"wells": "res:A1", "volume": 15000.0}},
            ),
            ERR_TIP_EXHAUSTED,
        ),
        (
            "source_underflow_multi_chunk_distribute",
            # 7 * 90 uL across 200 uL tip (disp=20): batch=1 -> 7 * (90+20) = 770 uL > 700 uL!
            _base_proto(
                [{"distribute": {"src": "res:A1", "dst": "plate:A1-A7", "volume": 90.0}}],
                liquids={"reagent_a": {"wells": "res:A1", "volume": 700.0}},
            ),
            ERR_SOURCE_UNDERFLOW,
        ),
        (
            "destination_well_overfill",
            # Corning 96 max capacity is 360 uL; 2 * 200 uL = 400 uL > 360 uL
            _base_proto(
                [
                    {"transfer": {"src": "res:A1", "dst": "plate:A1", "volume": 200.0}},
                    {"transfer": {"src": "res:A1", "dst": "plate:A1", "volume": 200.0}},
                ]
            ),
            ERR_WELL_OVERFILL,
        ),
        (
            "mix_volume_exceeds_well_volume",
            _base_proto(
                [
                    {"transfer": {"src": "res:A1", "dst": "plate:A1", "volume": 30.0}},
                    {"mix": {"wells": "plate:A1", "volume": 80.0, "reps": 3}},
                ]
            ),
            ERR_MIX_UNDERFLOW,
        ),
        (
            "wet_tip_bottom_dispense_cross_contamination",
            # Step 1 puts reagent_a in A1..A2; Step 2 dispenses reagent_b at bottom of A1 with new_tip='once',
            # picking up reagent_a onto tip before moving to A2 (or back to res:A2 on multi-stroke)!
            _base_proto(
                [
                    {"transfer": {"src": "res:A1", "dst": "plate:A1", "volume": 50.0}},
                    {
                        "transfer": {
                            "src": "res:A2",
                            "dst": ["plate:A1", "plate:A2"],
                            "volume": 50.0,
                            "new_tip": "once",
                            "dispense_position": "bottom",
                        }
                    },
                ]
            ),
            ERR_CROSS_CONTAMINATION,
        ),
    ]

    protos = [p for _, p, _ in cases]
    verifier = BatchDeckVerifier(backend=backend, device="cpu", volume_mode=volume_mode)
    res = verifier.verify_batch(protos)

    for idx, (label, proto, exp_code) in enumerate(cases):
        scalar_valid = True
        try:
            py_code = compile_protocol(proto)
            chk = check_protocol_source(py_code, use_mock=True)
            scalar_valid = chk.ok
        except ValidationError:
            scalar_valid = False

        assert bool(res.ok[idx]) == scalar_valid, f"Verdict mismatch on {label}"
        assert int(res.error_codes[idx]) == exp_code, (
            f"Error code mismatch on {label}: got {res.error_name(idx)} ({res.error_codes[idx]}), expected {exp_code}"
        )

    # Verify exact final volumes & tip occupancy on valid case 0
    spec0 = parse_and_validate(cases[0][1])
    plate_slot = slot_to_tensor_index(1)
    tips_slot = slot_to_tensor_index(3)
    plate_w2i = spec0.deck["plate"].spec.well_to_idx
    for w_name in ("A1", "A2", "A3"):
        w_idx = plate_w2i[w_name]
        assert abs(float(res.volumes_ul[0, plate_slot, w_idx]) - 100.0) < 1e-4
        assert int(res.volumes_nl[0, plate_slot, w_idx]) == 100_000
    assert int(res.tips_used_per_mount[0, 0]) == spec0.tips_used_per_mount["left"] == 2
    assert int(res.tip_occupancy[0, tips_slot].sum()) == 96 - 2
    assert int(res.tip_occupancy[0, tips_slot, 0]) == 0
    assert int(res.tip_occupancy[0, tips_slot, 1]) == 0
    assert int(res.tip_occupancy[0, tips_slot, 2]) == 1


@pytest.mark.parametrize("volume_mode", ["int64_nl", "float64_ul"])
@pytest.mark.parametrize(
    "backend",
    ["numpy", pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="no torch"))],
)
def test_batch_verifier_matches_36_public_assays_and_seeded_fuzz_100pct(
    backend: str, volume_mode: str
) -> None:
    suite = build_public_assay_suite()
    public_protos = [p for _, _, p in suite]

    rng = random.Random(20260601)
    fuzz_protos: list[dict[str, Any]] = []
    for i in range(600):
        p = _generate_random_protocol(rng, i)
        fault_roll = i % 10
        if fault_roll == 1:
            # Source underflow
            first_liq = next(iter(p["liquids"].values()))
            first_liq["volume"] = 3.0
        elif fault_roll == 2:
            # Destination overfill
            p["steps"].append(
                {
                    "transfer": {
                        "src": "res:A1",
                        "dst": "plate:A1",
                        "volume": 2500.0,
                        "multi_aspirate": True,
                    }
                }
            )
        elif fault_roll == 3:
            # Cross-contamination via chained never-tip
            p["steps"].append(
                {"transfer": {"src": "res:A1", "dst": "plate:A6", "volume": 25.0, "new_tip": "never"}}
            )
            p["steps"].append(
                {"transfer": {"src": "res:A2", "dst": "plate:A7", "volume": 25.0, "new_tip": "never"}}
            )
        elif fault_roll == 4:
            # Non-finite NaN injection
            step0_body = next(iter(p["steps"][0].values()))
            if isinstance(step0_body, dict) and "volume" in step0_body:
                step0_body["volume"] = float("nan")
        fuzz_protos.append(p)

    all_protos = public_protos + fuzz_protos
    scalar_verdicts: list[bool] = []
    scalar_tips: list[int] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for proto in all_protos:
            try:
                spec = parse_and_validate(proto)
                code = compile_protocol(proto)
                chk = check_protocol_source(code, use_mock=True)
                scalar_verdicts.append(bool(chk.ok))
                scalar_tips.append(sum(spec.tips_used_per_mount.values()))
            except ValidationError:
                scalar_verdicts.append(False)
                scalar_tips.append(-1)

        batch_res = check_protocols_batch(
            all_protos, backend=backend, device="cpu", volume_mode=volume_mode
        )

    assert batch_res.ok.tolist() == scalar_verdicts
    for idx, is_ok in enumerate(scalar_verdicts):
        if is_ok:
            assert int(batch_res.tips_used_per_mount[idx].sum()) == scalar_tips[idx]


@pytest.mark.parametrize("volume_mode", ["int64_nl", "float64_ul"])
@pytest.mark.parametrize(
    "backend",
    ["numpy", pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="no torch"))],
)
def test_verdicts_only_fastpath_matches_full_state(backend: str, volume_mode: str) -> None:
    rng = random.Random(20260602)
    protos = [_generate_random_protocol(rng, i) for i in range(128)]
    verifier = BatchDeckVerifier(backend=backend, device="cpu", volume_mode=volume_mode)
    bucketed = verifier.encode_bucketed(protos, bucket_size=32)

    full = verifier.verify_bucketed(bucketed, verdicts_only=False)
    fast = verifier.verify_bucketed(bucketed, verdicts_only=True)
    assert fast.ok.tolist() == full.ok.tolist()
    assert fast.error_codes.tolist() == full.error_codes.tolist()
    assert fast.tips_used_per_mount.tolist() == full.tips_used_per_mount.tolist()


def test_batch_verifier_matches_live_opentrons_simulate_parity() -> None:
    ot_simulate = pytest.importorskip("opentrons.simulate")
    import io
    import logging

    from stepbot import reduce_opentrons_runlog_actions

    suite = build_public_assay_suite()
    protos = [p for _, _, p in suite]
    res_nl = check_protocols_batch(
        protos, backend="numpy", device="cpu", volume_mode="int64_nl"
    )
    res_ul = check_protocols_batch(
        protos, backend="numpy", device="cpu", volume_mode="float64_ul"
    )
    assert bool(res_nl.ok.all()), "All 36 public assays must pass BatchDeckVerifier (int64_nl)"
    assert bool(res_ul.ok.all()), "All 36 public assays must pass BatchDeckVerifier (float64_ul)"

    prev_disable = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for idx, (assay_id, _, proto) in enumerate(suite):
                spec = parse_and_validate(proto)
                py_code = compile_protocol(proto)
                runlog, _ = ot_simulate.simulate(io.StringIO(py_code))
                ot_actions = reduce_opentrons_runlog_actions(runlog)
                assert len(ot_actions) > 0, f"Empty simulator runlog on {assay_id}"
                exp_tips = sum(spec.tips_used_per_mount.values())
                assert int(res_nl.tips_used_per_mount[idx].sum()) == exp_tips
                assert int(res_ul.tips_used_per_mount[idx].sum()) == exp_tips
                if len(spec.pipettes) == 1:
                    only_pip = next(iter(spec.pipettes.values()))
                    ot_tips = (
                        sum(1 for a in ot_actions if a[0] == "pick_up_tip") * only_pip.spec.channels
                    )
                    assert int(res_nl.tips_used_per_mount[idx].sum()) == ot_tips
    finally:
        logging.disable(prev_disable)


