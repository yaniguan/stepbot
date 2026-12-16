"""Unit tests for `stepbot.world_model_jepa` (`LiquidDeckJEPA` & safety-shielded CEM planner)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from stepbot.world_model_jepa import (
    D_DECK_STATE,
    D_PIPETTE_ACTION,
    LiquidDeckJEPA,
    LiquidDeckJEPASpec,
    TrainOnlyDeckScaler,
    build_liquid_deck_dataset,
    evaluate_liquid_deck_world_model,
    evaluate_single_pipette_shield,
    project_pipette_action_to_safe_bounds,
    verify_zero_group_overlap,
)

FIXTURES_RUNLOGS = Path(__file__).resolve().parent / "fixtures" / "runlogs"


def test_frozen_spec_and_zero_leakage_guards() -> None:
    spec = LiquidDeckJEPASpec()
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 64  # type: ignore[misc]

    transitions = build_liquid_deck_dataset(runlogs_dir=FIXTURES_RUNLOGS, n_families=18, seed=0)
    assert len(transitions) >= 120
    verify_zero_group_overlap(transitions)

    # Injecting group overlap across splits must fail closed
    leaked = list(transitions[:4])
    leaked.append(replace(transitions[0], split="test"))
    with pytest.raises(ValueError, match="LOAO group leakage"):
        verify_zero_group_overlap(leaked)

    # Normalizer must refuse non-train rows
    scaler = TrainOnlyDeckScaler()
    raw_s = np.ones((6, D_DECK_STATE), dtype=np.float64)
    raw_a = np.ones((6, D_PIPETTE_ACTION), dtype=np.float64)
    with pytest.raises(ValueError, match="refuses non-train rows"):
        scaler.fit(raw_s, raw_a, ["train", "train", "train", "train", "calib", "test"])


def test_platform_metatoken_zeroed_at_inference_and_vicreg_support() -> None:
    transitions = build_liquid_deck_dataset(runlogs_dir=FIXTURES_RUNLOGS, n_families=16, seed=3)
    spec = LiquidDeckJEPASpec(epochs=14, d_model=24)
    model = LiquidDeckJEPA(spec, seed=3)
    info = model.fit(transitions)
    assert info["conformal_q_radius"] > 0.0

    sample_states = np.asarray([t.state for t in transitions[:10]], dtype=np.float64)
    ot2_ids = np.zeros((10,), dtype=np.int64)
    flex_ids = np.ones((10,), dtype=np.int64)

    # During training-mode metatoken conditioning, OT-2 vs Flex embeddings differ
    z_train_ot2 = model.encode(sample_states, ot2_ids, inference_zero_metatoken=False)
    z_train_flex = model.encode(sample_states, flex_ids, inference_zero_metatoken=False)
    assert float(np.max(np.abs(z_train_ot2 - z_train_flex))) > 1e-4

    # At inference, platform metatoken is strictly zeroed -> exact platform invariance
    z_inf_ot2 = model.encode(sample_states, ot2_ids, inference_zero_metatoken=True)
    z_inf_flex = model.encode(sample_states, flex_ids, inference_zero_metatoken=True)
    np.testing.assert_allclose(z_inf_ot2, z_inf_flex, atol=1e-12)

    # Verify VICReg anti-collapse mode trains cleanly as well
    vic_model = LiquidDeckJEPA(LiquidDeckJEPASpec(epochs=10, d_model=24, reg_mode="vicreg"), seed=1)
    vic_info = vic_model.fit(transitions)
    assert np.isfinite(vic_info["final_train_loss"])


def test_four_gate_physical_pipette_safety_shield_and_projection() -> None:
    spec = LiquidDeckJEPASpec()
    # Deck state: src=30 uL, dst=340 uL, cap=360 uL, pip_max=300 uL, fragile_cargo=1.0
    state = [
        30.0, 340.0, 360.0, 25.0, 100.0, 0.94,
        1.0, 0.5, 0.5, 0.6,
        1.0, 0.0, 1.0, 300.0, 10.0,
        37.0, 0.0, 1.0, 20.0, 0.5,
    ]
    # Unsafe distribute: vol=40 uL (underflows src dead vol & overflows dst 360 uL cap),
    # disposal=2 uL (< 10 uL min reserve), shear=1300 s^-1 (> 850 s^-1 fragile limit)
    unsafe_act = [40.0, 150.0, 2.0, 1300.0, 2.0, 0.0]
    rep = evaluate_single_pipette_shield(state, unsafe_act, action_type=1, spec=spec)
    assert not rep.is_safe
    assert rep.dead_volume_violation
    assert rep.well_capacity_violation
    assert rep.disposal_reserve_violation
    assert rep.fragile_shear_violation

    # Deterministic safe projection must clear every single physical violation
    s_arr = np.asarray([state], dtype=np.float64)
    a_arr = np.asarray([unsafe_act], dtype=np.float64)
    t_arr = np.asarray([1], dtype=np.int64)
    safe_t, safe_a = project_pipette_action_to_safe_bounds(s_arr, a_arr, t_arr, spec)
    rep_safe = evaluate_single_pipette_shield(
        state, safe_a[0].tolist(), int(safe_t[0]), spec=spec
    )
    assert rep_safe.is_safe
    assert not rep_safe.dead_volume_violation
    assert not rep_safe.well_capacity_violation
    assert not rep_safe.disposal_reserve_violation
    assert not rep_safe.fragile_shear_violation


def test_loao_evaluation_dual_null_controls_and_shielded_cem() -> None:
    transitions = build_liquid_deck_dataset(runlogs_dir=FIXTURES_RUNLOGS, n_families=24, seed=7)
    spec = LiquidDeckJEPASpec(
        d_model=28,
        epochs=28,
        cem_candidates=48,
        cem_iters=3,
    )
    report = evaluate_liquid_deck_world_model(transitions, spec=spec, seed=7)
    assert report["zero_group_overlap"] is True

    arms = report["arms"]
    dumb = arms["dumb_persistence"]
    jepa = arms["liquid_deck_jepa_sigreg_shielded"]

    # Representation & closed-loop unroll quality over dumb baseline
    assert jepa["erank"] > 4.0
    assert jepa["probe_r2"] > dumb["probe_r2"] + 0.25
    assert jepa["probe_mae"] < dumb["probe_mae"]
    assert jepa["rollout_1step_cosine"] > 0.70
    assert jepa["rollout_3step_cosine"] > 0.55

    # Dual Null Controls: active pipette intervention shifts latent manifold far above nulls
    assert jepa["counterfactual_w2_active"] > 2.5 * jepa["counterfactual_w2_inert_null"]
    assert jepa["counterfactual_w2_active"] > 2.0 * jepa["counterfactual_w2_random_null"]
    assert jepa["counterfactual_snr"] > 2.5

    # Shielded Intent-to-Pipette-Action planner achieves 0.0% physical violations even under 1.8x stress
    assert jepa["safety_violation_rate"] == 0.0
    assert jepa["stress_safety_violation_rate"] == 0.0
