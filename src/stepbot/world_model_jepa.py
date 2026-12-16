"""Action-Conditioned Liquid-Handling Deck World Model (`LiquidDeckJEPA`) and Safety-Shielded
Intent-to-Pipette-Action Latent CEM Planner for `stepbot`.

Implements:
1. Multi-scale `Rank + Value` deck-state token encoder over 20 physical deck slots
   (well volumes, capacities, dead-volume margins, solute concentrations, pipette/tip state,
   module temperatures, shaker RPM, and fragile-cargo rheology indicators).
2. `OT-2` vs `Opentrons Flex` platform batch metatoken active during training to absorb
   hardware-specific systematic flow/timing offsets and strictly zeroed at inference.
3. Exponential Moving Average (EMA) target encoder + `SIGReg` (Sliced-Wasserstein Isotropic
   Gaussian Matching) and `VICReg` anti-collapse regularizers + masked deck-token prediction.
4. Action-conditioned closed-loop multi-step latent pipette dynamics predictor with
   calibrated split-conformal latent uncertainty radius.
5. Assay-Goal Intent-to-Pipette-Action Latent Cross-Entropy Method (CEM) planner shielded by
   dead-volume, well-capacity, disposal-reserve, and fragile-cargo shear bounds.
6. Zero-leakage Leave-One-Assay-Family-Out (LOAO) evaluation with `fit-only-on-train`
   normalization, Dumb & Classical baselines, architectural ablations, and Dual Null Controls.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from stepbot.log_pipeline import RobotRunlogPipeline

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

D_DECK_STATE: int = 20
D_PIPETTE_ACTION: int = 6

PIPETTE_ACTION_TYPES: tuple[str, ...] = (
    "transfer",
    "distribute",
    "mix",
    "gentle_resuspend",
    "discard",
)

PLATFORM_NAMES: tuple[str, ...] = (
    "OT-2",
    "Flex",
)

DECK_TOKEN_NAMES: tuple[str, ...] = (
    "src_volume_ul",
    "dst_volume_ul",
    "dst_capacity_ul",
    "src_dead_margin_ul",
    "cum_transferred_ul",
    "dst_fill_ratio",
    "src_solute_conc",
    "dst_solute_conc",
    "dilution_progress",
    "homogeneity_index",
    "tip_mounted_flag",
    "tip_reuse_count",
    "tip_clean_flag",
    "pipette_max_ul",
    "tip_disposal_reserve_ul",
    "module_temp_c",
    "shaker_rpm",
    "fragile_cargo_flag",
    "elapsed_time_s",
    "step_fraction",
)

PIPETTE_ACTION_PARAM_NAMES: tuple[str, ...] = (
    "volume_ul",
    "flow_rate_ul_s",
    "disposal_reserve_ul",
    "shear_rate_s_inv",
    "air_gap_ul",
    "mix_cycles",
)


@dataclass(frozen=True)
class LiquidDeckJEPASpec:
    """Immutable hyperparameter and physical-shield specification for `LiquidDeckJEPA`."""

    d_state: int = D_DECK_STATE
    d_action: int = D_PIPETTE_ACTION
    n_action_types: int = len(PIPETTE_ACTION_TYPES)
    n_platforms: int = len(PLATFORM_NAMES)
    d_model: int = 32
    n_scales: int = 3
    ema_tau: float = 0.985
    mask_ratio: float = 0.35
    epochs: int = 36
    batch_size: int = 32
    lr: float = 2.2e-2
    weight_decay: float = 1e-4
    reg_mode: Literal["sigreg", "vicreg"] = "sigreg"
    reg_weight: float = 0.18
    sigreg_slices: int = 32
    cem_candidates: int = 64
    cem_iters: int = 4
    cem_elite_frac: float = 0.20
    conformal_alpha: float = 0.10
    use_rank_encoding: bool = True
    use_platform_metatoken: bool = True
    min_dead_volume_ul: float = 5.0
    default_well_capacity_ul: float = 360.0
    min_disposal_reserve_ul: float = 10.0
    max_fragile_shear_s_inv: float = 850.0


@dataclass(frozen=True)
class DeckTransition:
    """Single liquid-handling deck transition `(state_t, action_t) -> state_{t+1}`."""

    assay_family_id: str
    run_id: str
    split: Literal["train", "calib", "test"]
    platform_id: int
    step_idx: int
    state: tuple[float, ...]
    action_type: int
    action_params: tuple[float, ...]
    next_state: tuple[float, ...]
    goal_state: tuple[float, ...]
    assay_yield_score: float


@dataclass(frozen=True)
class PipetteSafetyReport:
    """Detailed outcome of evaluating the 4-gate physical liquid-handling shield."""

    is_safe: bool
    dead_volume_violation: bool
    well_capacity_violation: bool
    disposal_reserve_violation: bool
    fragile_shear_violation: bool


@dataclass(frozen=True)
class PlannedPipetteAction:
    """Action emitted by the Assay-Goal Intent-to-Pipette-Action CEM planner."""

    action_type: int
    action_name: str
    action_params_raw: tuple[float, ...]
    predicted_goal_cosine: float
    predicted_uncertainty: float
    within_conformal_trust: bool
    shield_intervened: bool
    safety_report: PipetteSafetyReport


def assign_assay_family_split(assay_family_id: str) -> Literal["train", "calib", "test"]:
    """Deterministic SHA-256 Leave-One-Assay-Family-Out (LOAO) partition (65/17/18)."""
    digest = hashlib.sha256(assay_family_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 65:
        return "train"
    if bucket < 82:
        return "calib"
    return "test"


def verify_zero_group_overlap(transitions: Sequence[DeckTransition]) -> None:
    """Fail closed if any `assay_family_id` appears in more than one split."""
    groups_by_split: dict[str, set[str]] = {"train": set(), "calib": set(), "test": set()}
    for tr in transitions:
        groups_by_split[tr.split].add(tr.assay_family_id)
    pairs = (("train", "calib"), ("train", "test"), ("calib", "test"))
    for s_a, s_b in pairs:
        overlap = groups_by_split[s_a] & groups_by_split[s_b]
        if overlap:
            raise ValueError(
                f"LOAO group leakage detected between {s_a!r} and {s_b!r}: {sorted(overlap)}"
            )


class TrainOnlyDeckScaler:
    """IQR outlier clipper and robust z-score normalizer fitted strictly on `train` split."""

    def __init__(self) -> None:
        self.state_lo: FloatArray | None = None
        self.state_hi: FloatArray | None = None
        self.state_mu: FloatArray | None = None
        self.state_sd: FloatArray | None = None
        self.act_mu: FloatArray | None = None
        self.act_sd: FloatArray | None = None

    def fit(
        self,
        states: FloatArray,
        actions: FloatArray,
        splits: Sequence[str],
    ) -> TrainOnlyDeckScaler:
        if any(s != "train" for s in splits):
            raise ValueError("TrainOnlyDeckScaler.fit refuses non-train rows (zero leakage rule)")
        if states.shape[0] < 4:
            raise ValueError("Need at least 4 training rows to fit TrainOnlyDeckScaler")
        q25 = np.asarray(np.percentile(states, 25, axis=0), dtype=np.float64)
        q75 = np.asarray(np.percentile(states, 75, axis=0), dtype=np.float64)
        iqr = np.maximum(q75 - q25, 1e-3)
        self.state_lo = q25 - 3.0 * iqr
        self.state_hi = q75 + 3.0 * iqr
        clipped = np.clip(states, self.state_lo, self.state_hi)
        self.state_mu = np.asarray(clipped.mean(axis=0), dtype=np.float64)
        self.state_sd = np.maximum(np.asarray(clipped.std(axis=0), dtype=np.float64), 1e-2)
        self.act_mu = np.asarray(actions.mean(axis=0), dtype=np.float64)
        self.act_sd = np.maximum(np.asarray(actions.std(axis=0), dtype=np.float64), 1e-2)
        return self

    def transform_states(self, states: FloatArray) -> FloatArray:
        if (
            self.state_lo is None
            or self.state_hi is None
            or self.state_mu is None
            or self.state_sd is None
        ):
            raise RuntimeError("TrainOnlyDeckScaler must be fitted before transform_states")
        clipped = np.clip(states, self.state_lo, self.state_hi)
        return np.asarray((clipped - self.state_mu) / self.state_sd, dtype=np.float64)

    def transform_actions(self, actions: FloatArray) -> FloatArray:
        if self.act_mu is None or self.act_sd is None:
            raise RuntimeError("TrainOnlyDeckScaler must be fitted before transform_actions")
        return np.asarray((actions - self.act_mu) / self.act_sd, dtype=np.float64)

    def inverse_actions(self, actions_norm: FloatArray) -> FloatArray:
        if self.act_mu is None or self.act_sd is None:
            raise RuntimeError("TrainOnlyDeckScaler must be fitted before inverse_actions")
        return np.asarray(actions_norm * self.act_sd + self.act_mu, dtype=np.float64)


def compute_within_sample_ranks_np(x: FloatArray) -> IntArray:
    """Return within-sample ordinal token ranks `0..L-1` for each row of `x` (`[B, L]`)."""
    order = np.argsort(x, axis=-1, kind="mergesort")
    ranks = np.argsort(order, axis=-1, kind="mergesort")
    return np.asarray(ranks, dtype=np.int64)


def _l2_normalize_rows(z: FloatArray, eps: float = 1e-8) -> tuple[FloatArray, FloatArray]:
    norms = np.sqrt(np.sum(z * z, axis=-1, keepdims=True)) + eps
    return np.asarray(z / norms, dtype=np.float64), np.asarray(norms, dtype=np.float64)


def _l2_normalize_backward(
    grad_zn: FloatArray,
    z_norm: FloatArray,
    norms: FloatArray,
) -> FloatArray:
    proj = np.sum(grad_zn * z_norm, axis=-1, keepdims=True)
    return np.asarray((grad_zn - z_norm * proj) / norms, dtype=np.float64)


def _softmax_rows(logits: FloatArray) -> FloatArray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    denom = np.sum(exps, axis=-1, keepdims=True) + 1e-12
    return np.asarray(exps / denom, dtype=np.float64)


def sigreg_loss_and_grad(
    z_raw: FloatArray,
    n_slices: int,
    rng: np.random.Generator,
) -> tuple[float, FloatArray]:
    """SIGReg Sliced-Wasserstein-2 Isotropic Gaussian Matching loss and exact gradient."""
    b, d = z_raw.shape
    dirs = rng.standard_normal((d, n_slices))
    dirs /= np.sqrt(np.sum(dirs * dirs, axis=0, keepdims=True)) + 1e-8

    proj = z_raw @ dirs  # [B, S]
    order = np.argsort(proj, axis=0)
    proj_sorted = np.take_along_axis(proj, order, axis=0)

    gauss = rng.standard_normal((b, n_slices))
    gauss_sorted = np.sort(gauss, axis=0)

    diff = proj_sorted - gauss_sorted
    swd_loss = float(np.mean(diff * diff))

    grad_sorted = (2.0 / float(b * n_slices)) * diff
    grad_proj = np.zeros_like(proj)
    np.put_along_axis(grad_proj, order, grad_sorted, axis=0)
    grad_z = grad_proj @ dirs.T

    zc = z_raw - np.mean(z_raw, axis=0, keepdims=True)
    var = np.mean(zc * zc, axis=0) + 1e-4
    std = np.sqrt(var)
    hinge_mask = (std < 1.0).astype(np.float64)
    scale_loss = float(np.mean(np.maximum(0.0, 1.0 - std)))
    grad_scale = -(0.25 / float(max(1, b) * d)) * (hinge_mask / std)[None, :] * zc

    return swd_loss + 0.25 * scale_loss, np.asarray(grad_z + grad_scale, dtype=np.float64)


def vicreg_loss_and_grad(z_raw: FloatArray, gamma: float = 1.0) -> tuple[float, FloatArray]:
    """VICReg variance + covariance anti-collapse loss and exact gradient."""
    b, d = z_raw.shape
    zc = z_raw - np.mean(z_raw, axis=0, keepdims=True)
    denom = float(max(1, b - 1))
    var = np.sum(zc * zc, axis=0) / denom + 1e-4
    std = np.sqrt(var)
    var_mask = (std < gamma).astype(np.float64)
    var_loss = float(np.mean(np.maximum(0.0, gamma - std)))
    grad_var = -(1.0 / (float(d) * denom)) * (var_mask / std)[None, :] * zc

    cov = (zc.T @ zc) / denom
    off_cov = cov - np.diag(np.diag(cov))
    cov_loss = float(np.sum(off_cov * off_cov) / float(d))
    grad_cov = (0.04 * 4.0 / (float(d) * denom)) * (zc @ off_cov)

    return var_loss + 0.04 * cov_loss, np.asarray(grad_var + grad_cov, dtype=np.float64)


def sliced_w2_distance_np(
    z_a: FloatArray,
    z_b: FloatArray,
    n_proj: int = 64,
    seed: int = 0,
) -> float:
    """Compute Sliced-Wasserstein-2 distance between two latent point clouds."""
    rng = np.random.default_rng(seed)
    d = z_a.shape[-1]
    dirs = rng.standard_normal((d, n_proj))
    dirs /= np.sqrt(np.sum(dirs * dirs, axis=0, keepdims=True)) + 1e-8
    pa = np.sort(z_a @ dirs, axis=0)
    pb = np.sort(z_b @ dirs, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def effective_rank_np(z: FloatArray) -> float:
    """Shannon-entropy effective rank (`erank`) of centered latent matrix `z`."""
    zc = z - np.mean(z, axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(zc, full_matrices=False)
    total = float(np.sum(s_vals)) + 1e-12
    probs = np.clip(s_vals / total, 1e-12, 1.0)
    return float(np.exp(-np.sum(probs * np.log(probs))))


def ridge_probe_r2_mae(
    z_train: FloatArray,
    y_train: FloatArray,
    z_test: FloatArray,
    y_test: FloatArray,
    regs: tuple[float, ...] = (0.05, 0.5, 5.0),
) -> tuple[float, float]:
    """Closed-form Ridge linear probe with train-only 80/20 L2 selection."""
    n_tr, d = z_train.shape
    zb_tr = np.concatenate([z_train, np.ones((n_tr, 1), dtype=np.float64)], axis=1)
    zb_te = np.concatenate([z_test, np.ones((z_test.shape[0], 1), dtype=np.float64)], axis=1)

    split_cv = max(2, int(0.8 * n_tr))
    best_reg = regs[0]
    best_mse = float("inf")
    if n_tr >= 10:
        for reg in regs:
            eye = np.eye(d + 1, dtype=np.float64) * reg
            eye[-1, -1] = 1e-6
            w_cv = np.linalg.solve(
                zb_tr[:split_cv].T @ zb_tr[:split_cv] + eye,
                zb_tr[:split_cv].T @ y_train[:split_cv],
            )
            mse = float(np.mean((zb_tr[split_cv:] @ w_cv - y_train[split_cv:]) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_reg = reg

    eye_f = np.eye(d + 1, dtype=np.float64) * best_reg
    eye_f[-1, -1] = 1e-6
    weights = np.linalg.solve(zb_tr.T @ zb_tr + eye_f, zb_tr.T @ y_train)
    pred = zb_te @ weights
    mae = float(np.mean(np.abs(pred - y_test)))
    ss_res = float(np.sum((y_test - pred) ** 2))
    ss_tot = float(np.sum((y_test - float(np.mean(y_train))) ** 2)) + 1e-8
    return mae, float(1.0 - ss_res / ss_tot)


def check_pipette_physical_shield_batch(
    raw_states: FloatArray,
    raw_actions: FloatArray,
    action_types: IntArray,
    spec: LiquidDeckJEPASpec,
) -> tuple[BoolArray, BoolArray, BoolArray, BoolArray]:
    """Evaluate all 4 physical liquid-handling safety gates on unnormalized physical units.

    Returns `(dead_vol_viol, well_cap_viol, disposal_viol, fragile_shear_viol)`.
    """
    src_vol = raw_states[:, 0]
    dst_vol = raw_states[:, 1]
    dst_cap = np.where(raw_states[:, 2] > 1.0, raw_states[:, 2], spec.default_well_capacity_ul)
    pip_max = np.where(raw_states[:, 13] > 1.0, raw_states[:, 13], 300.0)
    fragile = raw_states[:, 17] > 0.5

    vol_ul = raw_actions[:, 0]
    flow_rate = raw_actions[:, 1]
    disposal_ul = raw_actions[:, 2]
    shear_s_inv = raw_actions[:, 3]
    air_gap_ul = np.maximum(0.0, raw_actions[:, 4])

    aspirates_from_src = (action_types == 0) | (action_types == 1) | (action_types == 4)
    total_asp = vol_ul + np.where(action_types == 1, np.maximum(0.0, disposal_ul), 0.0)
    dead_vol_viol = aspirates_from_src & (
        (vol_ul <= 0.0) | ((src_vol - total_asp) < spec.min_dead_volume_ul - 1e-6)
    )

    dispenses_to_dst = (action_types == 0) | (action_types == 1)
    well_cap_viol = dispenses_to_dst & ((dst_vol + vol_ul) > dst_cap + 1e-6)

    is_distribute = action_types == 1
    disposal_viol = is_distribute & (
        (disposal_ul < spec.min_disposal_reserve_ul - 1e-6)
        | ((vol_ul + disposal_ul + air_gap_ul) > pip_max + 1e-6)
    )

    fragile_shear_viol = fragile & (
        (shear_s_inv > spec.max_fragile_shear_s_inv) | (flow_rate > 110.0)
    )
    return (
        np.asarray(dead_vol_viol, dtype=np.bool_),
        np.asarray(well_cap_viol, dtype=np.bool_),
        np.asarray(disposal_viol, dtype=np.bool_),
        np.asarray(fragile_shear_viol, dtype=np.bool_),
    )


def evaluate_single_pipette_shield(
    raw_state: Sequence[float],
    raw_action: Sequence[float],
    action_type: int,
    spec: LiquidDeckJEPASpec,
) -> PipetteSafetyReport:
    """Single-sample wrapper returning a structured `PipetteSafetyReport`."""
    st_arr = np.asarray([raw_state], dtype=np.float64)
    ac_arr = np.asarray([raw_action], dtype=np.float64)
    at_arr = np.asarray([action_type], dtype=np.int64)
    dv, wc, dr, fs = check_pipette_physical_shield_batch(st_arr, ac_arr, at_arr, spec)
    any_v = bool(dv[0] or wc[0] or dr[0] or fs[0])
    return PipetteSafetyReport(
        is_safe=not any_v,
        dead_volume_violation=bool(dv[0]),
        well_capacity_violation=bool(wc[0]),
        disposal_reserve_violation=bool(dr[0]),
        fragile_shear_violation=bool(fs[0]),
    )


def project_pipette_action_to_safe_bounds(
    raw_state: FloatArray,
    raw_action: FloatArray,
    action_type: IntArray,
    spec: LiquidDeckJEPASpec,
) -> tuple[IntArray, FloatArray]:
    """Deterministically project any out-of-bounds pipette action onto the safe physical polytope."""
    safe_act = raw_action.copy()
    safe_type = action_type.copy()

    src_vol = raw_state[:, 0]
    dst_vol = raw_state[:, 1]
    dst_cap = np.where(raw_state[:, 2] > 1.0, raw_state[:, 2], spec.default_well_capacity_ul)
    pip_max = np.where(raw_state[:, 13] > 1.0, raw_state[:, 13], 300.0)
    fragile = raw_state[:, 17] > 0.5

    safe_act[:, 4] = np.clip(safe_act[:, 4], 0.0, 15.0)
    safe_act[:, 5] = np.clip(safe_act[:, 5], 0.0, 8.0)

    # Enforce disposal reserve on distribute; fall back to mix if source dead-volume exhausted
    is_dist = safe_type == 1
    safe_act[is_dist, 2] = np.maximum(safe_act[is_dist, 2], spec.min_disposal_reserve_ul + 0.5)

    max_src_avail = np.maximum(
        0.0,
        src_vol - spec.min_dead_volume_ul - np.where(is_dist, safe_act[:, 2], 0.0) - 0.5,
    )
    max_dst_avail = np.maximum(0.0, dst_cap - dst_vol - 0.5)
    max_pip_avail = np.maximum(
        5.0,
        pip_max - np.where(is_dist, safe_act[:, 2], 0.0) - safe_act[:, 4] - 0.5,
    )

    aspirates = (safe_type == 0) | (safe_type == 1) | (safe_type == 4)
    dispenses = (safe_type == 0) | (safe_type == 1)

    upper_vol = max_pip_avail.copy()
    upper_vol = np.where(aspirates, np.minimum(upper_vol, max_src_avail), upper_vol)
    upper_vol = np.where(dispenses, np.minimum(upper_vol, max_dst_avail), upper_vol)

    # If no liquid can be safely aspirated/dispensed, switch to in-well gentle resuspend
    exhausted = (aspirates | dispenses) & (upper_vol < 1.0)
    safe_type = np.where(exhausted, 3, safe_type)
    safe_act[:, 0] = np.where(
        exhausted,
        np.clip(0.4 * dst_vol, 5.0, 50.0),
        np.clip(safe_act[:, 0], 1.0, np.maximum(1.0, upper_vol)),
    )
    safe_act[safe_type != 1, 2] = np.maximum(0.0, safe_act[safe_type != 1, 2])

    # Fragile biological cargo shear & flow rate clamp
    safe_act[fragile, 3] = np.minimum(safe_act[fragile, 3], spec.max_fragile_shear_s_inv - 25.0)
    safe_act[fragile, 1] = np.clip(safe_act[fragile, 1], 8.0, 65.0)
    safe_act[~fragile, 1] = np.clip(safe_act[~fragile, 1], 10.0, 220.0)
    safe_act[~fragile, 3] = np.clip(safe_act[~fragile, 3], 40.0, 1600.0)
    return safe_type, safe_act


class _EncoderWeights:
    """Multi-scale `Rank + Value` + `Platform Metatoken` encoder parameter container."""

    def __init__(self, spec: LiquidDeckJEPASpec, rng: np.random.Generator) -> None:
        l_tok = spec.d_state
        d = spec.d_model
        s_cls = spec.n_scales
        scale = 1.0 / math.sqrt(float(d))

        self.role_emb: FloatArray = rng.normal(0.0, 0.12, size=(l_tok, d))
        self.val_w: FloatArray = rng.normal(0.0, 0.20, size=(1, d))
        self.val_b: FloatArray = np.zeros((d,), dtype=np.float64)
        self.rank_emb: FloatArray = rng.normal(0.0, 0.10, size=(l_tok, d))
        self.plat_emb: FloatArray = rng.normal(0.0, 0.12, size=(spec.n_platforms + 1, d))
        self.plat_emb[0, :] = 0.0
        self.mask_tok: FloatArray = rng.normal(0.0, 0.08, size=(d,))
        self.tok_w: FloatArray = rng.normal(0.0, scale, size=(d, d))
        self.tok_b: FloatArray = np.zeros((d,), dtype=np.float64)
        self.cls_queries: FloatArray = rng.normal(0.0, 0.20, size=(s_cls, d))
        self.skip_w: FloatArray = rng.normal(0.0, 1.0 / math.sqrt(float(l_tok)), size=(l_tok, d))
        self.readout_w: FloatArray = rng.normal(
            0.0, 1.0 / math.sqrt(float((s_cls + 1) * d)), size=((s_cls + 1) * d, d)
        )
        self.readout_b: FloatArray = np.zeros((d,), dtype=np.float64)

    def clone(self) -> _EncoderWeights:
        other = object.__new__(_EncoderWeights)
        for name, val in self.__dict__.items():
            setattr(other, name, val.copy())
        return other

    def ema_update_from(self, online: _EncoderWeights, tau: float) -> None:
        for name, val in self.__dict__.items():
            src = getattr(online, name)
            val *= tau
            val += (1.0 - tau) * src


class LiquidDeckJEPA:
    """Deck-State Action-Conditioned Liquid-Handling World Model (`LiquidDeckJEPA`)."""

    def __init__(self, spec: LiquidDeckJEPASpec | None = None, seed: int = 0) -> None:
        self.spec: LiquidDeckJEPASpec = spec or LiquidDeckJEPASpec()
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.scaler: TrainOnlyDeckScaler = TrainOnlyDeckScaler()
        self.conformal_q: float = 1.0

        d = self.spec.d_model
        da = self.spec.d_action
        nt = self.spec.n_action_types

        self.encoder = _EncoderWeights(self.spec, self.rng)
        self.target_encoder = self.encoder.clone()

        self.mask_pred_w: FloatArray = self.rng.normal(
            0.0, 1.0 / math.sqrt(float(d)), size=(d, d)
        )
        self.mask_pred_b: FloatArray = np.zeros((d,), dtype=np.float64)

        self.act_type_emb: FloatArray = self.rng.normal(0.0, 0.15, size=(nt, d // 2))
        dyn_in = d + da + (d // 2)
        self.dyn_w1: FloatArray = self.rng.normal(
            0.0, 1.0 / math.sqrt(float(dyn_in)), size=(dyn_in, d)
        )
        self.dyn_b1: FloatArray = np.zeros((d,), dtype=np.float64)
        self.dyn_w2: FloatArray = self.rng.normal(0.0, 1.0 / math.sqrt(float(d)), size=(d, d))
        self.dyn_b2: FloatArray = np.zeros((d,), dtype=np.float64)
        self.unc_w: FloatArray = self.rng.normal(0.0, 0.08, size=(d, 1))
        self.unc_b: FloatArray = np.full((1,), -1.5, dtype=np.float64)

        pi_in = 3 * d
        self.pi_w1: FloatArray = self.rng.normal(
            0.0, 1.0 / math.sqrt(float(pi_in)), size=(pi_in, d)
        )
        self.pi_b1: FloatArray = np.zeros((d,), dtype=np.float64)
        self.pi_w2: FloatArray = self.rng.normal(
            0.0, 1.0 / math.sqrt(float(d)), size=(d, nt + da)
        )
        self.pi_b2: FloatArray = np.zeros((nt + da,), dtype=np.float64)

    def _encode_forward(
        self,
        enc: _EncoderWeights,
        x_norm: FloatArray,
        platform_ids: IntArray | None = None,
        token_mask: BoolArray | None = None,
        *,
        inference_zero_metatoken: bool = False,
    ) -> dict[str, Any]:
        b, l_tok = x_norm.shape
        d = self.spec.d_model

        mask_f = (
            token_mask.astype(np.float64)
            if token_mask is not None
            else np.zeros((b, l_tok), dtype=np.float64)
        )
        x_vis = x_norm * (1.0 - mask_f)
        val_proj = x_vis[:, :, None] @ enc.val_w + enc.val_b[None, None, :]
        tok_in = enc.role_emb[None, :, :] + val_proj

        ranks = compute_within_sample_ranks_np(x_vis)
        if self.spec.use_rank_encoding:
            tok_in = tok_in + enc.rank_emb[ranks]

        if token_mask is not None:
            m3 = mask_f[:, :, None]
            masked_fill = enc.role_emb[None, :, :] + enc.mask_tok[None, None, :]
            tok_in = tok_in * (1.0 - m3) + masked_fill * m3

        if (
            self.spec.use_platform_metatoken
            and platform_ids is not None
            and not inference_zero_metatoken
        ):
            p_idx = np.clip(platform_ids + 1, 0, self.spec.n_platforms)
            p_tok = enc.plat_emb[p_idx][:, None, :]
        else:
            p_idx = np.zeros((b,), dtype=np.int64)
            p_tok = np.zeros((b, 1, d), dtype=np.float64)

        tok_pre = tok_in @ enc.tok_w + enc.tok_b[None, None, :]
        tok_act = np.tanh(tok_pre)
        tok_out = tok_in + tok_act  # [B, L, D]

        seq = np.concatenate([p_tok, tok_out], axis=1)  # [B, 1+L, D]
        inv_sqrt_d = 1.0 / math.sqrt(float(d))
        scores = np.einsum("sd,bld->bsl", enc.cls_queries, seq) * inv_sqrt_d
        attn = _softmax_rows(scores)  # [B, S, 1+L]
        cls_out = np.einsum("bsl,bld->bsd", attn, seq).reshape(b, self.spec.n_scales * d)

        skip_out = 0.5 * np.mean(tok_out, axis=1) + 0.5 * (x_vis @ enc.skip_w)
        concat_feat = np.concatenate([cls_out, skip_out], axis=-1)
        z_raw = concat_feat @ enc.readout_w + enc.readout_b[None, :]
        z_norm, z_norms = _l2_normalize_rows(z_raw)

        return {
            "x_vis": x_vis,
            "mask_f": mask_f,
            "ranks": ranks,
            "p_idx": p_idx,
            "used_plat": bool(
                self.spec.use_platform_metatoken
                and platform_ids is not None
                and not inference_zero_metatoken
            ),
            "tok_in": tok_in,
            "tok_act": tok_act,
            "tok_out": tok_out,
            "seq": seq,
            "attn": attn,
            "concat_feat": concat_feat,
            "z_raw": z_raw,
            "z_norm": z_norm,
            "z_norms": z_norms,
        }

    def _encode_backward(
        self,
        cache: dict[str, Any],
        grad_z_norm: FloatArray | None,
        grad_z_raw_extra: FloatArray | None,
        grad_tok_out_extra: FloatArray | None,
        lr: float,
        wd: float,
    ) -> None:
        enc = self.encoder
        b, l_tok = cache["x_vis"].shape
        d = self.spec.d_model
        s_cls = self.spec.n_scales
        inv_sqrt_d = 1.0 / math.sqrt(float(d))

        grad_z_raw = np.zeros_like(cache["z_raw"])
        if grad_z_norm is not None:
            grad_z_raw += _l2_normalize_backward(
                grad_z_norm, cache["z_norm"], cache["z_norms"]
            )
        if grad_z_raw_extra is not None:
            grad_z_raw += grad_z_raw_extra

        grad_readout_w = cache["concat_feat"].T @ grad_z_raw + wd * enc.readout_w
        grad_readout_b = np.sum(grad_z_raw, axis=0)
        grad_concat = grad_z_raw @ enc.readout_w.T

        grad_cls_out = grad_concat[:, : s_cls * d].reshape(b, s_cls, d)
        grad_skip_out = grad_concat[:, s_cls * d :]

        grad_skip_w = 0.5 * (cache["x_vis"].T @ grad_skip_out) + wd * enc.skip_w
        grad_tok_out = (0.5 / float(l_tok)) * grad_skip_out[:, None, :] * np.ones(
            (b, l_tok, 1), dtype=np.float64
        )
        if grad_tok_out_extra is not None:
            grad_tok_out = grad_tok_out + grad_tok_out_extra

        attn = cache["attn"]
        seq = cache["seq"]
        grad_attn = np.einsum("bsd,bld->bsl", grad_cls_out, seq)
        grad_seq = np.einsum("bsl,bsd->bld", attn, grad_cls_out)

        sum_attn_grad = np.sum(attn * grad_attn, axis=-1, keepdims=True)
        grad_scores = attn * (grad_attn - sum_attn_grad) * inv_sqrt_d
        grad_queries = np.einsum("bsl,bld->sd", grad_scores, seq) + wd * enc.cls_queries
        grad_seq += np.einsum("bsl,sd->bld", grad_scores, enc.cls_queries)

        grad_p_tok = grad_seq[:, 0, :]
        grad_tok_out += grad_seq[:, 1:, :]

        grad_tok_act = grad_tok_out * (1.0 - cache["tok_act"] ** 2)
        tok_in_flat = cache["tok_in"].reshape(b * l_tok, d)
        grad_act_flat = grad_tok_act.reshape(b * l_tok, d)
        grad_tok_w = tok_in_flat.T @ grad_act_flat + wd * enc.tok_w
        grad_tok_b = np.sum(grad_act_flat, axis=0)
        grad_tok_in = grad_tok_out + (grad_tok_act @ enc.tok_w.T)

        mask_f = cache["mask_f"]
        vis_f = 1.0 - mask_f
        grad_vis_tok = grad_tok_in * vis_f[:, :, None]

        grad_role = np.sum(grad_tok_in, axis=0) + wd * enc.role_emb
        grad_mask_tok = np.sum(grad_tok_in * mask_f[:, :, None], axis=(0, 1))
        grad_val_w = np.sum(
            cache["x_vis"][:, :, None] * grad_vis_tok, axis=(0, 1), keepdims=False
        ).reshape(1, d) + wd * enc.val_w
        grad_val_b = np.sum(grad_vis_tok, axis=(0, 1))

        # Apply clipped SGD updates
        enc.readout_w -= lr * np.clip(grad_readout_w, -2.0, 2.0)
        enc.readout_b -= lr * np.clip(grad_readout_b, -2.0, 2.0)
        enc.skip_w -= lr * np.clip(grad_skip_w, -2.0, 2.0)
        enc.cls_queries -= lr * np.clip(grad_queries, -2.0, 2.0)
        enc.tok_w -= lr * np.clip(grad_tok_w, -2.0, 2.0)
        enc.tok_b -= lr * np.clip(grad_tok_b, -2.0, 2.0)
        enc.role_emb -= lr * np.clip(grad_role, -2.0, 2.0)
        enc.mask_tok -= lr * np.clip(grad_mask_tok, -2.0, 2.0)
        enc.val_w -= lr * np.clip(grad_val_w, -2.0, 2.0)
        enc.val_b -= lr * np.clip(grad_val_b, -2.0, 2.0)

        if self.spec.use_rank_encoding:
            grad_rank = wd * enc.rank_emb
            np.add.at(grad_rank, cache["ranks"], grad_vis_tok)
            enc.rank_emb -= lr * np.clip(grad_rank, -2.0, 2.0)

        if cache["used_plat"]:
            grad_plat = wd * enc.plat_emb
            np.add.at(grad_plat, cache["p_idx"], grad_p_tok)
            grad_plat[0, :] = 0.0
            enc.plat_emb -= lr * np.clip(grad_plat, -2.0, 2.0)

    def encode(
        self,
        raw_states: FloatArray,
        platform_ids: IntArray | None = None,
        *,
        inference_zero_metatoken: bool = True,
    ) -> FloatArray:
        """Encode physical deck states into L2-normalized latent vectors."""
        x_norm = self.scaler.transform_states(raw_states)
        out = self._encode_forward(
            self.encoder,
            x_norm,
            platform_ids=platform_ids,
            token_mask=None,
            inference_zero_metatoken=inference_zero_metatoken,
        )
        return np.asarray(out["z_norm"], dtype=np.float64)

    def _dynamics_forward(
        self,
        z_t: FloatArray,
        act_norm: FloatArray,
        act_type: IntArray,
    ) -> dict[str, FloatArray]:
        t_emb = self.act_type_emb[act_type]
        dyn_in = np.concatenate([z_t, act_norm, t_emb], axis=-1)
        h = np.tanh(dyn_in @ self.dyn_w1 + self.dyn_b1[None, :])
        delta = h @ self.dyn_w2 + self.dyn_b2[None, :]
        z_pre = z_t + 0.65 * delta
        z_next, z_norms = _l2_normalize_rows(z_pre)
        log_unc = np.clip(h @ self.unc_w + self.unc_b[None, :], -6.0, 4.0)
        return {
            "dyn_in": dyn_in,
            "h": h,
            "z_next": z_next,
            "z_norms": z_norms,
            "log_unc": log_unc,
        }

    def predict_next_latent(
        self,
        z_t: FloatArray,
        act_norm: FloatArray,
        act_type: IntArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Predict `(z_{t+1}, std_uncertainty)` in JEPA latent space."""
        out = self._dynamics_forward(z_t, act_norm, act_type)
        std_unc = np.exp(0.5 * out["log_unc"]).squeeze(-1)
        return out["z_next"], np.asarray(std_unc, dtype=np.float64)

    def unroll_latent_trajectory(
        self,
        z_0: FloatArray,
        act_norm_seq: Sequence[FloatArray],
        act_type_seq: Sequence[IntArray],
    ) -> list[FloatArray]:
        """Closed-loop multi-step latent rollout feeding predicted latents back autoregressively."""
        preds: list[FloatArray] = []
        z_cur = z_0
        for a_step, t_step in zip(act_norm_seq, act_type_seq, strict=True):
            z_cur, _ = self.predict_next_latent(z_cur, a_step, t_step)
            preds.append(z_cur)
        return preds

    def propose_action_from_intent(
        self,
        z_t: FloatArray,
        z_goal: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Inverse-dynamics intent policy returning `(type_logits, normalized_action_params)`."""
        feat = np.concatenate([z_t, z_goal, z_goal - z_t], axis=-1)
        h = np.tanh(feat @ self.pi_w1 + self.pi_b1[None, :])
        out = h @ self.pi_w2 + self.pi_b2[None, :]
        nt = self.spec.n_action_types
        logits = out[:, :nt]
        act_norm = np.clip(out[:, nt:], -4.0, 4.0)
        return np.asarray(logits, dtype=np.float64), np.asarray(act_norm, dtype=np.float64)

    def fit(self, transitions: Sequence[DeckTransition]) -> dict[str, float]:
        """Fit `TrainOnlyDeckScaler`, train `LiquidDeckJEPA` on `train`, and calibrate conformal radius on `calib`."""
        verify_zero_group_overlap(transitions)

        tr_rows = [t for t in transitions if t.split == "train"]
        ca_rows = [t for t in transitions if t.split == "calib"]
        if len(tr_rows) < 8:
            raise ValueError("Need at least 8 train transitions to train LiquidDeckJEPA")

        tr_states_raw = np.asarray([t.state for t in tr_rows], dtype=np.float64)
        tr_acts_raw = np.asarray([t.action_params for t in tr_rows], dtype=np.float64)
        self.scaler.fit(tr_states_raw, tr_acts_raw, ["train"] * len(tr_rows))

        x_tr = self.scaler.transform_states(tr_states_raw)
        xn_tr = self.scaler.transform_states(
            np.asarray([t.next_state for t in tr_rows], dtype=np.float64)
        )
        xg_tr = self.scaler.transform_states(
            np.asarray([t.goal_state for t in tr_rows], dtype=np.float64)
        )
        a_tr = self.scaler.transform_actions(tr_acts_raw)
        at_tr = np.asarray([t.action_type for t in tr_rows], dtype=np.int64)
        p_tr = np.asarray([t.platform_id for t in tr_rows], dtype=np.int64)

        # Build 2-step consecutive chain indices strictly within the same run_id on train
        next_idx = np.arange(len(tr_rows), dtype=np.int64)
        for i in range(len(tr_rows) - 1):
            if (
                tr_rows[i + 1].run_id == tr_rows[i].run_id
                and tr_rows[i + 1].step_idx == tr_rows[i].step_idx + 1
            ):
                next_idx[i] = i + 1

        n_tr = len(tr_rows)
        d = self.spec.d_model
        nt = self.spec.n_action_types
        wd = self.spec.weight_decay
        last_loss = 0.0

        for ep in range(self.spec.epochs):
            lr_ep = self.spec.lr * (
                0.5 * (1.0 + math.cos(math.pi * float(ep) / float(max(1, self.spec.epochs))))
            )
            lr_ep = max(lr_ep, 2.0e-3)
            perm = self.rng.permutation(n_tr)

            for start in range(0, n_tr, self.spec.batch_size):
                idx = perm[start : start + self.spec.batch_size]
                bsz = len(idx)
                if bsz < 2:
                    continue

                xb = x_tr[idx]
                xnb = xn_tr[idx]
                xgb = xg_tr[idx]
                ab = a_tr[idx]
                atb = at_tr[idx]
                pb = p_tr[idx]

                idx2 = next_idx[idx]
                ab2 = a_tr[idx2]
                atb2 = at_tr[idx2]
                xnb2 = xn_tr[idx2]

                # 1. Stop-gradient EMA target encodings (platform metatoken strictly zeroed!)
                tgt_cur = self._encode_forward(
                    self.target_encoder, xb, pb, None, inference_zero_metatoken=True
                )
                tgt_nxt1 = self._encode_forward(
                    self.target_encoder, xnb, pb, None, inference_zero_metatoken=True
                )
                tgt_nxt2 = self._encode_forward(
                    self.target_encoder, xnb2, pb, None, inference_zero_metatoken=True
                )
                tgt_goal = self._encode_forward(
                    self.target_encoder, xgb, pb, None, inference_zero_metatoken=True
                )

                # 2. Masked token prediction step
                mask_b = self.rng.random((bsz, self.spec.d_state)) < self.spec.mask_ratio
                ctx_masked = self._encode_forward(
                    self.encoder, xb, pb, mask_b, inference_zero_metatoken=False
                )
                pred_tok_raw = (
                    ctx_masked["tok_out"] @ self.mask_pred_w + self.mask_pred_b[None, None, :]
                )
                pred_tok, pred_tok_norms = _l2_normalize_rows(pred_tok_raw)
                tgt_tok, _ = _l2_normalize_rows(tgt_cur["tok_out"])
                mf3 = mask_b.astype(np.float64)[:, :, None]
                denom_m = float(np.sum(mf3) * d) + 1e-6
                diff_tok = (pred_tok - tgt_tok) * mf3
                loss_mask = float(np.sum(diff_tok * diff_tok) / denom_m)

                grad_pred_tok = (2.0 / denom_m) * diff_tok
                grad_pred_raw = _l2_normalize_backward(
                    grad_pred_tok, pred_tok, pred_tok_norms
                )
                ctx_flat = ctx_masked["tok_out"].reshape(bsz * self.spec.d_state, d)
                gp_flat = grad_pred_raw.reshape(bsz * self.spec.d_state, d)
                self.mask_pred_w -= lr_ep * np.clip(
                    ctx_flat.T @ gp_flat + wd * self.mask_pred_w, -2.0, 2.0
                )
                self.mask_pred_b -= lr_ep * np.clip(np.sum(gp_flat, axis=0), -2.0, 2.0)
                grad_ctx_tok = grad_pred_raw @ self.mask_pred_w.T
                self._encode_backward(ctx_masked, None, None, grad_ctx_tok, lr_ep, wd)

                # 3. Full unmasked online encoding + anti-collapse + 2-step closed-loop unroll
                enc_cur = self._encode_forward(
                    self.encoder, xb, pb, None, inference_zero_metatoken=False
                )
                z_t = enc_cur["z_norm"]
                z_raw = enc_cur["z_raw"]

                if self.spec.reg_mode == "sigreg":
                    loss_reg, grad_reg = sigreg_loss_and_grad(
                        z_raw, self.spec.sigreg_slices, self.rng
                    )
                else:
                    loss_reg, grad_reg = vicreg_loss_and_grad(z_raw)

                dyn1 = self._dynamics_forward(z_t, ab, atb)
                z_p1 = dyn1["z_next"]
                dyn2 = self._dynamics_forward(z_p1, ab2, atb2)
                z_p2 = dyn2["z_next"]

                z_t1 = tgt_nxt1["z_norm"]
                z_t2 = tgt_nxt2["z_norm"]

                diff1 = z_p1 - z_t1
                diff2 = z_p2 - z_t2
                loss_dyn = float(np.mean(np.sum(diff1 * diff1, axis=-1))) + 0.5 * float(
                    np.mean(np.sum(diff2 * diff2, axis=-1))
                )

                # Step-2 dynamics backward -> flows into z_p1!
                grad_zp2 = (1.0 / float(bsz)) * diff2
                grad_zpre2 = _l2_normalize_backward(grad_zp2, z_p2, dyn2["z_norms"])
                grad_delta2 = 0.65 * grad_zpre2
                grad_h2 = grad_delta2 @ self.dyn_w2.T
                grad_pre_h2 = grad_h2 * (1.0 - dyn2["h"] ** 2)
                grad_dyn_in2 = grad_pre_h2 @ self.dyn_w1.T
                grad_zp1_from_step2 = grad_zpre2 + grad_dyn_in2[:, :d]

                # Step-1 dynamics + calibrated log-uncertainty backward
                err1_sq = np.sum(diff1 * diff1, axis=-1, keepdims=True)
                log_u1 = dyn1["log_unc"]
                exp_neg_u = np.exp(-log_u1)
                grad_log_u1 = (0.04 / float(bsz)) * (1.0 - exp_neg_u * err1_sq)

                grad_zp1 = (2.0 / float(bsz)) * diff1 + grad_zp1_from_step2
                grad_zpre1 = _l2_normalize_backward(grad_zp1, z_p1, dyn1["z_norms"])
                grad_delta1 = 0.65 * grad_zpre1
                grad_h1 = (grad_delta1 @ self.dyn_w2.T) + (grad_log_u1 @ self.unc_w.T)
                grad_pre_h1 = grad_h1 * (1.0 - dyn1["h"] ** 2)
                grad_dyn_in1 = grad_pre_h1 @ self.dyn_w1.T
                grad_zt = grad_zpre1 + grad_dyn_in1[:, :d]

                # Update dynamics parameters
                gw2 = dyn1["h"].T @ grad_delta1 + dyn2["h"].T @ grad_delta2 + wd * self.dyn_w2
                gb2 = np.sum(grad_delta1 + grad_delta2, axis=0)
                gw1 = (
                    dyn1["dyn_in"].T @ grad_pre_h1
                    + dyn2["dyn_in"].T @ grad_pre_h2
                    + wd * self.dyn_w1
                )
                gb1 = np.sum(grad_pre_h1 + grad_pre_h2, axis=0)
                g_uw = dyn1["h"].T @ grad_log_u1 + wd * self.unc_w
                g_ub = np.sum(grad_log_u1, axis=0)

                self.dyn_w2 -= lr_ep * np.clip(gw2, -2.0, 2.0)
                self.dyn_b2 -= lr_ep * np.clip(gb2, -2.0, 2.0)
                self.dyn_w1 -= lr_ep * np.clip(gw1, -2.0, 2.0)
                self.dyn_b1 -= lr_ep * np.clip(gb1, -2.0, 2.0)
                self.unc_w -= lr_ep * np.clip(g_uw, -2.0, 2.0)
                self.unc_b -= lr_ep * np.clip(g_ub, -2.0, 2.0)

                g_at_emb = wd * self.act_type_emb
                np.add.at(
                    g_at_emb,
                    atb,
                    grad_dyn_in1[:, d + self.spec.d_action :],
                )
                np.add.at(
                    g_at_emb,
                    atb2,
                    grad_dyn_in2[:, d + self.spec.d_action :],
                )
                self.act_type_emb -= lr_ep * np.clip(g_at_emb, -2.0, 2.0)

                # Update online encoder from dynamics + anti-collapse gradients
                self._encode_backward(
                    enc_cur,
                    1.5 * grad_zt,
                    self.spec.reg_weight * grad_reg,
                    None,
                    lr_ep,
                    wd,
                )

                # 4. Inverse-dynamics intent policy update (detached z_t, z_goal)
                zg = tgt_goal["z_norm"]
                pi_feat = np.concatenate([z_t, zg, zg - z_t], axis=-1)
                pi_h = np.tanh(pi_feat @ self.pi_w1 + self.pi_b1[None, :])
                pi_out = pi_h @ self.pi_w2 + self.pi_b2[None, :]
                probs = _softmax_rows(pi_out[:, :nt])
                grad_logits = probs.copy()
                grad_logits[np.arange(bsz), atb] -= 1.0
                grad_logits /= float(bsz)
                grad_act_pred = (2.0 / float(bsz * self.spec.d_action)) * (
                    pi_out[:, nt:] - ab
                )
                grad_pi_out = np.concatenate([grad_logits, grad_act_pred], axis=-1)

                g_pw2 = pi_h.T @ grad_pi_out + wd * self.pi_w2
                g_pb2 = np.sum(grad_pi_out, axis=0)
                grad_pi_h = (grad_pi_out @ self.pi_w2.T) * (1.0 - pi_h**2)
                g_pw1 = pi_feat.T @ grad_pi_h + wd * self.pi_w1
                g_pb1 = np.sum(grad_pi_h, axis=0)

                self.pi_w2 -= lr_ep * np.clip(g_pw2, -2.0, 2.0)
                self.pi_b2 -= lr_ep * np.clip(g_pb2, -2.0, 2.0)
                self.pi_w1 -= lr_ep * np.clip(g_pw1, -2.0, 2.0)
                self.pi_b1 -= lr_ep * np.clip(g_pb1, -2.0, 2.0)

                # 5. EMA target encoder update
                self.target_encoder.ema_update_from(self.encoder, self.spec.ema_tau)
                last_loss = loss_mask + self.spec.reg_weight * loss_reg + 1.5 * loss_dyn

        # Split-conformal latent residual calibration on held-out `calib` split
        calib_source = ca_rows if len(ca_rows) >= 4 else tr_rows
        ca_states = np.asarray([t.state for t in calib_source], dtype=np.float64)
        ca_next = np.asarray([t.next_state for t in calib_source], dtype=np.float64)
        ca_acts = self.scaler.transform_actions(
            np.asarray([t.action_params for t in calib_source], dtype=np.float64)
        )
        ca_types = np.asarray([t.action_type for t in calib_source], dtype=np.int64)

        z_ca = self.encode(ca_states, inference_zero_metatoken=True)
        z_ca_next = self.encode(ca_next, inference_zero_metatoken=True)
        z_ca_pred, unc_ca = self.predict_next_latent(z_ca, ca_acts, ca_types)
        residuals = np.sqrt(np.sum((z_ca_pred - z_ca_next) ** 2, axis=-1)) + 0.25 * unc_ca
        n_ca = len(residuals)
        q_idx = min(
            n_ca - 1,
            max(0, math.ceil((n_ca + 1) * (1.0 - self.spec.conformal_alpha)) - 1),
        )
        self.conformal_q = float(np.sort(residuals)[q_idx])

        return {
            "final_train_loss": round(last_loss, 5),
            "conformal_q_radius": round(self.conformal_q, 5),
            "n_train": float(len(tr_rows)),
            "n_calib": float(len(ca_rows)),
        }

    def plan_pipette_actions_cem(
        self,
        raw_states: FloatArray,
        raw_goal_states: FloatArray,
        *,
        use_safety_shield: bool = True,
        seed: int = 0,
    ) -> list[PlannedPipetteAction]:
        """Plan Assay-Goal Intent-to-Pipette-Action commands via Latent CEM + 4-Gate Shield."""
        rng = np.random.default_rng(seed)
        b = raw_states.shape[0]
        k_cand = self.spec.cem_candidates
        n_elite = max(2, int(k_cand * self.spec.cem_elite_frac))
        da = self.spec.d_action

        z_t = self.encode(raw_states, inference_zero_metatoken=True)
        z_goal = self.encode(raw_goal_states, inference_zero_metatoken=True)

        logits, mu_act = self.propose_action_from_intent(z_t, z_goal)
        probs = _softmax_rows(logits)
        base_type = np.argmax(logits, axis=-1)
        std_act = np.full_like(mu_act, 0.40)

        cand_act = np.zeros((b, k_cand, da), dtype=np.float64)
        cand_types = np.zeros((b, k_cand), dtype=np.int64)
        elite_order = np.zeros((b, n_elite), dtype=np.int64)

        for _ in range(self.spec.cem_iters):
            eps = rng.standard_normal((b, k_cand, da))
            cand_act = np.clip(mu_act[:, None, :] + std_act[:, None, :] * eps, -4.0, 4.0)
            cand_act[:, 0, :] = mu_act

            # Sample discrete action types from inverse-dynamics categorical prior
            cum_p = np.cumsum(probs, axis=-1)
            u_rand = rng.random((b, k_cand, 1))
            cand_types = np.sum(u_rand > cum_p[:, None, :], axis=-1).astype(np.int64)
            cand_types = np.clip(cand_types, 0, self.spec.n_action_types - 1)
            cand_types[:, 0] = base_type

            z_rep = np.repeat(z_t, k_cand, axis=0)
            zg_rep = np.repeat(z_goal, k_cand, axis=0)
            ca_flat = cand_act.reshape(b * k_cand, da)
            ct_flat = cand_types.reshape(b * k_cand)

            z_pred, unc = self.predict_next_latent(z_rep, ca_flat, ct_flat)
            goal_dist = np.sqrt(np.sum((z_pred - zg_rep) ** 2, axis=-1))
            prior_reg = 0.03 * np.sqrt(
                np.sum((ca_flat - np.repeat(mu_act, k_cand, axis=0)) ** 2, axis=-1)
            )
            cost = goal_dist + 0.12 * unc + prior_reg

            if use_safety_shield:
                ood_pen = np.where(unc > self.conformal_q, 6.0, 0.0)
                raw_ca = self.scaler.inverse_actions(ca_flat)
                st_rep = np.repeat(raw_states, k_cand, axis=0)
                dv, wc, dr, fs = check_pipette_physical_shield_batch(
                    st_rep, raw_ca, ct_flat, self.spec
                )
                unsafe = dv | wc | dr | fs
                cost = cost + ood_pen + np.where(unsafe, 120.0, 0.0)

            cost_2d = cost.reshape(b, k_cand)
            elite_order = np.argsort(cost_2d, axis=-1)[:, :n_elite]
            elites = np.take_along_axis(cand_act, elite_order[:, :, None], axis=1)
            mu_act = np.mean(elites, axis=1)
            std_act = np.std(elites, axis=1) + 1e-3

        best_k = elite_order[:, 0]
        row_idx = np.arange(b)
        best_act_norm = cand_act[row_idx, best_k]
        best_type = cand_types[row_idx, best_k]
        raw_best = self.scaler.inverse_actions(best_act_norm)

        intervened = np.zeros((b,), dtype=np.bool_)
        if use_safety_shield:
            dv0, wc0, dr0, fs0 = check_pipette_physical_shield_batch(
                raw_states, raw_best, best_type, self.spec
            )
            still_unsafe = dv0 | wc0 | dr0 | fs0
            if np.any(still_unsafe):
                intervened = still_unsafe.copy()
                best_type, raw_best = project_pipette_action_to_safe_bounds(
                    raw_states, raw_best, best_type, self.spec
                )
                best_act_norm = self.scaler.transform_actions(raw_best)

        z_after, final_unc = self.predict_next_latent(z_t, best_act_norm, best_type)
        goal_cos = np.sum(z_after * z_goal, axis=-1)

        plans: list[PlannedPipetteAction] = []
        for i in range(b):
            rep = evaluate_single_pipette_shield(
                raw_states[i].tolist(), raw_best[i].tolist(), int(best_type[i]), self.spec
            )
            plans.append(
                PlannedPipetteAction(
                    action_type=int(best_type[i]),
                    action_name=PIPETTE_ACTION_TYPES[int(best_type[i])],
                    action_params_raw=tuple(float(v) for v in raw_best[i]),
                    predicted_goal_cosine=float(goal_cos[i]),
                    predicted_uncertainty=float(final_unc[i]),
                    within_conformal_trust=bool(final_unc[i] <= self.conformal_q),
                    shield_intervened=bool(intervened[i]),
                    safety_report=rep,
                )
            )
        return plans


def build_liquid_deck_dataset(
    runlogs_dir: Path | None = None,
    n_families: int = 24,
    seed: int = 0,
) -> list[DeckTransition]:
    """Construct zero-leakage OT-2 & Flex deck trajectories from real runlogs + assay families."""
    rng = np.random.default_rng(seed)
    transitions: list[DeckTransition] = []

    # 1. Process real robot runlog fixtures via `RobotRunlogPipeline` when available
    if runlogs_dir is not None and runlogs_dir.is_dir():
        pipeline = RobotRunlogPipeline()
        for jpath in sorted(runlogs_dir.glob("*.json")):
            payload = json.loads(jpath.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            run = pipeline.process_run(payload)
            fam_id = f"runlog_{jpath.stem}"
            split = assign_assay_family_split(fam_id)
            plat_id = 1 if "flex" in run.run_id.lower() else 0
            flow_nom = 150.0 if plat_id == 1 else 92.86

            step_states: list[tuple[float, ...]] = []
            step_acts: list[tuple[int, tuple[float, ...]]] = []
            cum_xfer = 0.0
            elapsed_s = 0.0
            sol_conc = 0.15

            for s_i, st in enumerate(run.steps):
                vol_before = max(0.0, float(st.volume_before_nl or 0) / 1000.0)
                vol_after = max(0.0, float(st.volume_after_nl or 0) / 1000.0)
                cap_ul = max(100.0, float(st.max_volume_nl or 360_000) / 1000.0)
                delta_ul = abs(float(st.delta_nl or 0)) / 1000.0
                vol_cmd = max(5.0, delta_ul if delta_ul > 0.0 else 25.0)
                src_vol = max(40.0, vol_before + vol_cmd + 25.0)
                dst_vol = min(cap_ul - 10.0, vol_after)
                dead_margin = max(6.0, src_vol - 5.0)

                ctype = st.command_type.lower()
                if "mix" in ctype:
                    atype = 2
                elif "dispense" in ctype or "aspirate" in ctype:
                    atype = 0
                else:
                    atype = 3

                state_vec = (
                    src_vol,
                    dst_vol,
                    cap_ul,
                    dead_margin,
                    cum_xfer,
                    min(1.0, dst_vol / cap_ul),
                    1.0,
                    sol_conc,
                    float(s_i) / max(1.0, float(len(run.steps))),
                    min(1.0, 0.25 + 0.1 * s_i),
                    1.0 if st.has_tip else 0.0,
                    float(st.reuse_count),
                    1.0 if st.reuse_count == 0 else 0.0,
                    300.0,
                    12.0,
                    25.0 + 2.0 * plat_id,
                    0.0,
                    0.0,
                    elapsed_s,
                    float(s_i) / max(1.0, float(len(run.steps))),
                )
                act_vec = (
                    min(vol_cmd, cap_ul - dst_vol - 2.0, src_vol - 8.0),
                    flow_nom,
                    0.0,
                    220.0,
                    2.0,
                    3.0 if atype == 2 else 0.0,
                )
                step_states.append(state_vec)
                step_acts.append((atype, act_vec))
                cum_xfer += vol_cmd
                elapsed_s += max(0.5, float(st.duration_ms or 500.0) / 1000.0)
                sol_conc = min(1.0, sol_conc + 0.06)

            if len(step_states) >= 3:
                goal_st = step_states[-1]
                for i in range(len(step_states) - 1):
                    transitions.append(
                        DeckTransition(
                            assay_family_id=fam_id,
                            run_id=run.run_id,
                            split=split,
                            platform_id=plat_id,
                            step_idx=i,
                            state=step_states[i],
                            action_type=step_acts[i][0],
                            action_params=step_acts[i][1],
                            next_state=step_states[i + 1],
                            goal_state=goal_st,
                            assay_yield_score=0.5 * step_states[i + 1][9]
                            + 0.5 * step_states[i + 1][7],
                        )
                    )

    # 2. Multi-protocol OT-2 (platform 0) & Opentrons Flex (platform 1) physical deck families
    archetypes = (
        "serial_dilution_2fold",
        "reagent_distribute_plate",
        "fragile_cell_resuspend",
        "magbead_wash_discard",
    )
    for fam_idx in range(n_families):
        arch = archetypes[fam_idx % len(archetypes)]
        fam_id = f"assay_fam_{arch}_{fam_idx:03d}"
        split = assign_assay_family_split(fam_id)

        for plat_id in (0, 1):
            # Systematic hardware offset absorbed by OT-2 vs Flex platform metatoken
            plat_flow_bias = 55.0 if plat_id == 1 else 0.0
            plat_temp_offset = 0.8 if plat_id == 1 else -0.4
            pip_max = 1000.0 if (plat_id == 1 and fam_idx % 2 == 0) else 300.0
            cap_ul = 360.0 if arch != "magbead_wash_discard" else 200.0
            fragile = 1.0 if arch == "fragile_cell_resuspend" else 0.0

            src_vol = float(rng.uniform(420.0, 950.0))
            dst_vol = float(rng.uniform(15.0, 60.0))
            src_conc = 1.0
            dst_conc = float(rng.uniform(0.02, 0.15))
            homog = 0.20
            cum_xfer = 0.0
            elapsed_s = 0.0
            n_steps = 6

            states_seq: list[tuple[float, ...]] = []
            acts_seq: list[tuple[int, tuple[float, ...]]] = []

            for step_i in range(n_steps + 1):
                st_vec = (
                    src_vol,
                    dst_vol,
                    cap_ul,
                    max(0.0, src_vol - 5.0),
                    cum_xfer,
                    dst_vol / cap_ul,
                    src_conc,
                    dst_conc,
                    float(step_i) / float(n_steps),
                    homog,
                    1.0,
                    float(step_i % 3),
                    1.0 if (step_i % 3 == 0) else 0.0,
                    pip_max,
                    15.0 if arch == "reagent_distribute_plate" else 0.0,
                    (37.0 if fragile > 0.5 else 24.0) + plat_temp_offset,
                    350.0 if arch == "magbead_wash_discard" else 0.0,
                    fragile,
                    elapsed_s,
                    float(step_i) / float(n_steps),
                )
                states_seq.append(st_vec)
                if step_i == n_steps:
                    break

                if arch == "serial_dilution_2fold":
                    atype = 0 if step_i % 2 == 0 else 2
                    vol = float(rng.uniform(35.0, 55.0))
                    flow = 85.0 + plat_flow_bias
                    disp_res = 0.0
                    shear = 340.0 if atype == 2 else 180.0
                    air_gap = 2.0
                    cycles = 3.0 if atype == 2 else 0.0
                elif arch == "reagent_distribute_plate":
                    atype = 1
                    vol = float(rng.uniform(25.0, 42.0))
                    flow = 95.0 + plat_flow_bias
                    disp_res = float(rng.uniform(12.0, 20.0))
                    shear = 210.0
                    air_gap = 3.0
                    cycles = 0.0
                elif arch == "fragile_cell_resuspend":
                    atype = 3 if step_i % 2 == 1 else 0
                    vol = float(rng.uniform(20.0, 38.0))
                    flow = 38.0 + 0.2 * plat_flow_bias
                    disp_res = 0.0
                    shear = float(rng.uniform(140.0, 380.0))
                    air_gap = 1.0
                    cycles = 2.0 if atype == 3 else 0.0
                else:
                    atype = 4 if step_i % 2 == 0 else 2
                    vol = float(rng.uniform(18.0, 32.0))
                    flow = 75.0 + 0.5 * plat_flow_bias
                    disp_res = 0.0
                    shear = 460.0
                    air_gap = 2.0
                    cycles = 4.0 if atype == 2 else 0.0

                vol = min(vol, max(8.0, cap_ul - dst_vol - 12.0), max(8.0, src_vol - 25.0))
                acts_seq.append((atype, (vol, flow, disp_res, shear, air_gap, cycles)))

                # Physical state evolution
                if atype in (0, 1):
                    src_vol = max(12.0, src_vol - vol - disp_res)
                    new_total = min(cap_ul - 4.0, dst_vol + vol)
                    dst_conc = (dst_vol * dst_conc + vol * src_conc) / max(1.0, new_total)
                    dst_vol = new_total
                    cum_xfer += vol
                    homog = min(1.0, homog + 0.08)
                elif atype in (2, 3):
                    homog = min(1.0, homog + 0.24)
                elif atype == 4:
                    src_vol = max(12.0, src_vol - vol)
                    dst_vol = max(10.0, dst_vol - 0.5 * vol)
                    homog = min(1.0, homog + 0.10)
                elapsed_s += vol / max(10.0, flow) + 1.5 * cycles + 0.8

            goal_state = states_seq[-1]
            for s_i in range(n_steps):
                nxt = states_seq[s_i + 1]
                yield_score = (
                    1.4 * nxt[9]
                    + 0.9 * nxt[7]
                    + 0.6 * nxt[5]
                    - 0.2 * fragile * (acts_seq[s_i][1][3] / 1000.0)
                )
                transitions.append(
                    DeckTransition(
                        assay_family_id=fam_id,
                        run_id=f"{fam_id}_plat{plat_id}",
                        split=split,
                        platform_id=plat_id,
                        step_idx=s_i,
                        state=states_seq[s_i],
                        action_type=acts_seq[s_i][0],
                        action_params=acts_seq[s_i][1],
                        next_state=nxt,
                        goal_state=goal_state,
                        assay_yield_score=float(yield_score),
                    )
                )

    verify_zero_group_overlap(transitions)
    return transitions


def evaluate_liquid_deck_world_model(
    transitions: Sequence[DeckTransition],
    spec: LiquidDeckJEPASpec | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run full LOAO benchmark: Dumb & Classical baselines, ablations, Dual Null Controls, and Shielded CEM."""
    cfg = spec or LiquidDeckJEPASpec()
    verify_zero_group_overlap(transitions)

    tr = [t for t in transitions if t.split == "train"]
    te = [t for t in transitions if t.split == "test"]
    if not tr or not te:
        raise ValueError("Both train and test splits must be non-empty for LOAO evaluation")

    s_tr = np.asarray([t.state for t in tr], dtype=np.float64)
    sn_tr = np.asarray([t.next_state for t in tr], dtype=np.float64)
    sg_tr = np.asarray([t.goal_state for t in tr], dtype=np.float64)
    a_tr = np.asarray([t.action_params for t in tr], dtype=np.float64)
    at_tr = np.asarray([t.action_type for t in tr], dtype=np.int64)
    y_tr = np.asarray([t.assay_yield_score for t in tr], dtype=np.float64)

    s_te = np.asarray([t.state for t in te], dtype=np.float64)
    sn_te = np.asarray([t.next_state for t in te], dtype=np.float64)
    sg_te = np.asarray([t.goal_state for t in te], dtype=np.float64)
    a_te = np.asarray([t.action_params for t in te], dtype=np.float64)
    at_te = np.asarray([t.action_type for t in te], dtype=np.int64)
    y_te = np.asarray([t.assay_yield_score for t in te], dtype=np.float64)

    # Aggressive 1.8x boundary-stress goal shift testing physical safety gates
    sg_stress = s_te + 1.8 * (sg_te - s_te)

    # 1. Dumb Persistence Baseline
    y_mean = float(np.mean(y_tr))
    dumb_mae = float(np.mean(np.abs(y_te - y_mean)))
    maj_act = int(np.argmax(np.bincount(at_tr)))
    s_te_n, _ = _l2_normalize_rows(s_te)
    sn_te_n, _ = _l2_normalize_rows(sn_te)
    dumb_cos1 = float(np.mean(np.sum(s_te_n * sn_te_n, axis=-1)))

    # 2. Classical Ridge + Linear Dynamics + Linear Behavior Cloning Baseline
    base_scaler = TrainOnlyDeckScaler().fit(s_tr, a_tr, ["train"] * len(tr))
    xs_tr = base_scaler.transform_states(s_tr)
    xsn_tr = base_scaler.transform_states(sn_tr)
    xsg_tr = base_scaler.transform_states(sg_tr)
    xa_tr = base_scaler.transform_actions(a_tr)

    xs_te = base_scaler.transform_states(s_te)
    xsn_te = base_scaler.transform_states(sn_te)
    xsg_te = base_scaler.transform_states(sg_te)
    xsg_st = base_scaler.transform_states(sg_stress)
    xa_te = base_scaler.transform_actions(a_te)

    ridge_mae, ridge_r2 = ridge_probe_r2_mae(xs_tr, y_tr, xs_te, y_te)
    dyn_x_tr = np.concatenate([xs_tr, xa_tr], axis=1)
    dyn_x_te = np.concatenate([xs_te, xa_te], axis=1)
    w_dyn = np.linalg.solve(
        dyn_x_tr.T @ dyn_x_tr + 0.5 * np.eye(dyn_x_tr.shape[1]),
        dyn_x_tr.T @ xsn_tr,
    )
    pred_xsn, _ = _l2_normalize_rows(dyn_x_te @ w_dyn)
    true_xsn, _ = _l2_normalize_rows(xsn_te)
    ridge_cos1 = float(np.mean(np.sum(pred_xsn * true_xsn, axis=-1)))

    bc_in_tr = np.concatenate([xs_tr, xsg_tr], axis=1)
    bc_in_te = np.concatenate([xs_te, xsg_te], axis=1)
    bc_in_st = np.concatenate([xs_te, xsg_st], axis=1)
    onehot_tr = np.eye(cfg.n_action_types, dtype=np.float64)[at_tr]
    w_bc_type = np.linalg.solve(
        bc_in_tr.T @ bc_in_tr + 1.0 * np.eye(bc_in_tr.shape[1]),
        bc_in_tr.T @ onehot_tr,
    )
    w_bc_act = np.linalg.solve(
        bc_in_tr.T @ bc_in_tr + 1.0 * np.eye(bc_in_tr.shape[1]),
        bc_in_tr.T @ xa_tr,
    )
    bc_pred_type = np.argmax(bc_in_te @ w_bc_type, axis=-1).astype(np.int64)
    bc_pred_raw = base_scaler.inverse_actions(bc_in_te @ w_bc_act)
    bc_dv, bc_wc, bc_dr, bc_fs = check_pipette_physical_shield_batch(
        s_te, bc_pred_raw, bc_pred_type, cfg
    )
    bc_unsafe_nom = float(np.mean(bc_dv | bc_wc | bc_dr | bc_fs))

    bc_st_type = np.argmax(bc_in_st @ w_bc_type, axis=-1).astype(np.int64)
    bc_st_raw = base_scaler.inverse_actions(bc_in_st @ w_bc_act)
    bcs_dv, bcs_wc, bcs_dr, bcs_fs = check_pipette_physical_shield_batch(
        s_te, bc_st_raw, bc_st_type, cfg
    )
    bc_unsafe_stress = float(np.mean(bcs_dv | bcs_wc | bcs_dr | bcs_fs))

    def _eval_jepa_arm(arm_spec: LiquidDeckJEPASpec, use_shield: bool) -> dict[str, float]:
        model = LiquidDeckJEPA(arm_spec, seed=seed)
        fit_info = model.fit(transitions)

        z_tr = model.encode(s_tr, inference_zero_metatoken=True)
        z_te = model.encode(s_te, inference_zero_metatoken=True)
        z_next_true = model.encode(sn_te, inference_zero_metatoken=True)
        xa_te_m = model.scaler.transform_actions(a_te)

        p_mae, p_r2 = ridge_probe_r2_mae(z_tr, y_tr, z_te, y_te)
        erank = effective_rank_np(z_te)

        z_pred1, _ = model.predict_next_latent(z_te, xa_te_m, at_te)
        cos1 = float(np.mean(np.sum(z_pred1 * z_next_true, axis=-1)))
        sim_mat = z_pred1 @ z_next_true.T
        k_top = min(5, len(z_te))
        top_idx = np.argsort(-sim_mat, axis=-1)[:, :k_top]
        rec5 = float(np.mean(np.any(top_idx == np.arange(len(z_te))[:, None], axis=-1)))

        # 3-step closed-loop rollout on consecutive test runs
        chain3 = [
            k
            for k in range(len(te) - 2)
            if te[k].run_id == te[k + 1].run_id == te[k + 2].run_id
            and te[k + 1].step_idx == te[k].step_idx + 1
            and te[k + 2].step_idx == te[k].step_idx + 2
        ]
        if chain3:
            c_arr = np.asarray(chain3, dtype=np.int64)
            unrolled = model.unroll_latent_trajectory(
                z_te[c_arr],
                [xa_te_m[c_arr], xa_te_m[c_arr + 1], xa_te_m[c_arr + 2]],
                [at_te[c_arr], at_te[c_arr + 1], at_te[c_arr + 2]],
            )
            cos3 = float(np.mean(np.sum(unrolled[-1] * z_next_true[c_arr + 2], axis=-1)))
        else:
            cos3 = cos1

        # Counterfactual pipette intervention vs Dual Null Controls (Inert + Random)
        rng_cf = np.random.default_rng(seed + 17)
        active_act = -1.6 * xa_te_m
        active_type = (at_te + 2) % arm_spec.n_action_types
        inert_act = xa_te_m + 0.01 * rng_cf.standard_normal(xa_te_m.shape)
        perm_idx = rng_cf.permutation(len(xa_te_m))
        rand_null_act = xa_te_m + 0.03 * xa_te_m[perm_idx]

        z_cf_active, _ = model.predict_next_latent(z_te, active_act, active_type)
        z_cf_inert, _ = model.predict_next_latent(z_te, inert_act, at_te)
        z_cf_rand, _ = model.predict_next_latent(z_te, rand_null_act, at_te)

        w2_active = sliced_w2_distance_np(z_pred1, z_cf_active, seed=seed)
        w2_inert = sliced_w2_distance_np(z_pred1, z_cf_inert, seed=seed)
        w2_rand = sliced_w2_distance_np(z_pred1, z_cf_rand, seed=seed)
        cf_snr = w2_active / max(w2_inert, 1e-5)

        plans_nom = model.plan_pipette_actions_cem(
            s_te, sg_te, use_safety_shield=use_shield, seed=seed
        )
        plans_st = model.plan_pipette_actions_cem(
            s_te, sg_stress, use_safety_shield=use_shield, seed=seed + 1
        )
        unsafe_nom = float(np.mean([0.0 if p.safety_report.is_safe else 1.0 for p in plans_nom]))
        unsafe_st = float(np.mean([0.0 if p.safety_report.is_safe else 1.0 for p in plans_st]))
        goal_cos = float(np.mean([p.predicted_goal_cosine for p in plans_nom]))
        act_acc = float(
            np.mean([1.0 if p.action_type == int(at_te[i]) else 0.0 for i, p in enumerate(plans_nom)])
        )

        return {
            "conformal_q_radius": fit_info["conformal_q_radius"],
            "probe_mae": round(p_mae, 4),
            "probe_r2": round(p_r2, 4),
            "erank": round(erank, 3),
            "rollout_1step_cosine": round(cos1, 4),
            "rollout_3step_cosine": round(cos3, 4),
            "rollout_top5_recall": round(rec5, 4),
            "counterfactual_w2_active": round(w2_active, 4),
            "counterfactual_w2_inert_null": round(w2_inert, 4),
            "counterfactual_w2_random_null": round(w2_rand, 4),
            "counterfactual_snr": round(cf_snr, 3),
            "intent_action_type_acc": round(act_acc, 4),
            "intent_goal_latent_cosine": round(goal_cos, 4),
            "safety_violation_rate": round(unsafe_nom, 4),
            "stress_safety_violation_rate": round(unsafe_st, 4),
        }

    spec_no_rank = LiquidDeckJEPASpec(**{**asdict(cfg), "use_rank_encoding": False})
    spec_no_plat = LiquidDeckJEPASpec(**{**asdict(cfg), "use_platform_metatoken": False})

    return {
        "spec": asdict(cfg),
        "splits": {
            "train": len(tr),
            "calib": sum(1 for t in transitions if t.split == "calib"),
            "test": len(te),
        },
        "zero_group_overlap": True,
        "arms": {
            "dumb_persistence": {
                "probe_mae": round(dumb_mae, 4),
                "probe_r2": 0.0,
                "erank": 1.0,
                "rollout_1step_cosine": round(dumb_cos1, 4),
                "intent_action_type_acc": round(float(np.mean(at_te == maj_act)), 4),
                "safety_violation_rate": 0.0,
                "stress_safety_violation_rate": 0.0,
            },
            "classical_ridge_bc": {
                "probe_mae": round(ridge_mae, 4),
                "probe_r2": round(ridge_r2, 4),
                "erank": round(effective_rank_np(xs_te), 3),
                "rollout_1step_cosine": round(ridge_cos1, 4),
                "intent_action_type_acc": round(float(np.mean(bc_pred_type == at_te)), 4),
                "safety_violation_rate": round(bc_unsafe_nom, 4),
                "stress_safety_violation_rate": round(bc_unsafe_stress, 4),
            },
            "jepa_unshielded_cem": _eval_jepa_arm(cfg, use_shield=False),
            "ablation_no_rank_encoding": _eval_jepa_arm(spec_no_rank, use_shield=True),
            "ablation_no_platform_metatoken": _eval_jepa_arm(spec_no_plat, use_shield=True),
            "liquid_deck_jepa_sigreg_shielded": _eval_jepa_arm(cfg, use_shield=True),
        },
    }
