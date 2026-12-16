# `LiquidDeckJEPA`: Deck-State Action-Conditioned World Model & Safety-Shielded Pipette Planner

`stepbot.world_model_jepa` equips `stepbot` with a self-supervised Joint-Embedding Predictive Architecture (`LiquidDeckJEPA`) over physical liquid-handling deck states, paired with an **Assay-Goal Intent-to-Pipette-Action** Latent Cross-Entropy Method (CEM) planner shielded by four hard physical deck invariants.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    S["Deck State x_t (20 Tokens:\nVolumes, Solutes, Tips, Modules)"] --> RV["Rank + Value\nToken Embedding"]
    P["Platform Metatoken\n(OT-2 vs Flex, zeroed at inference)"] --> ENC["Multi-Scale Attention Encoder\n(3 Scale Queries + Slot Skip)"]
    RV --> ENC
    ENC --> ZT["Latent Deck State z_t"]
    ZT --> DYN["Action-Conditioned Dynamics\nf_dyn(z_t, a_t) -> (z_{t+1}, sigma_t)"]
    S_NEXT["Next Deck State x_{t+1}"] --> EMA["EMA Target Encoder\n(Zeroed Platform Metatoken)"]
    EMA --> Z_EMA["Stop-Grad Target z^{EMA}_{t+1}"]
    ZT --> REG["SIGReg / VICReg\nAnti-Collapse Regularizer"]
    DYN --> CEM["Intent-to-Pipette-Action\nLatent CEM Shooting"]
    CEM --> SHIELD["4-Gate Physical Pipette Shield +\nSplit-Conformal Trust Radius"]
```

### Key Design Choices
1. **20-Token Physical Deck State (`D_DECK_STATE = 20`)**:
   - **Well Volume & Capacity Tokens (`0..5`)**: source well volume ($\mu\text{L}$), destination well volume ($\mu\text{L}$), destination capacity ($\mu\text{L}$), source dead-volume margin ($\mu\text{L}$), cumulative transferred volume ($\mu\text{L}$), and destination fill ratio.
   - **Solute & Homogeneity Tokens (`6..9`)**: source solute concentration, destination solute concentration, dilution progress, and mixing homogeneity index.
   - **Tip & Pipette State Tokens (`10..14`)**: mounted-tip indicator, tip reuse count, clean-tip indicator, pipette effective stroke capacity ($\mu\text{L}$), and tip disposal reserve ($\mu\text{L}$).
   - **Module & Rheology Tokens (`15..19`)**: module temperature (${}^\circ\text{C}$), shaker speed (RPM), fragile biological cargo flag, cumulative elapsed time ($\text{s}$), and protocol step fraction.
2. **Dual `Rank + Value` Tokenization**:
   - Combines train-only IQR-clipped continuous value projections with within-sample ordinal rank embeddings (`0..19`), preserving monotonic relative volume/concentration orderings across labware scales (e.g. $100\,\mu\text{L}$ PCR plates vs $15\,\text{mL}$ reservoirs).
3. **`OT-2` vs `Opentrons Flex` Platform Batch Metatoken**:
   - Absorbs robot-specific flow-rate and module-offset nuances during training (`inference_zero_metatoken=False`) and is **strictly zeroed at inference** (`inference_zero_metatoken=True`) to produce hardware-invariant deck representations.
4. **EMA Target Encoder + `SIGReg` Anti-Collapse + Closed-Loop Multi-Step Unroll**:
   - Trains masked deck-token prediction alongside 2-step autoregressive closed-loop latent unrolls ($\hat{z}_{t+1} \to \hat{z}_{t+2}$) against stop-gradient EMA target embeddings, regularized by Sliced-Wasserstein-2 Isotropic Gaussian Matching (`SIGReg`) or `VICReg`.

---

## 2. Four-Gate Physical Pipette Safety Shield

Candidate pipette commands `(action_type, volume_ul, flow_rate_ul_s, disposal_reserve_ul, shear_rate_s_inv, air_gap_ul, mix_cycles)` scored during Latent CEM shooting are gated in **unnormalized physical units** (`check_pipette_physical_shield_batch` & `project_pipette_action_to_safe_bounds`):

| Physical Safety Gate | Invariant Enforced | Hazard Prevented |
| :--- | :--- | :--- |
| **1. Dead-Volume Bound** | $V_{\text{src}} - V_{\text{aspirate,total}} \ge V_{\text{dead,min}}$ (`5.0 uL`) | Air aspiration, foam generation, well underflow |
| **2. Well-Capacity Bound** | $V_{\text{dst}} + V_{\text{dispense}} \le C_{\text{dst}}$ | Well overflow and cross-well deck spillage |
| **3. Disposal-Reserve Bound** | For `distribute`: $V_{\text{disposal}} \ge 10.0\,\mu\text{L}$ and $V_{\text{vol}} + V_{\text{disposal}} + V_{\text{air}} \le C_{\text{pipette}}$ | Last-aliquot starvation in Opentrons multi-dispense chunks |
| **4. Fragile-Cargo Shear Bound** | When `fragile_cargo == 1`: $\dot{\gamma} \le 850\,\text{s}^{-1}$ and flow $\le 110\,\mu\text{L/s}$ | Mechanical lysis of primary cells, LNPs, or HMW genomic DNA |

Additionally, a **Split-Conformal Latent Trust Radius** $\hat{q}_{1-\alpha}$ calibrated strictly on the held-out `calib` split penalizes out-of-distribution latent transitions during CEM shooting.

---

## 3. Sci-ML Honesty & Zero-Leakage Protocol

- **Immutable Specification**: `@dataclass(frozen=True)` `LiquidDeckJEPASpec`.
- **Strict Leave-One-Assay-Family-Out (`LOAO`) Partition**: SHA-256 deterministic group split over `assay_family_id` with fail-closed `verify_zero_group_overlap`.
- **Fit-Only-On-Train Normalization**: `TrainOnlyDeckScaler` fits IQR clipping bounds and z-score statistics strictly on `split == "train"` and raises `ValueError` if non-train samples are supplied.
- **Baselines, Ablations & Dual Null Controls**: Evaluates against `dumb_persistence`, `classical_ridge_bc`, `ablation_no_rank_encoding`, `ablation_no_platform_metatoken`, and `jepa_unshielded_cem`, plus **Dual Null Controls** comparing active counterfactual pipette interventions against both $\epsilon$-jitter **Inert Null** and shuffled **Random Null** perturbations via Sliced-Wasserstein-2 (`Sliced-W2`) divergence.
