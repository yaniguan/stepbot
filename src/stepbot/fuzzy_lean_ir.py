"""Lean 4 FuzzyLiquidIR transpiler, Pi/N verifier, and certified Opentrons lowering.

Mirrors the machine-checked definitions and soundness theorems in ``lean/StepbotLean.lean``
(Issue #55):

- Exact fixed-point trapezoidal fuzzy quantities (``FuzzyQuantity`` in nanoliters ``nL`` or
  inverse-second shear rates ``s^-1``) with outward-rounded permille ``alpha``-cuts
  ``alpha in [0, 1000]``.
- Hardware pipette tolerance ``+-pip_tol_nl`` superimposed across all ``alpha``-cuts,
  including ``1``-cut core narrowing.
- Cargo shear-rate bounds (``CargoFragility`` vs ``~gently``, ``~mixWell``, ``~vigorously``)
  and multi-chunk ``distribute`` disposal-reserve conservation under ``0``-cut tolerances.
- Transpilation of ``stepbot`` ``ProtocolSpec`` / YAML protocol dictionaries into native
  Lean 4 ``stepbot_protocol`` DSL modules and certified lowering to deterministic Opentrons
  Python API v2 commands.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from stepbot.compiler import parse_and_validate
from stepbot.models import (
    DistributeStep,
    MixStep,
    ProtocolSpec,
    RheologySpec,
    TransferStep,
)

CargoFragilityLiteral = Literal[
    "robust_buffer",
    "viscous_glycerol",
    "protein_complex",
    "fragile_genomic_or_cell",
]
PipetteOpKind = Literal["aspirate", "dispense", "mix", "distribute"]
FuzzyVerdictStatus = Literal[
    "necessarily_safe",
    "core_safe_needs_narrowing",
    "necessarily_unsafe",
]

CARGO_MAX_SHEAR_S_INV: dict[CargoFragilityLiteral, int] = {
    "robust_buffer": 3000,
    "viscous_glycerol": 900,
    "protein_complex": 600,
    "fragile_genomic_or_cell": 350,
}

CARGO_TO_LEAN_CTOR: dict[CargoFragilityLiteral, str] = {
    "robust_buffer": ".robustBuffer",
    "viscous_glycerol": ".viscousGlycerol",
    "protein_complex": ".proteinComplex",
    "fragile_genomic_or_cell": ".fragileGenomicOrCell",
}


def ul_to_nl(vol_ul: float) -> int:
    """Convert microliters (``uL``) to exact integer nanoliters (``nL``)."""
    return round(float(vol_ul) * 1000.0)


def nl_to_ul(vol_nl: int) -> float:
    """Convert integer nanoliters (``nL``) to microliters (``uL``)."""
    return float(vol_nl) / 1000.0


def distribute_batch_size(eff_max_nl: int, vol_nl: int, disp_vol_nl: int) -> int:
    """Mirror ``StepbotLean.distributeBatchSize`` on non-negative integer ``nL`` quantities."""
    if vol_nl <= 0:
        return 1
    avail = max(0, eff_max_nl - max(0, disp_vol_nl))
    return max(1, avail // vol_nl)


def distribute_chunks(eff_max_nl: int, vol_nl: int, disp_vol_nl: int, n_dst: int) -> int:
    """Mirror ``StepbotLean.distributeChunks`` across ``n_dst`` destination wells."""
    if n_dst <= 0:
        return 0
    batch = distribute_batch_size(eff_max_nl, vol_nl, disp_vol_nl)
    return (n_dst + batch - 1) // batch


def distribute_total_aspirated(
    eff_max_nl: int, vol_nl: int, disp_vol_nl: int, n_dst: int
) -> int:
    """Mirror ``StepbotLean.distributeTotalAspirated`` in ``nL``."""
    return n_dst * vol_nl + distribute_chunks(eff_max_nl, vol_nl, disp_vol_nl, n_dst) * disp_vol_nl


@dataclass(frozen=True, slots=True)
class IntervalInt:
    """Closed integer interval ``[lo, hi]`` matching ``StepbotLean.Interval``."""

    lo: int
    hi: int

    def is_well_formed(self) -> bool:
        """Return ``True`` iff ``lo <= hi``."""
        return self.lo <= self.hi

    def contains(self, x: int) -> bool:
        """Return ``True`` iff ``lo <= x <= hi``."""
        return self.lo <= x <= self.hi

    def is_subset_of(self, other: IntervalInt) -> bool:
        """Return ``True`` iff ``[self.lo, self.hi] <= [other.lo, other.hi]``."""
        return other.lo <= self.lo and self.hi <= other.hi

    def add(self, other: IntervalInt) -> IntervalInt:
        """Exact interval addition ``[a.lo + b.lo, a.hi + b.hi]``."""
        return IntervalInt(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: IntervalInt) -> IntervalInt:
        """Exact interval subtraction ``[a.lo - b.hi, a.hi - b.lo]``."""
        return IntervalInt(self.lo - other.hi, self.hi - other.lo)


@dataclass(frozen=True, slots=True)
class FuzzyQuantity:
    """Trapezoidal fixed-point fuzzy quantity ``<supp_lo, core_lo, core_hi, supp_hi>``."""

    supp_lo: int
    core_lo: int
    core_hi: int
    supp_hi: int
    label: str = "crisp"

    def is_well_formed(self) -> bool:
        """Return ``True`` iff ``supp_lo <= core_lo <= core_hi <= supp_hi``."""
        return self.supp_lo <= self.core_lo <= self.core_hi <= self.supp_hi

    @classmethod
    def crisp(cls, value: int, label: str = "crisp") -> FuzzyQuantity:
        """Create a point-valued trapezoidal quantity ``<v, v, v, v>``."""
        return cls(value, value, value, value, label=label)

    @classmethod
    def with_tol(cls, nominal: int, tol: int, label: str = "tol") -> FuzzyQuantity:
        """Create a symmetric triangular/tolerance quantity ``<v - t, v, v, v + t>``."""
        t = max(0, tol)
        return cls(nominal - t, nominal, nominal, nominal + t, label=label)

    def core_interval(self) -> IntervalInt:
        """Return the ``1``-cut core ``[core_lo, core_hi]`` (``alpha = 1000`` permille)."""
        return IntervalInt(self.core_lo, self.core_hi)

    def support_interval(self) -> IntervalInt:
        """Return the ``0``-cut support ``[supp_lo, supp_hi]`` (``alpha = 0`` permille)."""
        return IntervalInt(self.supp_lo, self.supp_hi)

    def defuzz_core(self) -> int:
        """Return the lower-midpoint ``(core_lo + core_hi) // 2`` matching Lean ``defuzzCore``."""
        return (self.core_lo + self.core_hi) // 2

    def alpha_cut(self, alpha_permille: int) -> IntervalInt:
        """Compute outward-rounded permille ``alpha``-cut matching ``FuzzyVal.alphaCut``."""
        if alpha_permille < 0:
            raise ValueError(f"alpha_permille must be non-negative, got {alpha_permille}")
        clamped = min(alpha_permille, 1000)
        lo = self.supp_lo + ((self.core_lo - self.supp_lo) * clamped) // 1000
        hi = self.supp_hi - ((self.supp_hi - self.core_hi) * clamped) // 1000
        return IntervalInt(lo=lo, hi=hi)

    def clamp_to_core(self) -> FuzzyQuantity:
        """Collapse ``0``-cut support tails onto the ``1``-cut core ``[core_lo, core_hi]``."""
        return FuzzyQuantity(
            supp_lo=self.core_lo,
            core_lo=self.core_lo,
            core_hi=self.core_hi,
            supp_hi=self.core_hi,
            label=f"{self.label}[core]",
        )

    def to_lean_dsl(self) -> str:
        """Render as a ``sb_fqty`` token inside ``stepbot_protocol``."""
        for token, lex_val in FUZZY_LIQUID_LEXICON.items():
            if (
                self.supp_lo == lex_val.supp_lo
                and self.core_lo == lex_val.core_lo
                and self.core_hi == lex_val.core_hi
                and self.supp_hi == lex_val.supp_hi
                and self.label == lex_val.label
            ):
                return token
        if self.supp_lo == self.core_lo == self.core_hi == self.supp_hi:
            return f"crisp({self.core_lo})"
        if (
            self.core_lo == self.core_hi
            and (self.core_lo - self.supp_lo) == (self.supp_hi - self.core_hi)
            and self.label == "tol"
        ):
            tol = self.core_lo - self.supp_lo
            return f"tol({self.core_lo} +- {tol})"
        safe_lbl = self.label.replace("\\", "\\\\").replace('"', '\\"')
        return (
            f'trap({self.supp_lo}, {self.core_lo}, {self.core_hi}, {self.supp_hi}; "{safe_lbl}")'
        )


FUZZY_LIQUID_LEXICON: dict[str, FuzzyQuantity] = {
    "~gently": FuzzyQuantity(40, 80, 160, 240, label="~gently"),
    "~mixWell": FuzzyQuantity(180, 300, 500, 750, label="~mixWell"),
    "~vigorously": FuzzyQuantity(800, 1200, 1800, 2500, label="~vigorously"),
    "~standardStrokes": FuzzyQuantity(3, 5, 5, 8, label="~standardStrokes"),
    "~thoroughStrokes": FuzzyQuantity(5, 8, 10, 12, label="~thoroughStrokes"),
}


@dataclass(frozen=True, slots=True)
class FuzzyLiquidWellSpec:
    """Deck well volume bounds (``nL``) and cargo shear fragility."""

    well_id: int
    name: str
    init_vol_nl: int
    dead_vol_nl: int
    cap_vol_nl: int
    fragility: CargoFragilityLiteral = "robust_buffer"

    def max_shear_s_inv(self) -> int:
        """Return maximum safe pipette shear rate (``s^-1``) for this well's cargo."""
        return CARGO_MAX_SHEAR_S_INV[self.fragility]


@dataclass(frozen=True, slots=True)
class FuzzyLiquidWellState:
    """Abstract ``alpha``-cut well volume envelope state."""

    vol_nl: IntervalInt
    dead_vol_nl: int
    cap_vol_nl: int
    fragility: CargoFragilityLiteral


@dataclass(frozen=True, slots=True)
class FuzzyPipetteStep:
    """Tagged L1 fuzzy pipette instruction matching ``StepbotLean.FuzzyPipetteStep``."""

    op: PipetteOpKind
    src: int = 0
    dst: int = 0
    dsts: tuple[int, ...] = ()
    vol_nl: FuzzyQuantity = FuzzyQuantity(0, 0, 0, 0)
    disp_vol_nl: FuzzyQuantity = FuzzyQuantity(0, 0, 0, 0)
    pip_tol_nl: int = 0
    shear_rate: FuzzyQuantity = FUZZY_LIQUID_LEXICON["~gently"]
    strokes: FuzzyQuantity = FUZZY_LIQUID_LEXICON["~standardStrokes"]

    @classmethod
    def aspirate(
        cls,
        src: int,
        vol_nl: FuzzyQuantity,
        *,
        pip_tol_nl: int = 0,
        shear_rate: FuzzyQuantity | None = None,
    ) -> FuzzyPipetteStep:
        """Construct a fuzzy ``aspirate`` primitive."""
        return cls(
            op="aspirate",
            src=src,
            vol_nl=vol_nl,
            pip_tol_nl=pip_tol_nl,
            shear_rate=shear_rate or FUZZY_LIQUID_LEXICON["~gently"],
        )

    @classmethod
    def dispense(
        cls,
        dst: int,
        vol_nl: FuzzyQuantity,
        *,
        pip_tol_nl: int = 0,
        shear_rate: FuzzyQuantity | None = None,
    ) -> FuzzyPipetteStep:
        """Construct a fuzzy ``dispense`` primitive."""
        return cls(
            op="dispense",
            dst=dst,
            vol_nl=vol_nl,
            pip_tol_nl=pip_tol_nl,
            shear_rate=shear_rate or FUZZY_LIQUID_LEXICON["~gently"],
        )

    @classmethod
    def mix(
        cls,
        well_id: int,
        vol_nl: FuzzyQuantity,
        *,
        shear_rate: FuzzyQuantity | None = None,
        strokes: FuzzyQuantity | None = None,
    ) -> FuzzyPipetteStep:
        """Construct a fuzzy ``mix`` primitive."""
        return cls(
            op="mix",
            src=well_id,
            vol_nl=vol_nl,
            shear_rate=shear_rate or FUZZY_LIQUID_LEXICON["~mixWell"],
            strokes=strokes or FUZZY_LIQUID_LEXICON["~standardStrokes"],
        )

    @classmethod
    def distribute(
        cls,
        src: int,
        dsts: tuple[int, ...] | list[int],
        vol_nl: FuzzyQuantity,
        disp_vol_nl: FuzzyQuantity,
        *,
        pip_tol_nl: int = 0,
    ) -> FuzzyPipetteStep:
        """Construct a fuzzy multi-dispense ``distribute`` primitive."""
        return cls(
            op="distribute",
            src=src,
            dsts=tuple(dsts),
            vol_nl=vol_nl,
            disp_vol_nl=disp_vol_nl,
            pip_tol_nl=pip_tol_nl,
        )

    def narrow_to_core(self) -> FuzzyPipetteStep:
        """Clamp fuzzy trapezoidal parameters to their ``1``-cut core (keeping ``pip_tol_nl``)."""
        if self.op == "aspirate":
            return FuzzyPipetteStep.aspirate(
                self.src,
                self.vol_nl.clamp_to_core(),
                pip_tol_nl=self.pip_tol_nl,
                shear_rate=self.shear_rate.clamp_to_core(),
            )
        if self.op == "dispense":
            return FuzzyPipetteStep.dispense(
                self.dst,
                self.vol_nl.clamp_to_core(),
                pip_tol_nl=self.pip_tol_nl,
                shear_rate=self.shear_rate.clamp_to_core(),
            )
        if self.op == "mix":
            return FuzzyPipetteStep.mix(
                self.src,
                self.vol_nl.clamp_to_core(),
                shear_rate=self.shear_rate.clamp_to_core(),
                strokes=self.strokes.clamp_to_core(),
            )
        return FuzzyPipetteStep.distribute(
            self.src,
            self.dsts,
            self.vol_nl.clamp_to_core(),
            self.disp_vol_nl.clamp_to_core(),
            pip_tol_nl=self.pip_tol_nl,
        )

    def to_lean_dsl(self) -> str:
        """Render as a ``sb_fstep`` syntax clause inside ``stepbot_protocol``."""
        if self.op == "aspirate":
            return (
                f"aspirate_well {self.src} vol {self.vol_nl.to_lean_dsl()} "
                f"pipTol {self.pip_tol_nl} shear {self.shear_rate.to_lean_dsl()}"
            )
        if self.op == "dispense":
            return (
                f"dispense_well {self.dst} vol {self.vol_nl.to_lean_dsl()} "
                f"pipTol {self.pip_tol_nl} shear {self.shear_rate.to_lean_dsl()}"
            )
        if self.op == "mix":
            return (
                f"mix_well {self.src} vol {self.vol_nl.to_lean_dsl()} "
                f"shear {self.shear_rate.to_lean_dsl()} strokes {self.strokes.to_lean_dsl()}"
            )
        dst_str = ", ".join(str(d) for d in self.dsts)
        return (
            f"distribute_well {self.src} to [{dst_str}] vol {self.vol_nl.to_lean_dsl()} "
            f"disposal {self.disp_vol_nl.to_lean_dsl()} pipTol {self.pip_tol_nl}"
        )


@dataclass(frozen=True, slots=True)
class FuzzyLiquidProgram:
    """Complete ``FuzzyLiquidIR`` protocol ready for ``Pi / N`` verification and Lean emission."""

    name: str
    wells: tuple[FuzzyLiquidWellSpec, ...]
    steps: tuple[FuzzyPipetteStep, ...]
    eff_tip_cap_nl: int = 300_000


@dataclass(frozen=True, slots=True)
class CertifiedOpentronsCmd:
    """Deterministic lowered Opentrons instruction matching ``StepbotLean.CertifiedOpentronsCmd``."""

    op: PipetteOpKind
    src: int = 0
    dst: int = 0
    dsts: tuple[int, ...] = ()
    vol_nl: int = 0
    disp_vol_nl: int = 0
    shear_s_inv: int = 0
    reps: int = 0

    def to_opentrons_python(
        self,
        well_names: dict[int, str],
        *,
        pipette_var: str = "pipette",
    ) -> str:
        """Render deterministic Opentrons Python API v2 statement with shear-capped flow rate."""
        # Calibrate flow_rate (uL/s) conservatively from shear ceiling (1 s^-1 ~ 0.15 uL/s on 200-300 uL tip).
        flow_ul_s = round(max(2.0, min(300.0, self.shear_s_inv * 0.15)), 2)
        vol_ul = round(nl_to_ul(self.vol_nl), 3)
        if self.op == "aspirate":
            src_ref = _well_expr(well_names[self.src])
            return (
                f"{pipette_var}.flow_rate.aspirate = {flow_ul_s}; "
                f"{pipette_var}.aspirate({vol_ul}, {src_ref})"
            )
        if self.op == "dispense":
            dst_ref = _well_expr(well_names[self.dst])
            return (
                f"{pipette_var}.flow_rate.dispense = {flow_ul_s}; "
                f"{pipette_var}.dispense({vol_ul}, {dst_ref})"
            )
        if self.op == "mix":
            w_ref = _well_expr(well_names[self.src])
            return (
                f"{pipette_var}.flow_rate.aspirate = {flow_ul_s}; "
                f"{pipette_var}.flow_rate.dispense = {flow_ul_s}; "
                f"{pipette_var}.mix({self.reps}, {vol_ul}, {w_ref})"
            )
        src_ref = _well_expr(well_names[self.src])
        dst_refs = ", ".join(_well_expr(well_names[d]) for d in self.dsts)
        disp_ul = round(nl_to_ul(self.disp_vol_nl), 3)
        return (
            f"{pipette_var}.distribute({vol_ul}, {src_ref}, [{dst_refs}], "
            f"disposal_volume={disp_ul}, new_tip='once')"
        )


@dataclass(frozen=True, slots=True)
class FuzzyPipetteExecState:
    """Abstract pipette tip and deck volume intervals after an ``alpha``-cut rollout."""

    eff_tip_cap_nl: int
    tip_vol_nl: IntervalInt
    wells: dict[int, FuzzyLiquidWellState]


@dataclass(frozen=True, slots=True)
class FuzzyLiquidCompileResult:
    """Result of dual ``Pi / N`` verification, optional core auto-narrowing, and lowering."""

    status: FuzzyVerdictStatus
    commands: tuple[CertifiedOpentronsCmd, ...]
    diagnostic: str = ""
    narrowed_program: FuzzyLiquidProgram | None = None
    final_state: FuzzyPipetteExecState | None = None


def _well_expr(name: str) -> str:
    if ":" in name:
        labware, well = name.split(":", 1)
        return f'{labware}["{well}"]'
    return f'deck["{name}"]'


def narrow_liquid_program_to_core(prog: FuzzyLiquidProgram) -> FuzzyLiquidProgram:
    """Mirror ``StepbotLean.narrowLiquidProgramToCore``."""
    return FuzzyLiquidProgram(
        name=f"{prog.name} [Core-Narrowed]",
        eff_tip_cap_nl=prog.eff_tip_cap_nl,
        wells=prog.wells,
        steps=tuple(step.narrow_to_core() for step in prog.steps),
    )


def lower_fuzzy_liquid_program(prog: FuzzyLiquidProgram) -> tuple[CertifiedOpentronsCmd, ...]:
    """Mirror ``StepbotLean.lowerFuzzyLiquidProgram``."""
    cmds: list[CertifiedOpentronsCmd] = []
    for step in prog.steps:
        if step.op == "aspirate":
            cmds.append(
                CertifiedOpentronsCmd(
                    op="aspirate",
                    src=step.src,
                    vol_nl=step.vol_nl.defuzz_core(),
                    shear_s_inv=step.shear_rate.supp_hi,
                )
            )
        elif step.op == "dispense":
            cmds.append(
                CertifiedOpentronsCmd(
                    op="dispense",
                    dst=step.dst,
                    vol_nl=step.vol_nl.defuzz_core(),
                    shear_s_inv=step.shear_rate.supp_hi,
                )
            )
        elif step.op == "mix":
            cmds.append(
                CertifiedOpentronsCmd(
                    op="mix",
                    src=step.src,
                    vol_nl=step.vol_nl.defuzz_core(),
                    shear_s_inv=step.shear_rate.defuzz_core(),
                    reps=step.strokes.defuzz_core(),
                )
            )
        else:
            cmds.append(
                CertifiedOpentronsCmd(
                    op="distribute",
                    src=step.src,
                    dsts=step.dsts,
                    vol_nl=step.vol_nl.defuzz_core(),
                    disp_vol_nl=step.disp_vol_nl.defuzz_core(),
                    shear_s_inv=FUZZY_LIQUID_LEXICON["~gently"].supp_hi,
                )
            )
    return tuple(cmds)


def run_fuzzy_liquid_at_alpha(
    alpha_permille: int, prog: FuzzyLiquidProgram
) -> tuple[FuzzyPipetteExecState | None, str | None]:
    """Execute exact ``alpha``-cut abstract interpretation matching ``runFuzzyLiquidAtAlpha``."""
    if prog.eff_tip_cap_nl <= 0:
        return None, f"invalid tip capacity {prog.eff_tip_cap_nl} nL"
    wells: dict[int, FuzzyLiquidWellState] = {}
    for w in prog.wells:
        if not (0 <= w.dead_vol_nl <= w.init_vol_nl <= w.cap_vol_nl):
            return None, f"invalid initial well bounds on {w.name}"
        wells[w.well_id] = FuzzyLiquidWellState(
            vol_nl=IntervalInt(w.init_vol_nl, w.init_vol_nl),
            dead_vol_nl=w.dead_vol_nl,
            cap_vol_nl=w.cap_vol_nl,
            fragility=w.fragility,
        )

    tip_vol = IntervalInt(0, 0)
    for step in prog.steps:
        if step.op == "aspirate":
            if not (step.vol_nl.is_well_formed() and step.shear_rate.is_well_formed()):
                return None, f"malformed fuzzy trapezoid on aspirate(well={step.src})"
            ws_src = wells.get(step.src)
            if ws_src is None:
                return None, f"undeclared source well {step.src}"
            tol = max(0, step.pip_tol_nl)
            base_iv = step.vol_nl.alpha_cut(alpha_permille)
            eff_iv = IntervalInt(base_iv.lo - tol, base_iv.hi + tol)
            shear_iv = step.shear_rate.alpha_cut(alpha_permille)
            max_shear = CARGO_MAX_SHEAR_S_INV[ws_src.fragility]
            if eff_iv.lo <= 0:
                return None, f"non-positive aspirate lower bound {eff_iv.lo} nL on well {step.src}"
            if shear_iv.hi > max_shear:
                return (
                    None,
                    (f"aspirate shear {shear_iv.hi} s^-1 exceeds cargo limit "
                    f"{max_shear} s^-1 on well {step.src}"),
                )
            next_tip = tip_vol.add(eff_iv)
            if next_tip.hi > prog.eff_tip_cap_nl:
                return (
                    None,
                    (f"tip capacity overflow on aspirate(well={step.src}): "
                    f"max tip {next_tip.hi} nL > cap {prog.eff_tip_cap_nl} nL"),
                )
            next_src_vol = ws_src.vol_nl.sub(eff_iv)
            if next_src_vol.lo < ws_src.dead_vol_nl:
                return (
                    None,
                    (f"source dead-volume underflow on aspirate(well={step.src}) at "
                    f"alpha={alpha_permille} permille: min {next_src_vol.lo} nL < "
                    f"deadVol {ws_src.dead_vol_nl} nL"),
                )
            tip_vol = next_tip
            wells[step.src] = FuzzyLiquidWellState(
                vol_nl=next_src_vol,
                dead_vol_nl=ws_src.dead_vol_nl,
                cap_vol_nl=ws_src.cap_vol_nl,
                fragility=ws_src.fragility,
            )

        elif step.op == "dispense":
            if not (step.vol_nl.is_well_formed() and step.shear_rate.is_well_formed()):
                return None, f"malformed fuzzy trapezoid on dispense(well={step.dst})"
            ws_dst = wells.get(step.dst)
            if ws_dst is None:
                return None, f"undeclared dest well {step.dst}"
            tol = max(0, step.pip_tol_nl)
            base_iv = step.vol_nl.alpha_cut(alpha_permille)
            eff_iv = IntervalInt(base_iv.lo - tol, base_iv.hi + tol)
            shear_iv = step.shear_rate.alpha_cut(alpha_permille)
            max_shear = CARGO_MAX_SHEAR_S_INV[ws_dst.fragility]
            if eff_iv.lo <= 0:
                return None, f"non-positive dispense lower bound {eff_iv.lo} nL on well {step.dst}"
            if shear_iv.hi > max_shear:
                return (
                    None,
                    (f"dispense shear {shear_iv.hi} s^-1 exceeds cargo limit "
                    f"{max_shear} s^-1 on well {step.dst}"),
                )
            if eff_iv.lo > tip_vol.lo:
                return (
                    None,
                    (f"tip volume underflow on dispense(well={step.dst}): min dispense "
                    f"{eff_iv.lo} nL > min mounted tip liquid {tip_vol.lo} nL"),
                )
            next_dst_vol = ws_dst.vol_nl.add(eff_iv)
            if next_dst_vol.hi > ws_dst.cap_vol_nl:
                return (
                    None,
                    (f"dest capacity overflow on dispense(well={step.dst}) at "
                    f"alpha={alpha_permille} permille: max {next_dst_vol.hi} nL > "
                    f"cap {ws_dst.cap_vol_nl} nL"),
                )
            raw_tip = tip_vol.sub(eff_iv)
            tip_vol = IntervalInt(max(0, raw_tip.lo), max(0, raw_tip.hi))
            wells[step.dst] = FuzzyLiquidWellState(
                vol_nl=next_dst_vol,
                dead_vol_nl=ws_dst.dead_vol_nl,
                cap_vol_nl=ws_dst.cap_vol_nl,
                fragility=ws_dst.fragility,
            )

        elif step.op == "mix":
            if not (
                step.vol_nl.is_well_formed()
                and step.shear_rate.is_well_formed()
                and step.strokes.is_well_formed()
            ):
                return None, f"malformed fuzzy trapezoid on mix(well={step.src})"
            ws = wells.get(step.src)
            if ws is None:
                return None, f"undeclared well {step.src}"
            vol_iv = step.vol_nl.alpha_cut(alpha_permille)
            shear_iv = step.shear_rate.alpha_cut(alpha_permille)
            stroke_iv = step.strokes.alpha_cut(alpha_permille)
            max_shear = CARGO_MAX_SHEAR_S_INV[ws.fragility]
            if shear_iv.hi > max_shear:
                return (
                    None,
                    (f"shear damage on well {step.src} at alpha={alpha_permille} permille "
                    f"({step.shear_rate.label}): max shear {shear_iv.hi} s^-1 > "
                    f"cargo limit {max_shear} s^-1"),
                )
            if vol_iv.lo <= 0 or vol_iv.hi > prog.eff_tip_cap_nl:
                return (
                    None,
                    (f"mix volume {vol_iv.lo}..{vol_iv.hi} nL out of tip range "
                    f"(0, {prog.eff_tip_cap_nl}] on well {step.src}"),
                )
            if vol_iv.hi > ws.vol_nl.lo:
                return (
                    None,
                    (f"mix volume {vol_iv.hi} nL exceeds minimum well liquid "
                    f"{ws.vol_nl.lo} nL on well {step.src}"),
                )
            if stroke_iv.lo < 3:
                return (
                    None,
                    (f"insufficient mix homogenization strokes {stroke_iv.lo} < 3 "
                    f"on well {step.src} ({step.strokes.label})"),
                )

        else:
            if tip_vol.hi > 0:
                return (
                    None,
                    (f"distribute(src={step.src}) requires an empty tip before multi-aspirate "
                    f"(current max tip {tip_vol.hi} nL)"),
                )
            ws_src = wells.get(step.src)
            if ws_src is None:
                return None, f"undeclared source well {step.src}"
            if not (step.vol_nl.is_well_formed() and step.disp_vol_nl.is_well_formed()):
                return None, f"malformed fuzzy trapezoid on distribute(src={step.src})"
            n_dst = len(step.dsts)
            if n_dst == 0:
                return None, f"distribute(src={step.src}) requires at least one destination well"
            tol = max(0, step.pip_tol_nl)
            v_iv = step.vol_nl.alpha_cut(alpha_permille)
            d_iv = step.disp_vol_nl.alpha_cut(alpha_permille)
            eff_vol = IntervalInt(v_iv.lo - tol, v_iv.hi + tol)
            if eff_vol.lo <= 0:
                return (
                    None,
                    f"non-positive distribute lower volume {eff_vol.lo} nL on well {step.src}",
                )
            if d_iv.lo < 0:
                return (
                    None,
                    f"negative distribute disposal reserve {d_iv.lo} nL on well {step.src}",
                )
            if eff_vol.hi + d_iv.hi > prog.eff_tip_cap_nl:
                return (
                    None,
                    (f"distribute stroke + disposal ({eff_vol.hi + d_iv.hi} nL) exceeds "
                    f"tip cap {prog.eff_tip_cap_nl} nL"),
                )
            max_chunks = distribute_chunks(prog.eff_tip_cap_nl, eff_vol.hi, d_iv.hi, n_dst)
            min_total_asp = n_dst * eff_vol.lo + d_iv.lo
            max_total_asp = n_dst * eff_vol.hi + max_chunks * d_iv.hi
            new_src_vol = ws_src.vol_nl.sub(IntervalInt(min_total_asp, max_total_asp))
            if new_src_vol.lo < ws_src.dead_vol_nl:
                return (
                    None,
                    (f"distribute dead-volume underflow on well {step.src} at "
                    f"alpha={alpha_permille} permille: min remaining {new_src_vol.lo} nL < "
                    f"deadVol {ws_src.dead_vol_nl} nL"),
                )
            wells[step.src] = FuzzyLiquidWellState(
                vol_nl=new_src_vol,
                dead_vol_nl=ws_src.dead_vol_nl,
                cap_vol_nl=ws_src.cap_vol_nl,
                fragility=ws_src.fragility,
            )
            for dst in step.dsts:
                if dst == step.src:
                    return None, f"distribute self-target well {dst} is disallowed"
                ws_dst = wells.get(dst)
                if ws_dst is None:
                    return None, f"undeclared distribute destination well {dst}"
                new_dst_vol = ws_dst.vol_nl.add(eff_vol)
                if new_dst_vol.hi > ws_dst.cap_vol_nl:
                    return (
                        None,
                        (f"distribute overflow on well {dst} at alpha={alpha_permille} permille: "
                        f"max {new_dst_vol.hi} nL > cap {ws_dst.cap_vol_nl} nL"),
                    )
                wells[dst] = FuzzyLiquidWellState(
                    vol_nl=new_dst_vol,
                    dead_vol_nl=ws_dst.dead_vol_nl,
                    cap_vol_nl=ws_dst.cap_vol_nl,
                    fragility=ws_dst.fragility,
                )

    return FuzzyPipetteExecState(
        eff_tip_cap_nl=prog.eff_tip_cap_nl,
        tip_vol_nl=tip_vol,
        wells=wells,
    ), None


def compile_fuzzy_liquid_ir(prog: FuzzyLiquidProgram) -> FuzzyLiquidCompileResult:
    """Verify ``prog`` under ``Pi / N`` logic, auto-narrowing to ``1``-cut core if needed."""
    st0, err0 = run_fuzzy_liquid_at_alpha(0, prog)
    if err0 is None and st0 is not None:
        return FuzzyLiquidCompileResult(
            status="necessarily_safe",
            commands=lower_fuzzy_liquid_program(prog),
            final_state=st0,
        )
    narrowed = narrow_liquid_program_to_core(prog)
    st_nar, err_nar = run_fuzzy_liquid_at_alpha(0, narrowed)
    if err_nar is None and st_nar is not None:
        return FuzzyLiquidCompileResult(
            status="core_safe_needs_narrowing",
            commands=lower_fuzzy_liquid_program(narrowed),
            diagnostic=err0 or "0-cut support hazard",
            narrowed_program=narrowed,
            final_state=st_nar,
        )
    return FuzzyLiquidCompileResult(
        status="necessarily_unsafe",
        commands=(),
        diagnostic=err_nar or err0 or "1-cut core hazard",
    )


def render_opentrons_python_commands(
    prog: FuzzyLiquidProgram,
    result: FuzzyLiquidCompileResult,
    *,
    pipette_var: str = "pipette",
) -> list[str]:
    """Render lowered ``CertifiedOpentronsCmd`` list as deterministic Opentrons API v2 code."""
    if result.status == "necessarily_unsafe":
        raise ValueError(f"Cannot lower unsafe FuzzyLiquidProgram: {result.diagnostic}")
    well_names = {w.well_id: w.name for w in prog.wells}
    return [cmd.to_opentrons_python(well_names, pipette_var=pipette_var) for cmd in result.commands]


def _infer_fragility_from_liquid_class(liquid_class: str | None) -> CargoFragilityLiteral:
    if liquid_class is None:
        return "robust_buffer"
    lc = liquid_class.strip().lower()
    if "cell" in lc or "genom" in lc or "fragile" in lc:
        return "fragile_genomic_or_cell"
    if "protein" in lc or "enzyme" in lc:
        return "protein_complex"
    if "glycerol" in lc or "viscous" in lc:
        return "viscous_glycerol"
    return "robust_buffer"


def _infer_shear_from_rheology(rheology: RheologySpec | None) -> FuzzyQuantity:
    if rheology is None:
        return FUZZY_LIQUID_LEXICON["~gently"]
    lc = rheology.liquid_class.strip().lower()
    if "cell" in lc or "fragile" in lc:
        return FUZZY_LIQUID_LEXICON["~gently"]
    if rheology.aspirate_flow_rate >= 180.0:
        return FUZZY_LIQUID_LEXICON["~vigorously"]
    if rheology.aspirate_flow_rate >= 60.0:
        return FUZZY_LIQUID_LEXICON["~mixWell"]
    return FUZZY_LIQUID_LEXICON["~gently"]


def protocol_spec_to_fuzzy_liquid_ir(
    spec: ProtocolSpec,
    *,
    rel_pipette_tol: float = 0.015,
    default_dead_vol_ul: float = 5.0,
) -> FuzzyLiquidProgram:
    """Transpile a validated ``stepbot`` ``ProtocolSpec`` into ``FuzzyLiquidProgram``.

    Each ``TransferStep`` stroke is decomposed into explicit ``aspirate`` + ``dispense``
    pairs (preserving effective tip capacity bounds even for multi-stroke volumes),
    ``DistributeStep`` maps to ``FuzzyPipetteStep.distribute`` with chunked disposal
    conservation, and ``MixStep`` maps to ``FuzzyPipetteStep.mix`` with rheology-derived
    shear bounds.
    """
    eff_tip_caps_nl: list[int] = [
        ul_to_nl(p.effective_max_volume) for p in spec.pipettes.values()
    ]
    eff_tip_cap_nl = min(eff_tip_caps_nl) if eff_tip_caps_nl else 300_000

    liquid_by_key: dict[str, tuple[float, CargoFragilityLiteral]] = {}
    for liq in spec.liquids:
        frag = _infer_fragility_from_liquid_class(liq.liquid_class)
        for wref in liq.wells:
            prev_vol, _ = liquid_by_key.get(wref.key(), (0.0, frag))
            liquid_by_key[wref.key()] = (prev_vol + liq.volume, frag)

    well_id_by_key: dict[str, int] = {}
    well_specs: list[FuzzyLiquidWellSpec] = []

    def ensure_well(labware_alias: str, well_name: str) -> int:
        key = f"{labware_alias}:{well_name}"
        existing = well_id_by_key.get(key)
        if existing is not None:
            return existing
        wid = len(well_specs)
        well_id_by_key[key] = wid
        deck_item = spec.deck[labware_alias]
        cap_nl = ul_to_nl(deck_item.spec.max_volume_for(well_name))
        summary = spec.well_summaries.get(key)
        liq_vol_ul, frag = liquid_by_key.get(key, (0.0, "robust_buffer"))
        init_ul = summary.initial_ul if summary is not None else liq_vol_ul
        init_nl = ul_to_nl(init_ul)
        dead_nl = min(init_nl, ul_to_nl(default_dead_vol_ul)) if init_nl > 0 else 0
        well_specs.append(
            FuzzyLiquidWellSpec(
                well_id=wid,
                name=key,
                init_vol_nl=init_nl,
                dead_vol_nl=dead_nl,
                cap_vol_nl=cap_nl,
                fragility=frag,
            )
        )
        return wid

    for liq in spec.liquids:
        for wref in liq.wells:
            ensure_well(wref.labware, wref.well)

    fuzzy_steps: list[FuzzyPipetteStep] = []
    for step in spec.steps:
        if isinstance(step, TransferStep):
            shear = _infer_shear_from_rheology(step.rheology)
            n_pairs = max(len(step.src), len(step.dst))
            for idx in range(n_pairs):
                s_ref = step.src[idx if len(step.src) > 1 else 0]
                d_ref = step.dst[idx if len(step.dst) > 1 else 0]
                s_id = ensure_well(s_ref.labware, s_ref.well)
                d_id = ensure_well(d_ref.labware, d_ref.well)
                total_nl = ul_to_nl(step.volume)
                # Split transfers exceeding eff_tip_cap_nl into safe single-tip strokes.
                max_stroke_nl = max(1000, int(eff_tip_cap_nl * 0.95))
                rem_nl = total_nl
                while rem_nl > 0:
                    stroke_nl = min(rem_nl, max_stroke_nl)
                    tol_nl = max(0, round(stroke_nl * rel_pipette_tol))
                    vol_q = FuzzyQuantity.crisp(stroke_nl)
                    fuzzy_steps.append(
                        FuzzyPipetteStep.aspirate(
                            s_id, vol_q, pip_tol_nl=tol_nl, shear_rate=shear
                        )
                    )
                    fuzzy_steps.append(
                        FuzzyPipetteStep.dispense(
                            d_id, vol_q, pip_tol_nl=tol_nl, shear_rate=shear
                        )
                    )
                    rem_nl -= stroke_nl
                if step.mix_after is not None:
                    reps, mix_vol_ul = step.mix_after
                    mix_nl = min(ul_to_nl(mix_vol_ul), eff_tip_cap_nl)
                    fuzzy_steps.append(
                        FuzzyPipetteStep.mix(
                            d_id,
                            FuzzyQuantity.crisp(mix_nl),
                            shear_rate=shear,
                            strokes=FuzzyQuantity.crisp(max(3, reps)),
                        )
                    )

        elif isinstance(step, DistributeStep):
            s_id = ensure_well(step.src.labware, step.src.well)
            d_ids = [ensure_well(d.labware, d.well) for d in step.dst]
            vol_nl = ul_to_nl(step.volume)
            pip_cfg = spec.pipettes[step.pipette]
            disp_ul = (
                step.disposal_volume
                if step.disposal_volume is not None
                else pip_cfg.spec.min_volume
            )
            disp_nl = ul_to_nl(disp_ul)
            tol_nl = max(0, round(vol_nl * rel_pipette_tol))
            fuzzy_steps.append(
                FuzzyPipetteStep.distribute(
                    s_id,
                    d_ids,
                    FuzzyQuantity.crisp(vol_nl),
                    FuzzyQuantity.crisp(disp_nl),
                    pip_tol_nl=tol_nl,
                )
            )

        elif isinstance(step, MixStep):
            shear = _infer_shear_from_rheology(step.rheology)
            mix_nl = min(ul_to_nl(step.volume), eff_tip_cap_nl)
            for wref in step.wells:
                w_id = ensure_well(wref.labware, wref.well)
                fuzzy_steps.append(
                    FuzzyPipetteStep.mix(
                        w_id,
                        FuzzyQuantity.crisp(mix_nl),
                        shear_rate=shear,
                        strokes=FuzzyQuantity.crisp(max(3, step.reps)),
                    )
                )

    return FuzzyLiquidProgram(
        name=spec.name,
        eff_tip_cap_nl=eff_tip_cap_nl,
        wells=tuple(well_specs),
        steps=tuple(fuzzy_steps),
    )


def protocol_dict_to_fuzzy_liquid_ir(
    raw: dict[str, Any],
    *,
    rel_pipette_tol: float = 0.015,
    default_dead_vol_ul: float = 5.0,
) -> FuzzyLiquidProgram:
    """Parse and validate a ``stepbot`` YAML/JSON dictionary and convert to ``FuzzyLiquidIR``."""
    spec = parse_and_validate(raw)
    return protocol_spec_to_fuzzy_liquid_ir(
        spec,
        rel_pipette_tol=rel_pipette_tol,
        default_dead_vol_ul=default_dead_vol_ul,
    )


def _sanitize_lean_ident(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"proto_{cleaned}"
    return cleaned


def emit_stepbot_lean_module(
    prog: FuzzyLiquidProgram,
    *,
    def_name: str | None = None,
    include_guard: bool = True,
) -> str:
    """Emit a standalone Lean 4 module authoring ``prog`` via the ``stepbot_protocol`` DSL."""
    ident = _sanitize_lean_ident(def_name or prog.name)
    safe_name = prog.name.replace("\\", "\\\\").replace('"', '\\"')

    well_lines: list[str] = []
    for w in prog.wells:
        w_name = w.name.replace("\\", "\\\\").replace('"', '\\"')
        frag_ctor = CARGO_TO_LEAN_CTOR[w.fragility]
        well_lines.append(
            f'      {{ wellId := {w.well_id}, name := "{w_name}", '
            f"initVolNl := {w.init_vol_nl}, deadVolNl := {w.dead_vol_nl}, "
            f"capVolNl := {w.cap_vol_nl}, fragility := {frag_ctor} }}"
        )

    step_lines = [f"      {step.to_lean_dsl()}" for step in prog.steps]
    wells_block = ",\n".join(well_lines)
    steps_block = ",\n".join(step_lines)

    lines = [
        "import StepbotLean",
        "",
        "open StepbotLean",
        "",
        f"def {ident} : FuzzyLiquidProgram :=",
        f'  stepbot_protocol "{safe_name}" tip_cap {prog.eff_tip_cap_nl}',
        "    with_wells [",
        wells_block,
        "    ]",
        "    do_pipette [",
        steps_block,
        "    ]",
    ]

    if include_guard:
        res = compile_fuzzy_liquid_ir(prog)
        lines.append("")
        if res.status == "necessarily_safe":
            lines.append(
                f"#guard match compileFuzzyLiquidIR {ident} with"
                f" | .necessarilySafe cmds => cmds.length == {len(res.commands)}"
                " | _ => false"
            )
        elif res.status == "core_safe_needs_narrowing":
            lines.append(
                f"#guard match compileFuzzyLiquidIR {ident} with"
                f" | .coreSafeNeedsNarrowing _ cmds => cmds.length == {len(res.commands)}"
                " | _ => false"
            )
        else:
            lines.append(
                f"#guard match compileFuzzyLiquidIR {ident} with"
                " | .necessarilyUnsafe _ => true"
                " | _ => false"
            )

    lines.append("")
    return "\n".join(lines)
