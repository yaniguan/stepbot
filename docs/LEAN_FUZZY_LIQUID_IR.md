# Lean 4 Fuzzy Liquid-Handling IR (`FuzzyLiquidIR`) & Certified Opentrons Lowering

`stepbot` (Layer L1) provides a machine-checked **Fuzzy Liquid-Handling Intermediate Representation (`FuzzyLiquidIR`)** in [`lean/StepbotLean.lean`](../lean/StepbotLean.lean) paired with a strictly typed Python transpiler, `Pi / N` verifier, and certified Opentrons Python API v2 lowering module in [`src/stepbot/fuzzy_lean_ir.py`](../src/stepbot/fuzzy_lean_ir.py).

## 1. Motivation: Avoiding Premature Defuzzification in L1 Pipetting

Wet-lab liquid-handling SOPs combine three distinct sources of physical and linguistic range uncertainty:

1. **Metrological tolerances & hardware pipette inaccuracy**: Nominal transfers (e.g., `100 uL +- 2 uL`) superimpose irreducible pipette delivery inaccuracy `+-pipTolNl` across every stroke.
2. **Qualitative shear & homogenization adverbs**: Adverbs such as `~gently`, `~mixWell`, and `~vigorously` constrain pipette flow-induced shear rates (`s^-1`) relative to biological cargo fragility (`fragileGenomicOrCell <= 350 s^-1`, `proteinComplex <= 600 s^-1`, `viscousGlycerol <= 900 s^-1`, `robustBuffer <= 3000 s^-1`).
3. **Chunked multi-dispense `distribute` disposal reserves**: Under `0`-cut worst-case upper per-well volume `volHi + pipTolNl` and upper disposal blowout `dispHi`, Opentrons `distribute` can split into *more* aspirate/blowout chunks than a crisp midpoint simulation predicts, causing silent reservoir dead-volume underflow.

## 2. Formal Semantics in Lean 4.36.0 (`StepbotLean.lean`)

All volumes (`nL`) and shear rates (`s^-1`) are modeled over exact fixed-point integers (`Int`), eliminating floating-point rounding drift:

- **Trapezoidal Fuzzy Quantity (`FuzzyVal`)**:
  `q = <suppLo, coreLo, coreHi, suppHi>` with `suppLo <= coreLo <= coreHi <= suppHi`.
  - `1`-cut core (`alpha = 1000` permille): `[coreLo, coreHi]`, defuzzified via `defuzzCore = (coreLo + coreHi) / 2`.
  - `0`-cut support (`alpha = 0` permille): `[suppLo, suppHi]`.
  - Outward-rounded permille `alpha`-cut (`alpha in [0, 1000]`):
    `lo(alpha) = suppLo + ((coreLo - suppLo) * min(alpha, 1000)) / 1000`
    `hi(alpha) = suppHi - ((suppHi - coreHi) * min(alpha, 1000)) / 1000`

### Embedded `stepbot_protocol` DSL

Protocols can be authored directly in Lean 4 using hygienic `sb_fqty` and `sb_fstep` syntax categories:

```lean
def sampleSafeCellPlating : FuzzyLiquidProgram :=
  stepbot_protocol "Safe_Gentle_Cell_Plating" tip_cap 300000
    with_wells [
      { wellId := 0, name := "cell_suspension_src", initVolNl := 1200000, deadVolNl := 150000,
        capVolNl := 2000000, fragility := .fragileGenomicOrCell },
      { wellId := 1, name := "assay_A1", initVolNl := 50000, deadVolNl := 10000,
        capVolNl := 360000, fragility := .fragileGenomicOrCell }
    ]
    do_pipette [
      distribute_well 0 to [1] vol tol(100000 +- 2000) disposal crisp(20000) pipTol 1500,
      aspirate_well 0 vol crisp(80000) pipTol 1000 shear ~gently,
      dispense_well 1 vol crisp(75000) pipTol 1000 shear ~gently,
      mix_well 1 vol crisp(100000) shear ~gently strokes ~standardStrokes
    ]
```

### Machine-Checked Soundness Theorems (`0 sorry`, No User Axioms)

| Theorem | Formal Guarantee |
| :--- | :--- |
| `alphaCut_antitone` | Higher confidence `alpha1 <= alpha2` yields nested interval enclosure `[q]_{alpha2} <= [q]_{alpha1}`. |
| `distributeChunks_mono_vol_disp` | Worst-case upper per-well volume and disposal upper-bound multi-dispense chunk splitting. |
| `fuzzy_distribute_reserve_sound` | Any concrete `distribute` realization `vNom + deltaPip` (`vNom in [vol]_alpha`, `abs(deltaPip) <= pipTolNl`) and concrete disposal `dAct in [dispVol]_alpha` aspirates `distributeTotalAspirated <= maxTotalAsp`, preserving `wsSrc.deadVolNl` and staying within `effTipCapNl`. |
| `fragile_shear_denied` | Any `mix` step whose `alpha`-cut upper shear exceeds `ws.fragility.maxShear` (e.g., `~vigorously` on `fragileGenomicOrCell`) is unconditionally rejected. |
| `narrowed_liquid_ir_sound` | Both `necessarilySafe` and `coreSafeNeedsNarrowing` (`Pi = 1, N < 1` auto-narrowed to `1`-cut core while keeping `+-pipTolNl`) guarantee full `0`-cut verification of the lowered Opentrons command list. |

## 3. Python Transpiler & Certified Lowering (`stepbot.fuzzy_lean_ir`)

```python
from stepbot import (
    compile_fuzzy_liquid_ir,
    emit_stepbot_lean_module,
    protocol_dict_to_fuzzy_liquid_ir,
    render_opentrons_python_commands,
)

prog = protocol_dict_to_fuzzy_liquid_ir(raw_protocol_dict, rel_pipette_tol=0.015)
lean_source = emit_stepbot_lean_module(prog)
verdict = compile_fuzzy_liquid_ir(prog)
robot_cmds = render_opentrons_python_commands(prog, verdict)
```
