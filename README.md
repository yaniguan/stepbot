# stepbot

`stepbot` compiles simple YAML or JSON liquid-handling protocols into deterministic, readable Opentrons Python API v2 protocol files (`metadata = {"apiLevel": "2.16"}` and `def run(protocol): ...`) and checks them with either the Opentrons simulator or a built-in safe AST mock context. The emitted `apiLevel` is always `2.16` unless the input sets `metadata.apiLevel`; it does not depend on which `opentrons` version is installed.

## Install

Base install (compiler, CLI, and built-in mock checker):

```bash
pip install -e .
```

With the Opentrons Python API v2 simulator and test dependencies:

```bash
pip install -e ".[sim,dev]"
```

## System Profile: Object · Data · Model · Training · History · Unique Properties

`stepbot` is part of the [Robot AI Auto-Lab (`auto-lab`)](https://github.com/yaniguan/auto-lab) ecosystem ([Project Studio](https://yaniguan.github.io/auto-lab/)) at **Layer `L1 · Protocol Compiler & Visuo-Tactile Manipulation`**.

- **Object**: Deterministic liquid-handling compiler and dual-backend verifier translating declarative YAML/JSON protocols into idiomatic Opentrons Python API v2 scripts (OT-2 `apiLevel` `2.16` and Opentrons Flex `apiLevel` `2.18`--`2.20` with `requirements` and `load_trash_bin`) plus optional JSON manifests (`--manifest`).
- **Data**: Strictly validated protocol schema (`metadata`, optional `requirements`, `deck`, `pipettes`, optional `liquids` with `liquid_class` rheology profiles, and `steps` with strict finiteness guards rejecting `NaN`/`Infinity`), built-in catalog of `30` Opentrons OT-2 and Flex labware definitions (including heterogeneous 4x50 mL + 6x15 mL Falcon racks, reservoir `touchTipDisabled` quirks, and Flex `50/200/1000 uL` tip racks) and `16` OT-2 Gen1/Gen2 and Flex 1-/8-channel pipettes, `twinstep` protocol importer (`stepbot.interop.from_twinstep`), `3` end-to-end YAML/Python example pairs, and a `36`-protocol public multi-step assay benchmark (`benchmarks/public_protocols_eval.py`).
- **Model**: Four-stage pipeline (`wells.py` 2D row/column grid & range resolver -> `compiler.py` strict schema validator, canonical two-stage Opentrons 8.8.2 stroke splitter, `_TipStateTracker` automaton, and `_WellVolumeTracker` with 8-channel `A..H` column broadcasting, multi-chunk `distribute` disposal-volume accounting, destination-contact reagent-lineage tracking, and `dispense_position: bottom|top` modeling -> `codegen.py` slot/mount-sorted Python, calibrated rheology, & `allow_nan=False` manifest emitter -> `checker.py` AST-gated `opentrons.simulate` + execution-safe `MockProtocolContext` -> `mcp_runtime.py` & `robot_http.py` zero-trust `lean-mcp/v1` executor and hardware-optional `:31950` HTTP Run API v2 adapter), backed by machine-checked Lean 4.36.0 proofs in `lean/StepbotLean.lean`.
- **Training**: Rule-based symbolic compiler (zero learned weights), verified by deterministic codegen checks, strict `mypy` type checking, `100.0%` differential simulation parity against `opentrons.simulate` `8.8.2` (`311/311` seeded protocols + `36/36` public wet-lab assays), and `278` pytest cases (`278 passed` with `opentrons 8.8.2`, `272 passed, 6 skipped` without `[sim]`).
- **History**: `4534ff1` (2026-11-18, `main` v0.1.0 compiler, mock/Opentrons checker, CLI, examples, and CI) -> `ef6865f` (2026-11-18, `review-fixes` deterministic `apiLevel`, `liquids` & well-volume tracking, multichannel/alias guards) -> full safety, AST mock sandbox, reagent-lineage, `twinstep` interop, and `--manifest` hardening.
- **Unique Properties**: Byte-reproducible LF code generation across Linux/macOS/Windows, compile-time tip-rack compatibility, liquid-volume conservation, and cross-contamination lineage checks before hardware touch, and direct `L1` integration across the 15-repository Auto-Lab stack with [`twinstep`](https://github.com/yaniguan/twinstep), [`lab-rehearsal`](https://github.com/yaniguan/lab-rehearsal), [`lab-verify`](https://github.com/yaniguan/lab-verify) (`lean-mcp/v1`), [`lab-ears`](https://github.com/yaniguan/lab-ears), [`labshift`](https://github.com/yaniguan/labshift), [`lab-hands`](https://github.com/yaniguan/lab-hands), [`lab-feet`](https://github.com/yaniguan/lab-feet), and downstream post-run partner [`lab-attrib`](https://github.com/yaniguan/lab-attrib) (`stepbot -> lab-attrib` execution telemetry).

Full technical specification: [`docs/ARCHITECTURE_AND_HISTORY.md`](docs/ARCHITECTURE_AND_HISTORY.md).

## Repository Layout

```text
stepbot/
├── .github/workflows/ci.yml      # Cross-OS mock tests, mypy --strict, and Opentrons sim CI
├── autolab_wire.py               # 15-repo autolab-wire/v1 L1 compile & Lean-MCP execution node
├── benchmarks/
│   ├── bench_r06_squeeze.py      # 10k-protocol BatchDeckVerifier + OT-2 preflight benchmark
│   ├── public_protocols_eval.py  # 36-assay multi-step Opentrons 8.8.2 benchmark suite
│   └── r06_squeeze_report.json   # Verified R06 throughput, 10k parity, & preflight report
├── docs/
│   └── ARCHITECTURE_AND_HISTORY.md
├── examples/
│   ├── dilution_series.yaml      # 8-well 2-fold serial dilution example
│   ├── plate_fill.yaml           # Multi-reagent distribute, top-dispense transfer, and mix
│   ├── reservoir_mix.yaml        # Dual-pipette (p300 + p20) 24-well example
│   └── out/                      # Deterministically compiled Opentrons Python API v2 scripts
├── lean/
│   └── StepbotLean.lean          # Zero-sorry Lean 4.36.0 stroke, tip, and volume proofs
├── pyproject.toml                # Package metadata, CLI entrypoint, pytest/mypy config
├── src/stepbot/
│   ├── batch_verifier.py         # Vectorized NumPy + PyTorch (CPU/CUDA) BatchDeckVerifier
│   ├── catalog.py                # 30 labware specs, 16 1-/8-channel pipettes, rheology classes
│   ├── checker.py                # opentrons.simulate wrapper + safe AST/canonical mock + batch check
│   ├── cli.py                    # `compile`, `check`, `mcp-compile`, and `mcp-dispatch` CLI
│   ├── codegen.py                # Slot/mount-sorted Python API v2, rheology, & JSON manifest
│   ├── compiler.py               # Schema validator, stroke planner, 8-ch tip/volume/lineage
│   ├── expect.py                 # Environment-owned final-state expectation + differential check
│   ├── interop.py                # `from_twinstep` and `check_twinstep_protocol` bridge
│   ├── mcp_runtime.py            # Zero-trust `lean-mcp/v1` envelope compiler & stateful executor
│   ├── models.py                 # Frozen IR dataclasses, pre-indexed wells, and ValidationError
│   ├── robot_http.py             # OT-2 HTTP v2 (:31950) pre-flight gate, E-STOP, & DryRunAuditTransport
│   └── wells.py                  # O(1) well coordinate resolver, row/col 2D range & serial expanders
└── tests/                        # Differential sim, CLI, compiler, validation, and audit tests
```

## Quickstart

Compile a protocol from YAML or JSON (optionally writing a JSON static-analysis manifest):

```bash
stepbot compile examples/dilution_series.yaml -o examples/out/dilution_series.py --manifest manifest.json
```

Simulate and verify the compiled Python protocol:

```bash
stepbot check examples/out/dilution_series.py
```

Pass `--mock` to force the built-in mock simulator even when `opentrons` is installed, or `-v` to print the full run log:

```bash
stepbot check examples/out/dilution_series.py --mock
stepbot check examples/out/dilution_series.py -v
```

## Zero-Trust Lean-MCP Hardware Dispatch (`lean-mcp/v1`)

`stepbot.mcp_runtime` pairs deterministic `apiLevel 2.16` compilation with wire-compatible `lean-mcp/v1` capability envelopes shared with [`lab-verify`](https://github.com/yaniguan/lab-verify). Before executing a protocol on the simulator or deck, `StepbotMcpExecutor.dispatch` enforces:
1. Canonical HMAC-SHA256 authenticity (`mcp_hmac_authentic`);
2. Post-compile script SHA-256 binding (`mcp_payload_binding`);
3. Physical deck epoch freshness (`token_epoch == current_deck_epoch`, `mcp_epoch_freshness`);
4. Bounded FIFO single-use `nonce` replay prevention (`mcp_nonce_single_use`) with crash-safe `os.fsync` + `os.replace` + advisory lockfile `--state` persistence and fail-closed `mcp_state_corrupt` validation;
5. Script `envelope_bounds` verification (`deck_slots`, `max_transfer_ul`, `api_level`, `mcp_bounds_exceeded`) plus zero-click autonomous execution inside the certified regime (`lean_proof_valid and not is_frontier_exception`) or human-supervisor co-signed frontier override (`mcp_proof_or_cosigned_exception`), with optional two-phase pre-play nonce/epoch commit and `deck_tainted` fault lock over the hardware-optional `OpentronsHttpRunAdapter` (`--robot-url http://<robot-ip>:31950`, verified in CI against a loopback HTTP v2 mock server).

```bash
stepbot mcp-compile examples/dilution_series.yaml -o out.py --envelope envelope.json --epoch 1 --secret-key "$LEAN_MCP_SECRET_KEY"
stepbot mcp-dispatch out.py --envelope envelope.json --state deck_state.json --secret-key "$LEAN_MCP_SECRET_KEY" --mock --json
```

## Vectorized Batch Safety Verifier (`BatchDeckVerifier`) & Physical OT-2 Pre-Flight Gate

For high-throughput candidate protocol sweeps, RL rollouts (`twinstep` / `labbench-posttrain`), and 10,000-protocol fuzz audits, `stepbot.batch_verifier` provides `BatchDeckVerifier` (`backend="numpy" | "torch"`, `device="cpu" | "cuda"`, `volume_mode="float64_ul" | "int64_nl"`, default `"float64_ul"`):

- **Tensor State-Transition Verification**: Simultaneously tracks `[B, N_slots, N_wells]` liquid volumes in IEEE-754 microliters (`float64_ul`, default, same `1e-6 uL` tolerance as the scalar checker) or integer nanoliters (`int64_nl`), tip-rack occupancy tensors, single- and 8-channel pipette `min`/`max` stroke bounds, `multi_aspirate` air-gap and `distribute` disposal-volume headroom, wet-tip bottom-dispense cross-contamination bitmasks, and `NaN`/`Infinity` rejection across `B` protocols with length-sorted mini-batch bucketing (`BatchBucketedProgram`).
- **`int64_nl` quantization**: `int64_nl` stores volumes rounded to 1 nL. It runs integer kernels only when every declared volume, well capacity, and per-op volume is a whole number of nanoliters; any program with sub-nL volumes is verified on the `float64_ul` path instead, so 1 nL rounding never changes a verdict.
- **Exact Parity & Throughput (`benchmarks/r06_squeeze_report.json`)**: Achieves **`10,000 / 10,000` (`100.0%`)** exact verdict parity against scalar `compile_protocol` + `check_protocol_source`, accelerating single-protocol scalar validation by **`6.31x`** (`480.5 -> 3,030.0 protocols/s`) and tensor-kernel verification up to **`47.3x`–`91.7x`** (`27,859`–`54,047 protocols/s` on CPU; CUDA GPU supported via `device="cuda"`).
- **Physical OT-2 Hardware Pre-Flight & `DryRunAuditTransport` (`stepbot.robot_http`)**: When the adapter is constructed with `strict_calibration=True` or a compiled `protocol_spec`, `OpentronsHttpRunAdapter.preflight_check` runs `verify_hardware_preflight` before dispatching to a physical Opentrons OT-2 (`Opentrons-Version: 3` on `:31950`); it enforces `/health` readiness, deck calibration `status == "OK"` + affine matrix finiteness, attached pipette mount/model/channel match against compiled `ProtocolSpec`, tip-length calibration sanity (`[15.0, 120.0] mm`, `markedBad != True`), and labware offset crash prevention rejecting any `z < -5.0 mm` (`validate_labware_offsets`). `DryRunAuditTransport` runs a deterministic loopback HTTP v2 server with a SHA-256 hash-chained `HttpAuditFrame` log exercising `POST /protocols`, `POST /runs`, and `POST /runs/{id}/actions` (`play`, `pause`, and `stop` E-STOP) end-to-end before touching physical motors. Note: `stepbot mcp-dispatch --robot-url` currently builds the adapter without either option, so it only runs the `/health` and idle-run checks; call `verify_hardware_preflight` (or construct the adapter with `strict_calibration=True`) yourself to enforce the full gate.

## 15-Repository Auto-Lab Wire Contract (`autolab-wire/v1`)

`autolab_wire.py` (`REPO_ID = "stepbot"`, `LAYER = "L1"`) connects `stepbot` to the 15-repository [Auto-Lab](https://github.com/yaniguan/auto-lab) closed-loop packet pipeline (`lab-ears -> lab-ask-why -> lab-decide -> lab-automation-atlas -> buy-or-make -> labshift -> lab-rehearsal -> lab-verify -> stepbot -> lab-hands -> lab-feet -> lab-attrib -> twinstep -> labfill -> labbench-posttrain`):

- **`compile_stage(packet)`**: Compiles `rehearsal.protocol_yaml_dict` (from [`lab-rehearsal`](https://github.com/yaniguan/lab-rehearsal)) or `examples/plate_fill.yaml` into deterministic Opentrons `apiLevel 2.16` Python code and emits `stepbot_compiled` (`python_code`, `protocol_sha256`, `envelope_bounds`, `self_envelope`) so [`lab-verify`](https://github.com/yaniguan/lab-verify) can co-mint a `lean-mcp/v1` capability token bound to the exact compiled script hash.
- **`process_packet(packet)`**: Dispatches the compiled script through `StepbotMcpExecutor` (`use_mock=True`, `simulate=True`) using `verification.mcp_envelope` when its `protocol_sha256` matches (or `self_envelope` / `force_envelope` override), halting with `L1_MCP_BLOCK:<rule>` on stale epochs, replayed nonces, or HMAC/SHA-256 tampering (`invariant = "mcp_payload_and_epoch_binding"`).
- **Downstream Post-Run Telemetry (`stepbot -> lab-feet -> lab-attrib`)**: Emits `stepbot_execution` (`dispatch_receipt`, `protocol_sha256`, `mcp_envelope`, `next_deck_epoch`, and structured `telemetry` containing `well_volumes_ul`, `well_levels_ul`, `tips_consumed`, `tip_telemetry`, and Poiseuille/rheology `rheology_and_pressure` diagnostics), merges non-clobbering L1 fields into `assay_telemetry`, updates bounded `consumed_nonces`, and advances `deck_epoch` for [`lab-feet`](https://github.com/yaniguan/lab-feet) (`L0` INT8/4-bit bench runtime) and downstream post-run causal blame partner [`lab-attrib`](https://github.com/yaniguan/lab-attrib) (`L4`), which fuses robotic liquid-handling execution telemetry with NNLS precursor deconvolution to quarantine `EXECUTION_ARTIFACT` runs before SFT/RLVR memory admission.

## Input format

```yaml
metadata:
  name: Two-fold dilution series
  apiLevel: "2.16"        # optional; must be a quoted string

deck:
  plate: {labware: corning_96_wellplate_360ul_flat, slot: 1}
  reservoir: {labware: nest_12_reservoir_15ml, slot: 2}
  tips: {labware: opentrons_96_tiprack_300ul, slot: 3}

pipettes:
  left: {model: p300_single_gen2, tip_racks: [tips]}

liquids:                  # starting volumes; every other well starts empty
  dye: {wells: reservoir:A1, volume: 2000}
  buffer: {wells: reservoir:A2, volume: 5000}

steps:
  - transfer: {src: reservoir:A1, dst: plate:A1-A4, volume: 50}
```

- `apiLevel` must be a quoted string of the form `2.<minor>`. Unquoted YAML numbers are rejected because YAML reads `2.10` as the number `2.1`.
- Non-finite floating-point numbers (YAML `.nan`, `.inf`, `-.inf`; JSON `NaN`, `Infinity`, `-Infinity`) are rejected across all numeric inputs (`volume`, `mix_after`, `disposal_volume`, `delay`, `pause`, `dilution_series` `factor`/`final_volume`, `liquids`, and `rheology` overrides) with `ValidationError: ... must be a finite number` (CLI exit code `1`, zero raw tracebacks), and manifests serialize strictly with `json.dumps(..., allow_nan=False)`.
- Unknown or misspelled keys (e.g. `new_tips: always` or `liquid:`) are rejected with `difflib` suggestions.
- `liquids` gives each listed well its starting volume (in uL), reagent species identity for cross-contamination checks (`allow_contamination: true` opts out when reuse is intentional), and optional `liquid_class` (`aqueous`, `viscous_glycerol`, `volatile_ethanol`, or `serum`). It is compiled to `protocol.define_liquid(...)` and `well.load_liquid(...)`, which need `apiLevel` 2.14 or newer.
- **Destination-well liquid contact & `dispense_position`**: Both `transfer` and `distribute` accept `dispense_position: "bottom" | "top"` (`default = "bottom"`). Under default `"bottom"` dispensing, dispensing into a destination well that already holds liquid (`volume > 0`) brings the tip into contact with the destination mixture and propagates that well's reagent species onto the active tip, preventing subsequent reuse of the dirty tip on a clean reagent source (unless `allow_contamination: true` or a fresh tip is picked up). Setting `dispense_position: "top"` emits `well.top()` in Python codegen so liquid is dispensed from above the meniscus without touching existing destination liquid (provided `mix_after` is not set), as shown in `examples/plate_fill.yaml` step 5.
- **Two-stage `multi_aspirate` stroke splitting**: Matches Opentrons 8.8.2 (`expand_for_volume_constraints` by `pipette.max_volume` first, then tip-aware `"max first, then remainder"` by `min(pipette.max_volume, tip.max_volume)`). `new_tip: always` picks up 1 tip per outer stroke group, `mix_after` runs after every inner stroke, and any resulting stroke below `pipette.min_volume` is rejected at compile time.
- **8-channel pipettes & liquid-class rheology**: Supports OT-2 (`p10_multi`, `p20_multi_gen2`, `p50_multi`, `p300_multi`, `p300_multi_gen2`) and Flex (`flex_8channel_50`, `flex_8channel_1000`) 8-channel pipettes targeting row-`A` column heads (`plate:A1` or `plate:col:1-3`), broadcasting volumes and lineage across all 8 rows `A..H` (or clamping to 1-well trough reservoirs) and consuming 8 tips per pickup. Setting `liquid_class` (`aqueous | viscous_glycerol | volatile_ethanol | serum`) or step `rheology` emits calibrated `flow_rate.aspirate`/`dispense`, aspiration settle `delay`, `air_gap`, `touch_tip` (skipped automatically on `touchTipDisabled` reservoirs), and nominal flow-rate restoration.
- Deck aliases cannot be Python keywords or names used by the generated code (`protocol`, `metadata`, `liquids`, `pipette_left`, `pipette_right`).
- Rectangular 2D well ranges (`plate:A1-B4`) expand row-major by default; pass `well_order: col` or `plate:col:1-2` for column-major traversal.

## Example output

`stepbot check --mock` on the bundled examples (measured in this repository's test environment without `opentrons`):

```text
examples/out/dilution_series.py -> OK (mock): 91 commands, 91 run log lines
examples/out/plate_fill.py      -> OK (mock): 127 commands, 127 run log lines
examples/out/reservoir_mix.py   -> OK (mock): 114 commands, 114 run log lines
```

Start of `stepbot check examples/out/dilution_series.py --mock -v`:

```text
OK (mock): 91 commands, 91 run log lines
Comment: Prepare 2-fold dye dilution series across row A
Picking up tip from A1 of opentrons_96_tiprack_300ul on slot 3
Aspirating 220.0 uL from A2 of nest_12_reservoir_15ml on slot 2
Dispensing 100.0 uL into A2 of corning_96_wellplate_360ul_flat on slot 1
Dispensing 100.0 uL into A3 of corning_96_wellplate_360ul_flat on slot 1
Blowing out into Trash Bin on slot 12
Aspirating 220.0 uL from A2 of nest_12_reservoir_15ml on slot 2
...
```

Primitive-action `(action, volume, well, slot)` and tip-count parity against `opentrons.simulate` `8.8.2`:
- `examples/out/dilution_series.py` -> `83` primitive actions, `3` tips (`100.0%` match)
- `examples/out/plate_fill.py` -> `117` primitive actions, `14` tips (`100.0%` match)
- `examples/out/reservoir_mix.py` -> `105` primitive actions, `13` tips (`100.0%` match)

## Differential Verification & Public Wet-Lab Assay Benchmark (`opentrons 8.8.2`)

`tests/test_sim_differential.py` and `benchmarks/public_protocols_eval.py` measure exact primitive-action `(action, volume, well, slot)` sequence equality (`pick_up_tip`, `aspirate`, `air_gap`, `dispense`, `blow_out`, `touch_tip`, `drop_tip`, `delay`) and physical tip consumption between `stepbot`'s `MockProtocolContext` + static trackers and `opentrons.simulate` `8.8.2`:

- **Seeded Differential Fuzz Suite (`tests/test_sim_differential.py`)**: **`311 / 311` (`100.0%`, `ALLOWED_DIFFERENCES = {}`)** accepted protocols across seeds `(202601, 202602, 202603)` (`16.9 s`, covering `transfer` with/without `multi_aspirate`, `distribute` with `disposal_volume == 0` and `> 0`, `mix`, `dilution_series`, `dispense_position: top|bottom`, `p20`/`p300`/`p1000` 1- & 8-channel, Flex `50`/`1000`, `200 uL` filter & `300 uL` standard tips, and rheology profiles).
- **Public Multi-Step Assay Suite (`python benchmarks/public_protocols_eval.py --require-opentrons`)**: **`36 / 36` (`100.0%`)** exact agreement across `3,607` primitive actions and `971` physical tips (`19.4 s`):

| Assay Family | Protocols | Mock Valid | `opentrons 8.8.2` Exact Action & Tip Match | Primitive Actions | Physical Tips Tracked |
|---|---:|---:|---:|---:|---:|
| Sandwich ELISA (`1ch` & `8ch`, `top` dispense, `serum` conjugate, `disposal_volume=0` stop) | 6 | 6/6 | **6/6 (100.0%)** | 480 | 170 |
| PCR / qPCR Mastermix & Template Setup (dual-pipette `p300`+`p20`, `viscous_glycerol` mix) | 6 | 6/6 | **6/6 (100.0%)** | 472 | 50 |
| Serial Dilutions & Dose-Response (`2x..10x`, `row`/`col`, `8ch` column cascade, multi-stroke) | 6 | 6/6 | **6/6 (100.0%)** | 443 | 45 |
| SPRI Magnetic Bead Cleanup (`1ch` & `8ch`, viscous beads, `volatile_ethanol` air-gap washes) | 6 | 6/6 | **6/6 (100.0%)** | 864 | 587 |
| Bradford & BCA Protein Quantification (`dilution_series` BSA curve + `serum` unknowns) | 6 | 6/6 | **6/6 (100.0%)** | 654 | 51 |
| NGS Library Prep & Dual-Index Barcoding (`OT-2` & `Flex`, settle delay + `touch_tip` ligase) | 6 | 6/6 | **6/6 (100.0%)** | 694 | 68 |
| **Total** | **36** | **36/36** | **36/36 (100.0%)** | **3,607** | **971** |

## Duty Cycle, Deck Merging & Co-Execution (`stepbot coexec`)

A compiled protocol runs as one thread, so the pipette sits idle during every `delay`. `stepbot.coexec` estimates the busy time of each lowered step from a documented `TimingModel` (gantry moves and tip handling) and the pipettes' nominal flow rates, and reports the gantry duty cycle.

It can also run several protocols on one robot:

- **`merge_decks`**: gives every labware item a distinct slot and reports which items moved. Two protocols can share a mount only if they use the same pipette model.
- **`coexecute`**: interleaves the protocols on the single gantry. A delay of 300 s or less is a `tight_window`: it is scheduled together with the block that follows it, so the gantry is reserved at the deadline. Longer delays are `flexible_hold`s, and other protocols run inside them.
- **`check_schedule`**: re-verifies gantry exclusivity, step order and tight delays.
- **Export**: the result is written as a `protocol-trajectory/v1` record for sequence-model training.

```bash
stepbot coexec examples/plate_fill.yaml examples/dilution_series.yaml -o trajectory.json
```

Example: `plate_fill` and `dilution_series`, each with a 20 min incubation and a 60 s timed delay added. Run one after the other they take 3,016 s; interleaved they take 1,690 s (1.78x), and gantry utilization rises from 16% to 28%. Durations are estimates, not measured run times.

## Final-State Expectations (`stepbot expect`)

A wrong-target protocol (a destination range shifted by one column, source and destination swapped) is usually physically valid, so the volume, tip and lineage checks pass. `stepbot.expect` adds a differential check of the simulated final deck state (per-well volume within `1e-6 uL`, species set, and labware per alias) against an expectation that belongs to the verification environment, not to the candidate:

- The expectation is derived by simulating a trusted reference protocol and stored with the episode or benchmark record (`stepbot-expect/v1` JSON). `full` covers every non-tip-rack well (wells the reference never touched must end empty); `dest` covers only the reference's destination wells (initial 0 uL, final > 0 uL).
- It reaches the gate as a separate input: `compile_protocol(data, expect=...)`, `stepbot compile --expect FILE`, `draft_protocol(..., expect=...)`, `BatchDeckVerifier.verify_batch(..., expectations=...)`.
- A candidate protocol containing an `expect` key is rejected at parse time, so a candidate cannot supply, weaken or override its own expectation.

```bash
stepbot expect reference.yaml --mode full -o expect.json
stepbot compile candidate.yaml --expect expect.json
```

Seeded-fault benchmark (`python benchmarks/seeded_faults.py --seed 48 --expect dest full`, `341` mutants of `39` clean protocols, mock gate). "Before" is `benchmarks/seeded_faults_report_before_expect.json` (`stepbot check --mock`, no expectation); "after" is `benchmarks/seeded_faults_report.json`:

| Fault class | Mutants | Before: `check --mock` | After: `--mock` + expect `dest` | After: `--mock` + expect `full` |
|---|---:|---:|---:|---:|
| volume | 107 | 107 | 107 | 107 |
| lineage | 31 | 31 | 31 | 31 |
| tip | 77 | 77 | 77 | 77 |
| non_finite | 64 | 64 | 64 | 64 |
| wrong_target (`swap_src_dst` 32, `dispense_wrong_well_range` 30) | 62 | 27 (16 + 11) | 56 (28 + 28) | **62 (32 + 30)** |
| Clean protocols denied | 39 | 0 | 0 | 0 |

- On the 35 wrong-target mutants that passed every check before, `dest` catches 29 and `full` catches 35. The 6 `dest` misses are all `ngs_libprep_*` mutants that move liquid only between destination wells.
- Valid rewrites of the clean protocols that the mock gate accepts are not denied by either mode: `new_tip: always` everywhere (`0/16`) and `dispense_position: top` wherever `mix_after` is unset (`0/26`).
- The derived expectation lists more wells than the protocol has steps for `19/36` public assays in `dest` mode and `34/36` in `full` mode. The expectation is generated by simulation, not written by hand.
- Draft loop (`python benchmarks/nl_draft_eval.py --suite 20 --arms stub_oracle stub_fault_then_repair --expect full`, mock gate only): `stub_fault_then_repair` trace match goes from `17/20` without an expectation to `20/20` with `dest` or `full`; `stub_oracle` stays `20/20`.
- The rerun above had no `opentrons` package available, so the `stepbot_check_sim` and `raw_simulate` columns of the new report are empty; the `opentrons 8.8.2` columns are kept in the "before" report.

## How it works

1. **Parse and validate** (`stepbot.compiler`, `stepbot.wells`, `stepbot.catalog`):
   - Reads YAML or JSON with strict key validation and finiteness checks (`_finite_number`) on `metadata`, optional `requirements`, `deck`, `pipettes`, optional `liquids`, and `steps`.
   - Validates labware load names (with per-well capacities on mixed racks and `touchTipDisabled` quirks on reservoirs), OT-2 (`1`–`11`) and Flex (`A1`–`D4`) deck slots, well coordinates (including multi-letter rows `AA1..AF48` and explicit leading-zero diagnostics), single- and 8-channel pipette compatibility (`A..H` column-head validation and 8-tip column budgets), effective max volume (`min(pipette, tip_rack)`), and `apiLevel` format.
2. **Lower high-level steps and track well volumes + reagent lineage**:
   - Supports `transfer` (`new_tip` `once`/`always`/`never`, two-stage `multi_aspirate: true`, `dispense_position: bottom|top`, `liquid_class`/`rheology`), `distribute` (modeling Opentrons `disposal_volume` including `disposal_volume: 0` without blow-out), `mix`, `discard`, `dilution_series` (disjoint source/diluent/series check, configurable `precision`, and trash `blow_out`), `delay` (`minutes` and/or `seconds`), `pause`, and `comment`.
   - Keeps a running volume and reagent species set for every well (across all 8 `A..H` channels for multichannel mounts) and mounted tip across all steps, propagating destination-well liquid species onto the tip on `"bottom"` dispenses into non-empty wells while skipping destination contact on `"top"` dispenses without `mix_after`.
3. **Code and manifest generation** (`stepbot.codegen`):
   - Emits deterministic Python sorted by deck slot and pipette mount targeting Opentrons Python API v2 (`apiLevel` `2.16` on OT-2 or `2.19` on Flex unless overridden), lowering calibrated rheology profiles (`flow_rate`, settle `delay`, `air_gap`, `touch_tip`) and strict `allow_nan=False` JSON manifests (`--manifest`) with `source_sha256`, tip usage per rack, initial/peak/final well volumes, and step-index provenance.
4. **Simulation check** (`stepbot.checker`):
   - When `opentrons` is installed, checks `apiLevel` against the installed package's `MAX_SUPPORTED_VERSION` and runs `opentrons.simulate.simulate`.
   - Otherwise (or with `--mock`) runs a restricted AST interpreter against `MockProtocolContext` (no `exec()`/`eval()`), tracking shared tip-rack wells, two-stage stroke splitting, 8-channel `A..H` column operations, `.top()`/`.bottom()` well locations, `distribute` disposal volumes, rheology primitives, and per-well capacities.

## Tests

```bash
pytest
```

- With `opentrons 8.8.2` (`pip install -e ".[sim,dev]"`): **`278 passed`** (including `311` live differential protocols and all `5` Issue #35 Opentrons 8.8.2 parity cases).
- With the base install plus `pytest` (no `[sim]` extra): **`272 passed, 6 skipped`**.

## Limits

- Targets OT-2 (`1`–`11` + slot `12` fixed trash) and Opentrons Flex (`A1`–`D4` + `load_trash_bin`) decks across single- and 8-channel liquid-handling steps; hardware modules (temperature, shaker, thermocycler, magnetic block) and custom labware JSON files are not modeled.
- 8-channel pipettes address full 8-row (`A..H`) columns via row-`A` column heads (partial-tip pickup is not modeled).
- Real simulation via the `[sim]` extra requires `opentrons>=7.0,<9.0` (Opentrons v9+ removed OT-2 simulation from the `opentrons` package).
