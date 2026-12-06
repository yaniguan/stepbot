# Stepbot Protocol Step DAG Compiler, Non-Standard Intake & Formal Verifier

`stepbot.protocol_dag` and `stepbot.llm_protocol_intake` lower structured YAML/JSON
protocols, Opentrons Python API v2 `.py` ASTs, and non-standard wet-lab bench notes into
canonical `autolab-protocol-dag/v1` directed acyclic graphs (`ProtocolDAG`) backed by
deterministic physical rules and a formal mathematical verifier.

## Architecture Overview

```mermaid
flowchart LR
    A["YAML / JSON / ProtocolSpec"] --> D["build_protocol_dag"]
    B["Opentrons Python API v2 (.py AST)"] --> D
    C["Messy Bench Notes"] --> E["NonStandardBenchNoteCompiler (LLM + Shorthand + CEGAR)"]
    E --> D
    D --> F["ProtocolDAG (autolab-protocol-dag/v1)"]
    F --> G["DeterministicDAGRuleEngine"]
    G --> H["FormalProtocolDAGVerifier"]
```

## Key Capabilities

1. **Fine-Grained Well, Tip & Module DAG Construction (`build_protocol_dag`)**
   - Tracks per-well `(labware:well)` `RAW` (aspirate/mix after dispense/mix), `WAR`
     (dispense/mix after aspirate), and `WAW` hazards.
   - Commutes pure subtractive draws from unmodified stock reservoirs across
     self-contained tip-lifecycle blocks (`new_tip="once"` / `"always"`), exposing
     **genuinely parallel branches** (`depth_layers`) when preparing independent
     mastermixes, plate columns, or concurrent hardware modules (`thermocycler`,
     `temperature_module`, `heater_shaker`).
   - Computes the Hasse transitive reduction (preserving edges carrying explicit
     `min_lag_s` / `max_lag_s` temporal bounds), topological rank certificates
     $\tau(u)$, critical-path makespan (`critical_path_s`), and `parallelism_speedup`.

2. **LLM Non-Standard Bench-Note Intake (`NonStandardBenchNoteCompiler`)**
   - Pluggable structured JSON-schema clients (`OpenAIJsonSchemaClient`,
     `GeminiJsonSchemaClient`, `AnthropicJsonSchemaClient`) over Python stdlib HTTPS HTTP LLM backends have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.
     plus a deterministic offline semantic-clause compiler (`OfflineSemanticClauseParser`).
   - Normalizes wet-lab shorthands (`"RT"` -> `25 C`, `"ice"` -> `4 C`, `"O/N"` ->
     `43,200 s`, `"50 uL"` / `"0.1 mL"` / `"500 nL"`), reorders retroactive clauses
     (`"before adding enzyme to A1, pre-mix buffer in A1"`, `"add X after Y"`), unrolls
     `"3x wash"` loops, expands multi-well ranges (`"A1-A4"`), splits volumes exceeding
     pipette capacity via Opentrons 8.8.2 `plan_transfer_strokes`, and **fails closed**
     (`VagueBenchNoteError`) on unquantified expressions such as `"a splash of ethanol"`.
   - Runs a **CEGAR verifier-feedback repair loop** feeding formal counterexample
     diagnostics back to the LLM backend until every rule and formal invariant holds.

3. **Deterministic Rule Engine & Formal Verifier (`FormalProtocolDAGVerifier`)**
   - **Integer-Nanoliter Conservation**: Verifies exact `1 uL = 1,000 nL` conservation
     ($\sum_w \Delta V_w + \Delta V_{\text{trash}} = 0$) and single-stroke pipette bounds.
   - **Mandatory Tip Hygiene & Sealed-Lid Interlocks**: Rejects missing tips,
     cross-reagent contamination across non-diluent stocks, pipetting into closed/sealed
     labware (`PIPETTE_INTO_SEALED_LABWARE`), open-lid PCR cycling
     (`THERMOCYCLER_OPEN_LID_PROFILE`), and unlatched shaking (`HEATER_SHAKER_UNLATCHED`).
   - **Topological Rank Acyclicity Witness**: Checks $\forall (u \to v) \in E,\;
     \tau(u) < \tau(v)$ and extracts minimal cycle witnesses on failure.
   - **Bernstein Hazard Completeness & Confluence**: Audits transitive-closure hazard
     coverage and simulates extremal + randomized topological linearizations to prove
     bit-identical final nanoliter well volumes and reagent species sets.
   - **Difference-Bound Temporal Feasibility**: Solves `[min_lag_s, max_lag_s]`
     deadlines via Bellman-Ford, emitting either a concrete `schedule_start_s` witness
     or a minimal infeasible negative-cycle certificate.

## CLI Usage

```bash
python -m stepbot.protocol_dag examples/dilution_series.yaml
python -m stepbot.protocol_dag "Before adding 20 uL enzyme to A1, pre-mix 80 uL buffer in A1" --bench-notes
python -m stepbot.protocol_dag examples/plate_fill.yaml --mermaid
```
