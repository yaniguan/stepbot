# Step-Level Streaming Deck-Checkpoint `Try-Again@5` Compiler & Decoder

`src/stepbot/try_again_decoder.py` (`python -m stepbot.try_again_decoder`) implements decode-time formal verification at step boundaries, simulated deck-state rollback to the last verified step, and Tabu counterexample-masked self-correction (`K <= 5`) for Opentrons Python API v2 and `stepbot` YAML/JSON liquid-handling protocols.

---

## 1. Live Integer-Nanoliter Invariants Checked at Every Step Boundary

Rather than waiting for an LLM to emit an entire 10–30 step protocol before discovering an early physical hazard, `StreamingDeckState` and `verify_and_apply_step` validate each decoded step $s_j$ immediately upon step completion in exact integer nanoliters (`1 uL = 1,000 nL`):

1. **Integer-Nanoliter Well Volume Bounds (`source_underflow`, `well_overfill`, `mix_underflow`)**:
   - Enforces `well_volumes_nl[src] - aspirate_nl >= well_dead_volumes_nl[src]` (preventing air aspiration) and `well_volumes_nl[dst] + dispense_nl <= well_capacities_nl[dst]` (preventing well overflow).
2. **Pipette & Filter-Tip Stroke Bounds (`pipette_stroke_bounds`, `tip_rack_exhausted`)**:
   - Enforces `[pipette.min_volume_nl, min(pipette.max_volume_nl, tip_rack.max_volume_nl) - air_gap_nl]` and tracks exact multi-channel tip consumption across mounted tip racks.
3. **Tip Lifecycle & Reagent-Lineage Contamination (`missing_tip`, `double_pick_up_tip`, `drop_tip_with_held_liquid`, `cross_contamination`)**:
   - Tracks bitmask reagent species per well and mounted tip, blocking cross-reagent aspiration or sample carryover when `new_tip='never'` or `drop_tip` is omitted.
4. **Hardware Module Lid & Latch Interlocks (`closed_module_lid_collision`, `active_shaker_collision`, `unlatched_shaker_hazard`)**:
   - Prevents pipette collisions against closed `thermocycler` lids, pipetting into actively shaking `heater_shaker` plates, and starting orbital shaking with an open labware latch.

---

## 2. Deck-State Prefix Rollback & Tabu Action Masking

When step $j$ triggers a `DeckStepViolation`:
1. **Mid-Decode Abort**: Generation halts at step $j$; steps $j+1 \dots N-1$ are not requested from the generator.
2. **`DeckPrefixCheckpoint` Rollback**: Restores `(deck_state, verified_steps)` to step $j-1$, so the valid prefix steps $0 \dots j-1$ are kept rather than re-generated.
3. **`TabuActionSet`**: Records `(checkpoint_key, canonical_action_hash(s_j))` in a per-checkpoint Tabu ban set and emits a compact `delta_error_prompt` so tries `2..5` do not repeat a refuted step.
4. **Verified Lowering**: Compiles repaired protocols directly to Opentrons Python API v2 code verified by `stepbot.checker.check_protocol_source`.

No KV cache is kept. The checkpoint's `kv_prefix_tokens` is a modeled token offset, and the bundled live generators (`CommandProtocolStepGenerator`, `OpenAICompatibleProtocolStepGenerator`) make one stateless call per step, so every call re-sends the whole prompt. A real prefix-cache rollback would need a serving stack that exposes it.

---

## 3. Benchmark Harness (`40` Multi-Step Protocols)

### 3.1 Scripted-policy harness check (not a model)

`python -m stepbot.try_again_decoder --benchmark` with no `--generator-cmd` runs `ScriptedBenchmarkStepGenerator`. It is a scripted policy that exercises the loop, the verifier and the rollback. It is not a decoder or a model, and its pass rates are **inputs, not results**:

- **Fault rate (55%)**: faults are planted only when `idx % 20 >= 9`, so 9 of every 20 tasks are fault-free. This sets Pass@1 to 45%.
- **Blind resampling success (0.28)**: without feedback the policy returns the gold step with probability 0.28 per faulted step. This sets Naive@5 to 52.5%.
- **Repair behaviour**: with verifier feedback the policy returns the gold step (after at most one secondary fault), so both feedback regimes reach 100% by construction.
- **Token counts are modeled**: 1536 prompt tokens + 36 per step (+20 per streaming delta, +96 per full-redecode feedback round). The token ratios below are arithmetic on these constants.

| Regime (scripted policy) | Pass rate | Mean modeled tokens |
| :--- | :---: | :---: |
| `Pass@1` (`K=1`) | `45.0%` | `2,112.0` |
| `NaiveResampling@5` (no feedback) | `52.5%` | `6,336.0` |
| `FullRedecode Try-Again@5` | `100.0%` | `10,176.0` |
| `Streaming Prefix-Rollback Try-Again@5` | `100.0%` | `2,222.6` |

These rows only confirm that the harness wires the regimes together correctly. They are not solve rates and make no claim about any model.

### 3.2 Measuring a real model (`--generator-cmd`)

```bash
python -m stepbot.try_again_decoder --benchmark \
    --generator-cmd "python my_local_model_step.py" \
    --output benchmarks/try_again_<model>_report.json
```

The command runs once per step, mirroring `stepbot.draft.CommandGenerator`. It reads a JSON request on stdin with `task_description`, `header_spec`, `step_index`, `step_intent` (an English rendering of the intended step from `stepbot.describe`), `prefix_steps`, `well_volumes_ul`, `attempt_index`, `verifier_feedback`, `tabu_banned_hashes`, `rng_seed` and `system_prompt`. It prints either a bare JSON step or `{"step": {...}, "usage": {"prompt_tokens": N, "completion_tokens": M}}`.

A run counts as a pass only when the verifier and mock checker accept the protocol **and** replaying its steps leaves the same well volumes and module states as the task's gold steps (`matches_gold_final_state`). That check runs after decoding and is never shown to the generator, so a model that emits verifier-clean but wrong steps (for example only comments) does not pass.

When every call reports `usage`, the report has `"token_accounting": "measured"` and token columns are summed from the reported usage; otherwise it says `"modeled"` and falls back to the constants above.

**Criterion for the streaming-rollback claim**: the report's `streaming_rollback_criterion` checks whether, with a real model and measured tokens, Streaming@5 is at least 5 points above Naive@5 at equal or lower mean total tokens. If it fails, rollback should be treated as an internal utility rather than a headline result.

No real-model report is committed yet; running one needs a local 7-14B model on a GPU.

---

## 4. CLI Usage

```bash
# Scripted-policy harness check (not a model measurement)
python -m stepbot.try_again_decoder --benchmark

# Measure a local model on the 40 tasks and write a JSON report
python -m stepbot.try_again_decoder --benchmark --generator-cmd "<command>" --output report.json

# Repair a faulty YAML or JSON protocol in <= 5 streaming rollback tries
python -m stepbot.try_again_decoder --repair-file path/to/protocol.yaml --json
```
