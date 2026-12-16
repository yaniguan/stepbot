/-!
# StepbotLean: L1 Opentrons Protocol Lowering, Multi-Step Tip Depletion & Rheology Proofs

Formalizes the `stepbot` (Layer L1) deterministic liquid-handling compiler invariants:
1. **Deck Slot Validity & Uniqueness**: Every occupied OT-2 deck slot lies in `1..11`
   with zero collisions.
2. **Effective Pipette-Tip Capacity Cap**: `transferVol + disposalVol <= min(pipMax, tipRackMax)`.
3. **Multi-Chunk Distribute Disposal Conservation**: Splitting `nDst` wells across batches of
   `batchCount = max(1, (effMax - dispVol) / vol)` aspirates and blows out `dispVol` on every
   chunk (`nDst * vol + numChunks * dispVol <= sourceWellVol`).
4. **Inductive Multi-Step Tip-Rack Depletion & Source Conservation**: Across arbitrary sequences
   of `transfer`, `distribute`, and `mix` operations under `once | always | never` mounted-tip
   transitions and multi-rack inventories `List Nat`, cumulative tip consumption preserves exact
   rack-sum accounting (`finalState.racks.sum + finalState.tipsConsumed = initState.racks.sum`)
   and never underflows source wells or overfills destination capacity.
5. **Rheology-Aware Liquid-Class Lowering (Idea #18)**: Enforces viscosity/shear-capped
   aspiration flow rates, `transferVol + airGap <= min(pipMax, tipRackMax)`, rheology-adjusted
   dead-volume conservation, `ethanolVolatile` pre-wet + positive trailing air gap, and
   `glycerol80pct` post-aspirate equilibration + blowout drainage dwell times.
-/
namespace StepbotLean

/-- Structured boundary violation reporting repository, rule identifier, and detail. -/
structure RegimeViolation where
  repo   : String
  rule   : String
  detail : String
  deriving DecidableEq, Repr

/-- Return the first violation in a list of `(holds, violation)` checks. -/
def firstViolation : List (Bool × RegimeViolation) → Option RegimeViolation
  | [] => none
  | (true, _) :: rest => firstViolation rest
  | (false, v) :: _ => some v

@[simp] theorem firstViolation_nil : firstViolation [] = none := rfl

@[simp] theorem firstViolation_cons (b : Bool) (v : RegimeViolation)
    (rest : List (Bool × RegimeViolation)) :
    firstViolation ((b, v) :: rest) = none ↔ b = true ∧ firstViolation rest = none := by
  cases b <;> simp [firstViolation]

theorem firstViolation_none_iff (checks : List (Bool × RegimeViolation)) :
    firstViolation checks = none ↔ ∀ p ∈ checks, p.1 = true := by
  induction checks with
  | nil => simp [firstViolation]
  | cons hd tl ih =>
    rcases hd with ⟨b, _⟩
    cases b with
    | false => simp [firstViolation]
    | true => simp [firstViolation, ih]

/-- Positive ceiling division `ceil(a / b)` on `Nat`. -/
def ceilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

/-- Wells dispensed per single multi-aspirate stroke in Opentrons `distribute`. -/
def distributeBatchSize (effMax vol dispVol : Nat) : Nat :=
  max 1 ((effMax - dispVol) / vol)

/-- Number of aspirate/blow-out chunks executed by Opentrons `distribute` across `nDst` wells. -/
def distributeChunks (effMax vol dispVol nDst : Nat) : Nat :=
  if nDst = 0 then 0 else ceilDiv nDst (distributeBatchSize effMax vol dispVol)

/-- Total source liquid (`0.1 uL` units) aspirated across all `distribute` chunks. -/
def distributeTotalAspirated (effMax vol dispVol nDst : Nat) : Nat :=
  nDst * vol + distributeChunks effMax vol dispVol nDst * dispVol

theorem distributeBatchSize_pos (effMax vol dispVol : Nat) :
    0 < distributeBatchSize effMax vol dispVol := by
  unfold distributeBatchSize
  have hle : 1 ≤ max 1 ((effMax - dispVol) / vol) := Nat.le_max_left 1 _
  omega

theorem distributeChunks_pos (effMax vol dispVol nDst : Nat) (h : 0 < nDst) :
    1 ≤ distributeChunks effMax vol dispVol nDst := by
  unfold distributeChunks ceilDiv
  have hne : nDst ≠ 0 := by omega
  simp [hne]
  have hb : 0 < distributeBatchSize effMax vol dispVol := distributeBatchSize_pos effMax vol dispVol
  have hle : distributeBatchSize effMax vol dispVol ≤ nDst + distributeBatchSize effMax vol dispVol - 1 := by
    omega
  exact Nat.div_pos hle hb

theorem single_reserve_le_distributeTotalAspirated (effMax vol dispVol nDst : Nat)
    (h : 0 < nDst) :
    nDst * vol + dispVol ≤ distributeTotalAspirated effMax vol dispVol nDst := by
  unfold distributeTotalAspirated
  have hc : 1 ≤ distributeChunks effMax vol dispVol nDst :=
    distributeChunks_pos effMax vol dispVol nDst h
  have hmul : 1 * dispVol ≤ distributeChunks effMax vol dispVol nDst * dispVol :=
    Nat.mul_le_mul_right dispVol hc
  omega

/-- Compile-time deck, tip-family, and volume conservation state in `0.1 uL` units. -/
structure StepbotCompileCheck where
  occupiedSlots     : List Nat    -- OT-2 deck slots 1..11
  pipMaxTenthUL     : Nat
  tipRackMaxTenthUL : Nat
  transferVol       : Nat
  nDistributeWells  : Nat         -- `1` for simple transfer, `>= 2` for `distribute`
  disposalVol       : Nat         -- per-chunk blow-out / disposal reserve required by `distribute`
  sourceWellVol     : Nat
  tipsRequired      : Nat
  tipsAvailable     : Nat
  deriving DecidableEq, Repr

/-- Verify every occupied OT-2 deck slot lies in `1..11` and slots are pairwise distinct. -/
def slotsValidAndDistinct : List Nat → Bool
  | [] => true
  | s :: ss => decide (1 ≤ s ∧ s ≤ 11) && (!ss.contains s) && slotsValidAndDistinct ss

/-- Core L1 `stepbot` protocol compilation checker with multi-chunk `distribute` conservation. -/
def checkStepbot (c : StepbotCompileCheck) : Option RegimeViolation :=
  let effMax := Nat.min c.pipMaxTenthUL c.tipRackMaxTenthUL
  let reqSource := distributeTotalAspirated effMax c.transferVol c.disposalVol c.nDistributeWells
  firstViolation
    [ (slotsValidAndDistinct c.occupiedSlots,
        { repo := "stepbot", rule := "ot2_deck_slots_1_to_11_unique",
          detail := "labware slot out of OT-2 range 1..11 or two labwares share one slot" }),
      (decide (0 < c.transferVol ∧ c.transferVol + c.disposalVol ≤ effMax),
        { repo := "stepbot", rule := "effective_pipette_tip_volume_cap",
          detail := "transfer volume + disposal_volume exceeds min(pipette.max_volume, tiprack.max_volume)" }),
      (decide (reqSource ≤ c.sourceWellVol),
        { repo := "stepbot", rule := "distribute_disposal_volume_conservation",
          detail := "n * vol + numChunks * disposal_volume underflows source reservoir well" }),
      (decide (c.tipsRequired ≤ c.tipsAvailable),
        { repo := "stepbot", rule := "tip_rack_sufficiency",
          detail := "protocol requires more clean tips than mounted tipracks provide" }) ]

/-- Multi-Chunk Source Conservation & Tip-Cap Theorem: Accepted protocols never underflow
    multi-chunk `distribute` reservoir sources and stay within `min(pipette, tiprack)`. -/
theorem stepbot_never_underflows_distribute_source (c : StepbotCompileCheck)
    (hok : checkStepbot c = none) :
    distributeTotalAspirated (Nat.min c.pipMaxTenthUL c.tipRackMaxTenthUL)
      c.transferVol c.disposalVol c.nDistributeWells ≤ c.sourceWellVol ∧
    c.transferVol + c.disposalVol ≤ Nat.min c.pipMaxTenthUL c.tipRackMaxTenthUL ∧
    c.transferVol ≤ Nat.min c.pipMaxTenthUL c.tipRackMaxTenthUL := by
  unfold checkStepbot at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
  rcases hok with ⟨_, h2, h3, _⟩
  exact ⟨h3, h2.2, by omega⟩

/-- Deck & Tip-Sufficiency Theorem: Accepted protocols use valid distinct OT-2 slots
    and stay within mounted clean tip inventory. -/
theorem stepbot_slots_and_tips_valid (c : StepbotCompileCheck)
    (hok : checkStepbot c = none) :
    slotsValidAndDistinct c.occupiedSlots = true ∧ c.tipsRequired ≤ c.tipsAvailable := by
  unfold checkStepbot at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
  rcases hok with ⟨h1, _, _, h4⟩
  exact ⟨h1, h4⟩

/-! ## Opentrons 8.8.2 Two-Stage Multi-Aspirate Stroke Splitting & Tip Depletion (`#31`, `#35`) -/

/-- Fuel-bounded outer volume split mirroring Opentrons `expand_for_volume_constraints`. -/
def expandVolumeOuterAux : Nat → Nat → Nat → List Nat
  | 0, rem, _ => [rem]
  | fuel + 1, rem, pipMax =>
    if rem > pipMax * 2 then
      pipMax :: expandVolumeOuterAux fuel (rem - pipMax) pipMax
    else if rem > pipMax then
      let half1 := rem / 2
      [half1, rem - half1]
    else
      [rem]

/-- Outer volume split by `pipette.max_volume` (`0.1 uL` units). -/
def expandVolumeOuter (vol pipMax : Nat) : List Nat :=
  if vol = 0 ∨ pipMax = 0 then []
  else expandVolumeOuterAux vol vol pipMax

/-- Fuel-bounded inner volume split by tip-capped effective max ("max first, then remainder"). -/
def splitByTipMaxAux : Nat → Nat → Nat → List Nat
  | 0, rem, _ => if rem = 0 then [] else [rem]
  | fuel + 1, rem, effMax =>
    if rem = 0 then []
    else if rem > effMax then
      effMax :: splitByTipMaxAux fuel (rem - effMax) effMax
    else
      [rem]

/-- Inner volume split by `min(pipette.max_volume, tiprack.max_volume)` (`0.1 uL` units). -/
def splitByTipMax (stepVol effMax : Nat) : List Nat :=
  if stepVol = 0 ∨ effMax = 0 then []
  else splitByTipMaxAux stepVol stepVol effMax

/-- Canonical two-stage Opentrons 8.8.2 stroke groups `[[s_11, ...], [s_21, ...], ...]`. -/
def planTransferStrokeGroups (vol pipMax effMax : Nat) : List (List Nat) :=
  (expandVolumeOuter vol pipMax).map (fun stepVol => splitByTipMax stepVol effMax)

/-- Flattened stroke list across all outer tip groups for one `(src, dst)` well pair. -/
def flatTransferStrokes (vol pipMax effMax : Nat) : List Nat :=
  (planTransferStrokeGroups vol pipMax effMax).flatten

/-- Every planned inner stroke must satisfy `pipMin <= s <= effMax`. -/
def strokesWithinBounds (strokes : List Nat) (pipMin effMax : Nat) : Bool :=
  !strokes.isEmpty && strokes.all (fun s => decide (pipMin ≤ s ∧ s ≤ effMax))

theorem expandVolumeOuterAux_sum (fuel rem pipMax : Nat) :
    (expandVolumeOuterAux fuel rem pipMax).sum = rem := by
  induction fuel generalizing rem with
  | zero =>
    simp [expandVolumeOuterAux]
  | succ f ih =>
    unfold expandVolumeOuterAux
    split
    · rename_i hgt2
      have hih := ih (rem - pipMax)
      simp [List.sum_cons, hih]
      omega
    · split
      · simp [List.sum_cons]
        omega
      · simp

theorem expandVolumeOuter_sum (vol pipMax : Nat) (hv : 0 < vol) (hp : 0 < pipMax) :
    (expandVolumeOuter vol pipMax).sum = vol := by
  unfold expandVolumeOuter
  have hne : ¬(vol = 0 ∨ pipMax = 0) := by omega
  simp [hne, expandVolumeOuterAux_sum]

theorem splitByTipMaxAux_sum (fuel rem effMax : Nat) :
    (splitByTipMaxAux fuel rem effMax).sum = rem := by
  induction fuel generalizing rem with
  | zero =>
    unfold splitByTipMaxAux
    split <;> simp_all
  | succ f ih =>
    unfold splitByTipMaxAux
    split
    · simp_all
    · split
      · rename_i _ hgt
        have hih := ih (rem - effMax)
        simp [List.sum_cons, hih]
        omega
      · simp

theorem splitByTipMax_sum (stepVol effMax : Nat) (heff : 0 < effMax) :
    (splitByTipMax stepVol effMax).sum = stepVol := by
  unfold splitByTipMax
  by_cases hs : stepVol = 0
  · subst hs; simp
  · have hne : ¬(stepVol = 0 ∨ effMax = 0) := by omega
    simp [hne, splitByTipMaxAux_sum]

/-- Opentrons `new_tip` lifecycle policy for lowered liquid-handling operations. -/
inductive NewTipMode where
  | once
  | always
  | never
  deriving DecidableEq, Repr

/-- High-level `stepbot` protocol operations in `0.1 uL` volume units. -/
inductive ProtocolOp where
  | transfer   (fanout : Nat) (vol : Nat) (mode : NewTipMode)
  | distribute (nDst : Nat) (vol : Nat) (dispVol : Nat) (mode : NewTipMode)
  | mix        (nWells : Nat) (vol : Nat) (reps : Nat) (mode : NewTipMode)
  deriving DecidableEq, Repr

/-- Exact clean-tip consumption and post-step `hasTip` state mirroring `_TipStateTracker` (#35:
    `new_tip = .always` consumes one clean tip per outer `expand_for_volume_constraints` group). -/
def stepTipCount (pipMax : Nat) (hasTip : Bool) : ProtocolOp → Nat × Bool
  | .transfer _ _ .never        => (if hasTip then 0 else 1, true)
  | .transfer _ _ .once         => (1, false)
  | .transfer fanout vol .always => (fanout * (expandVolumeOuter vol pipMax).length, false)
  | .distribute _ _ _ .never    => (if hasTip then 0 else 1, true)
  | .distribute _ _ _ .once     => (1, false)
  | .distribute _ _ _ .always   => (1, false)
  | .mix _ _ _ .never           => (if hasTip then 0 else 1, true)
  | .mix _ _ _ .once            => (1, false)
  | .mix nWells _ _ .always     => (nWells, false)

/-- Sequential tip-rack inventory depletion mirroring `_TipStateTracker.consume_tips`. -/
def consumeRacks : List Nat → Nat → Option (List Nat)
  | racks, 0 => some racks
  | [], _ + 1 => none
  | r :: rs, needed + 1 =>
    if needed + 1 ≤ r then
      some ((r - (needed + 1)) :: rs)
    else
      match consumeRacks rs ((needed + 1) - r) with
      | some rs' => some (0 :: rs')
      | none => none

/-- Exact Rack-Sum Depletion Lemma: Successful `consumeRacks` deducts `needed` tips across racks. -/
theorem consumeRacks_sum (racks racks' : List Nat) (needed : Nat)
    (h : consumeRacks racks needed = some racks') :
    racks'.sum + needed = racks.sum := by
  induction racks generalizing racks' needed with
  | nil =>
    cases needed with
    | zero =>
      simp [consumeRacks] at h
      subst h
      omega
    | succ k =>
      simp [consumeRacks] at h
  | cons r rs ih =>
    cases needed with
    | zero =>
      simp [consumeRacks] at h
      subst h
      omega
    | succ k =>
      simp only [consumeRacks] at h
      split at h
      · simp at h
        subst h
        simp [List.sum_cons]
        omega
      · cases hrec : consumeRacks rs (k + 1 - r) with
        | none =>
          simp [hrec] at h
        | some rs' =>
          simp [hrec] at h
          subst h
          have hih := ih rs' (k + 1 - r) hrec
          simp [List.sum_cons]
          omega

/-- Source volume (`0.1 uL` units) drawn by a single `ProtocolOp`. -/
def opRequiredSource (effMax : Nat) : ProtocolOp → Nat
  | .transfer fanout vol _         => fanout * vol
  | .distribute nDst vol dispVol _ => distributeTotalAspirated effMax vol dispVol nDst
  | .mix _ _ _ _                   => 0

/-- Cumulative source volume (`0.1 uL` units) drawn across a multi-step protocol trace. -/
def opsRequiredSource (effMax : Nat) : List ProtocolOp → Nat
  | [] => 0
  | op :: ops => opRequiredSource effMax op + opsRequiredSource effMax ops

/-- Mutable deck execution state threaded across multi-step `ProtocolOp` verification. -/
structure ProtocolExecState where
  pipMinTenthUL : Nat := 200
  pipMaxTenthUL : Nat := 3000
  effMaxTenthUL : Nat
  racks         : List Nat
  tipsConsumed  : Nat
  hasTip        : Bool
  sourceVol     : Nat
  destVol       : Nat
  destCap       : Nat
  deriving DecidableEq, Repr

/-- Execute and verify a single `ProtocolOp` against tip-rack, pipette, stroke, and well bounds. -/
def stepProtocol (st : ProtocolExecState) (op : ProtocolOp) :
    Except RegimeViolation ProtocolExecState :=
  let (neededTips, nextHasTip) := stepTipCount st.pipMaxTenthUL st.hasTip op
  match op with
  | .transfer fanout vol _ =>
    let strokes := flatTransferStrokes vol st.pipMaxTenthUL st.effMaxTenthUL
    if !(0 < fanout ∧ 0 < vol ∧ strokesWithinBounds strokes st.pipMinTenthUL st.effMaxTenthUL) then
      .error { repo := "stepbot", rule := "transfer_stroke_bounds",
               detail := "transfer requires positive fanout and every Opentrons stroke within [pipMin, effMax]" }
    else if !(fanout * vol ≤ st.sourceVol) then
      .error { repo := "stepbot", rule := "source_underflow",
               detail := "transfer aspirates more liquid than source well contains" }
    else if !(st.destVol + fanout * vol ≤ st.destCap) then
      .error { repo := "stepbot", rule := "dest_overfill",
               detail := "transfer exceeds destination capacity" }
    else
      match consumeRacks st.racks neededTips with
      | none =>
        .error { repo := "stepbot", rule := "tip_rack_exhausted",
                 detail := "insufficient clean tips across assigned tip racks" }
      | some racks' =>
        .ok { st with
              racks        := racks'
              tipsConsumed := st.tipsConsumed + neededTips
              hasTip       := nextHasTip
              sourceVol    := st.sourceVol - fanout * vol
              destVol      := st.destVol + fanout * vol }
  | .distribute nDst vol dispVol mode =>
    let totalAsp := distributeTotalAspirated st.effMaxTenthUL vol dispVol nDst
    if mode = .always then
      .error { repo := "stepbot", rule := "distribute_tip_mode",
               detail := "distribute supports only once or never tip modes" }
    else if !(0 < nDst ∧ 0 < vol ∧ vol + dispVol ≤ st.effMaxTenthUL) then
      .error { repo := "stepbot", rule := "distribute_bounds",
               detail := "distribute requires 0 < nDst, 0 < vol, and vol + dispVol <= effMax" }
    else if !(totalAsp ≤ st.sourceVol) then
      .error { repo := "stepbot", rule := "distribute_source_underflow",
               detail := "multi-chunk distribute underflows source reservoir" }
    else if !(st.destVol + nDst * vol ≤ st.destCap) then
      .error { repo := "stepbot", rule := "distribute_dest_overfill",
               detail := "distribute exceeds destination capacity" }
    else
      match consumeRacks st.racks neededTips with
      | none =>
        .error { repo := "stepbot", rule := "tip_rack_exhausted",
                 detail := "insufficient clean tips across assigned tip racks" }
      | some racks' =>
        .ok { st with
              racks        := racks'
              tipsConsumed := st.tipsConsumed + neededTips
              hasTip       := nextHasTip
              sourceVol    := st.sourceVol - totalAsp
              destVol      := st.destVol + nDst * vol }
  | .mix nWells vol reps _ =>
    if !(0 < nWells ∧ 0 < reps ∧ 0 < vol ∧ vol ≤ st.effMaxTenthUL) then
      .error { repo := "stepbot", rule := "mix_bounds",
               detail := "mix requires positive wells/reps and 0 < vol <= effMax" }
    else if !(vol ≤ st.destVol ∧ st.destVol ≤ st.destCap) then
      .error { repo := "stepbot", rule := "mix_exceeds_well_volume",
               detail := "mix volume exceeds current liquid in target well" }
    else
      match consumeRacks st.racks neededTips with
      | none =>
        .error { repo := "stepbot", rule := "tip_rack_exhausted",
                 detail := "insufficient clean tips across assigned tip racks" }
      | some racks' =>
        .ok { st with
              racks        := racks'
              tipsConsumed := st.tipsConsumed + neededTips
              hasTip       := nextHasTip }

/-- Fold `stepProtocol` across a sequence of lowered `ProtocolOp` steps. -/
def runProtocolSteps (st : ProtocolExecState) :
    List ProtocolOp → Except RegimeViolation ProtocolExecState
  | [] => .ok st
  | op :: ops =>
    match stepProtocol st op with
    | .error e => .error e
    | .ok st'  => runProtocolSteps st' ops

theorem stepProtocol_invariants (st st' : ProtocolExecState) (op : ProtocolOp)
    (hok : stepProtocol st op = .ok st') :
    st'.racks.sum + st'.tipsConsumed = st.racks.sum + st.tipsConsumed ∧
    st'.sourceVol + opRequiredSource st.effMaxTenthUL op = st.sourceVol ∧
    st'.effMaxTenthUL = st.effMaxTenthUL ∧
    st'.destCap = st.destCap ∧
    st'.destVol ≤ st'.destCap := by
  cases op with
  | transfer fanout vol mode =>
    simp only [stepProtocol] at hok
    split at hok
    · cases hok
    · split at hok
      · cases hok
      · rename_i _ hsrc
        split at hok
        · cases hok
        · rename_i hdst
          cases hcr : consumeRacks st.racks (stepTipCount st.pipMaxTenthUL st.hasTip (.transfer fanout vol mode)).1 with
          | none => simp [hcr] at hok
          | some racks' =>
            simp [hcr] at hok
            subst hok
            have hsum := consumeRacks_sum st.racks racks' _ hcr
            simp at hsrc hdst
            dsimp only [opRequiredSource]
            exact ⟨by omega, by omega, rfl, rfl, hdst⟩
  | distribute nDst vol dispVol mode =>
    simp only [stepProtocol] at hok
    split at hok
    · cases hok
    · split at hok
      · cases hok
      · split at hok
        · cases hok
        · rename_i _ _ hsrc
          split at hok
          · cases hok
          · rename_i hdst
            cases hcr : consumeRacks st.racks (stepTipCount st.pipMaxTenthUL st.hasTip (.distribute nDst vol dispVol mode)).1 with
            | none => simp [hcr] at hok
            | some racks' =>
              simp [hcr] at hok
              subst hok
              have hsum := consumeRacks_sum st.racks racks' _ hcr
              simp at hsrc hdst
              dsimp only [opRequiredSource]
              exact ⟨by omega, by omega, rfl, rfl, hdst⟩
  | mix nWells vol reps mode =>
    simp only [stepProtocol] at hok
    split at hok
    · cases hok
    · split at hok
      · cases hok
      · rename_i _ hcap
        cases hcr : consumeRacks st.racks (stepTipCount st.pipMaxTenthUL st.hasTip (.mix nWells vol reps mode)).1 with
        | none => simp [hcr] at hok
        | some racks' =>
          simp [hcr] at hok
          subst hok
          have hsum := consumeRacks_sum st.racks racks' _ hcr
          simp at hcap
          dsimp only [opRequiredSource]
          exact ⟨by omega, by omega, rfl, rfl, hcap.2⟩

theorem runProtocolSteps_invariants (initState finalState : ProtocolExecState)
    (ops : List ProtocolOp)
    (hcap0 : initState.destVol ≤ initState.destCap)
    (hok : runProtocolSteps initState ops = .ok finalState) :
    finalState.racks.sum + finalState.tipsConsumed =
      initState.racks.sum + initState.tipsConsumed ∧
    finalState.sourceVol + opsRequiredSource initState.effMaxTenthUL ops =
      initState.sourceVol ∧
    finalState.effMaxTenthUL = initState.effMaxTenthUL ∧
    finalState.destVol ≤ finalState.destCap := by
  induction ops generalizing initState with
  | nil =>
    simp [runProtocolSteps] at hok
    subst hok
    simp [opsRequiredSource, hcap0]
  | cons op tl ih =>
    simp only [runProtocolSteps] at hok
    cases hst : stepProtocol initState op with
    | error e => simp [hst] at hok
    | ok mid =>
      simp [hst] at hok
      obtain ⟨hrk1, hsrc1, heff1, _, hdst1⟩ := stepProtocol_invariants initState mid op hst
      obtain ⟨hrk2, hsrc2, heff2, hdst2⟩ := ih mid hdst1 hok
      rw [heff1] at hsrc2 heff2
      simp only [opsRequiredSource]
      exact ⟨by omega, by omega, heff2, hdst2⟩

/-- Multi-Step Cumulative Tip-Rack Conservation Theorem: Starting from `tipsConsumed = 0`,
    any accepted `transfer` + `distribute` + `mix` sequence preserves
    `finalState.racks.sum + finalState.tipsConsumed = initState.racks.sum`, bounding
    cumulative tip depletion by total initial rack inventory. -/
theorem runProtocolSteps_preserves_rack_sum (initState finalState : ProtocolExecState)
    (ops : List ProtocolOp)
    (hzero : initState.tipsConsumed = 0)
    (hcap0 : initState.destVol ≤ initState.destCap)
    (hok : runProtocolSteps initState ops = .ok finalState) :
    finalState.racks.sum + finalState.tipsConsumed = initState.racks.sum ∧
    finalState.tipsConsumed ≤ initState.racks.sum := by
  obtain ⟨hrk, _, _, _⟩ := runProtocolSteps_invariants initState finalState ops hcap0 hok
  omega

/-- Multi-Step Source Conservation Theorem: Accepted multi-step traces never underflow
    the source reservoir across chained `transfer` and multi-chunk `distribute` steps. -/
theorem runProtocolSteps_never_underflows_source (initState finalState : ProtocolExecState)
    (ops : List ProtocolOp)
    (hcap0 : initState.destVol ≤ initState.destCap)
    (hok : runProtocolSteps initState ops = .ok finalState) :
    opsRequiredSource initState.effMaxTenthUL ops ≤ initState.sourceVol ∧
    finalState.sourceVol + opsRequiredSource initState.effMaxTenthUL ops = initState.sourceVol ∧
    finalState.destVol ≤ finalState.destCap := by
  obtain ⟨_, hsrc, _, hdst⟩ := runProtocolSteps_invariants initState finalState ops hcap0 hok
  exact ⟨by omega, hsrc, hdst⟩

/-! ## Rheology-Aware Liquid-Class Lowering (Idea #18) -/

/-- Physical liquid classes lowered by Idea #18 (`liquid_class_compiler.py`). -/
inductive LiquidClassId where
  | aqueous
  | glycerol80pct
  | dmso
  | ethanolVolatile
  | fragileCells
  deriving DecidableEq, Repr

/-- Rheology-lowered Opentrons `apiLevel 2.16` transfer check (`0.1 uL` and `ms` units). -/
structure RheologyLoweringCheck where
  base                           : StepbotCompileCheck
  liquidClass                    : LiquidClassId
  aspirateRateTenthULPerS        : Nat
  maxSafeAspirateRateTenthULPerS : Nat
  postAspirateWaitMs             : Nat
  blowoutDelayMs                 : Nat
  preWetEnabled                  : Bool
  airGapTenthUL                  : Nat
  rheologyDeadVolTenthUL         : Nat
  deriving DecidableEq, Repr

/-- Verify rheology-aware liquid-class lowering invariants on top of `checkStepbot`. -/
def checkRheologyLowering (r : RheologyLoweringCheck) : Option RegimeViolation :=
  match checkStepbot r.base with
  | some v => some v
  | none =>
    let effMax := Nat.min r.base.pipMaxTenthUL r.base.tipRackMaxTenthUL
    let baseAsp := distributeTotalAspirated effMax r.base.transferVol r.base.disposalVol r.base.nDistributeWells
    firstViolation
      [ (decide (0 < r.aspirateRateTenthULPerS ∧
                 r.aspirateRateTenthULPerS ≤ r.maxSafeAspirateRateTenthULPerS),
          { repo := "stepbot", rule := "rheology_flow_and_shear_cap",
            detail := "aspiration flow rate is zero or exceeds viscosity/shear safety ceiling" }),
        (decide (r.base.transferVol + r.airGapTenthUL ≤ effMax),
          { repo := "stepbot", rule := "air_gap_tip_capacity_conservation",
            detail := "transfer volume plus trailing air_gap overflows effective tip capacity" }),
        (decide (baseAsp + r.rheologyDeadVolTenthUL ≤ r.base.sourceWellVol),
          { repo := "stepbot", rule := "rheology_dead_volume_conservation",
            detail := "multi-chunk distribute + rheology-adjusted dead volume underflows source well" }),
        (decide (r.liquidClass = .ethanolVolatile → (r.preWetEnabled = true ∧ 0 < r.airGapTenthUL)),
          { repo := "stepbot", rule := "volatile_ethanol_prewet_and_airgap",
            detail := "volatile ethanol requires headspace pre-wet and trailing air_gap" }),
        (decide (r.liquidClass = .glycerol80pct →
                 (1500 ≤ r.postAspirateWaitMs ∧ 800 ≤ r.blowoutDelayMs)),
          { repo := "stepbot", rule := "viscous_glycerol_equilibration_dwell",
            detail := "80% glycerol requires >= 1500 ms post-aspirate pause and >= 800 ms blowout dwell" }) ]

/-- Air-Gap Tip Safety: Lowered transfers with trailing air gaps never overflow tip capacity. -/
theorem rheologyLowering_prevents_tip_overflow_with_air_gap (r : RheologyLoweringCheck)
    (hok : checkRheologyLowering r = none) :
    r.base.transferVol + r.airGapTenthUL ≤ Nat.min r.base.pipMaxTenthUL r.base.tipRackMaxTenthUL := by
  unfold checkRheologyLowering at hok
  cases hb : checkStepbot r.base with
  | some v => simp [hb] at hok
  | none =>
    simp only [hb, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
    exact hok.2.1

/-- Rheology Dead-Volume Conservation: Source well covers multi-chunk nominal dispense,
    per-chunk disposal reserve, and viscosity/volatility dead-volume reserve. -/
theorem rheologyLowering_conserves_rheology_dead_volume (r : RheologyLoweringCheck)
    (hok : checkRheologyLowering r = none) :
    distributeTotalAspirated (Nat.min r.base.pipMaxTenthUL r.base.tipRackMaxTenthUL)
      r.base.transferVol r.base.disposalVol r.base.nDistributeWells +
      r.rheologyDeadVolTenthUL ≤ r.base.sourceWellVol := by
  unfold checkRheologyLowering at hok
  cases hb : checkStepbot r.base with
  | some v => simp [hb] at hok
  | none =>
    simp only [hb, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
    exact hok.2.2.1

/-- Volatile Anti-Drip Soundness: Accepted `ethanolVolatile` transfers always enable
    headspace pre-wetting and a strictly positive trailing `air_gap`. -/
theorem volatile_ethanol_enforces_prewet_and_airgap (r : RheologyLoweringCheck)
    (hok : checkRheologyLowering r = none)
    (heth : r.liquidClass = .ethanolVolatile) :
    r.preWetEnabled = true ∧ 0 < r.airGapTenthUL := by
  unfold checkRheologyLowering at hok
  cases hb : checkStepbot r.base with
  | some v => simp [hb] at hok
  | none =>
    simp only [hb, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
    exact hok.2.2.2.1 heth

/-- Viscous Equilibration Soundness: Accepted `glycerol80pct` transfers guarantee
    >= 1500 ms post-aspirate pressure equilibration and >= 800 ms blowout drainage delay. -/
theorem viscous_glycerol_enforces_equilibration_and_blowout (r : RheologyLoweringCheck)
    (hok : checkRheologyLowering r = none)
    (hgly : r.liquidClass = .glycerol80pct) :
    1500 ≤ r.postAspirateWaitMs ∧ 800 ≤ r.blowoutDelayMs := by
  unfold checkRheologyLowering at hok
  cases hb : checkStepbot r.base with
  | some v => simp [hb] at hok
  | none =>
    simp only [hb, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
    exact hok.2.2.2.2 hgly

/-- Shear-Rate Cap Soundness: Accepted lowered transfers never exceed the class-specific
    safe aspiration rate ceiling (`fragileCells` shear cap / viscosity cap). -/
theorem rheologyLowering_caps_aspiration_rate (r : RheologyLoweringCheck)
    (hok : checkRheologyLowering r = none) :
    0 < r.aspirateRateTenthULPerS ∧
    r.aspirateRateTenthULPerS ≤ r.maxSafeAspirateRateTenthULPerS := by
  unfold checkRheologyLowering at hok
  cases hb : checkStepbot r.base with
  | some v => simp [hb] at hok
  | none =>
    simp only [hb, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
    exact hok.1

/-! ## Compile-Time `#guard` Witnesses -/

def validStepbot : StepbotCompileCheck :=
  { occupiedSlots     := [1, 2, 4]
    pipMaxTenthUL     := 3000
    tipRackMaxTenthUL := 2000
    transferVol       := 800
    nDistributeWells  := 2
    disposalVol       := 100
    sourceWellVol     := 2500
    tipsRequired      := 4
    tipsAvailable     := 96 }

/-- Issue #31 reproducer: `7 x 100 uL` (`1000` tenth-uL) on `p300` (`effMax = 3000`, `dispVol = 200`)
    splits into `4` chunks (`batchCount = 2`), requiring `7800` tenth-uL (`780 uL`) > `7200` (`720 uL`). -/
def multiChunkCounterexample : StepbotCompileCheck :=
  { occupiedSlots     := [1, 2, 3]
    pipMaxTenthUL     := 3000
    tipRackMaxTenthUL := 3000
    transferVol       := 1000
    nDistributeWells  := 7
    disposalVol       := 200
    sourceWellVol     := 7200
    tipsRequired      := 1
    tipsAvailable     := 96 }

def validEthanolLowering : RheologyLoweringCheck :=
  { base                           := validStepbot
    liquidClass                    := .ethanolVolatile
    aspirateRateTenthULPerS        := 600
    maxSafeAspirateRateTenthULPerS := 650
    postAspirateWaitMs             := 100
    blowoutDelayMs                 := 100
    preWetEnabled                  := true
    airGapTenthUL                  := 150
    rheologyDeadVolTenthUL         := 300 }

def validGlycerolLowering : RheologyLoweringCheck :=
  { base                           := validStepbot
    liquidClass                    := .glycerol80pct
    aspirateRateTenthULPerS        := 150
    maxSafeAspirateRateTenthULPerS := 180
    postAspirateWaitMs             := 2000
    blowoutDelayMs                 := 1000
    preWetEnabled                  := false
    airGapTenthUL                  := 0
    rheologyDeadVolTenthUL         := 450 }

def sampleMultiStepOps : List ProtocolOp :=
  [ .distribute 7 1000 200 .once,
    .transfer 8 500 .always,
    .mix 1 500 3 .never,
    .mix 1 500 3 .never,
    .mix 6 500 3 .always ]

def sampleInitExecState : ProtocolExecState :=
  { effMaxTenthUL := 3000
    racks         := [10, 96]
    tipsConsumed  := 0
    hasTip        := false
    sourceVol     := 15000
    destVol       := 0
    destCap       := 30000 }

#guard checkStepbot validStepbot == none
#guard checkRheologyLowering validEthanolLowering == none
#guard checkRheologyLowering validGlycerolLowering == none

-- Multi-chunk distribute counterexample (#31): 720 uL (7200) is rejected; 780 uL (7800) passes
#guard distributeChunks 3000 1000 200 7 == 4
#guard distributeTotalAspirated 3000 1000 200 7 == 7800
#guard (checkStepbot multiChunkCounterexample).isSome == true
#guard checkStepbot { multiChunkCounterexample with sourceWellVol := 7800 } == none

-- Multi-step cumulative tip depletion across [10, 96] -> [0, 90] (1 + 8 + 1 + 0 + 6 = 16 tips)
#guard (runProtocolSteps sampleInitExecState sampleMultiStepOps).toOption ==
  some { effMaxTenthUL := 3000
         racks         := [0, 90]
         tipsConsumed  := 16
         hasTip        := false
         sourceVol     := 3200
         destVol       := 11000
         destCap       := 30000 }

-- Insufficient second rack ([10, 5] = 15 < 16 tips) is rejected at step 5
#guard (runProtocolSteps { sampleInitExecState with racks := [10, 5] } sampleMultiStepOps).isOk == false

-- Duplicate deck slot `[1, 2, 2]` or out-of-range slot `12` is rejected
#guard (checkStepbot { validStepbot with occupiedSlots := [1, 2, 2] }).isSome == true
#guard (checkStepbot { validStepbot with occupiedSlots := [1, 12] }).isSome == true

-- Distribute disposal volume underflowing source reservoir is rejected
#guard (checkStepbot { validStepbot with disposalVol := 1000 }).isSome == true

-- Ethanol without trailing air_gap (`airGapTenthUL = 0`) is rejected
#guard (checkRheologyLowering { validEthanolLowering with airGapTenthUL := 0 }).isSome == true

-- Ethanol whose `transferVol + airGap` overflows `min(3000, 2000) = 2000` is rejected
#guard (checkRheologyLowering { validEthanolLowering with airGapTenthUL := 1300 }).isSome == true

-- Issue #35 multi-aspirate stroke splitting & per-stroke tip depletion witnesses:
-- (1) 700 uL (7000) on p300 (3000) + 300 uL tips (3000) -> [[3000], [2000], [2000]] -> 40 * 3 = 120 tips (> 96)
#guard planTransferStrokeGroups 7000 3000 3000 == [[3000], [2000], [2000]]
#guard (stepTipCount 3000 false (.transfer 40 7000 .always)).1 == 120
#guard (stepProtocol { sampleInitExecState with racks := [96], sourceVol := 500000, destCap := 500000 }
        (.transfer 40 7000 .always)).isOk == false
#guard (stepProtocol { sampleInitExecState with racks := [96, 96], sourceVol := 500000, destCap := 500000 }
        (.transfer 40 7000 .always)).toOption.map (·.tipsConsumed) == some 120

-- (2) 600 uL (6000) into 2 wells with `always` -> [[3000], [3000]] -> 2 * 2 = 4 tips
#guard (stepTipCount 3000 false (.transfer 2 6000 .always)).1 == 4

-- (3) p300 (min 200 = 20 uL, max 3000) + 200 uL filter tips (2000), 210 uL (2100) -> [[2000, 100]] rejected (< 200)
#guard planTransferStrokeGroups 2100 3000 2000 == [[2000, 100]]
#guard (stepProtocol { sampleInitExecState with effMaxTenthUL := 2000 } (.transfer 1 2100 .once)).isOk == false

-- (4) Same pipette/tips, 405 uL (4050) -> [[2000, 25], [2000, 25]] rejected (< 200)
#guard planTransferStrokeGroups 4050 3000 2000 == [[2000, 25], [2000, 25]]
#guard (stepProtocol { sampleInitExecState with effMaxTenthUL := 2000 } (.transfer 1 4050 .always)).isOk == false

-- 80% glycerol without post-aspirate equilibration pause is rejected
#guard (checkRheologyLowering { validGlycerolLowering with postAspirateWaitMs := 200 }).isSome == true

/-! ## FuzzyLiquidIR: Lean 4 Liquid-Handling LabDSL, Fuzzy Shear/Pipette-Tolerance IR & Certified Opentrons Lowering (#55) -/

/-- Closed integer interval `[lo, hi]` for exact scaled quantities (`nL` volumes, `s⁻¹` shear rates). -/
@[ext]
structure Interval where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

def Interval.wf (iv : Interval) : Prop := iv.lo ≤ iv.hi

def Interval.mem (x : Int) (iv : Interval) : Prop := iv.lo ≤ x ∧ x ≤ iv.hi

def Interval.subsetB (a b : Interval) : Bool :=
  decide (b.lo ≤ a.lo ∧ a.hi ≤ b.hi)

def Interval.add (a b : Interval) : Interval :=
  { lo := a.lo + b.lo, hi := a.hi + b.hi }

def Interval.sub (a b : Interval) : Interval :=
  { lo := a.lo - b.hi, hi := a.hi - b.lo }

theorem Interval.add_mem_sound {a b : Interval} {x y : Int}
    (hx : a.mem x) (hy : b.mem y) : (a.add b).mem (x + y) := by
  simp only [Interval.mem, Interval.add] at *
  omega

theorem Interval.sub_mem_sound {a b : Interval} {x y : Int}
    (hx : a.mem x) (hy : b.mem y) : (a.sub b).mem (x - y) := by
  simp only [Interval.mem, Interval.sub] at *
  omega

/-- Exact fixed-point trapezoidal fuzzy quantity `⟨suppLo, coreLo, coreHi, suppHi⟩`:
    - `[coreLo, coreHi]` (`α = 1000` permille) is the canonical `1`-cut core.
    - `[suppLo, suppHi]` (`α = 0` permille) is the full plausible `0`-cut support. -/
structure FuzzyVal where
  suppLo : Int
  coreLo : Int
  coreHi : Int
  suppHi : Int
  label  : String := "crisp"
  deriving DecidableEq, Repr

def FuzzyVal.wfB (q : FuzzyVal) : Bool :=
  decide (q.suppLo ≤ q.coreLo ∧ q.coreLo ≤ q.coreHi ∧ q.coreHi ≤ q.suppHi)

def FuzzyVal.crisp (v : Int) (lbl : String := "crisp") : FuzzyVal :=
  { suppLo := v, coreLo := v, coreHi := v, suppHi := v, label := lbl }

def FuzzyVal.withTol (v tol : Int) (lbl : String := "tol") : FuzzyVal :=
  let t := if 0 ≤ tol then tol else 0
  { suppLo := v - t, coreLo := v, coreHi := v, suppHi := v + t, label := lbl }

def FuzzyVal.coreInterval (q : FuzzyVal) : Interval :=
  { lo := q.coreLo, hi := q.coreHi }

def FuzzyVal.supportInterval (q : FuzzyVal) : Interval :=
  { lo := q.suppLo, hi := q.suppHi }

/-- Canonical defuzzification: lower-midpoint `(coreLo + coreHi) / 2` of the `1`-cut core. -/
def FuzzyVal.defuzzCore (q : FuzzyVal) : Int :=
  (q.coreLo + q.coreHi) / 2

/-- Outward-rounded conservative integer `α`-cut for `α ∈ [0, 1000]` permille. -/
def FuzzyVal.alphaCut (q : FuzzyVal) (alphaPermille : Nat) : Interval :=
  { lo := q.suppLo + ((q.coreLo - q.suppLo) * min (alphaPermille : Int) 1000) / 1000
    hi := q.suppHi - ((q.suppHi - q.coreHi) * min (alphaPermille : Int) 1000) / 1000 }

theorem FuzzyVal.alphaCut_zero (q : FuzzyVal) :
    q.alphaCut 0 = q.supportInterval := by
  have hm0 : min ((0 : Nat) : Int) 1000 = 0 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.supportInterval, hm0,
                     Int.mul_zero, Int.zero_ediv, Int.add_zero, Int.sub_zero]

theorem FuzzyVal.alphaCut_thousand (q : FuzzyVal) :
    q.alphaCut 1000 = q.coreInterval := by
  have h1 : ((q.coreLo - q.suppLo) * 1000) / 1000 = q.coreLo - q.suppLo :=
    Int.mul_ediv_cancel (q.coreLo - q.suppLo) (by decide)
  have h2 : ((q.suppHi - q.coreHi) * 1000) / 1000 = q.suppHi - q.coreHi :=
    Int.mul_ediv_cancel (q.suppHi - q.coreHi) (by decide)
  have hm : min ((1000 : Nat) : Int) 1000 = 1000 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.coreInterval, hm, h1, h2] <;> omega

/-- Antitone Nesting Theorem of `α`-cuts (`α₁ ≤ α₂ ⟹ [q]_{α₂} ⊆ [q]_{α₁}`). -/
theorem alphaCut_antitone (q : FuzzyVal) (hwf : q.wfB = true)
    {a1 a2 : Nat} (hle : a1 ≤ a2) :
    ∀ x : Int, (q.alphaCut a2).mem x → (q.alphaCut a1).mem x := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  intro x hx
  simp only [FuzzyVal.alphaCut, Interval.mem] at *
  have hmle : min (a1 : Int) 1000 ≤ min (a2 : Int) 1000 := by omega
  have hd1 : 0 ≤ q.coreLo - q.suppLo := by omega
  have hd2 : 0 ≤ q.suppHi - q.coreHi := by omega
  have hmul1 : (q.coreLo - q.suppLo) * min (a1 : Int) 1000 ≤
               (q.coreLo - q.suppLo) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd1
  have hmul2 : (q.suppHi - q.coreHi) * min (a1 : Int) 1000 ≤
               (q.suppHi - q.coreHi) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd2
  have hdiv1 : ((q.coreLo - q.suppLo) * min (a1 : Int) 1000) / 1000 ≤
               ((q.coreLo - q.suppLo) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul1
  have hdiv2 : ((q.suppHi - q.coreHi) * min (a1 : Int) 1000) / 1000 ≤
               ((q.suppHi - q.coreHi) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul2
  omega

theorem FuzzyVal.defuzzCore_mem_core (q : FuzzyVal) (hwf : q.wfB = true) :
    q.coreInterval.mem q.defuzzCore := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  simp only [FuzzyVal.coreInterval, FuzzyVal.defuzzCore, Interval.mem]
  omega

theorem FuzzyVal.defuzzCore_mem_support (q : FuzzyVal) (hwf : q.wfB = true) :
    q.supportInterval.mem q.defuzzCore := by
  have hcore := q.defuzzCore_mem_core hwf
  rw [← q.alphaCut_thousand] at hcore
  have h0 := alphaCut_antitone q hwf (a1 := 0) (a2 := 1000) (by decide) q.defuzzCore hcore
  rwa [q.alphaCut_zero] at h0

/-! ### Wet-lab liquid-handling fuzzy shear & stroke lexicon (`s⁻¹` shear rate and cycle counts) -/
namespace FuzzyLexicon

def gentlyMix : FuzzyVal :=
  { suppLo := 40, coreLo := 80, coreHi := 160, suppHi := 240, label := "~gently" }

def mixWell : FuzzyVal :=
  { suppLo := 180, coreLo := 300, coreHi := 500, suppHi := 750, label := "~mixWell" }

def vigorouslyMix : FuzzyVal :=
  { suppLo := 800, coreLo := 1200, coreHi := 1800, suppHi := 2500, label := "~vigorously" }

def standardStrokes : FuzzyVal :=
  { suppLo := 3, coreLo := 5, coreHi := 5, suppHi := 8, label := "~standardStrokes" }

def thoroughStrokes : FuzzyVal :=
  { suppLo := 5, coreLo := 8, coreHi := 10, suppHi := 12, label := "~thoroughStrokes" }

end FuzzyLexicon

/-- Biological and rheological cargo shear sensitivity classes. -/
inductive CargoFragility where
  | robustBuffer
  | viscousGlycerol
  | proteinComplex
  | fragileGenomicOrCell
  deriving DecidableEq, Repr

/-- Maximum safe pipette shear rate (`s⁻¹`) before macromolecular shearing, cell lysis, or cavitation. -/
def CargoFragility.maxShear : CargoFragility → Int
  | .robustBuffer         => 3000
  | .viscousGlycerol      => 900
  | .proteinComplex       => 600
  | .fragileGenomicOrCell => 350

/-- Deck well specification in nanoliters (`1 uL = 1000 nL`). -/
structure FuzzyLiquidWellSpec where
  wellId    : Nat
  name      : String
  initVolNl : Int
  deadVolNl : Int
  capVolNl  : Int
  fragility : CargoFragility := .robustBuffer
  deriving DecidableEq, Repr

/-- Abstract `α`-cut well volume envelope state. -/
structure FuzzyLiquidWellState where
  volNl     : Interval
  deadVolNl : Int
  capVolNl  : Int
  fragility : CargoFragility
  deriving DecidableEq, Repr

def initFuzzyLiquidWell (w : FuzzyLiquidWellSpec) : FuzzyLiquidWellState :=
  { volNl     := { lo := w.initVolNl, hi := w.initVolNl }
    deadVolNl := w.deadVolNl
    capVolNl  := w.capVolNl
    fragility := w.fragility }

/-- L1 fuzzy liquid-handling primitives (`aspirate`, `dispense`, `mix`, `distribute`). -/
inductive FuzzyPipetteStep where
  | aspirate (src : Nat) (volNl : FuzzyVal) (pipTolNl : Int := 0)
             (shearRate : FuzzyVal := FuzzyLexicon.gentlyMix)
  | dispense (dst : Nat) (volNl : FuzzyVal) (pipTolNl : Int := 0)
             (shearRate : FuzzyVal := FuzzyLexicon.gentlyMix)
  | mix (wellId : Nat) (volNl : FuzzyVal) (shearRate : FuzzyVal) (strokes : FuzzyVal)
  | distribute (src : Nat) (dsts : List Nat) (volNl : FuzzyVal) (dispVolNl : FuzzyVal)
               (pipTolNl : Int := 0)
  deriving DecidableEq, Repr

/-- Complete fuzzy liquid-handling program with effective tip-stroke capacity (`nL`). -/
structure FuzzyLiquidProgram where
  name        : String
  effTipCapNl : Int := 300000
  wells       : List FuzzyLiquidWellSpec
  steps       : List FuzzyPipetteStep
  deriving DecidableEq, Repr

/-- Certified deterministic Opentrons commands lowered from verified `FuzzyLiquidIR`. -/
inductive CertifiedOpentronsCmd where
  | opAspirate (src : Nat) (volNl : Int) (maxShearSInv : Int)
  | opDispense (dst : Nat) (volNl : Int) (maxShearSInv : Int)
  | opMix (wellId : Nat) (volNl : Int) (shearRateSInv : Int) (reps : Int)
  | opDistribute (src : Nat) (dsts : List Nat) (volNl : Int) (dispVolNl : Int)
  deriving DecidableEq, Repr

/-- Abstract pipette & deck state threaded during `α`-cut verification. -/
structure FuzzyPipetteExecState where
  effTipCapNl : Int
  tipVolNl    : Interval
  wells       : List (Nat × FuzzyLiquidWellState)
  deriving DecidableEq, Repr

def lookupFuzzyWell (st : List (Nat × FuzzyLiquidWellState)) (wid : Nat) :
    Option FuzzyLiquidWellState :=
  (st.find? (fun p => p.1 == wid)).map Prod.snd

def updateFuzzyWell (st : List (Nat × FuzzyLiquidWellState)) (wid : Nat)
    (ws : FuzzyLiquidWellState) : List (Nat × FuzzyLiquidWellState) :=
  st.map (fun p => if p.1 == wid then (wid, ws) else p)

private theorem ceilDiv_antitone_right (n : Nat) {b1 b2 : Nat}
    (hb1 : 0 < b1) (hle : b1 ≤ b2) :
    ceilDiv n b2 ≤ ceilDiv n b1 := by
  unfold ceilDiv
  have hb2 : 0 < b2 := by omega
  by_cases hn : n = 0
  · subst hn
    have h1 : (0 + b2 - 1) / b2 = 0 := Nat.div_eq_of_lt (by omega)
    have h2 : (0 + b1 - 1) / b1 = 0 := Nat.div_eq_of_lt (by omega)
    omega
  · have hrem := Nat.lt_div_mul_add hb1 (a := n + b1 - 1)
    have hq1_ge_n : n ≤ ((n + b1 - 1) / b1) * b1 := by omega
    have hq1_mul : ((n + b1 - 1) / b1) * b1 ≤ ((n + b1 - 1) / b1) * b2 :=
      Nat.mul_le_mul_left ((n + b1 - 1) / b1) hle
    have hlt_mul : n + b2 - 1 < (((n + b1 - 1) / b1) + 1) * b2 := by
      rw [Nat.succ_mul]
      omega
    have hdiv_lt : (n + b2 - 1) / b2 < ((n + b1 - 1) / b1) + 1 :=
      (Nat.div_lt_iff_lt_mul hb2).mpr hlt_mul
    omega

private theorem distributeBatchSize_antitone {effMax v1 v2 d1 d2 : Nat}
    (hv1 : 0 < v1) (hv : v1 ≤ v2) (hd : d1 ≤ d2) :
    distributeBatchSize effMax v2 d2 ≤ distributeBatchSize effMax v1 d1 := by
  unfold distributeBatchSize
  have hsub : effMax - d2 ≤ effMax - d1 := by omega
  have hdiv1 : (effMax - d2) / v2 ≤ (effMax - d2) / v1 :=
    Nat.div_le_div_left hv hv1
  have hdiv2 : (effMax - d2) / v1 ≤ (effMax - d1) / v1 :=
    Nat.div_le_div_right hsub
  omega

theorem distributeChunks_mono_vol_disp (effMax : Nat) {v1 v2 d1 d2 : Nat} (nDst : Nat)
    (hv1 : 0 < v1) (hv : v1 ≤ v2) (hd : d1 ≤ d2) :
    distributeChunks effMax v1 d1 nDst ≤ distributeChunks effMax v2 d2 nDst := by
  unfold distributeChunks
  split
  · exact Nat.le_refl 0
  · exact ceilDiv_antitone_right nDst
      (distributeBatchSize_pos effMax v2 d2)
      (distributeBatchSize_antitone hv1 hv hd)

/-- Evaluate worst-case `α`-cut source reservoir depletion for multi-dispense `distribute`. -/
def evalFuzzyDistributeSource (alphaPermille : Nat) (effTipCapNl : Int)
    (wsSrc : FuzzyLiquidWellState) (src nDst : Nat)
    (volNl dispVolNl : FuzzyVal) (pipTolNl : Int) :
    Except String FuzzyLiquidWellState :=
  if !volNl.wfB || !dispVolNl.wfB then
    .error s!"malformed fuzzy trapezoid on distribute(src={src})"
  else if nDst == 0 then
    .error s!"distribute(src={src}) requires at least one destination well"
  else
    let tol := max 0 pipTolNl
    let vIv := volNl.alphaCut alphaPermille
    let dIv := dispVolNl.alphaCut alphaPermille
    let effVol : Interval := { lo := vIv.lo - tol, hi := vIv.hi + tol }
    if effVol.lo ≤ 0 then
      .error s!"non-positive distribute lower volume {effVol.lo} nL on well {src} ({volNl.label})"
    else if dIv.lo < 0 then
      .error s!"negative distribute disposal reserve {dIv.lo} nL on well {src} ({dispVolNl.label})"
    else if effVol.hi + dIv.hi > effTipCapNl then
      .error s!"distribute stroke + disposal ({effVol.hi + dIv.hi} nL) exceeds tip cap {effTipCapNl} nL"
    else
      let maxChunks := distributeChunks effTipCapNl.toNat effVol.hi.toNat dIv.hi.toNat nDst
      let minTotalAsp : Int := (nDst : Int) * effVol.lo + dIv.lo
      let maxTotalAsp : Int := (nDst : Int) * effVol.hi + (maxChunks : Int) * dIv.hi
      let aspIv : Interval := { lo := minTotalAsp, hi := maxTotalAsp }
      let newSrcVol := wsSrc.volNl.sub aspIv
      if newSrcVol.lo < wsSrc.deadVolNl then
        .error s!"distribute dead-volume underflow on well {src} at α={alphaPermille}‰: min remaining {newSrcVol.lo} nL < deadVol {wsSrc.deadVolNl} nL"
      else
        .ok { wsSrc with volNl := newSrcVol }

/-- Apply per-destination `α`-cut volume addition across `dsts` for `distribute`. -/
def applyDistributeDests (alphaPermille : Nat) (effVol : Interval) (src : Nat)
    (wells : List (Nat × FuzzyLiquidWellState)) :
    List Nat → Except String (List (Nat × FuzzyLiquidWellState))
  | [] => .ok wells
  | dst :: rest =>
    if dst == src then
      .error s!"distribute self-target well {dst} is disallowed"
    else
      match lookupFuzzyWell wells dst with
      | none => .error s!"undeclared distribute destination well {dst}"
      | some wsDst =>
        let newDstVol := wsDst.volNl.add effVol
        if newDstVol.hi > wsDst.capVolNl then
          .error s!"distribute overflow on well {dst} at α={alphaPermille}‰: max {newDstVol.hi} nL > cap {wsDst.capVolNl} nL"
        else
          let wells' := updateFuzzyWell wells dst { wsDst with volNl := newDstVol }
          applyDistributeDests alphaPermille effVol src wells' rest

/-- Pure `mix` validator checking shear ceiling, stroke count, tip cap, and well liquid level. -/
def evalFuzzyMix (alphaPermille : Nat) (effTipCapNl : Int)
    (ws : FuzzyLiquidWellState) (wid : Nat)
    (volNl shearRate strokes : FuzzyVal) : Except String Unit :=
  if !volNl.wfB || !shearRate.wfB || !strokes.wfB then
    .error s!"malformed fuzzy trapezoid on mix(well={wid})"
  else
    let volIv := volNl.alphaCut alphaPermille
    let shearIv := shearRate.alphaCut alphaPermille
    let strokeIv := strokes.alphaCut alphaPermille
    if shearIv.hi > ws.fragility.maxShear then
      .error s!"shear damage on well {wid} at α={alphaPermille}‰ ({shearRate.label}): max shear {shearIv.hi} s⁻¹ > cargo limit {ws.fragility.maxShear} s⁻¹"
    else if volIv.lo ≤ 0 || volIv.hi > effTipCapNl then
      .error s!"mix volume {volIv.lo}..{volIv.hi} nL out of tip range (0, {effTipCapNl}] on well {wid}"
    else if volIv.hi > ws.volNl.lo then
      .error s!"mix volume {volIv.hi} nL exceeds minimum well liquid {ws.volNl.lo} nL on well {wid}"
    else if strokeIv.lo < 3 then
      .error s!"insufficient mix homogenization strokes {strokeIv.lo} < 3 on well {wid} ({strokes.label})"
    else
      .ok ()

/-- Single-step `α`-cut abstract interpreter for `FuzzyPipetteStep`. -/
def stepFuzzyLiquidAtAlpha (alphaPermille : Nat) (st : FuzzyPipetteExecState)
    (step : FuzzyPipetteStep) : Except String FuzzyPipetteExecState := do
  match step with
  | .aspirate src volNl pipTolNl shearRate =>
    if !volNl.wfB || !shearRate.wfB then
      throw s!"malformed fuzzy trapezoid on aspirate(well={src})"
    let some wsSrc := lookupFuzzyWell st.wells src | throw s!"undeclared source well {src}"
    let tol := max 0 pipTolNl
    let baseIv := volNl.alphaCut alphaPermille
    let effIv : Interval := { lo := baseIv.lo - tol, hi := baseIv.hi + tol }
    let shearIv := shearRate.alphaCut alphaPermille
    if effIv.lo ≤ 0 then
      throw s!"non-positive aspirate lower bound {effIv.lo} nL on well {src}"
    if shearIv.hi > wsSrc.fragility.maxShear then
      throw s!"aspirate shear {shearIv.hi} s⁻¹ exceeds cargo limit {wsSrc.fragility.maxShear} s⁻¹ on well {src}"
    let nextTip := st.tipVolNl.add effIv
    if nextTip.hi > st.effTipCapNl then
      throw s!"tip capacity overflow on aspirate(well={src}): max tip {nextTip.hi} nL > cap {st.effTipCapNl} nL"
    let nextSrcVol := wsSrc.volNl.sub effIv
    if nextSrcVol.lo < wsSrc.deadVolNl then
      throw s!"source dead-volume underflow on aspirate(well={src}) at α={alphaPermille}‰: min {nextSrcVol.lo} nL < deadVol {wsSrc.deadVolNl} nL"
    pure { st with tipVolNl := nextTip,
                   wells := updateFuzzyWell st.wells src { wsSrc with volNl := nextSrcVol } }

  | .dispense dst volNl pipTolNl shearRate =>
    if !volNl.wfB || !shearRate.wfB then
      throw s!"malformed fuzzy trapezoid on dispense(well={dst})"
    let some wsDst := lookupFuzzyWell st.wells dst | throw s!"undeclared dest well {dst}"
    let tol := max 0 pipTolNl
    let baseIv := volNl.alphaCut alphaPermille
    let effIv : Interval := { lo := baseIv.lo - tol, hi := baseIv.hi + tol }
    let shearIv := shearRate.alphaCut alphaPermille
    if effIv.lo ≤ 0 then
      throw s!"non-positive dispense lower bound {effIv.lo} nL on well {dst}"
    if shearIv.hi > wsDst.fragility.maxShear then
      throw s!"dispense shear {shearIv.hi} s⁻¹ exceeds cargo limit {wsDst.fragility.maxShear} s⁻¹ on well {dst}"
    if effIv.lo > st.tipVolNl.lo then
      throw s!"tip volume underflow on dispense(well={dst}): min dispense {effIv.lo} nL > min mounted tip liquid {st.tipVolNl.lo} nL"
    let nextDstVol := wsDst.volNl.add effIv
    if nextDstVol.hi > wsDst.capVolNl then
      throw s!"dest capacity overflow on dispense(well={dst}) at α={alphaPermille}‰: max {nextDstVol.hi} nL > cap {wsDst.capVolNl} nL"
    let rawTip := st.tipVolNl.sub effIv
    let clampedTip : Interval := { lo := max 0 rawTip.lo, hi := max 0 rawTip.hi }
    pure { st with tipVolNl := clampedTip,
                   wells := updateFuzzyWell st.wells dst { wsDst with volNl := nextDstVol } }

  | .mix wid volNl shearRate strokes =>
    let some ws := lookupFuzzyWell st.wells wid | throw s!"undeclared well {wid}"
    evalFuzzyMix alphaPermille st.effTipCapNl ws wid volNl shearRate strokes
    pure st

  | .distribute src dsts volNl dispVolNl pipTolNl =>
    if st.tipVolNl.hi > 0 then
      throw s!"distribute(src={src}) requires an empty tip before multi-aspirate (current max tip {st.tipVolNl.hi} nL)"
    let some wsSrc := lookupFuzzyWell st.wells src | throw s!"undeclared source well {src}"
    let wsSrc' ← evalFuzzyDistributeSource alphaPermille st.effTipCapNl wsSrc src dsts.length volNl dispVolNl pipTolNl
    let tol := max 0 pipTolNl
    let vIv := volNl.alphaCut alphaPermille
    let effVol : Interval := { lo := vIv.lo - tol, hi := vIv.hi + tol }
    let wells1 := updateFuzzyWell st.wells src wsSrc'
    let wells2 ← applyDistributeDests alphaPermille effVol src wells1 dsts
    pure { st with wells := wells2 }

/-- Run an entire `FuzzyLiquidProgram` at confidence level `alphaPermille ∈ [0, 1000]`. -/
def runFuzzyLiquidAtAlpha (alphaPermille : Nat) (prog : FuzzyLiquidProgram) :
    Except String FuzzyPipetteExecState := do
  if prog.effTipCapNl ≤ 0 then
    throw s!"invalid tip capacity {prog.effTipCapNl} nL"
  for w in prog.wells do
    if !(0 ≤ w.deadVolNl && w.deadVolNl ≤ w.initVolNl && w.initVolNl ≤ w.capVolNl) then
      throw s!"invalid initial well bounds on {w.name}"
  let initSt : FuzzyPipetteExecState :=
    { effTipCapNl := prog.effTipCapNl
      tipVolNl    := { lo := 0, hi := 0 }
      wells       := prog.wells.map (fun w => (w.wellId, initFuzzyLiquidWell w)) }
  prog.steps.foldlM (stepFuzzyLiquidAtAlpha alphaPermille) initSt

/-! ### Dual Possibility (`Π`) / Necessity (`N`) Verification, Core Auto-Narrowing & Certified Lowering -/

inductive FuzzyLiquidVerdict where
  | necessarilySafe (cmds : List CertifiedOpentronsCmd)
  | coreSafeNeedsNarrowing (tailHazard : String) (narrowedCmds : List CertifiedOpentronsCmd)
  | necessarilyUnsafe (reason : String)
  deriving DecidableEq, Repr

def clampFuzzyValToCore (q : FuzzyVal) : FuzzyVal :=
  { suppLo := q.coreLo, coreLo := q.coreLo, coreHi := q.coreHi, suppHi := q.coreHi,
    label := q.label ++ "[core]" }

def narrowPipetteStepToCore : FuzzyPipetteStep → FuzzyPipetteStep
  | .aspirate src v tol sh =>
      .aspirate src (clampFuzzyValToCore v) tol (clampFuzzyValToCore sh)
  | .dispense dst v tol sh =>
      .dispense dst (clampFuzzyValToCore v) tol (clampFuzzyValToCore sh)
  | .mix wid v sh st =>
      .mix wid (clampFuzzyValToCore v) (clampFuzzyValToCore sh) (clampFuzzyValToCore st)
  | .distribute src dsts v d tol =>
      .distribute src dsts (clampFuzzyValToCore v) (clampFuzzyValToCore d) tol

def narrowLiquidProgramToCore (prog : FuzzyLiquidProgram) : FuzzyLiquidProgram :=
  { prog with name  := prog.name ++ " [Core-Narrowed]",
              steps := prog.steps.map narrowPipetteStepToCore }

def lowerPipetteStepToOpentrons : FuzzyPipetteStep → CertifiedOpentronsCmd
  | .aspirate src v _ sh        => .opAspirate src v.defuzzCore sh.suppHi
  | .dispense dst v _ sh        => .opDispense dst v.defuzzCore sh.suppHi
  | .mix wid v sh st            => .opMix wid v.defuzzCore sh.defuzzCore st.defuzzCore
  | .distribute src dsts v d _  => .opDistribute src dsts v.defuzzCore d.defuzzCore

def lowerFuzzyLiquidProgram (prog : FuzzyLiquidProgram) : List CertifiedOpentronsCmd :=
  prog.steps.map lowerPipetteStepToOpentrons

def compileFuzzyLiquidIR (prog : FuzzyLiquidProgram) : FuzzyLiquidVerdict :=
  match runFuzzyLiquidAtAlpha 0 prog with
  | .ok _ =>
      .necessarilySafe (lowerFuzzyLiquidProgram prog)
  | .error supportErr =>
      let narrowed := narrowLiquidProgramToCore prog
      match runFuzzyLiquidAtAlpha 0 narrowed with
      | .ok _ => .coreSafeNeedsNarrowing supportErr (lowerFuzzyLiquidProgram narrowed)
      | .error coreErr => .necessarilyUnsafe coreErr

/-! ### Machine-Checked Soundness Theorems for `FuzzyLiquidIR` -/

/-- Multi-Dispense `distribute` Disposal Reserve Soundness under `α`-Cut & Pipette Tolerances:
    For ANY concrete nominal per-well volume `vNom ∈ [volNl]_α`, concrete pipette error
    `|deltaPip| ≤ pipTolNl`, and concrete per-chunk disposal reserve `dAct ∈ [dispVolNl]_α`,
    if `evalFuzzyDistributeSource` succeeds, then the exact Opentrons multi-chunk aspirated
    total `distributeTotalAspirated` never underflows `wsSrc.deadVolNl` and stays enclosed
    inside the post-step abstract source interval `wsSrc'.volNl`! -/
theorem fuzzy_distribute_reserve_sound
    (alpha : Nat) (effTipCapNl : Int)
    (wsSrc wsSrc' : FuzzyLiquidWellState) (src nDst : Nat)
    (volNl dispVolNl : FuzzyVal) (pipTolNl : Int)
    (_hcapPos : 0 < effTipCapNl)
    (hpipNonneg : 0 ≤ pipTolNl)
    (hok : evalFuzzyDistributeSource alpha effTipCapNl wsSrc src nDst volNl dispVolNl pipTolNl = .ok wsSrc')
    {srcConcrete vNom deltaPip dAct : Int}
    (hsrc : wsSrc.volNl.mem srcConcrete)
    (hv : (volNl.alphaCut alpha).mem vNom)
    (hdelta : -pipTolNl ≤ deltaPip ∧ deltaPip ≤ pipTolNl)
    (hd : (dispVolNl.alphaCut alpha).mem dAct) :
    let vActNat := (vNom + deltaPip).toNat
    let dActNat := dAct.toNat
    let totalAsp := (distributeTotalAspirated effTipCapNl.toNat vActNat dActNat nDst : Int)
    wsSrc.deadVolNl ≤ srcConcrete - totalAsp ∧
    wsSrc'.volNl.mem (srcConcrete - totalAsp) ∧
    (vNom + deltaPip) + dAct ≤ effTipCapNl := by
  unfold evalFuzzyDistributeSource at hok
  dsimp only [] at hok
  split at hok
  · contradiction
  · split at hok
    · contradiction
    · split at hok
      · contradiction
      · split at hok
        · contradiction
        · split at hok
          · contradiction
          · split at hok
            · contradiction
            · rename_i hwf hne hpos hdneg hfit hdead
              injection hok with hws
              subst hws
              simp only [Interval.mem, Interval.sub] at *
              have htol : max 0 pipTolNl = pipTolNl := by omega
              rw [htol] at hpos hfit hdead ⊢
              have hnDstPos : 0 < nDst := by
                cases nDst with
                | zero => simp at hne
                | succ k => omega
              have hvActPos : 0 < vNom + deltaPip := by omega
              have hdActNonneg : 0 ≤ dAct := by omega
              have hvHiPos : 0 < (volNl.alphaCut alpha).hi + pipTolNl := by omega
              have hdHiNonneg : 0 ≤ (dispVolNl.alphaCut alpha).hi := by omega
              have hvNatPos : 0 < (vNom + deltaPip).toNat := by omega
              have hvNatLe : (vNom + deltaPip).toNat ≤ ((volNl.alphaCut alpha).hi + pipTolNl).toNat := by omega
              have hdNatLe : dAct.toNat ≤ (dispVolNl.alphaCut alpha).hi.toNat := by omega
              have hchunksLe :
                  distributeChunks effTipCapNl.toNat (vNom + deltaPip).toNat dAct.toNat nDst ≤
                  distributeChunks effTipCapNl.toNat ((volNl.alphaCut alpha).hi + pipTolNl).toNat
                    (dispVolNl.alphaCut alpha).hi.toNat nDst :=
                distributeChunks_mono_vol_disp effTipCapNl.toNat nDst hvNatPos hvNatLe hdNatLe
              have htotGe :
                  nDst * (vNom + deltaPip).toNat + dAct.toNat ≤
                  distributeTotalAspirated effTipCapNl.toNat (vNom + deltaPip).toNat dAct.toNat nDst :=
                single_reserve_le_distributeTotalAspirated effTipCapNl.toNat
                  (vNom + deltaPip).toNat dAct.toNat nDst hnDstPos
              have htotLeNat :
                  distributeTotalAspirated effTipCapNl.toNat (vNom + deltaPip).toNat dAct.toNat nDst ≤
                  nDst * ((volNl.alphaCut alpha).hi + pipTolNl).toNat +
                  distributeChunks effTipCapNl.toNat ((volNl.alphaCut alpha).hi + pipTolNl).toNat
                    (dispVolNl.alphaCut alpha).hi.toNat nDst *
                    (dispVolNl.alphaCut alpha).hi.toNat := by
                unfold distributeTotalAspirated
                have hm1 : nDst * (vNom + deltaPip).toNat ≤
                           nDst * ((volNl.alphaCut alpha).hi + pipTolNl).toNat :=
                  Nat.mul_le_mul_left nDst hvNatLe
                have hm2 : distributeChunks effTipCapNl.toNat (vNom + deltaPip).toNat dAct.toNat nDst * dAct.toNat ≤
                           distributeChunks effTipCapNl.toNat ((volNl.alphaCut alpha).hi + pipTolNl).toNat
                             (dispVolNl.alphaCut alpha).hi.toNat nDst *
                             (dispVolNl.alphaCut alpha).hi.toNat :=
                  Nat.mul_le_mul hchunksLe hdNatLe
                omega
              have hcastLo :
                  (nDst : Int) * ((volNl.alphaCut alpha).lo - pipTolNl) + (dispVolNl.alphaCut alpha).lo ≤
                  ((nDst * (vNom + deltaPip).toNat + dAct.toNat : Nat) : Int) := by
                have hvEq : ((vNom + deltaPip).toNat : Int) = vNom + deltaPip :=
                  Int.toNat_of_nonneg (by omega)
                have hdEq : (dAct.toNat : Int) = dAct := Int.toNat_of_nonneg hdActNonneg
                rw [Int.natCast_add, Int.natCast_mul, hvEq, hdEq]
                have hmulLo : (nDst : Int) * ((volNl.alphaCut alpha).lo - pipTolNl) ≤
                              (nDst : Int) * (vNom + deltaPip) :=
                  Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
                omega
              have hcastHi :
                  ((nDst * ((volNl.alphaCut alpha).hi + pipTolNl).toNat +
                    distributeChunks effTipCapNl.toNat ((volNl.alphaCut alpha).hi + pipTolNl).toNat
                      (dispVolNl.alphaCut alpha).hi.toNat nDst *
                      (dispVolNl.alphaCut alpha).hi.toNat : Nat) : Int) =
                  (nDst : Int) * ((volNl.alphaCut alpha).hi + pipTolNl) +
                  (distributeChunks effTipCapNl.toNat ((volNl.alphaCut alpha).hi + pipTolNl).toNat
                    (dispVolNl.alphaCut alpha).hi.toNat nDst : Int) *
                    (dispVolNl.alphaCut alpha).hi := by
                have hvHiEq : (((volNl.alphaCut alpha).hi + pipTolNl).toNat : Int) =
                              (volNl.alphaCut alpha).hi + pipTolNl :=
                  Int.toNat_of_nonneg (by omega)
                have hdHiEq : ((dispVolNl.alphaCut alpha).hi.toNat : Int) =
                              (dispVolNl.alphaCut alpha).hi :=
                  Int.toNat_of_nonneg hdHiNonneg
                rw [Int.natCast_add, Int.natCast_mul, Int.natCast_mul, hvHiEq, hdHiEq]
              have htotGeInt :
                  ((nDst * (vNom + deltaPip).toNat + dAct.toNat : Nat) : Int) ≤
                  (distributeTotalAspirated effTipCapNl.toNat (vNom + deltaPip).toNat dAct.toNat nDst : Int) :=
                Int.ofNat_le.mpr htotGe
              have htotLeInt :
                  (distributeTotalAspirated effTipCapNl.toNat (vNom + deltaPip).toNat dAct.toNat nDst : Int) ≤
                  (nDst : Int) * ((volNl.alphaCut alpha).hi + pipTolNl) +
                  (distributeChunks effTipCapNl.toNat ((volNl.alphaCut alpha).hi + pipTolNl).toNat
                    (dispVolNl.alphaCut alpha).hi.toNat nDst : Int) *
                    (dispVolNl.alphaCut alpha).hi := by
                rw [← hcastHi]
                exact Int.ofNat_le.mpr htotLeNat
              omega

/-- Fragile Cargo Shear-Damage Denial Theorem:
    Whenever a `mix` operation applies an `α`-cut upper shear rate exceeding the well cargo's
    `maxShear` ceiling (e.g., `~vigorously` on `fragileGenomicOrCell`), `evalFuzzyMix` and
    `stepFuzzyLiquidAtAlpha` unconditionally reject the step. -/
theorem fragile_shear_denied
    (alpha : Nat) (st : FuzzyPipetteExecState)
    (wid : Nat) (ws : FuzzyLiquidWellState)
    (volNl shearRate strokes : FuzzyVal)
    (hlookup : lookupFuzzyWell st.wells wid = some ws)
    (hshear : ws.fragility.maxShear < (shearRate.alphaCut alpha).hi) :
    (stepFuzzyLiquidAtAlpha alpha st (.mix wid volNl shearRate strokes)).isOk = false := by
  unfold stepFuzzyLiquidAtAlpha
  simp only [hlookup, Bind.bind, Except.bind]
  cases hmix : evalFuzzyMix alpha st.effTipCapNl ws wid volNl shearRate strokes with
  | error _ => rfl
  | ok _ =>
    unfold evalFuzzyMix at hmix
    have hcond : (shearRate.alphaCut alpha).hi > ws.fragility.maxShear := hshear
    simp only [hcond, ↓reduceIte] at hmix
    split at hmix <;> contradiction

/-- Certified Narrowing & Lowering Soundness Theorem:
    1. If `compileFuzzyLiquidIR` returns `.necessarilySafe cmds`, the unnarrowed `0`-cut support
       abstract interpreter succeeded and `cmds = lowerFuzzyLiquidProgram prog`.
    2. If `compileFuzzyLiquidIR` returns `.coreSafeNeedsNarrowing err cmds`, the core-narrowed
       program provably passes `0`-cut support verification (`N(Safe) = 1` on the narrowed
       envelope!) and `cmds = lowerFuzzyLiquidProgram (narrowLiquidProgramToCore prog)`. -/
theorem narrowed_liquid_ir_sound (prog : FuzzyLiquidProgram) :
    (∀ cmds, compileFuzzyLiquidIR prog = .necessarilySafe cmds →
      (∃ stEnd, runFuzzyLiquidAtAlpha 0 prog = .ok stEnd) ∧
      cmds = lowerFuzzyLiquidProgram prog) ∧
    (∀ err cmds, compileFuzzyLiquidIR prog = .coreSafeNeedsNarrowing err cmds →
      (∃ stEnd, runFuzzyLiquidAtAlpha 0 (narrowLiquidProgramToCore prog) = .ok stEnd) ∧
      cmds = lowerFuzzyLiquidProgram (narrowLiquidProgramToCore prog)) := by
  constructor
  · intro cmds hok
    unfold compileFuzzyLiquidIR at hok
    cases hrun : runFuzzyLiquidAtAlpha 0 prog with
    | ok stEnd =>
      rw [hrun] at hok
      injection hok with hcmds
      exact ⟨⟨stEnd, rfl⟩, hcmds.symm⟩
    | error e =>
      rw [hrun] at hok
      dsimp only [] at hok
      cases hnar : runFuzzyLiquidAtAlpha 0 (narrowLiquidProgramToCore prog) <;>
        (rw [hnar] at hok; contradiction)
  · intro err cmds hnarOk
    unfold compileFuzzyLiquidIR at hnarOk
    cases hrun : runFuzzyLiquidAtAlpha 0 prog with
    | ok stEnd =>
      rw [hrun] at hnarOk
      contradiction
    | error e =>
      rw [hrun] at hnarOk
      dsimp only [] at hnarOk
      cases hnar : runFuzzyLiquidAtAlpha 0 (narrowLiquidProgramToCore prog) with
      | ok stNar =>
        rw [hnar] at hnarOk
        injection hnarOk with _ hcmds
        exact ⟨⟨stNar, rfl⟩, hcmds.symm⟩
      | error e2 =>
        rw [hnar] at hnarOk
        contradiction

/-! ### Embedded Lean 4 `stepbot_protocol` DSL (`declare_syntax_cat` + `macro_rules`) -/

declare_syntax_cat sb_fqty
syntax "crisp(" term ")"                                   : sb_fqty
syntax "tol(" term:max "+-" term:max ")"                   : sb_fqty
syntax "trap(" term "," term "," term "," term ";" str ")" : sb_fqty
syntax "~" ident                                           : sb_fqty

syntax "sbfqty%" sb_fqty : term

macro_rules
  | `(sbfqty% crisp($e))      => `(FuzzyVal.crisp $e)
  | `(sbfqty% tol($v +- $t))  => `(FuzzyVal.withTol $v $t)
  | `(sbfqty% trap($a, $b, $c, $d; $lbl)) =>
      `({ suppLo := $a, coreLo := $b, coreHi := $c, suppHi := $d, label := $lbl : FuzzyVal })
  | `(sbfqty% ~gently)          => `(FuzzyLexicon.gentlyMix)
  | `(sbfqty% ~mixWell)         => `(FuzzyLexicon.mixWell)
  | `(sbfqty% ~vigorously)      => `(FuzzyLexicon.vigorouslyMix)
  | `(sbfqty% ~standardStrokes) => `(FuzzyLexicon.standardStrokes)
  | `(sbfqty% ~thoroughStrokes) => `(FuzzyLexicon.thoroughStrokes)

declare_syntax_cat sb_fstep
syntax "aspirate_well" term:max "vol" sb_fqty "pipTol" term:max "shear" sb_fqty : sb_fstep
syntax "dispense_well" term:max "vol" sb_fqty "pipTol" term:max "shear" sb_fqty : sb_fstep
syntax "mix_well" term:max "vol" sb_fqty "shear" sb_fqty "strokes" sb_fqty : sb_fstep
syntax "distribute_well" term:max "to" "[" term,* "]" "vol" sb_fqty "disposal" sb_fqty "pipTol" term:max : sb_fstep

syntax "sbfstep%" sb_fstep : term

macro_rules
  | `(sbfstep% aspirate_well $s vol $v:sb_fqty pipTol $tol shear $sh:sb_fqty) =>
      `(FuzzyPipetteStep.aspirate $s (sbfqty% $v) $tol (sbfqty% $sh))
  | `(sbfstep% dispense_well $d vol $v:sb_fqty pipTol $tol shear $sh:sb_fqty) =>
      `(FuzzyPipetteStep.dispense $d (sbfqty% $v) $tol (sbfqty% $sh))
  | `(sbfstep% mix_well $w vol $v:sb_fqty shear $sh:sb_fqty strokes $st:sb_fqty) =>
      `(FuzzyPipetteStep.mix $w (sbfqty% $v) (sbfqty% $sh) (sbfqty% $st))
  | `(sbfstep% distribute_well $s to [ $[$ds],* ] vol $v:sb_fqty disposal $disp:sb_fqty pipTol $tol) =>
      `(FuzzyPipetteStep.distribute $s [ $[$ds],* ] (sbfqty% $v) (sbfqty% $disp) $tol)

macro "stepbot_protocol " nm:str " tip_cap " cap:term:max
      " with_wells " "[" ws:term,* "]"
      " do_pipette " "[" ss:sb_fstep,* "]" : term =>
  `({ name := $nm, effTipCapNl := $cap,
      wells := [ $[$ws],* ],
      steps := [ $[sbfstep% $ss],* ] : FuzzyLiquidProgram })

/-! ### `FuzzyLiquidIR` Compile-Time `#guard` Witnesses -/

def sampleSafeCellPlating : FuzzyLiquidProgram :=
  stepbot_protocol "Safe_Gentle_Cell_Plating" tip_cap 300000
    with_wells [
      { wellId := 0, name := "cell_suspension_src", initVolNl := 1200000, deadVolNl := 150000,
        capVolNl := 2000000, fragility := .fragileGenomicOrCell },
      { wellId := 1, name := "assay_A1", initVolNl := 50000, deadVolNl := 10000,
        capVolNl := 360000, fragility := .fragileGenomicOrCell },
      { wellId := 2, name := "assay_A2", initVolNl := 50000, deadVolNl := 10000,
        capVolNl := 360000, fragility := .fragileGenomicOrCell },
      { wellId := 3, name := "assay_A3", initVolNl := 50000, deadVolNl := 10000,
        capVolNl := 360000, fragility := .fragileGenomicOrCell }
    ]
    do_pipette [
      distribute_well 0 to [1, 2, 3] vol tol(100000 +- 2000) disposal crisp(20000) pipTol 1500,
      aspirate_well 0 vol crisp(80000) pipTol 1000 shear ~gently,
      dispense_well 1 vol crisp(75000) pipTol 1000 shear ~gently,
      mix_well 1 vol crisp(100000) shear ~gently strokes ~standardStrokes
    ]

/-- `Π = 1, N < 1` witness: wide disposal reserve `trap(10000, 15000, 20000, 80000)` is core-safe
    (3 * 101.5 uL + 2 * 20 uL = 344.5 uL <= 380 uL usable source),
    but its `0`-cut upper tail (80 uL disposal -> 3 chunks * 80 uL = 240 uL disposal -> 544.5 uL > 380 uL)
    underflows dead volume and triggers automatic `1`-cut core narrowing! -/
def sampleTailUnderflowDistribute : FuzzyLiquidProgram :=
  stepbot_protocol "Tail_Disposal_Underflow_Needs_Narrowing" tip_cap 300000
    with_wells [
      { wellId := 0, name := "reagent_trough", initVolNl := 500000, deadVolNl := 120000,
        capVolNl := 1500000 },
      { wellId := 1, name := "dst_A1", initVolNl := 0, deadVolNl := 0, capVolNl := 360000 },
      { wellId := 2, name := "dst_A2", initVolNl := 0, deadVolNl := 0, capVolNl := 360000 },
      { wellId := 3, name := "dst_A3", initVolNl := 0, deadVolNl := 0, capVolNl := 360000 }
    ]
    do_pipette [
      distribute_well 0 to [1, 2, 3] vol crisp(100000)
        disposal trap(10000, 15000, 20000, 80000; "generous_blowout_reserve") pipTol 1500
    ]

def sampleVigorousFragileShear : FuzzyLiquidProgram :=
  stepbot_protocol "Vigorous_Genomic_Shear_Fault" tip_cap 300000
    with_wells [
      { wellId := 0, name := "genomic_dna_well", initVolNl := 200000, deadVolNl := 20000,
        capVolNl := 360000, fragility := .fragileGenomicOrCell }
    ]
    do_pipette [
      mix_well 0 vol crisp(100000) shear ~vigorously strokes ~standardStrokes
    ]

#guard match compileFuzzyLiquidIR sampleSafeCellPlating with
  | .necessarilySafe cmds => cmds.length == 4
  | _ => false

#guard match compileFuzzyLiquidIR sampleTailUnderflowDistribute with
  | .coreSafeNeedsNarrowing _ cmds =>
      cmds == [.opDistribute 0 [1, 2, 3] 100000 17500]
  | _ => false

#guard match compileFuzzyLiquidIR sampleVigorousFragileShear with
  | .necessarilyUnsafe _ => true
  | _ => false

#guard ((FuzzyLexicon.gentlyMix.alphaCut 1000).subsetB (FuzzyLexicon.gentlyMix.alphaCut 500)) == true
#guard ((FuzzyLexicon.gentlyMix.alphaCut 500).subsetB (FuzzyLexicon.gentlyMix.alphaCut 0)) == true

end StepbotLean
