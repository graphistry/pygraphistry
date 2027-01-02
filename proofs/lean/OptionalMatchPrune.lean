/-
Issue #3481: pruning an OPTIONAL MATCH arm before the optional join preserves
the result, including row multiplicity.

Model one optional arm. Required rows `R : List (K × A)` and optional rows
`O : List (K × B)` share key `K = (m, p)`; `A` is the rest of the required
binding and `B` is the new optional binding (`r`).

Procedure 1 (`leftJoin R O`): for every required row, emit every optional row
with the same key; if there is none, emit the required row with `none`.

Procedure 2 (`leftJoin R (prune R O)`): keep the optional rows whose key occurs
in `R`, then left join the original required rows to those survivors.

`leftJoin_prune_eq` proves both procedures return the same list of bindings,
so in particular the same multiset and the same number of rows. The key lemma
`filter_prune_eq` shows that pruning keeps exactly the matching optional rows
with their original multiplicity: it only filters `O`, never duplicates it.
Each required row then sees the same optional list, so duplicate required keys
still match every copy of an optional row (and do not multiply them).

Assumptions: keys are non-null and both sides compare with the same equality;
`decide` supplies that equality base for the model.  Chained optional matches
and nullable keys are not covered here.

Check: `lean proofs/lean/OptionalMatchPrune.lean`   (core Lean 4, no Mathlib)
-/

def keep {K A B : Type} [DecidableEq K]
    (R : List (K × A)) (o : K × B) : Bool :=
  R.any fun r => decide (r.1 = o.1)

def prune {K A B : Type} [DecidableEq K]
    (R : List (K × A)) (O : List (K × B)) : List (K × B) :=
  O.filter (keep R)

def joinKey {K A B : Type} [DecidableEq K]
    (k : K) (a : A) (O : List (K × B)) : List (K × A × Option B) :=
  match O.filter (fun o => decide (o.1 = k)) with
  | [] => [(k, a, none)]
  | o :: os => (o :: os).map fun o => (k, a, some o.2)

def leftJoin {K A B : Type} [DecidableEq K]
    (R : List (K × A)) (O : List (K × B)) : List (K × A × Option B) :=
  R.flatMap fun r => joinKey r.1 r.2 O

/-- A required key that already occurs on the left keeps the per-key slice of
`O` unchanged under pruning. -/
theorem filter_prune_eq {K A B : Type} [DecidableEq K]
    (R : List (K × A)) (O : List (K × B)) (k : K)
    (hk : ∃ a, (k, a) ∈ R) :
    (prune R O).filter (fun o => decide (o.1 = k)) =
      O.filter (fun o => decide (o.1 = k)) := by
  induction O with
  | nil => simp [prune]
  | cons o os ih =>
    have hkeq : ∀ a : K × B, a.1 = k → keep R a = true := by
      intro a ha
      obtain ⟨a0, ha0⟩ := hk
      simp only [keep, List.any_eq_true, decide_eq_true_eq]
      exact ⟨(k, a0), ha0, ha.symm⟩
    have hpred : ∀ a : K × B, (decide (a.1 = k) && keep R a) = decide (a.1 = k) := by
      intro a
      by_cases h : a.1 = k
      · have hk' : keep R a = true := hkeq a h
        simp [h, hk']
      · simp [h]
    by_cases ho : o.1 = k
    · have hkeep : keep R o = true := hkeq o ho
      simp [prune, List.filter_cons, hkeep, ho, ih, hpred]
    · by_cases hkeep : keep R o = true
      · simp [prune, List.filter_cons, hkeep, ho, ih, hpred]
      · simp [prune, List.filter_cons, hkeep, ho, ih, hpred]

/-- Pruning the optional arm before the left join does not change the rows. -/
theorem leftJoin_prune_eq {K A B : Type} [DecidableEq K]
    (R : List (K × A)) (O : List (K × B)) :
    leftJoin R (prune R O) = leftJoin R O := by
  have gen : ∀ (R' : List (K × A)) (R : List (K × A)) (O : List (K × B)),
      (∀ r ∈ R', ∃ a, (r.1, a) ∈ R) →
      leftJoin R' (prune R O) = leftJoin R' O := by
    intro R' R O hsub
    induction R' with
    | nil => simp [leftJoin]
    | cons r rs ih =>
      obtain ⟨k, a⟩ := r
      have hk : ∃ a', (k, a') ∈ R := hsub (k, a) (by simp)
      have hstep : joinKey k a (prune R O) = joinKey k a O := by
        unfold joinKey
        rw [filter_prune_eq R O k hk]
      have ih' : leftJoin rs (prune R O) = leftJoin rs O :=
        ih (fun r' hr' => hsub r' (by simp [hr']))
      calc leftJoin ((k, a) :: rs) (prune R O)
          = joinKey k a (prune R O) ++ leftJoin rs (prune R O) := by
              simp [leftJoin, List.flatMap_cons]
        _ = joinKey k a O ++ leftJoin rs O := by rw [hstep, ih']
        _ = leftJoin ((k, a) :: rs) O := by
              simp [leftJoin, List.flatMap_cons]
  exact gen R R O (fun r hr => ⟨r.2, hr⟩)

-- Issue example: required (6,2), (6,2), (6,3); optional (6,2,101), (6,2,102), (7,3,103).
abbrev Key := Nat × Nat

example :
    (leftJoin
      ([((6, 2), ()), ((6, 2), ()), ((6, 3), ())] : List (Key × Unit))
      ([((6, 2), 101), ((6, 2), 102), ((7, 3), 103)] : List (Key × Nat))).length = 5 := by
  decide

example :
    leftJoin
      ([((6, 2), ()), ((6, 2), ()), ((6, 3), ())] : List (Key × Unit))
      (prune
        ([((6, 2), ()), ((6, 2), ()), ((6, 3), ())] : List (Key × Unit))
        ([((6, 2), 101), ((6, 2), 102), ((7, 3), 103)] : List (Key × Nat))) =
    leftJoin
      ([((6, 2), ()), ((6, 2), ()), ((6, 3), ())] : List (Key × Unit))
      ([((6, 2), 101), ((6, 2), 102), ((7, 3), 103)] : List (Key × Nat)) := by
  decide
