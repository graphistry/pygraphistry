import Init

/-!
# Two-hop self-loop counting for GFQL

For one fixed middle node, let `I` and `O` be the incoming and outgoing physical
edge IDs after filtering. Each list is duplicate-free.

`orderedPairs I O` enumerates every pair in `I × O`. This is the count when two
separate `MATCH` clauses permit relationship reuse.

`permittedPairs I O` drops pairs whose two physical edge IDs are equal. This is
the count for one ordinary `MATCH`, which requires `r ≠ s`.

The main theorem proves

  `|permittedPairs I O| = |I| * |O| - |commonIds I O|`

where `commonIds I O` is the incoming IDs that also occur in `O`, representing
the intersection of the two duplicate-free inputs.
-/

namespace GFQL.TwoHopLoopCount

section GenericLists

variable {α : Type}

/-- Row-major enumeration of the Cartesian product `I × O`. -/
def orderedPairs : List α → List α → List (α × α)
  | [], _ => []
  | x :: xs, ys => ys.map (fun y => (x, y)) ++ orderedPairs xs ys

theorem orderedPairs_length (xs ys : List α) :
    (orderedPairs xs ys).length = xs.length * ys.length := by
  induction xs with
  | nil =>
      simp [orderedPairs]
  | cons x xs ih =>
      simp [orderedPairs, ih]
      rw [Nat.add_mul, Nat.one_mul]
      simp +arith

/-- A predicate and its complement partition the length of a list. -/
theorem filter_length_partition (p : α → Bool) (xs : List α) :
    (xs.filter p).length + (xs.filter (fun x => !p x)).length = xs.length := by
  induction xs with
  | nil =>
      simp
  | cons x xs ih =>
      cases h : p x <;> simp +arith [h, ih]

/-- Under exact subtraction bounds, the two ways of subtracting from a sum agree. -/
theorem add_sub_sub_add (A Y m c : Nat)
    (hm : m ≤ A) (hc : c ≤ Y) :
    (Y - c) + (A - m) = A + Y - (m + c) := by
  have hgroup : (m + c) + ((Y - c) + (A - m)) = A + Y := by
    calc
      (m + c) + ((Y - c) + (A - m)) =
          (c + (Y - c)) + (m + (A - m)) := by ac_rfl
      _ = Y + A := by rw [Nat.add_sub_of_le hc, Nat.add_sub_of_le hm]
      _ = A + Y := Nat.add_comm Y A
  have hgroup' :
      ((Y - c) + (A - m)) + (m + c) = A + Y := by
    rw [Nat.add_comm ((Y - c) + (A - m)) (m + c)]
    exact hgroup
  exact Nat.eq_sub_of_add_eq hgroup'

/-- Separate `MATCH` clauses permitting reuse keep every pair in `I × O`. -/
theorem reuse_match_count (xs ys : List α) :
    (orderedPairs xs ys).length = xs.length * ys.length :=
  orderedPairs_length xs ys

end GenericLists

section EqualityBasics

variable {α : Type} [BEq α]

/-- Pairs admitted by one ordinary `MATCH`: `r ≠ s` for each `(r, s) ∈ I × O`. -/
def permittedPairs : List α → List α → List (α × α)
  | [], _ => []
  | x :: xs, ys =>
      (ys.filter (fun y => !(y == x))).map (fun y => (x, y)) ++
        permittedPairs xs ys

/-- Incoming IDs that also occur in the outgoing ID list. -/
def commonIds (xs ys : List α) : List α :=
  xs.filter (fun x => ys.contains x)

/-- Negative control: subtract once when a middle node has any loop ID in common. -/
def perVertexFlagCount (xs ys : List α) : Nat :=
  xs.length * ys.length - if (commonIds xs ys).isEmpty then 0 else 1

theorem permittedPairs_cons_length (x : α) (xs ys : List α) :
    (permittedPairs (x :: xs) ys).length =
      (ys.filter (fun y => !(y == x))).length +
        (permittedPairs xs ys).length := by
  simp [permittedPairs]

theorem commonIds_length_le (xs ys : List α) :
    (commonIds xs ys).length ≤ xs.length := by
  exact List.length_filter_le (fun x => ys.contains x) xs

end EqualityBasics

section Counting

variable {α : Type} [BEq α] [LawfulBEq α]

theorem commonIds_cons_length (x : α) (xs ys : List α) :
    (commonIds (x :: xs) ys).length =
      (commonIds xs ys).length + if x ∈ ys then 1 else 0 := by
  by_cases h : x ∈ ys <;> simp +arith [commonIds, h]

/-- In a duplicate-free list, equality with a fixed ID occurs zero or one time. -/
theorem filter_beq_length (y : α) (ys : List α) (hys : ys.Nodup) :
    (ys.filter (fun x => x == y)).length =
      if y ∈ ys then 1 else 0 := by
  induction ys with
  | nil =>
      simp
  | cons z zs ih =>
      rw [List.filter_cons]
      have hnodup := List.nodup_cons.mp hys
      have hz : z ∉ zs := hnodup.1
      have hzs : zs.Nodup := hnodup.2
      have htail := ih hzs
      cases h : (z == y)
      · have hne : z ≠ y := by
          intro heq
          have htrue : (z == y) = true := beq_iff_eq.mpr heq
          simp [h] at htrue
        simp [h, htail, List.mem_cons, Ne.symm hne]
      · have hzy : z = y := LawfulBEq.eq_of_beq h
        have hyz : y ∉ zs := by
          simpa [hzy] using hz
        simp [h, htail, List.mem_cons, hzy, hyz]

/-- Fixing the first ID removes exactly one second-hop ID when it is a loop. -/
theorem allowed_for_one_length (x : α) (ys : List α) (hys : ys.Nodup) :
    (ys.filter (fun y => !(y == x))).length =
      ys.length - if x ∈ ys then 1 else 0 := by
  let matching := ys.filter (fun y => y == x)
  let permitted := ys.filter (fun y => !(y == x))
  have hpart : matching.length + permitted.length = ys.length :=
    filter_length_partition (fun y => y == x) ys
  have hmatching : matching.length = if x ∈ ys then 1 else 0 :=
    filter_beq_length x ys hys
  calc
    permitted.length = (matching.length + permitted.length) - matching.length :=
      (Nat.add_sub_cancel_left matching.length permitted.length).symm
    _ = ys.length - matching.length := by rw [hpart]
    _ = ys.length - (if x ∈ ys then 1 else 0) := by rw [hmatching]

theorem commonIds_length_eq_zero_of_nil (xs : List α) :
    (commonIds xs []).length = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp [commonIds]

theorem commonIds_length_le_product (xs ys : List α) :
    (commonIds xs ys).length ≤ xs.length * ys.length := by
  by_cases h : ys = []
  · subst ys
    rw [commonIds_length_eq_zero_of_nil]
    exact Nat.zero_le _
  · have hpos : 0 < ys.length := Nat.pos_of_ne_zero (by
      intro hlen
      exact h (List.length_eq_zero_iff.mp hlen))
    have hx : xs.length ≤ xs.length * ys.length := by
      cases xs.length with
      | zero => simp
      | succ n =>
          rw [Nat.add_mul, Nat.one_mul]
          have hle : n ≤ n * ys.length := by
            simpa using Nat.mul_le_mul_left n hpos
          have hle' : n + 1 ≤ n * ys.length + ys.length :=
            Nat.add_le_add hle hpos
          simpa [Nat.add_comm] using hle'
    exact Nat.le_trans (commonIds_length_le xs ys) hx

theorem indicator_le_length (x : α) (ys : List α) :
    (if x ∈ ys then 1 else 0) ≤ ys.length := by
  by_cases h : x ∈ ys
  · simp [h]
    cases ys with
    | nil => simp at h
    | cons y ys => simp
  · simp [h]

/--
With duplicate-free inputs, one ordinary `MATCH` permits
`|I| * |O| - |I ∩ O|` ordered pairs.
-/
theorem ordinary_match_count (xs ys : List α)
    (hxs : xs.Nodup) (hys : ys.Nodup) :
    (permittedPairs xs ys).length =
      xs.length * ys.length - (commonIds xs ys).length := by
  induction xs with
  | nil =>
      simp [permittedPairs, commonIds]
  | cons x xs ih =>
      have hxs_tail : xs.Nodup := (List.nodup_cons.mp hxs).2
      rw [permittedPairs_cons_length, allowed_for_one_length x ys hys,
        commonIds_cons_length]
      rw [ih hxs_tail]
      simp only [List.length_cons]
      rw [Nat.add_mul, Nat.one_mul]
      have hm : (commonIds xs ys).length ≤ xs.length * ys.length :=
        commonIds_length_le_product xs ys
      have hc : (if x ∈ ys then 1 else 0) ≤ ys.length :=
        indicator_le_length x ys
      exact add_sub_sub_add (xs.length * ys.length) ys.length
        (commonIds xs ys).length (if x ∈ ys then 1 else 0) hm hc

end Counting

section Examples

variable {α : Type} [BEq α] [LawfulBEq α]

#eval (permittedPairs [7, 8, 9] [7, 8, 10]).length
#eval (orderedPairs [7, 8, 9] [7, 8, 10]).length
#eval perVertexFlagCount [7, 8, 9] [7, 8, 10]
#eval (permittedPairs [0, 1] [0, 1, 2]).length
#eval (orderedPairs [0, 1] [0, 1, 2]).length
#eval perVertexFlagCount [0, 1] [0, 1, 2]
#eval (permittedPairs [1, 2] [2]).length
#eval (orderedPairs [1, 2] [2]).length

theorem q8_ordinary_match_count :
    (permittedPairs [7, 8, 9] [7, 8, 10]).length = 7 := by
  decide

theorem q8_reuse_match_count :
    (orderedPairs [7, 8, 9] [7, 8, 10]).length = 9 := by
  decide

theorem q8_per_vertex_flag_negative_control :
    perVertexFlagCount [7, 8, 9] [7, 8, 10] = 8 := by
  decide

theorem parallel_loop_ordinary_match_count :
    (permittedPairs [0, 1] [0, 1, 2]).length = 4 := by
  decide

theorem parallel_loop_reuse_match_count :
    (orderedPairs [0, 1] [0, 1, 2]).length = 6 := by
  decide

theorem parallel_loop_per_vertex_flag_negative_control :
    perVertexFlagCount [0, 1] [0, 1, 2] = 5 := by
  decide

theorem separate_match_middle_two_ordinary_count :
    (permittedPairs [1, 2] [2]).length = 1 := by
  decide

theorem separate_match_middle_two_reuse_count :
    (orderedPairs [1, 2] [2]).length = 2 := by
  decide

theorem separate_match_ordinary_total :
    (permittedPairs [0] [1]).length +
      (permittedPairs [1, 2] [2]).length = 2 := by
  decide

theorem separate_match_reuse_total :
    (orderedPairs [0] [1]).length +
      (orderedPairs [1, 2] [2]).length = 3 := by
  decide

end Examples

end GFQL.TwoHopLoopCount
