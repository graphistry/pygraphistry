/-
Issue #3462: a semijoin on an endpoint followed by an inner join to the same
filtered node table equals the inner join alone, as multisets (here: lists,
so row counts and order are preserved), with no uniqueness assumption on node ids.

Check: `lean lean/SemijoinJoin.lean`   (core Lean 4 only, no Mathlib)

GFQL mapping: `E` is the edge endpoint key column, `N` the filtered node key
column. `semi E N` is the membership check, `join E N` is the property join.
Each edge row with key k contributes (count of k in N) rows to the join, and
that is 0 exactly when the semijoin would drop it. Rows kept by the semijoin
are not duplicated by it. So the semijoin is redundant.

Assumptions that matter: the same key and equality in both steps, non-null
keys, and the join is against the SAME filtered N. With an unfiltered N the
semijoin no longer enforces the node filter (Q4 source side), and with no
join at all the filter is not applied to the surviving rows' properties.
-/

def semi (E N : List Nat) : List Nat := E.filter fun e => N.contains e

def join (E N : List Nat) : List (Nat × Nat) :=
  E.flatMap fun e => (N.filter fun n => n == e).map fun n => (e, n)

theorem semi_join (E N : List Nat) : join (semi E N) N = join E N := by
  induction E with
  | nil => rfl
  | cons e t ih =>
    by_cases h : N.contains e = true
    · simp [semi, join, List.filter_cons, h] at ih ⊢
      exact ih
    · have h' : (N.filter fun n => n == e) = [] := by
        simp only [List.filter_eq_nil_iff]
        intro n hn heq
        have : n = e := by simpa using heq
        subst this
        exact h (List.contains_iff_mem.mpr hn |>.symm ▸ by simpa using hn)
      simp [semi, join, List.filter_cons, h, h'] at ih ⊢
      exact ih

-- Issue example: edge keys [2,2,3], node keys [2,2] give four rows either way.
example : (join [2, 2, 3] [2, 2]).length = 4 := by decide
example : join (semi [2, 2, 3] [2, 2]) [2, 2] = join [2, 2, 3] [2, 2] := by decide
