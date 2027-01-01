/-!
# Seeded one-hop bag rows: when is the length shortcut sound?

Models `_seeded_typed_hop_bag_rows` in
`graphistry/compute/gfql_fast_paths.py`.

`E` is the list of destination IDs, one item per surviving edge.
`D` is the deduplicated destination table: one row per distinct key in `E`
(and the caller's `dst_rows` is filtered by the same surviving edge set).

The shortcut returns `D` directly when `E.length = D.length`.  That is sound
provided `D` contains no key outside `E`.  Without that assumption the
counterexample `E = [2, 2]`, `D = [2, 3]` has equal lengths but different key
sets.  The caller establishes the assumption because `D` is built from the
destination IDs of the surviving edges, and then both sides are restricted to
the same keys before `_seeded_typed_hop_bag_rows` is called.
-/

namespace GFQL.SeededTypedHop

/-- One row per edge key, looked up in `D` (the bag expansion). -/
def lookupAll (D E : List Nat) : List Nat :=
  E.flatMap (fun k => D.filter (fun d => d == k))

/-- Number of occurrences of a key in a list. -/
def occ (x : Nat) (xs : List Nat) : Nat :=
  (xs.filter (fun y => y == x)).length

/-- If `D` has no duplicate keys and only keys that occur in `E`, and the two
lists have equal length, then every key occurs exactly once in both lists:
`E` is a permutation of `D`. -/
theorem perm_of_nodup_subset_length
    (E D : List Nat)
    (hD : D.Nodup)
    (hsub : ∀ k ∈ D, k ∈ E)
    (hlen : E.length = D.length) :
    E.Perm D := by
  induction D generalizing E with
  | nil =>
      have hE : E = [] := List.eq_nil_of_length_eq_zero (by simpa using hlen)
      subst hE
      exact List.Perm.nil
  | cons k D' ih =>
      have hk : k ∈ E := hsub k (by simp)
      have hkD' : k ∉ D' := (List.nodup_cons.mp hD).1
      have hD' : D'.Nodup := (List.nodup_cons.mp hD).2
      let E' := E.erase k
      have hE'len : E'.length = D'.length := by
        have hErase : E'.length + 1 = E.length := by
          simpa [E'] using List.length_erase_of_mem hk
        simp at hlen
        omega
      have hsub' : ∀ x ∈ D', x ∈ E' := by
        intro x hx
        have hxne : x ≠ k := by
          intro hxx
          subst hxx
          exact hkD' hx
        exact (List.mem_erase_of_ne hxne).2 (hsub x (by simp [hx]))
      have hE'perm : E'.Perm D' := ih E' hD' hsub' hE'len
      exact (List.perm_cons_erase hk).symm.trans (List.Perm.cons k hE'perm)

/-- Looking up one row of `D` per edge key in `E` (the bag expansion) gives a
permutation of `D` under the caller's assumptions, so returning `D` directly
when the lengths match preserves the multiset of rows. -/
theorem lookupAll_perm_of_length_eq
    (E D : List Nat)
    (hD : D.Nodup)
    (hsub : ∀ k ∈ D, k ∈ E)
    (hlen : E.length = D.length) :
    (lookupAll D E).Perm D := by
  have hEperm : E.Perm D := perm_of_nodup_subset_length E D hD hsub hlen
  -- Under `E.Perm D`, every key in `E` occurs in `D`, so each edge key looks
  -- up its unique destination row and `lookupAll D E` has the same keys as
  -- `E`; `E.Perm D` then gives the result.
  have hkeys : ∀ k ∈ E, k ∈ D := by
    intro k hk
    exact (List.Perm.mem_iff hEperm).mp hk
  simpa [lookupAll] using
    (List.Perm.flatMap_filter_eq_self D E hD hkeys).trans hEperm

/-- Check commands: the model and theorem are available. -/
#check @GFQL.SeededTypedHop.lookupAll_perm_of_length_eq
#check @GFQL.SeededTypedHop.perm_of_nodup_subset_length
#check @GFQL.SeededTypedHop.lookupAll
