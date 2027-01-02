import Std

/-!
# One directed hop followed by a mixed WITH projection (issue #3479)

    MATCH (a)-->(n) WITH n, n.flag AS t RETURN n.id AS k, t AS f

Each edge occurrence gives one match. A node table scan visits each reached
destination once. Comparing complete rows up to permutation preserves both
the binding and its multiplicity, independently of output order.

The names a, n, t, k, f are fixed, distinct slots. IDs are natural numbers.
Properties in the query are present, non-null booleans. There is no DISTINCT,
filter, ordering or aggregation. Loops and parallel edges are allowed.

The choice models `_lower_projection_chain` in
`graphistry/compute/gfql/cypher/lowering.py`. The mixed list of a node and a
scalar is the case to examine in `_projection_reads_node_properties` in
`projection_planning.py`. Compare #3478 and
`test_single_endpoint_projection_keeps_multiplicity` in
`graphistry/tests/compute/gfql/test_row_multiplicity_semantics.py`.
The theorem concerns this model only. The Python implementation is separate.

Check with Lean 4.37.1, standard library only, from the repository root.

    lean proofs/lean/MixedWithProjection.lean
-/

namespace GFQL.MixedWithProjection

structure Graph where
  nodes : List Nat
  edges : List (Nat × Nat)
  prop : Nat → String → Bool

structure Valid (g : Graph) : Prop where
  unique : g.nodes.Nodup
  endpoints : ∀ e ∈ g.edges, e.1 ∈ g.nodes ∧ e.2 ∈ g.nodes

/-- A scalar expression in the scope after WITH. -/
inductive Expr where
  | saved
  | property (key : String)
  | negate (arg : Expr)

structure Query where
  save : String
  result : Expr

abbrev Row := Nat × Bool

/- The interpreter carries a node and the already evaluated scalar. -/
structure Binding where
  node : Nat
  saved : Bool

def eval (g : Graph) (b : Binding) : Expr → Bool
  | .saved => b.saved
  | .property key => g.prop b.node key
  | .negate arg => !(eval g b arg)

def interpret (g : Graph) (q : Query) : List Row :=
  let afterWith := g.edges.map fun (_, n) => Binding.mk n (g.prop n q.save)
  afterWith.map fun b => (b.node, eval g b q.result)

/- The plan fuses WITH and RETURN into a column read and a possible negation. -/
structure Column where
  key : String
  invert : Bool

def lower (savedKey : String) : Expr → Column
  | .saved => ⟨savedKey, false⟩
  | .property key => ⟨key, false⟩
  | .negate arg =>
    let col := lower savedKey arg
    { col with invert := !col.invert }

def project (g : Graph) (col : Column) (n : Nat) : Row :=
  let value := g.prop n col.key
  (n, if col.invert then !value else value)

def destinations (g : Graph) : List Nat := g.edges.map Prod.snd

def reached (g : Graph) : List Nat :=
  g.nodes.filter fun n => g.edges.any fun e => e.2 == n

inductive Source where
  | perEdge
  | perNode
  deriving DecidableEq

structure Plan where
  source : Source
  column : Column

def run (g : Graph) (p : Plan) : List Row :=
  let ids := match p.source with
    | .perEdge => destinations g
    | .perNode => reached g
  ids.map (project g p.column)

/-- An executable specification of the choice. The test is a reference
criterion, not a proposal to scan every edge before planning a query. -/
def compile (g : Graph) (q : Query) : Plan :=
  let source := if (destinations g).Nodup then Source.perNode else Source.perEdge
  ⟨source, lower q.save q.result⟩

/-- Fusing the two projections preserves both the ID and the scalar binding. -/
theorem lower_correct (g : Graph) (n : Nat) (key : String) (e : Expr) :
    project g (lower key e) n = (n, eval g ⟨n, g.prop n key⟩ e) := by
  induction e with
  | saved | property => rfl
  | negate e ih =>
    have scalar := congrArg Prod.snd ih
    simp only [project, lower, eval, Prod.mk.injEq, true_and] at scalar ⊢
    rw [← scalar]
    by_cases h : (lower key e).invert = true <;> simp [h]

theorem interpret_eq (g : Graph) (q : Query) :
    interpret g q = (destinations g).map (project g (lower q.save q.result)) := by
  simp [interpret, destinations, List.map_map, Function.comp_def, lower_correct]

/-- A destination scan and a binding scan have the same support. -/
theorem mem_reached {g : Graph} (valid : Valid g) (n : Nat) :
    n ∈ reached g ↔ n ∈ destinations g := by
  simp only [reached, List.mem_filter, List.any_eq_true, beq_iff_eq,
    destinations, List.mem_map]
  constructor
  · exact And.right
  · rintro ⟨e, he, rfl⟩
    exact ⟨(valid.endpoints e he).2, e, he, rfl⟩

/-- Membership alone misses the bug. A reached node occurs exactly once
in the filtered node table, regardless of the number of incoming edges. -/
theorem reached_perm_iff {g : Graph} (valid : Valid g) :
    (reached g).Perm (destinations g) ↔ (destinations g).Nodup := by
  have unique : (reached g).Nodup := valid.unique.sublist List.filter_sublist
  constructor
  · intro perm
    exact perm.nodup_iff.mp unique
  · intro h
    rw [List.perm_iff_count]
    intro n
    simp [unique.count, h.count, mem_reached valid]

/-- The shortcut is exact precisely when no two matching edge occurrences
reach the same node. Mapping back to IDs proves necessity. Sufficiency
compares the full rows, including values read through the new scope. -/
theorem perNode_correct_iff {g : Graph} (valid : Valid g) (q : Query) :
    (run g ⟨.perNode, lower q.save q.result⟩).Perm (interpret g q) ↔
      (destinations g).Nodup := by
  rw [interpret_eq, ← reached_perm_iff valid]
  constructor
  · intro rows
    simpa [run, List.map_map, Function.comp_def, project] using rows.map Prod.fst
  · intro ids
    exact ids.map (project g (lower q.save q.result))

theorem perEdge_correct (g : Graph) (q : Query) :
    run g ⟨.perEdge, lower q.save q.result⟩ = interpret g q :=
  (interpret_eq g q).symm

theorem compile_correct {g : Graph} (valid : Valid g) (q : Query) :
    (run g (compile g q)).Perm (interpret g q) := by
  unfold compile
  split
  · exact (perNode_correct_iff valid q).mpr ‹_›
  · rw [perEdge_correct]

def mixed : Query := ⟨"flag", .saved⟩

def converging : Graph :=
  ⟨[1, 2, 3, 4], [(1, 2), (3, 2), (2, 4)], fun n key => key == "flag" && n != 2⟩

example : Valid converging := by constructor <;> simp [converging]

example : interpret converging mixed = [(2, false), (2, false), (4, true)] := by decide

example : run converging (compile converging mixed) = interpret converging mixed := by decide

example : run converging ⟨.perNode, lower mixed.save mixed.result⟩ =
    [(2, false), (4, true)] := by decide

example : ¬ (run converging ⟨.perNode, lower mixed.save mixed.result⟩).Perm
    (interpret converging mixed) := by decide

def parallelEdges : Graph := { converging with edges := [(1, 2), (1, 2), (4, 4)] }

example : (compile parallelEdges mixed).source = .perEdge := by decide

example : run parallelEdges (compile parallelEdges mixed) =
    [(2, false), (2, false), (4, true)] := by decide

def reordered : Graph := { converging with nodes := [4, 3, 2, 1], edges := [(2, 2), (1, 4)] }

def inverted : Query := ⟨"flag", .negate .saved⟩

example : (compile reordered inverted).source = .perNode := by decide

example : interpret reordered inverted = [(2, true), (4, false)] := by decide

example : run reordered (compile reordered inverted) = [(4, false), (2, true)] := by decide

example : (run reordered (compile reordered inverted)).Perm (interpret reordered inverted) :=
  compile_correct (by constructor <;> simp [reordered, converging]) inverted

end GFQL.MixedWithProjection
