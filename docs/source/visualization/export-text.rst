Export a small graph as DOT or Mermaid
=======================================

Use DOT to draw a graph with Graphviz. Use Mermaid to include a diagram in a
Markdown file. Both helpers return text and work with an edge table alone.

.. code-block:: python

   import pandas as pd
   import graphistry
   from graphistry.dot_export import to_dot, to_mermaid

   edges = pd.DataFrame({"src": ["A", "B"], "dst": ["B", "C"]})
   g = graphistry.edges(edges, "src", "dst")
   print(to_dot(g))
   print(to_mermaid(g))

Draw the DOT output
-------------------

Save this output from ``to_dot(g)`` as ``graph.dot``.

.. literalinclude:: small-graph.dot
   :language: text

Run ``dot -Tsvg graph.dot -o graph.svg`` with Graphviz installed.
Open ``graph.svg`` to see the two directed edges.

.. graphviz:: small-graph.dot
   :alt: A points to B, and B points to C.

Embed the Mermaid output
-------------------------

Copy the output of ``to_mermaid(g)`` into a Markdown file that supports Mermaid.
Wrap the output in a fenced block like this one.

.. code-block:: text

   ```mermaid
   flowchart LR
     n0["A"]
     n1["B"]
     n2["C"]
     n0 --> n1
     n1 --> n2
   ```

The diagram follows the arrows from left to right.

.. image:: small-graph-mermaid.png
   :alt: A points to B, and B points to C.
   :width: 320px

Limit the diagram
-----------------

Both helpers default to 64 nodes and 128 edges. Use
``to_dot(g, max_nodes=2, max_edges=1)`` to keep only A, B and their edge.

The helpers sort IDs as text, so ``"10"`` comes before ``"2"``. IDs with
the same text share a node. The helpers keep only edges between retained
nodes and draw each directed pair once. Self-loops are included.

The limits control diagram size. For large graphs, select a small subgraph
first to reduce the data the helpers scan.
