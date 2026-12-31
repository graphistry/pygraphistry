# GEXF render tests

From the repository root in a Python 3.12 virtual environment, run

```sh
python -m pip install -e . pytest networkx==3.7 matplotlib==3.11.2
python -m pytest -q test/e2e/gexf
```

The tests run offline without a display or a Graphistry account.
Each case leaves `graph.gexf` and `graph.png` in its own pytest temporary
directory. To inspect them in the current checkout, append
`--basetemp=.gexf-render-tmp` to the pytest command. Use a dedicated
directory because pytest deletes its contents before each run.

Both PyGraphistry and NetworkX read the same file. The tests use the default
GEXF 1.2draft format because NetworkX supports it. The directed graph has
explicit edge IDs. The undirected graph needs generated IDs because its
DataFrame index repeats. The last graph has nodes but no edges.

Matplotlib draws the graph from NetworkX's imported positions, sizes and
colors. Check the PNGs for two arrows, two plain lines and three isolated
nodes, respectively. The tests sample node centers and edge midpoints so
antialiasing around the outlines can vary across platforms.
