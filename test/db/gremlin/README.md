# Local Gremlin Server for end-to-end tests

A local [Apache TinkerPop Gremlin Server](https://tinkerpop.apache.org/) for testing
`graphistry/gremlin.py` (`g.gremlin(...)`, `g.gremlin_run(...)`, `fetch_nodes()`,
`fetch_edges()`, `nodes_to_queries(...)`) against a real Gremlin implementation instead of mocks.

The image is the official `tinkerpop/gremlin-server`, pinned by tag and digest. It runs the default
configuration: an in-memory TinkerGraph bound to the traversal source `g`, served over WebSocket at
`ws://localhost:8182/gremlin`. Data is lost when the container stops.

## Versions verified

| Component | Version |
| --- | --- |
| `tinkerpop/gremlin-server` | `3.8.3` (`sha256:da9c630bd8c524d8e97c974b3701072ed19a98676d6c70d00b0486d1737e2df1`) |
| `gremlinpython` | `3.8.3` |
| `graphistry` | `develop` at `b5ca1a08` |
| `pandas` | `3.1.2` |
| Python | `3.13.18` |
| Docker Engine | `29.10.2` |

Keep `gremlinpython` on the same minor version as the server.

## Start

From the repository root:

```bash
docker build -t pygraphistry-gremlin-test test/db/gremlin
docker run -d --name pygraphistry-gremlin-test -p 8182:8182 pygraphistry-gremlin-test
```

The server takes about 10 seconds to start. Wait until the health check reports `healthy`:

```bash
docker inspect -f '{{.State.Health.Status}}' pygraphistry-gremlin-test
```

## Stop and clean up

```bash
docker rm -f pygraphistry-gremlin-test
docker rmi pygraphistry-gremlin-test
```

## Python setup

```bash
pip install -e ".[gremlin]" "gremlinpython==3.8.3"
```

The examples below run in one Python session, in order. The outputs were produced against a freshly
started container.

### Connect

```python
import pandas as pd
import graphistry
from gremlin_python.driver.client import Client

client = Client("ws://localhost:8182/gremlin", "g")
g = graphistry.gremlin_client(client)
```

The default serializer (GraphBinary) matches the server's default configuration.

### Seed a sample graph

Three vertices and three edges, with explicit numeric ids so the outputs below are stable:

```python
seed = [
    "g.V().drop()",
    "g.addV('person').property(id, 1).property('name', 'alice').property('age', 29)",
    "g.addV('person').property(id, 2).property('name', 'bob').property('age', 31)",
    "g.addV('software').property(id, 3).property('name', 'pygraphistry').property('lang', 'python')",
    "g.V(1).addE('knows').to(__.V(2)).property(id, 10).property('since', 2021)",
    "g.V(1).addE('created').to(__.V(3)).property(id, 11).property('weight', 0.8)",
    "g.V(2).addE('created').to(__.V(3)).property(id, 12).property('weight', 0.5)",
]
for rs in g.gremlin_run(seed, throw=True):
    rs.all().result()  # wait for each write and surface any server error

print([rs.all().result() for rs in g.gremlin_run(["g.V().count()", "g.E().count()"], throw=True)])
```

```text
[[3], [3]]
```

`gremlin_run` returns before the server has finished, and a failed query only raises when its
results are read, so read each result as above.

### Common queries

```python
edges = g.gremlin("g.E()")
print(edges._edges)
print(edges._nodes)
```

```text
   id    label  src  dst
0  10    knows    2    1
1  11  created    3    1
2  12  created    3    2
   id     label
0   2    person
1   1    person
2   3  software
```

```python
people = g.gremlin("g.V().hasLabel('person')")
print(people._nodes)
```

```text
   id   label
0   1  person
1   2  person
```

```python
created = g.gremlin("g.V().has('name', 'alice').outE('created')").fetch_nodes()
print(created._edges)
print(created._nodes)
```

```text
   id    label  src  dst
0  11  created    3    1
   T.id   T.label          name    lang   age
0     3  software  pygraphistry  python   NaN
1     1    person         alice     NaN  29.0
```

### Custom data and queries

Load a pandas DataFrame with `nodes_to_queries`, then read it back:

```python
from graphistry.gremlin import nodes_to_queries

cities = pd.DataFrame({"type": ["city", "city"], "name": ["oslo", "lima"]})
queries = list(nodes_to_queries(graphistry.nodes(cities), type_col="type"))
print(queries)
for rs in g.gremlin_run(queries, throw=True):
    rs.all().result()

print(g.gremlin("g.V().hasLabel('city')").fetch_nodes()._nodes)
```

```text
["g.addV('city').property('name', 'oslo')", "g.addV('city').property('name', 'lima')"]
   T.id T.label  name
0     6    city  oslo
1     8    city  lima
```

The server assigns the ids of vertices created without one, so `6` and `8` can differ on a container
that already holds other data.

Any traversal string works. This one follows `knows`, then `created`:

```python
two_hop = g.gremlin("g.V(1).outE('knows').inV().outE('created')")
print(two_hop._edges)
```

```text
   id    label  src  dst
0  12  created    3    2
```

```python
client.close()
```

## Behavior seen with this setup

These outputs show the connector as it behaves on `develop` today, not necessarily as intended:

- Edge results have `src` set to the edge's head and `dst` to its tail, so `alice -knows-> bob`
  (ids 1 to 2) comes back as `src=2, dst=1`.
- `fetch_nodes()` names the id and label columns `T.id` and `T.label`, while plain vertex results
  use `id` and `label`.
- `edges_to_queries(...)` builds `g.v('1')...` queries, which TinkerPop 3 rejects with
  `No signature of method ... GraphTraversalSource.v()`. The server error is only raised when the
  results are read.
