# Local TigerGraph server for end-to-end tests

A local [TigerGraph Community Edition](https://hub.docker.com/r/tigergraph/community) server for testing
`graphistry/tigeristry.py` (`graphistry.tigergraph(...)`, `g.gsql_endpoint(...)`, `g.gsql(...)`) against a
real TigerGraph database instead of mocks.

The image is the official `tigergraph/community` image, pinned by tag and digest. It needs no license key.
TigerGraph's [Docker guide](https://www.tigergraph.com/docs/tigergraph-server/4.3/getting-started/docker)
asks for an x86-64 host (ARM, including Apple Silicon, is not supported), at least 4 cores and 8 GB of
memory, and `--ulimit nofile=1000000:1000000`. The login is `tigergraph` / `tigergraph`, which is fine
for a local test server only. Data is lost when the container is removed.

## Versions verified

| Component | Version |
| --- | --- |
| `tigergraph/community` | `4.3.1` (`sha256:6fc837aa7232c04da1f081a9b7a2d7c2e9776919c1394d49a1dd4cf2e1fce640`) |
| `graphistry` | `develop` at `6e4fce4e` |
| `requests` | `2.34.2` |
| `pandas` | `3.1.2` |
| Python | `3.13.18` |
| Docker Engine | `29.10.2` |

## Start

From the repository root:

```bash
docker build -t pygraphistry-tigergraph-test test/db/tigergraph
docker run -d --name pygraphistry-tigergraph-test \
  --ulimit nofile=1000000:1000000 \
  -p 9000:9000 -p 14240:14240 \
  pygraphistry-tigergraph-test
```

The services took about a minute to start here. Wait until the health check reports `healthy`:

```bash
docker inspect -f '{{.State.Health.Status}}' pygraphistry-tigergraph-test
```

## Seed a sample graph

This creates a `Social` graph of `Person` vertices joined by directed `Knows` edges, plus two installed
queries. Installing the queries compiles them and took about a minute here.

```bash
docker exec -i pygraphistry-tigergraph-test bash -c \
  'cat > /tmp/seed.gsql && /home/tigergraph/tigergraph/app/cmd/gsql /tmp/seed.gsql' <<'EOF'
CREATE VERTEX Person (PRIMARY_ID id STRING, name STRING, age INT) WITH primary_id_as_attribute="true"
CREATE DIRECTED EDGE Knows (FROM Person, TO Person, since INT)
CREATE GRAPH Social (Person, Knows)
USE GRAPH Social
CREATE QUERY neighbors(VERTEX<Person> p) FOR GRAPH Social {
  ListAccum<EDGE> @@edgeList;
  Start = {p};
  Hop = SELECT t FROM Start:s-(Knows:e)->Person:t ACCUM @@edgeList += e;
  PRINT @@edgeList;
}
CREATE QUERY knows_since(INT year) FOR GRAPH Social {
  ListAccum<EDGE> @@edgeList;
  Start = {Person.*};
  Hop = SELECT t FROM Start:s-(Knows:e)->Person:t WHERE e.since >= year ACCUM @@edgeList += e;
  PRINT @@edgeList;
}
INSTALL QUERY neighbors, knows_since
EOF
```

The last lines of its output:

```text
Query installation summary for graph 'Social': succeeded: 2, skipped: 0, failed: 0.
Query installation finished.
```

## Stop and clean up

```bash
docker rm -f pygraphistry-tigergraph-test
docker rmi pygraphistry-tigergraph-test
```

## Python examples

```bash
pip install -e . "requests==2.34.2"
```

The examples below run in one Python session, in order, after the seed step. The outputs were
produced against a freshly started container.

### Load sample data

Four people and four `Knows` edges, sent to TigerGraph's REST endpoint on port 9000:

```python
import graphistry
import requests

people = [("alice", "Alice", 30), ("bob", "Bob", 25), ("carol", "Carol", 40), ("dave", "Dave", 35)]
knows = [("alice", "bob", 2019), ("bob", "carol", 2020), ("alice", "carol", 2021), ("carol", "dave", 2022)]

upsert = {"vertices": {"Person": {}}, "edges": {"Person": {}}}
for pid, name, age in people:
    upsert["vertices"]["Person"][pid] = {"name": {"value": name}, "age": {"value": age}}
for src, dst, since in knows:
    targets = upsert["edges"]["Person"].setdefault(src, {"Knows": {"Person": {}}})["Knows"]["Person"]
    targets[dst] = {"since": {"value": since}}

print(requests.post("http://localhost:9000/graph/Social", json=upsert).json()["results"])
```

```text
[{'accepted_vertices': 4, 'accepted_edges': 4}]
```

### Common queries

`graphistry.tigergraph(...)` defaults to `localhost`, ports 9000 and 14240, and the `tigergraph` login.
`g.gsql_endpoint(...)` calls an installed query and turns the edges it prints into a graph:

```python
g = graphistry.tigergraph(db="Social")
print(g.gsql_endpoint("neighbors", {"p": "alice"}, dry_run=True))

out = g.gsql_endpoint("neighbors", {"p": "alice"})
print(out._edges[["from_id", "to_id", "e_type", "since"]].sort_values("to_id", ignore_index=True))
print(out._nodes.sort_values("node_id", ignore_index=True))
```

```text
http://localhost:9000/query/Social/neighbors?p=alice
  from_id  to_id e_type  since
0   alice    bob  Knows   2019
1   alice  carol  Knows   2021
  node_id    type
0   alice  Person
1     bob  Person
2   carol  Person
```

### Custom data and queries

An installed query with a numeric argument:

```python
recent = g.gsql_endpoint("knows_since", {"year": 2020})
print(recent._edges[["from_id", "to_id", "since"]].sort_values("since", ignore_index=True))
```

```text
  from_id  to_id  since
0     bob  carol   2020
1   alice  carol   2021
2   carol   dave   2022
```

The row order of TigerGraph results is not fixed, so the examples sort them.

## Known issues found with this harness

- `g.gsql(...)` (interpreted queries) fails against TigerGraph 4.3.1 with
  `('Database returned error', 'Route /gsqlserver/interpreted_query not found.')`. TigerGraph 4.x serves
  interpreted queries at `POST /gsql/v1/queries/interpret` on port 14240 instead.
- When `bindings={"nodes": ...}` names a printed vertex set, the nodes table has a `v_id` column, but the
  graph is still bound with `node="node_id"`.

## Updating TigerGraph

To move to a newer `tigergraph/community` release, pull it, update the tag, the digest and the versions
above together, and run every example again.
