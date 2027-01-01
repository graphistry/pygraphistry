# Local Kusto emulator for end-to-end tests

A local [Azure Data Explorer (Kusto) emulator](https://learn.microsoft.com/azure/data-explorer/kusto-emulator-overview)
for testing `graphistry/plugins/kusto.py` (`kusto_from_client(...)`, `g.kql(...)`, `g.kusto_graph(...)`,
nested `dynamic` columns) against a real Kusto engine instead of mocks.

The image is Microsoft's official `kustainer-linux`, pinned by tag and digest. It serves queries and
management commands at `http://localhost:8080` with the default database `NetDefaultDB`, and needs no
authentication. Data is lost when the container stops.

## License

The emulator is a free offering under the Microsoft Software License Terms, and it starts only when the
container runs with `-e ACCEPT_EULA=Y`. Passing that flag accepts the license, so read it first:
[Kusto emulator license](https://aka.ms/adx.emulator.license). The Dockerfile does not set the flag for you.

Microsoft's [install guide](https://learn.microsoft.com/azure/data-explorer/kusto-emulator-install) lists
the requirements: an x86-64 processor with SSE4.2/AVX2 (ARM, including Apple Silicon, is not supported),
at least 2 GB of memory (4 GB recommended), and plain `http://` with no Microsoft Entra authentication.

## Versions verified

| Component | Version |
| --- | --- |
| `kustainer-linux` | `2026.12.30.1414-2652-090b638-master` (`sha256:3d33fd3085d2916c189d644b38c3bc26c04e5d9bdde1eec61436c05acbcc17a7`), engine `1.0.9860.25826` |
| `azure-kusto-data` | `7.0.0` |
| `azure-identity` | `1.27.1` |
| `graphistry` | `develop` at `b5ca1a08` |
| `pandas` | `3.1.2` |
| Python | `3.13.18` |
| Docker Engine | `29.10.2` |

## Start

From the repository root:

```bash
docker build -t pygraphistry-kusto-test test/db/kusto
docker run -d --name pygraphistry-kusto-test -e ACCEPT_EULA=Y -m 4G -p 8080:8080 pygraphistry-kusto-test
```

It took about 10 seconds to start here.
Wait until the health check reports `healthy`:

```bash
docker inspect -f '{{.State.Health.Status}}' pygraphistry-kusto-test
```

## Stop and clean up

```bash
docker rm -f pygraphistry-kusto-test
docker rmi pygraphistry-kusto-test
```

## Python setup

```bash
pip install -e ".[kusto]" "azure-kusto-data==7.0.0"
```

The examples below run in one Python session, in order. The outputs were produced against a freshly
started container.

### Connect

```python
import graphistry
from azure.kusto.data import KustoClient, KustoConnectionStringBuilder

kcsb = KustoConnectionStringBuilder.with_no_authentication("http://localhost:8080")
client = KustoClient(kcsb)
g = graphistry.kusto_from_client(client, database="NetDefaultDB")
```

### Seed a sample table

A `Logins` table of users signing in to hosts, with a `dynamic` (JSON) column:

```python
seed = [
    ".drop table Logins ifexists",
    ".create table Logins (User: string, Host: string, Count: long, Meta: dynamic)",
    """.ingest inline into table Logins <|
alice,web01,3,"{""ip"": ""10.0.0.1"", ""tags"": [""vpn""]}"
alice,db01,1,"{""ip"": ""10.0.0.2"", ""tags"": []}"
bob,web01,5,"{""ip"": ""10.0.0.3"", ""tags"": [""office""]}"
carol,db01,2,"{""ip"": ""10.0.0.4"", ""tags"": [""vpn"", ""admin""]}"
""",
]
for cmd in seed:
    client.execute_mgmt("NetDefaultDB", cmd)

print(g.kql("Logins | count"))
```

```text
   Count
0      4
```

### Common queries

```python
df = g.kql("Logins | project User, Host, Count | order by User asc, Host asc")
print(df)

edges = g.kql("Logins | summarize Count = sum(Count) by User, Host | order by User asc, Host asc")
print(graphistry.edges(edges, "User", "Host").materialize_nodes()._nodes)
```

```text
    User   Host  Count
0  alice   db01      1
1  alice  web01      3
2    bob  web01      5
3  carol   db01      2
      id
0  alice
1    bob
2  carol
3   db01
4  web01
```

### Custom data and queries

A `dynamic` column unwrapped into flat columns, and a query that returns two tables:

```python
nested = g.kql("Logins | project User, Host, Meta | order by User asc, Host asc | take 2", unwrap_nested=True)
print(nested)

users, hosts = g.kql("Logins | distinct User | order by User asc; Logins | distinct Host | order by Host asc", single_table=False)
print(users)
print(hosts)
```

```text
    User   Host   Meta.ip Meta.tags
0  alice   db01  10.0.0.2        []
1  alice  web01  10.0.0.1     [vpn]
    User
0  alice
1    bob
2  carol
    Host
0   db01
1  web01
```

### Graph models with `kusto_graph`

Build a persistent graph model and a snapshot from the `Logins` table, then read it with
`g.kusto_graph(...)`:

````python
for cmd in [
    """.create-or-alter graph_model LoginGraph ```
{"Schema": {"Nodes": {"Entity": {"Name": "string"}}, "Edges": {"LoggedInto": {"Count": "long"}}},
 "Definition": {"Steps": [
   {"Kind": "AddEdges", "Query": "Logins | project Source = User, Target = Host, Count", "SourceColumn": "Source", "TargetColumn": "Target", "Labels": ["LoggedInto"]},
   {"Kind": "AddNodes", "Query": "Logins | project Name = User | union (Logins | project Name = Host) | distinct Name", "NodeIdColumn": "Name", "Labels": ["Entity"]}
 ]}}
```""",
    ".make graph_snapshot LoginSnap from LoginGraph",
]:
    client.execute_mgmt("NetDefaultDB", cmd)

lg = g.kusto_graph("LoginGraph", "LoginSnap")
print(lg._nodes.sort_values("Name", ignore_index=True))
print(lg._edges.sort_values(["Source", "Target"], ignore_index=True))
````

```text
              g_NodeId   Name
0  8332761332120969289  alice
1 -7888184235188891589    bob
2 -4481445677830452168  carol
3  2623163411317723202   db01
4  8752533839450176189  web01
                 g_src                g_dst Source Target  Count
0  8332761332120969289  2623163411317723202  alice   db01      1
1  8332761332120969289  8752533839450176189  alice  web01      3
2 -7888184235188891589  8752533839450176189    bob  web01      5
3 -4481445677830452168  2623163411317723202  carol   db01      2
```

`g_NodeId`, `g_src` and `g_dst` are ids that Kusto assigns to the graph's nodes. They were the same
on every fresh container here, but they may change with another emulator version. The row order of
`kusto_graph` results is not fixed, so the example sorts them.

```python
client.close()
```

## Updating the emulator

Microsoft publishes new `kustainer-linux` builds often. To move to a newer one, pull it, read its
engine version with `.show version`, and update the tag, the digest and the versions above together,
after running every example again.
