# Local Google Cloud Spanner Emulator Harness

Minimal local Docker setup for running real end-to-end tests against the official Google Cloud Spanner Emulator (`gcr.io/cloud-spanner-emulator/emulator:1.5.63`) when working on `graphistry/plugins/spanner.py` (`spanner_from_client`, `spanner_gql`, `spanner_gql_to_df`).

## 1. Build, Run, and Teardown

Build the pinned emulator image from the repository root:

```bash
docker build -t pygraphistry-spanner-emulator test/db/spanner
```

Start the emulator (gRPC on `9010`, REST on `9020`):

```bash
docker run -d --rm \
  --name pygraphistry-spanner \
  -p 9010:9010 \
  -p 9020:9020 \
  pygraphistry-spanner-emulator
```

Check readiness (REST endpoint returns HTTP `200`):

```bash
curl -sS -o /dev/null -w "HTTP %{http_code}\n" \
  http://localhost:9020/v1/projects/test-project/instances
```

Tear down the container when finished:

```bash
docker stop pygraphistry-spanner
```

## 2. Seed a Sample Property Graph (`FinGraph`)

Install the Spanner client in your Python environment (`pip install google-cloud-spanner`), export `SPANNER_EMULATOR_HOST=localhost:9010`, and create a local instance, database, and property graph:

```python
import os
from google.auth.credentials import AnonymousCredentials
from google.cloud import spanner

os.environ["SPANNER_EMULATOR_HOST"] = "localhost:9010"

PROJECT_ID = "test-project"
INSTANCE_ID = "test-instance"
DATABASE_ID = "test-db"

client = spanner.Client(project=PROJECT_ID, credentials=AnonymousCredentials())
instance = client.instance(INSTANCE_ID)
if not instance.exists():
    config_name = f"projects/{PROJECT_ID}/instanceConfigs/emulator-config"
    client.instance(
        INSTANCE_ID,
        configuration_name=config_name,
        display_name="Test Instance",
        node_count=1,
    ).create().result(timeout=60)

ddl = [
    """CREATE TABLE Account (
        id INT64 NOT NULL,
        nick_name STRING(MAX),
        account_type STRING(MAX),
    ) PRIMARY KEY (id)""",
    """CREATE TABLE AccountTransferAccount (
        id INT64 NOT NULL,
        to_id INT64 NOT NULL,
        amount FLOAT64,
        transfer_type STRING(MAX),
    ) PRIMARY KEY (id, to_id),
      INTERLEAVE IN PARENT Account ON DELETE CASCADE""",
    """CREATE PROPERTY GRAPH FinGraph
        NODE TABLES (
            Account
                KEY (id)
                LABEL Account PROPERTIES (id, nick_name, account_type)
        )
        EDGE TABLES (
            AccountTransferAccount
                KEY (id, to_id)
                SOURCE KEY (id) REFERENCES Account (id)
                DESTINATION KEY (to_id) REFERENCES Account (id)
                LABEL Transfers PROPERTIES (amount, transfer_type)
        )""",
]

database = instance.database(DATABASE_ID, ddl_statements=ddl)
if not database.exists():
    database.create().result(timeout=60)

with database.batch() as batch:
    batch.insert_or_update(
        table="Account",
        columns=("id", "nick_name", "account_type"),
        values=[
            (1, "Alice", "checking"),
            (2, "Bob", "savings"),
            (3, "Carol", "checking"),
        ],
    )
    batch.insert_or_update(
        table="AccountTransferAccount",
        columns=("id", "to_id", "amount", "transfer_type"),
        values=[
            (1, 2, 250.0, "wire"),
            (2, 3, 125.5, "ach"),
            (1, 3, 75.0, "wire"),
        ],
    )
```

## 3. Common `pygraphistry` Queries (`spanner_gql` & `spanner_gql_to_df`)

Connect with `spanner_dbapi.connect(..., credentials=AnonymousCredentials())` and bind the connection via `spanner_from_client`:

> **Note:** Set `conn.autocommit = True` alongside `conn.read_only = True` if you plan to insert additional rows between queries in the same session, so each read picks up freshly committed mutations instead of reusing an earlier read-only snapshot. Also note that `configure_spanner(project_id=..., instance_id=..., database_id=...)` currently forwards positional arguments to `spanner_dbapi.connect` in `(project_id, instance_id, database_id)` order, so use `spanner_from_client(conn)` when connecting to the local emulator.

```python
import os
from google.auth.credentials import AnonymousCredentials
from google.cloud import spanner_dbapi
import graphistry

os.environ["SPANNER_EMULATOR_HOST"] = "localhost:9010"

conn = spanner_dbapi.connect(
    "test-instance",
    "test-db",
    project="test-project",
    credentials=AnonymousCredentials(),
)
conn.autocommit = True
conn.read_only = True

g_client = graphistry.client().spanner_from_client(conn)

# 1. Graph path query -> Plottable with nodes & edges DataFrames
g = g_client.spanner_gql(
    """
    GRAPH FinGraph
    MATCH p = (a:Account)-[t:Transfers]->(b:Account)
    RETURN SAFE_TO_JSON(p) AS path
    """
)
print(g._nodes[["label", "type", "id", "nick_name", "account_type"]].sort_values("id").to_string(index=False))
print(g._edges[["label", "type", "amount", "transfer_type"]].sort_values("amount", ascending=False).to_string(index=False))

# 2. Tabular GQL aggregation -> pandas DataFrame
df_agg = g_client.spanner_gql_to_df(
    """
    GRAPH FinGraph
    MATCH (a:Account)-[t:Transfers]->(b:Account)
    RETURN a.nick_name AS sender, COUNT(t.amount) AS tx_count, SUM(t.amount) AS total_sent
    GROUP BY sender
    ORDER BY total_sent DESC
    """
)
print(df_agg.to_string(index=False))

g_client.spanner_close()
```

## 4. Custom Data and Filtered Queries

Insert custom nodes/edges into the same emulator database and run filtered GQL path queries or standard Spanner SQL:

```python
import os
from google.auth.credentials import AnonymousCredentials
from google.cloud import spanner, spanner_dbapi
import graphistry

os.environ["SPANNER_EMULATOR_HOST"] = "localhost:9010"

client = spanner.Client(project="test-project", credentials=AnonymousCredentials())
database = client.instance("test-instance").database("test-db")

with database.batch() as batch:
    batch.insert_or_update(
        table="Account",
        columns=("id", "nick_name", "account_type"),
        values=[(4, "Dave", "business")],
    )
    batch.insert_or_update(
        table="AccountTransferAccount",
        columns=("id", "to_id", "amount", "transfer_type"),
        values=[(3, 4, 500.0, "wire")],
    )

conn = spanner_dbapi.connect(
    "test-instance",
    "test-db",
    project="test-project",
    credentials=AnonymousCredentials(),
)
conn.autocommit = True
conn.read_only = True
g_client = graphistry.client().spanner_from_client(conn)

g_high = g_client.spanner_gql(
    """
    GRAPH FinGraph
    MATCH p = (a:Account)-[t:Transfers]->(b:Account)
    WHERE t.amount >= 200.0 AND t.transfer_type = 'wire'
    RETURN SAFE_TO_JSON(p) AS path
    """
)
print("Filtered wire >= 200 nodes:", sorted(g_high._nodes["nick_name"].tolist()))
print("Filtered wire >= 200 edges:", sorted(g_high._edges["amount"].tolist()))

df_sql = g_client.spanner_gql_to_df(
    "SELECT id, nick_name, account_type FROM Account WHERE account_type = 'checking' ORDER BY id"
)
print(df_sql.to_string(index=False))

g_client.spanner_close()
```

## 5. Verified Output and Environment

Verified locally with:
- Image: `gcr.io/cloud-spanner-emulator/emulator:1.5.63`
- Docker Engine: `29.10.2`
- Python: `3.14.7`
- `google-cloud-spanner`: `3.72.3`
- `pandas`: `3.1.2`

Sample output from sections 3 and 4:

```text
  label    type  id nick_name account_type
Account Account   1     Alice     checking
Account Account   2       Bob      savings
Account Account   3     Carol     checking

    label      type  amount transfer_type
Transfers Transfers   250.0          wire
Transfers Transfers   125.5           ach
Transfers Transfers    75.0          wire

Filtered wire >= 200 nodes: ['Alice', 'Bob', 'Carol', 'Dave']
Filtered wire >= 200 edges: [250.0, 500.0]

 id nick_name account_type
  1     Alice     checking
  3     Carol     checking
```
