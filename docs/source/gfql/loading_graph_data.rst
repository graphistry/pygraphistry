.. _loading-graph-data:

Loading Graph Data
==================

This guide covers various methods to load graph data into PyGraphistry for use with GFQL queries. Whether you're working with CSV files, databases, or existing graph formats, PyGraphistry provides flexible options for data ingestion.

Basic Graph Creation
--------------------

Creating from DataFrames
~~~~~~~~~~~~~~~~~~~~~~~~~

The most common way to create a graph is from edge and node DataFrames:

.. code-block:: python

    import pandas as pd
    import graphistry

    # Create edge DataFrame
    edges_df = pd.DataFrame({
        'source': ['Alice', 'Bob', 'Charlie', 'Alice'],
        'destination': ['Bob', 'Charlie', 'Alice', 'Charlie'],
        'weight': [1.0, 2.0, 3.0, 4.0],
        'type': ['friend', 'colleague', 'friend', 'colleague']
    })

    # Create node DataFrame (optional)
    nodes_df = pd.DataFrame({
        'id': ['Alice', 'Bob', 'Charlie'],
        'age': [30, 25, 35],
        'department': ['Sales', 'Engineering', 'Marketing']
    })

    # Create graph
    g = graphistry.edges(edges_df, source='source', destination='destination')
    g = g.nodes(nodes_df, node='id')

Column Name Configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~

You can use any column names for your graph structure:

.. code-block:: python

    # Custom column names
    edges_df = pd.DataFrame({
        'from_user': [...],
        'to_user': [...],
        'interaction_type': [...]
    })

    g = graphistry.edges(edges_df, source='from_user', destination='to_user')

Loading from Files
------------------

CSV Files
~~~~~~~~~

.. code-block:: python

    # Load edges from CSV
    edges_df = pd.read_csv('edges.csv')
    nodes_df = pd.read_csv('nodes.csv')

    g = graphistry.edges(edges_df, 'source', 'target')
    g = g.nodes(nodes_df, 'node_id')

    # Direct loading with custom parsing
    edges_df = pd.read_csv('transactions.csv',
                          parse_dates=['timestamp'],
                          dtype={'amount': float})

    g = graphistry.edges(edges_df, 'sender', 'receiver')

Parquet Files
~~~~~~~~~~~~~

For larger datasets, Parquet files offer better performance:

.. code-block:: python

    # CPU loading
    edges_df = pd.read_parquet('edges.parquet')
    nodes_df = pd.read_parquet('nodes.parquet')

    # GPU loading with cuDF
    import cudf
    edges_gdf = cudf.read_parquet('edges.parquet')
    nodes_gdf = cudf.read_parquet('nodes.parquet')

    g = graphistry.edges(edges_gdf, 'src', 'dst').nodes(nodes_gdf, 'id')

Parquet with Polars and cuDF
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Read Parquet with Polars or cuDF and query it with the matching GFQL engine. The frames
stay in Polars or cuDF, so GFQL does not convert them to pandas first.

**Scan lazily with Polars.** ``pl.scan_parquet`` builds a lazy plan. Polars then reads only
the columns in ``select`` and skips row groups that ``filter`` rules out. This example writes
two small files first so that it runs as is:

.. code-block:: python

    import os
    import tempfile

    import polars as pl
    import graphistry
    from graphistry import n, e_forward, gt

    data_dir = tempfile.mkdtemp()
    edges_path = os.path.join(data_dir, 'edges.parquet')
    nodes_path = os.path.join(data_dir, 'nodes.parquet')
    pl.DataFrame({
        'src': [0, 0, 1, 2, 3],
        'dst': [1, 2, 2, 3, 0],
        'amount': [10.0, 250.0, 40.0, 900.0, 5.0],
        'memo': ['rent', 'loan', 'gift', 'loan', 'fee'],
    }).write_parquet(edges_path)
    pl.DataFrame({
        'id': [0, 1, 2, 3],
        'name': ['Alice', 'Bob', 'Carol', 'Dave'],
        'risk': [0.1, 0.7, 0.4, 0.9],
    }).write_parquet(nodes_path)

    edges = (
        pl.scan_parquet(edges_path)
        .select('src', 'dst', 'amount')
        .filter(pl.col('amount') >= 20)
    )
    nodes = pl.scan_parquet(nodes_path)

    g = graphistry.edges(edges, 'src', 'dst').nodes(nodes, 'id')
    risky = g.gfql([n({'risk': gt(0.5)}), e_forward(), n()], engine='polars')
    print(risky._edges.to_dicts())
    # [{'src': 1, 'dst': 2, 'amount': 40.0}]

The graph must still fit in memory, because GFQL collects lazy frames before it runs the
query. For results larger than memory, see :ref:`gfql-larger-than-memory`.

**Read eagerly with Polars.** ``pl.read_parquet`` loads the whole file at once. Pass
``columns`` to read only what the query needs. Cypher queries run on the same engine:

.. code-block:: python

    edges = pl.read_parquet(edges_path, columns=['src', 'dst', 'amount'])
    nodes = pl.read_parquet(nodes_path, columns=['id', 'name'])

    g = graphistry.edges(edges, 'src', 'dst').nodes(nodes, 'id')
    large = g.gfql(
        'MATCH (a)-[e]->(b) WHERE e.amount > 100 '
        'RETURN a.name AS payer, b.name AS payee, e.amount AS amount '
        'ORDER BY amount DESC',
        engine='polars',
    )
    print(large._nodes.to_dicts())
    # [{'payer': 'Carol', 'payee': 'Dave', 'amount': 900.0},
    #  {'payer': 'Alice', 'payee': 'Carol', 'amount': 250.0}]

**Read with cuDF on a GPU.** ``cudf.read_parquet`` reads the file into GPU memory. Its
``columns`` and ``filters`` arguments limit what it reads. Query the graph with
``engine='cudf'``:

.. code-block:: python

    import cudf

    edges = cudf.read_parquet(
        edges_path,
        columns=['src', 'dst', 'amount'],
        filters=[('amount', '>=', 20)],
    )
    nodes = cudf.read_parquet(nodes_path)

    g = graphistry.edges(edges, 'src', 'dst').nodes(nodes, 'id')
    risky = g.gfql([n({'risk': gt(0.5)}), e_forward(), n()], engine='cudf')
    print(risky._edges.to_pandas().to_dict('records'))

**Keep every step on Polars.** Some GFQL ``call()`` analytics have no Polars
implementation. By default they run on pandas and warn once, which copies the graph to
pandas. Set the call mode to ``'strict'`` to raise an error instead:

.. code-block:: python

    from graphistry import call
    from graphistry.compute.gfql.lazy import set_call_mode

    set_call_mode('strict')
    try:
        g.gfql([call('prune_self_edges')], engine='polars')
    except NotImplementedError as err:
        print(type(err).__name__)
        # NotImplementedError
    finally:
        set_call_mode(None)

``set_call_mode(None)`` restores the default. See :ref:`gfql-offengine-calls` for the
``GFQL_POLARS_CALL_MODE`` environment variable and for which calls this affects.

**Choose integer IDs on large graphs.** Integer keys use less memory than strings and
make the joins in each hop cheaper. If your data uses string keys, map them to integers
once when you load it and keep the names as a node column. Use the same integer type for
node IDs and edge endpoints:

.. code-block:: python

    raw = pl.DataFrame({
        'src': ['alice', 'alice', 'bob'],
        'dst': ['bob', 'carol', 'carol'],
    })
    ids = (
        pl.concat([raw['src'], raw['dst']]).unique().sort()
        .to_frame('name')
        .with_row_index('id')
        .with_columns(pl.col('id').cast(pl.Int64))
    )
    edges = (
        raw.join(ids.rename({'name': 'src', 'id': 'src_id'}), on='src')
        .join(ids.rename({'name': 'dst', 'id': 'dst_id'}), on='dst')
        .select('src_id', 'dst_id')
    )

    g = graphistry.edges(edges, 'src_id', 'dst_id').nodes(ids, 'id')
    out = g.gfql([n({'name': 'alice'}), e_forward(), n()], engine='polars')
    print(out._nodes.sort('id').to_dicts())
    # [{'id': 0, 'name': 'alice'}, {'id': 1, 'name': 'bob'}, {'id': 2, 'name': 'carol'}]

JSON Files
~~~~~~~~~~

.. doc-test: skip

.. code-block:: python

    import json

    # Load JSON data
    with open('graph_data.json', 'r') as f:
        data = json.load(f)

    # Convert to DataFrames
    edges_df = pd.DataFrame(data['edges'])
    nodes_df = pd.DataFrame(data['nodes'])

    g = graphistry.edges(edges_df, 'source', 'target').nodes(nodes_df, 'id')

Loading from Databases
----------------------

SQL Databases
~~~~~~~~~~~~~

.. code-block:: python

    import pandas as pd
    from sqlalchemy import create_engine

    # Create database connection
    engine = create_engine('postgresql://user:password@host:port/database')

    # Load edges from SQL query
    edge_query = """
        SELECT user_id as source,
               friend_id as destination,
               created_at,
               relationship_type
        FROM friendships
        WHERE created_at > '2023-01-01'
    """
    edges_df = pd.read_sql(edge_query, engine)

    # Load nodes
    node_query = """
        SELECT user_id as id,
               username,
               created_date,
               account_type
        FROM users
    """
    nodes_df = pd.read_sql(node_query, engine)

    g = graphistry.edges(edges_df, 'source', 'destination')
    g = g.nodes(nodes_df, 'id')

NoSQL Databases
~~~~~~~~~~~~~~~

.. code-block:: python

    from pymongo import MongoClient

    # MongoDB example
    client = MongoClient('mongodb://localhost:27017/')
    db = client['graph_database']

    # Load edges
    edges = list(db.edges.find())
    edges_df = pd.DataFrame(edges)

    # Load nodes
    nodes = list(db.nodes.find())
    nodes_df = pd.DataFrame(nodes)

    g = graphistry.edges(edges_df, 'from', 'to').nodes(nodes_df, '_id')

Graph Database Export
~~~~~~~~~~~~~~~~~~~~~

.. doc-test: skip

.. code-block:: python

    # Neo4j export example
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver("neo4j://localhost:7687",
                                 auth=("neo4j", "password"))

    with driver.session() as session:
        # Export edges
        result = session.run("""
            MATCH (n)-[r]->(m)
            RETURN id(n) as source, id(m) as target, type(r) as rel_type
        """)
        edges_df = pd.DataFrame([r.data() for r in result])

        # Export nodes
        result = session.run("""
            MATCH (n)
            RETURN id(n) as id, labels(n) as labels, properties(n) as props
        """)
        nodes_df = pd.DataFrame([r.data() for r in result])

    g = graphistry.edges(edges_df, 'source', 'target').nodes(nodes_df, 'id')

Working with Large Datasets
----------------------------

Chunked Loading
~~~~~~~~~~~~~~~

For very large files, load data in chunks:

.. code-block:: python

    # Process large CSV in chunks
    chunk_size = 100000
    chunks = []

    for chunk in pd.read_csv('large_edges.csv', chunksize=chunk_size):
        # Process/filter each chunk
        filtered = chunk[chunk['weight'] > 0.5]
        chunks.append(filtered)

    edges_df = pd.concat(chunks, ignore_index=True)
    g = graphistry.edges(edges_df, 'source', 'target')

GPU Memory Management
~~~~~~~~~~~~~~~~~~~~~

When using GPU acceleration:

.. code-block:: python

    import cudf

    # Monitor GPU memory
    print(f"GPU memory before: {cudf.cuda.cuda.get_memory_info()}")

    # Load data
    edges_gdf = cudf.read_parquet('edges.parquet')

    # Sample if needed
    if len(edges_gdf) > 10_000_000:
        edges_gdf = edges_gdf.sample(n=10_000_000)

    g = graphistry.edges(edges_gdf, 'src', 'dst')

    print(f"GPU memory after: {cudf.cuda.cuda.get_memory_info()}")

Data Preprocessing
------------------

Type Conversion
~~~~~~~~~~~~~~~

Ensure proper data types for optimal performance:

.. doc-test: skip

.. code-block:: python

    # Convert types
    edges_df['weight'] = edges_df['weight'].astype(float)
    edges_df['timestamp'] = pd.to_datetime(edges_df['timestamp'])
    edges_df['category'] = edges_df['category'].astype('category')

    # For GPU, use appropriate types
    if using_gpu:
        edges_gdf['source'] = edges_gdf['source'].astype('int32')
        edges_gdf['destination'] = edges_gdf['destination'].astype('int32')

Handling Missing Data
~~~~~~~~~~~~~~~~~~~~~

.. doc-test: skip

.. code-block:: python

    # Fill missing values
    edges_df['weight'].fillna(1.0, inplace=True)
    nodes_df['label'].fillna('Unknown', inplace=True)

    # Drop rows with missing critical values
    edges_df = edges_df.dropna(subset=['source', 'destination'])

    # Infer missing nodes from edges
    g = graphistry.edges(edges_df, 'source', 'destination')
    # GFQL automatically infers nodes from edge endpoints

Data Validation
~~~~~~~~~~~~~~~

.. doc-test: skip

.. code-block:: python

    # Validate graph connectivity
    def validate_graph(edges_df, nodes_df=None):
        # Check for self-loops if needed
        self_loops = edges_df[edges_df['source'] == edges_df['destination']]
        print(f"Self-loops: {len(self_loops)}")

        # Check for duplicates
        duplicates = edges_df.duplicated(subset=['source', 'destination'])
        print(f"Duplicate edges: {duplicates.sum()}")

        # Verify node coverage
        if nodes_df is not None:
            edge_nodes = set(edges_df['source']) | set(edges_df['destination'])
            defined_nodes = set(nodes_df['id'])
            missing = edge_nodes - defined_nodes
            if missing:
                print(f"Warning: {len(missing)} nodes in edges but not in nodes table")

        return edges_df, nodes_df

    edges_df, nodes_df = validate_graph(edges_df, nodes_df)
    g = graphistry.edges(edges_df, 'source', 'destination').nodes(nodes_df, 'id')

Remote Data Loading
-------------------

Binding to Existing Datasets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Bind to remote dataset
    g = graphistry.bind(dataset_id='my-dataset-id')

    # Query remote data
    result = g.gfql_remote([
        n({'type': 'person'}),
        e_forward()
    ])

Uploading Local Data
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Upload local graph to remote server
    g = graphistry.edges(edges_df, 'source', 'destination')
    g = g.nodes(nodes_df, 'id')

    # Upload and get dataset ID
    g_remote = g.upload()
    print(f"Dataset ID: {g_remote._dataset_id}")

    # Run remote queries
    result = g_remote.gfql_remote([...])

Best Practices
--------------

1. **Schema Consistency**: Ensure consistent column names and types across your data pipeline
2. **Memory Management**: For large datasets, consider sampling or chunking strategies
3. **Index Optimization**: Create appropriate indexes in your database for graph queries
4. **Data Quality**: Validate and clean data before loading to avoid runtime errors
5. **GPU vs CPU**: Choose the appropriate engine based on data size and available resources

Example: Complete Loading Pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import pandas as pd
    import graphistry
    from graphistry import n, e_forward, gt

    def load_and_prepare_graph(edges_path, nodes_path, gpu=False):
        """Load and prepare graph data for GFQL analysis."""

        # Choose appropriate loader
        if gpu:
            import cudf
            edges_df = cudf.read_parquet(edges_path)
            nodes_df = cudf.read_parquet(nodes_path)
            engine = 'cudf'
        else:
            edges_df = pd.read_parquet(edges_path)
            nodes_df = pd.read_parquet(nodes_path)
            engine = 'pandas'

        # Data cleaning
        edges_df = edges_df.dropna(subset=['source', 'destination'])
        edges_df['weight'] = edges_df['weight'].fillna(1.0)

        # Create graph
        g = graphistry.edges(edges_df, 'source', 'destination')
        g = g.nodes(nodes_df, 'node_id')

        # Validate
        print(f"Loaded {len(g._edges)} edges and {len(g._nodes)} nodes")
        print(f"Using engine: {engine}")

        return g, engine

    # Use the pipeline
    g, engine = load_and_prepare_graph('edges.parquet', 'nodes.parquet', gpu=True)

    # Run GFQL query
    result = g.gfql([
        n({'risk_score': gt(75)}),
        e_forward(hops=2)
    ], engine=engine)

See Also
--------

- :ref:`gfql-quick` - Quick reference for GFQL operations
- :ref:`10min-gfql` - Tutorial on using GFQL with loaded data
- :doc:`../api/gfql/index` - API documentation for graph operations