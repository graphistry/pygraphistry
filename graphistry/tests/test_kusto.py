import logging
import os
import sys
import types
import pytest
import pandas as pd
from unittest.mock import Mock, patch, PropertyMock
import graphistry

# Check if azure module is available
try:
    import azure.kusto.data
    HAS_AZURE_MODULE = True
except ImportError:
    HAS_AZURE_MODULE = False


KUSTO_CLUSTER_URI = os.getenv("KUSTO_CLUSTER_URI")
KUSTO_DATABASE = os.getenv("KUSTO_DATABASE")
KUSTO_CLIENT_ID = os.getenv("KUSTO_CLIENT_ID")
KUSTO_CLIENT_SECRET = os.getenv("KUSTO_CLIENT_SECRET")
KUSTO_TENANT_ID = os.getenv("KUSTO_TENANT_ID")

HAS_KUSTO_CREDENTIALS = all([KUSTO_CLUSTER_URI, KUSTO_DATABASE, KUSTO_CLIENT_ID, KUSTO_CLIENT_SECRET, KUSTO_TENANT_ID])

# Test queries similar to kusto_example.txt
TEST_QUERIES = [
    "print hello='Hello World'",
    "print x=1, y=2",
    """
    datatable(user:string, metadata:dynamic)
    [
        "alice", dynamic({"age": 30, "city": "Delhi"}),
        "bob",   dynamic({"age": 25, "city": "Mumbai"}),
        "cara",  dynamic({}),                                
        "dave",  dynamic(null)                               
    ]
    """,
    """
    datatable(user:string, actions:dynamic)
    [
        "alice", dynamic([{"type": "click",  "ts": "2024-01-01"},
                          {"type": "scroll", "ts": "2024-01-02"}]),
        "bob",   dynamic([{"type": "click",  "ts": "2024-01-03"}]),
        "cara",  dynamic([]),                                  
        "dave",  dynamic(null)
    ]
    """,
]


class TestKustoIntegration:
    """Test Kusto integration with real queries using actual credentials when available."""

    @pytest.mark.skipif(not HAS_KUSTO_CREDENTIALS, reason="Kusto credentials not configured")
    def test_kql_basic(self):
        """Test basic KQL query execution."""
        # Configure with real credentials
        graphistry.configure_kusto(
            cluster=KUSTO_CLUSTER_URI,
            database=KUSTO_DATABASE,
            client_id=KUSTO_CLIENT_ID,
            client_secret=KUSTO_CLIENT_SECRET,
            tenant_id=KUSTO_TENANT_ID
        )
        
        # Test simple print query with single_table=True (default behavior)
        query = "print hello='Hello World'"
        df = graphistry.kql(query)
        
        # Verify a single dataframe was returned
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert 'hello' in df.columns
        assert df['hello'].iloc[0] == 'Hello World'
        
        # Test with single_table=False
        dfs = graphistry.kql(query, single_table=False)
        assert isinstance(dfs, list)
        assert len(dfs) == 1
        df = dfs[0]
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert 'hello' in df.columns
        assert df['hello'].iloc[0] == 'Hello World'

    @pytest.mark.skipif(not HAS_KUSTO_CREDENTIALS,reason="Kusto credentials not configured")
    def test_kql_datatable_with_graph(self):
        """Test creating a graph from KQL datatable results."""
        # Configure with real credentials
        graphistry.configure_kusto(
            cluster=KUSTO_CLUSTER_URI,
            database=KUSTO_DATABASE,
            client_id=KUSTO_CLIENT_ID,
            client_secret=KUSTO_CLIENT_SECRET,
            tenant_id=KUSTO_TENANT_ID
        )
        
        # Create a simple graph datatable
        query = """
        datatable(source:string, destination:string, weight:int)
        [
            "A", "B", 1,
            "B", "C", 2,
            "C", "A", 3
        ]
        """
        
        # Test single_table behavior (default)
        df = graphistry.kql(query)
        assert isinstance(df, pd.DataFrame)
        
        # Create graph from the results
        g = graphistry.bind(source='source', destination='destination').edges(df)
        
        # Verify the graph was created
        assert g is not None
        assert g._source == 'source'
        assert g._destination == 'destination'
        assert len(df) == 3

    @pytest.mark.skipif(not HAS_AZURE_MODULE, reason="Azure module not installed")
    def test_kusto_from_client(self):
        """Test creating Kusto client from credentials."""
        with patch('azure.kusto.data.KustoClient') as mock_client_class:
            mock_client = Mock()
            mock_client_class.return_value = mock_client
            
            g = graphistry.kusto_from_client(mock_client, "test-database")
            
            assert g._kusto_config._client is not None, "Kusto client not set"

    def test_client_kusto_isolation(self):
        """Test that different graphistry clients have isolated Kusto configs."""
        client1 = graphistry.client()
        client2 = graphistry.client()
        
        client1.configure_kusto(
            cluster="https://cluster1.kusto.windows.net",
            database="db1",
            client_id="id1",
            client_secret="secret1",
            tenant_id="tenant1"
        )
        
        client2.configure_kusto(
            cluster="https://cluster2.kusto.windows.net",
            database="db2",
            client_id="id2",
            client_secret="secret2",
            tenant_id="tenant2"
        )
        
        # TODO: Verify isolation of configs


    @pytest.mark.skipif(
        not HAS_KUSTO_CREDENTIALS,
        reason="Kusto credentials not configured"
    )
    def test_kql_dynamic_columns(self):
        """Test KQL query with dynamic column handling."""
        # Configure with real credentials
        graphistry.configure_kusto(
            cluster=KUSTO_CLUSTER_URI,
            database=KUSTO_DATABASE,
            client_id=KUSTO_CLIENT_ID,
            client_secret=KUSTO_CLIENT_SECRET,
            tenant_id=KUSTO_TENANT_ID
        )
        
        # Test query with dynamic columns
        query = TEST_QUERIES[2]  # datatable with metadata
        
        df = graphistry.kql(query)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4
        assert 'user' in df.columns
        
        # Dynamic columns should be expanded
        if 'metadata.age' in df.columns:
            assert df.loc[df['user'] == 'alice', 'metadata.age'].iloc[0] == 30
            assert df.loc[df['user'] == 'bob', 'metadata.age'].iloc[0] == 25

    @pytest.mark.skipif(
        not HAS_KUSTO_CREDENTIALS,
        reason="Kusto credentials not configured"
    )
    def test_kql_multiple_tables(self):
        """Test KQL query returning multiple tables always returns list."""
        # Configure with real credentials
        graphistry.configure_kusto(
            cluster=KUSTO_CLUSTER_URI,
            database=KUSTO_DATABASE,
            client_id=KUSTO_CLIENT_ID,
            client_secret=KUSTO_CLIENT_SECRET,
            tenant_id=KUSTO_TENANT_ID
        )
        
        # Query that returns two tables
        query = "print x=1, y=2; print a='foo', b='bar'"
        
        # Multiple tables with single_table=True returns first table with warning
        df = graphistry.kql(query)
        assert isinstance(df, pd.DataFrame)
        
        # Test with single_table=False to get all tables
        dfs = graphistry.kql(query, single_table=False)
        assert isinstance(dfs, list)
        assert len(dfs) == 2
        
        # First table
        df1 = dfs[0]
        assert isinstance(df1, pd.DataFrame)
        assert 'x' in df1.columns
        assert 'y' in df1.columns
        assert df1['x'].iloc[0] == 1
        assert df1['y'].iloc[0] == 2
        
        # Second table
        df2 = dfs[1]
        assert isinstance(df2, pd.DataFrame)
        assert 'a' in df2.columns
        assert 'b' in df2.columns
        assert df2['a'].iloc[0] == 'foo'
        assert df2['b'].iloc[0] == 'bar'

    def test_kusto_error_handling(self):
        """Test error handling for invalid configurations."""
        # Test missing required parameters
        with pytest.raises(TypeError):
            graphistry.configure_kusto()  # type: ignore



class TestKustoMocked:
    """Test Kusto functionality with mocked dependencies when credentials not available."""
    
    @pytest.mark.skipif(not HAS_AZURE_MODULE, reason="Azure module not installed")
    @patch('azure.kusto.data.KustoClient')
    def test_kusto_client_creation_mocked(self, mock_client_class):
        """Test Kusto client creation without real credentials."""
        mock_client = Mock()
        mock_response = Mock()
        
        # Create a mock result that has the proper structure
        mock_result = Mock()
        mock_result.rows = [[1], [2], [3]]  # Each row is a list
        mock_result.columns = [Mock(column_name='result', column_type='int')]
        
        # primary_results should be an iterable containing result objects
        mock_response.primary_results = [mock_result]
        
        mock_client_class.return_value = mock_client
        mock_client.execute.return_value = mock_response
        
        # Configure Kusto
        graphistry.configure_kusto(
            cluster="https://test.kusto.windows.net",
            database="test-database",
            client_id="test-id",
            client_secret="test-secret",
            tenant_id="test-tenant"
        )
        
        # Create a mock query execution
        with patch('graphistry.plugins.kusto.KustoMixin.kusto_client', new_callable=PropertyMock) as mock_client_prop:
            mock_client_prop.return_value = mock_client
            
            # Test single_table behavior (default)
            df = graphistry.kql("print 'test'")
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 3
            
            # Test with single_table=False
            dfs = graphistry.kql("print 'test'", single_table=False)
            assert isinstance(dfs, list)
            assert len(dfs) == 1
            df = dfs[0]
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 3

    def test_kql_logs_result_summary_without_printing(
        self, monkeypatch, caplog, capsys
    ):
        """Ensure _kql logs query summary via logger.info without stdout print()."""
        fake_exceptions = types.ModuleType("azure.kusto.data.exceptions")
        fake_exceptions.KustoServiceError = type("KustoServiceError", (Exception,), {})
        fake_data = types.ModuleType("azure.kusto.data")
        fake_data.exceptions = fake_exceptions
        fake_kusto = types.ModuleType("azure.kusto")
        fake_kusto.data = fake_data
        fake_azure = types.ModuleType("azure")
        fake_azure.kusto = fake_kusto

        for mod_name, mod in (
            ("azure", fake_azure),
            ("azure.kusto", fake_kusto),
            ("azure.kusto.data", fake_data),
            ("azure.kusto.data.exceptions", fake_exceptions),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod)

        mock_result = Mock()
        mock_result.rows = [[1], [2]]
        mock_result.columns = [Mock(column_name="val", column_type="int")]
        mock_response = Mock()
        mock_response.primary_results = [mock_result]
        mock_client = Mock()
        mock_client.execute.return_value = mock_response

        g = graphistry.client().kusto_from_client(mock_client, "test-database")

        with caplog.at_level(logging.INFO, logger="graphistry.plugins.kusto"):
            results = g._kql("print 1")

        assert len(results) == 1
        assert results[0].data == [[1], [2]]
        assert any(
            r.levelno == logging.INFO and "Query returned 1 results" in r.getMessage()
            for r in caplog.records
        )
        assert capsys.readouterr().out == ""

    def test_unwrap_nested_dict_and_nulls(self):
        """_unwrap_nested flattens dict dynamic columns and normalizes missing values to None."""
        from graphistry.plugins.kusto import KustoQueryResult, _unwrap_nested

        result = KustoQueryResult(
            data=[
                ["alice", {"age": 30, "city": "Delhi"}],
                ["bob", {"age": 25, "city": "Mumbai"}],
                ["cara", {}],
                ["dave", None],
            ],
            column_names=["user", "metadata"],
            column_types=["string", "dynamic"],
        )

        df = _unwrap_nested(result)

        assert list(df.columns) == ["user", "metadata.age", "metadata.city"]
        assert len(df) == 4
        assert df.loc[df["user"] == "alice", "metadata.age"].iloc[0] == 30
        assert df.loc[df["user"] == "alice", "metadata.city"].iloc[0] == "Delhi"
        assert df.loc[df["user"] == "bob", "metadata.age"].iloc[0] == 25
        assert df.loc[df["user"] == "cara", "metadata.age"].iloc[0] is None
        assert df.loc[df["user"] == "dave", "metadata.age"].iloc[0] is None
        assert df.loc[df["user"] == "dave", "metadata.city"].iloc[0] is None

    def test_unwrap_nested_list_of_dicts_and_empty(self):
        """_unwrap_nested explodes list-of-dict dynamic columns and handles empty lists and nulls."""
        from graphistry.plugins.kusto import KustoQueryResult, _unwrap_nested

        result = KustoQueryResult(
            data=[
                ["alice", [{"type": "click", "ts": "2024-01-01"}, {"type": "scroll", "ts": "2024-01-02"}]],
                ["bob", [{"type": "click", "ts": "2024-01-03"}]],
                ["cara", []],
                ["dave", None],
            ],
            column_names=["user", "actions"],
            column_types=["string", "dynamic"],
        )

        df = _unwrap_nested(result)

        assert list(df.columns) == ["user", "actions.type", "actions.ts"]
        assert len(df) == 5
        alice_rows = df[df["user"] == "alice"]
        assert alice_rows["actions.type"].tolist() == ["click", "scroll"]
        assert df.loc[df["user"] == "cara", "actions.type"].iloc[0] is None
        assert df.loc[df["user"] == "dave", "actions.type"].iloc[0] is None

    def test_unwrap_nested_empty_dataframe(self):
        """_unwrap_nested keeps every column of an empty result."""
        from graphistry.plugins.kusto import KustoQueryResult, _unwrap_nested

        result = KustoQueryResult(
            data=[],
            column_names=["user", "metadata"],
            column_types=["string", "dynamic"],
        )

        df = _unwrap_nested(result)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert list(df.columns) == ["user", "metadata"]

    def test_kql_unwrap_nested_true_and_default(self, monkeypatch):
        """kql() unwraps dynamic columns with unwrap_nested=True and unwrap_nested=None."""
        fake_exceptions = types.ModuleType("azure.kusto.data.exceptions")
        fake_exceptions.KustoServiceError = type("KustoServiceError", (Exception,), {})
        fake_data = types.ModuleType("azure.kusto.data")
        fake_data.exceptions = fake_exceptions
        fake_kusto = types.ModuleType("azure.kusto")
        fake_kusto.data = fake_data
        fake_azure = types.ModuleType("azure")
        fake_azure.kusto = fake_kusto

        for mod_name, mod in (
            ("azure", fake_azure),
            ("azure.kusto", fake_kusto),
            ("azure.kusto.data", fake_data),
            ("azure.kusto.data.exceptions", fake_exceptions),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod)

        mock_result = Mock()
        mock_result.rows = [
            ["alice", {"age": 30}],
            ["dave", None],
        ]
        mock_result.columns = [
            Mock(column_name="user", column_type="string"),
            Mock(column_name="metadata", column_type="dynamic"),
        ]
        mock_response = Mock()
        mock_response.primary_results = [mock_result]
        mock_client = Mock()
        mock_client.execute.return_value = mock_response

        g = graphistry.client().kusto_from_client(mock_client, "test-database")

        df_explicit = g.kql("print 1", unwrap_nested=True)
        assert list(df_explicit.columns) == ["user", "metadata.age"]
        assert df_explicit.loc[df_explicit["user"] == "alice", "metadata.age"].iloc[0] == 30
        assert df_explicit.loc[df_explicit["user"] == "dave", "metadata.age"].iloc[0] is None

        df_default = g.kql("print 1", unwrap_nested=None)
        assert list(df_default.columns) == ["user", "metadata.age"]
        assert df_default.loc[df_default["user"] == "alice", "metadata.age"].iloc[0] == 30
        assert df_default.loc[df_default["user"] == "dave", "metadata.age"].iloc[0] is None
