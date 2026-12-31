from contextlib import contextmanager
import os
import sys
import tempfile
import types
from typing import Iterator
import pytest
import pandas as pd
from unittest.mock import Mock, patch
import graphistry

# Check if google module is available
try:
    import google.cloud.spanner_dbapi
    HAS_GOOGLE_MODULE = True
except ImportError:
    HAS_GOOGLE_MODULE = False

SPANNER_PROJECT_ID = os.getenv("SPANNER_PROJECT_ID")
SPANNER_INSTANCE_ID = os.getenv("SPANNER_INSTANCE_ID")
SPANNER_DATABASE_ID = os.getenv("SPANNER_DATABASE_ID")
SPANNER_SERVICE_ACCOUNT_JSON = os.getenv("SPANNER_SERVICE_ACCOUNT_JSON")

HAS_SPANNER_CREDENTIALS = all([SPANNER_PROJECT_ID, SPANNER_INSTANCE_ID, SPANNER_DATABASE_ID, SPANNER_SERVICE_ACCOUNT_JSON])

SPANNER_SERVICE_ACCOUNT_JSON_PATH = "/dev/null"
if HAS_SPANNER_CREDENTIALS:
    tmp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
    tmp_file.write(SPANNER_SERVICE_ACCOUNT_JSON)
    tmp_file.close()
    SPANNER_SERVICE_ACCOUNT_JSON_PATH = tmp_file.name

class TestSpannerIntegration:
    """Test suite for Google Cloud Spanner integration."""

    @pytest.mark.skipif(
        not HAS_SPANNER_CREDENTIALS,
        reason="Spanner credentials not configured"
    )
    def test_spanner_gql_basic(self):
        """Test basic Spanner GQL query execution."""
        # Configure with real credentials
        g_client = graphistry.client().configure_spanner(
            instance_id=SPANNER_INSTANCE_ID,
            database_id=SPANNER_DATABASE_ID,
            credentials_file=SPANNER_SERVICE_ACCOUNT_JSON_PATH
        )
        
        # Test simple SQL query  
        query = "SELECT 1 as test_col"
        df = g_client.spanner_gql_to_df(query)
        
        # Verify the dataframe was returned
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert 'test_col' in df.columns
        assert df['test_col'].iloc[0] == 1

    @pytest.mark.skipif(
        not HAS_SPANNER_CREDENTIALS,
        reason="Spanner credentials not configured"
    )
    def test_spanner_gql_to_df(self):
        """Test Spanner GQL to DataFrame conversion."""
        g_client = graphistry.client().configure_spanner(
            instance_id=SPANNER_INSTANCE_ID,
            database_id=SPANNER_DATABASE_ID,
            credentials_file=SPANNER_SERVICE_ACCOUNT_JSON_PATH
        )
        
        # Test query with multiple columns
        query = "SELECT 'Alice' as name, 30 as age, 'Engineer' as role"
        df = g_client.spanner_gql_to_df(query)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert 'name' in df.columns
        assert 'age' in df.columns
        assert 'role' in df.columns
        assert df['name'].iloc[0] == 'Alice'
        assert df['age'].iloc[0] == 30
        assert df['role'].iloc[0] == 'Engineer'

    @pytest.mark.skipif(not HAS_GOOGLE_MODULE, reason="Google module not installed")
    def test_spanner_from_client(self):
        """Test creating Spanner client from existing connection."""
        with patch('google.cloud.spanner_dbapi.connect') as mock_connect:
            mock_connection = Mock()
            mock_connect.return_value = mock_connection
            
            # Test from_client method
            g = graphistry.client().spanner_from_client(mock_connection)
            
            # Verify configuration was set
            assert g is not None

    @pytest.mark.skipif(
        not HAS_SPANNER_CREDENTIALS,
        reason="Spanner credentials not configured"
    )
    def test_spanner_gql_complex_path(self):
        """Test Spanner GQL with more complex graph query."""
        g_client = graphistry.client().configure_spanner(
            instance_id=SPANNER_INSTANCE_ID,
            database_id=SPANNER_DATABASE_ID,
            credentials_file=SPANNER_SERVICE_ACCOUNT_JSON_PATH
        )
        
        g = g_client.spanner_gql("""
        SELECT 
            'node1' as source,
            'node2' as destination,
            'edge_type1' as edge_type,
            1.0 as weight
        UNION ALL
        SELECT 
            'node2' as source,
            'node3' as destination,
            'edge_type2' as edge_type,
            2.0 as weight
        """)
        
        assert g._nodes is not None and g._nodes.empty is False, "Nodes are empty"
        assert g._edges is not None and g._edges.empty is False, "Edges are empty"

    def test_spanner_error_handling(self):
        """Test error handling for invalid configurations."""
        with pytest.raises(TypeError):
            graphistry.configure_spanner()  # type: ignore


class TestSpannerMocked:
    """Test Spanner functionality with mocked dependencies when credentials not available."""
    
    @pytest.mark.skipif(not HAS_GOOGLE_MODULE, reason="Google module not installed")
    @patch('google.cloud.spanner_dbapi.connect')
    def test_spanner_client_creation_mocked(self, mock_connect):
        """Test Spanner client creation without real credentials."""
        mock_connection = Mock()
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = [('test_value',)]
        mock_cursor.description = [('test_col',)]
        mock_connection.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_connection
        
        # Configure Spanner
        g_client = graphistry.client().configure_spanner(
            project_id="test-project",
            instance_id="test-instance",
            database_id="test-database"
        )
        
        # Ensure the mock connection is used by setting it directly
        g_client.session.spanner._client = mock_connection
        
        df = g_client.spanner_gql_to_df("SELECT 'test' as test_col")
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert 'test_col' in df.columns

    def test_init_spanner_client_project_id_argument_order(self) -> None:
        """Test init_spanner_client forwards (instance_id, database_id, project=project_id)."""
        from graphistry.plugins.spanner import init_spanner_client
        from graphistry.plugins_types.spanner_types import SpannerConfig

        with _patch_spanner_connect() as mock_connect:
            mock_connection = Mock()
            mock_connect.return_value = mock_connection

            cfg = SpannerConfig(
                project_id="my-project",
                instance_id="my-instance",
                database_id="my-database",
            )
            conn = init_spanner_client(cfg)

            mock_connect.assert_called_once_with(
                "my-instance",
                "my-database",
                project="my-project",
            )
            assert conn is mock_connection
            assert conn.read_only is True

    def test_init_spanner_client_credentials_file_with_project_id(self) -> None:
        """Test init_spanner_client forwards project alongside credentials_file."""
        from graphistry.plugins.spanner import init_spanner_client
        from graphistry.plugins_types.spanner_types import SpannerConfig

        with _patch_spanner_connect() as mock_connect:
            mock_connection = Mock()
            mock_connect.return_value = mock_connection

            cfg = SpannerConfig(
                project_id="override-project",
                instance_id="my-instance",
                database_id="my-database",
                credentials_file="/tmp/fake-creds.json",
            )
            conn = init_spanner_client(cfg)

            mock_connect.assert_called_once_with(
                "my-instance",
                "my-database",
                project="override-project",
                credentials="/tmp/fake-creds.json",
            )
            assert conn is mock_connection
            assert conn.read_only is True

    def test_init_spanner_client_credentials_file_without_project_id(self) -> None:
        """Test init_spanner_client passes project=None when only credentials_file is given."""
        from graphistry.plugins.spanner import init_spanner_client
        from graphistry.plugins_types.spanner_types import SpannerConfig

        with _patch_spanner_connect() as mock_connect:
            mock_connection = Mock()
            mock_connect.return_value = mock_connection

            cfg = SpannerConfig(
                instance_id="my-instance",
                database_id="my-database",
                credentials_file="/tmp/fake-creds.json",
            )
            conn = init_spanner_client(cfg)

            mock_connect.assert_called_once_with(
                "my-instance",
                "my-database",
                project=None,
                credentials="/tmp/fake-creds.json",
            )
            assert conn is mock_connection
            assert conn.read_only is True


class _StubConnectionModule(types.ModuleType):
    connect: Mock

    def __init__(self, mock_connect: Mock) -> None:
        super().__init__("google.cloud.spanner_dbapi.connection")
        self.connect = mock_connect


@contextmanager
def _patch_spanner_connect() -> Iterator[Mock]:
    """Patch spanner_dbapi.connection.connect with or without google-cloud-spanner installed."""
    if HAS_GOOGLE_MODULE:
        with patch("google.cloud.spanner_dbapi.connection.connect") as mock_connect:
            yield mock_connect
        return

    mock_connect = Mock()
    google_mod = sys.modules.get("google") or types.ModuleType("google")
    cloud_mod = sys.modules.get("google.cloud") or types.ModuleType("google.cloud")
    dbapi_mod = types.ModuleType("google.cloud.spanner_dbapi")
    conn_mod = _StubConnectionModule(mock_connect)
    with patch.dict(
        sys.modules,
        {
            "google": google_mod,
            "google.cloud": cloud_mod,
            "google.cloud.spanner_dbapi": dbapi_mod,
            "google.cloud.spanner_dbapi.connection": conn_mod,
        },
    ):
        yield mock_connect


from graphistry.plugins.spanner import SpannerMixin


class TestSpannerDataFrames:
    """Unit tests for Spanner node/edge DataFrame conversion."""

    def test_get_edges_df_preserves_clashing_properties(self):
        json_data = [{
            "nodes": [],
            "edges": [{
                "label": "Transfers",
                "identifier": "e1",
                "source": "n1",
                "destination": "n2",
                "properties": {
                    "source": "wire",
                    "destination": "savings",
                    "identifier": "tx-9",
                    "label": "priority",
                    "amount": 5,
                },
            }],
        }]

        edges_df = SpannerMixin.get_edges_df(json_data)

        assert edges_df["source"].tolist() == ["n1"]
        assert edges_df["destination"].tolist() == ["n2"]
        assert edges_df["identifier"].tolist() == ["e1"]
        assert edges_df["label"].tolist() == ["Transfers"]
        assert edges_df["type"].tolist() == ["Transfers"]
        assert edges_df["source_property"].tolist() == ["wire"]
        assert edges_df["destination_property"].tolist() == ["savings"]
        assert edges_df["identifier_property"].tolist() == ["tx-9"]
        assert edges_df["label_property"].tolist() == ["priority"]
        assert edges_df["amount"].tolist() == [5]

    def test_get_nodes_df_preserves_clashing_properties_and_type_rename(self):
        json_data = [{
            "nodes": [
                {
                    "label": "Account",
                    "identifier": "n1",
                    "properties": {"identifier": "ACC-9", "label": "vip", "type": "checking"},
                },
                {
                    "label": "Account",
                    "identifier": "n2",
                    "properties": {"identifier": "ACC-8", "label": "std", "type": "savings"},
                },
            ],
            "edges": [],
        }]

        nodes_df = SpannerMixin.get_nodes_df(json_data)

        assert nodes_df["identifier"].tolist() == ["n1", "n2"]
        assert nodes_df["label"].tolist() == ["Account", "Account"]
        assert nodes_df["type"].tolist() == ["Account", "Account"]
        assert nodes_df["type_"].tolist() == ["checking", "savings"]
        assert nodes_df["identifier_property"].tolist() == ["ACC-9", "ACC-8"]
        assert nodes_df["label_property"].tolist() == ["vip", "std"]

    def test_clashing_property_avoids_existing_property_suffix(self):
        json_data = [{
            "nodes": [],
            "edges": [{
                "label": "Transfers",
                "identifier": "e1",
                "source": "n1",
                "destination": "n2",
                "properties": {
                    "source": "wire",
                    "source_property": "existing",
                },
            }],
        }]

        edges_df = SpannerMixin.get_edges_df(json_data)

        assert edges_df["source"].tolist() == ["n1"]
        assert edges_df["source_property"].tolist() == ["existing"]
        assert edges_df["source_property_"].tolist() == ["wire"]

    def test_unhashable_list_and_dict_properties_deduplicated(self):
        node = {
            "label": "Account",
            "identifier": "n1",
            "properties": {"tags": ["a", "b"], "meta": {"tier": 1}},
        }
        edge = {
            "label": "Transfers",
            "identifier": "e1",
            "source": "n1",
            "destination": "n2",
            "properties": {"flags": ["fast"], "extra": {"k": "v"}},
        }
        json_data = [
            {"nodes": [node, node], "edges": [edge, edge]},
            {"nodes": [node], "edges": [edge]},
        ]

        nodes_df = SpannerMixin.get_nodes_df(json_data)
        edges_df = SpannerMixin.get_edges_df(json_data)

        assert len(nodes_df) == 1
        assert nodes_df["tags"].tolist() == [["a", "b"]]
        assert nodes_df["meta"].tolist() == [{"tier": 1}]
        assert len(edges_df) == 1
        assert edges_df["flags"].tolist() == [["fast"]]
        assert edges_df["extra"].tolist() == [{"k": "v"}]

    def test_empty_and_none_properties(self):
        empty_nodes = SpannerMixin.get_nodes_df([])
        empty_edges = SpannerMixin.get_edges_df([])
        assert empty_nodes.empty
        assert empty_edges.empty

        json_data = [{
            "nodes": [{"label": "Account", "identifier": "n1", "properties": None}],
            "edges": [{
                "label": "Transfers",
                "identifier": "e1",
                "source": "n1",
                "destination": "n2",
                "properties": None,
            }],
        }]
        nodes_df = SpannerMixin.get_nodes_df(json_data)
        edges_df = SpannerMixin.get_edges_df(json_data)
        assert nodes_df["identifier"].tolist() == ["n1"]
        assert edges_df["source"].tolist() == ["n1"]
        assert edges_df["destination"].tolist() == ["n2"]

    def test_type_and_type_underscore_properties_avoid_duplicate_columns(self):
        json_data = [{
            "nodes": [{
                "label": "Account",
                "identifier": "n1",
                "properties": {"type": "checking", "type_": "existing_node"},
            }],
            "edges": [{
                "label": "Transfers",
                "identifier": "e1",
                "source": "n1",
                "destination": "n2",
                "properties": {"type": "wire", "type_": "existing_edge"},
            }],
        }]

        nodes_df = SpannerMixin.get_nodes_df(json_data)
        edges_df = SpannerMixin.get_edges_df(json_data)

        assert nodes_df.columns.is_unique
        assert nodes_df["type"].tolist() == ["Account"]
        assert nodes_df["type_"].tolist() == ["existing_node"]
        assert nodes_df["type__"].tolist() == ["checking"]

        assert edges_df.columns.is_unique
        assert edges_df["type"].tolist() == ["Transfers"]
        assert edges_df["type_"].tolist() == ["existing_edge"]
        assert edges_df["type__"].tolist() == ["wire"]

    def test_unhashable_dedup_returns_copy_and_handles_tuple_set_mixed_dict_keys(self):
        import warnings

        node = {
            "label": "Account",
            "identifier": "n1",
            "properties": {
                "type": "checking",
                "tags": ["a", "b"],
                "pair": (1, ["x"]),
                "groups": {"g1", "g2"},
                "mixed": {1: "int_key", "a": "str_key"},
            },
        }
        json_data = [{"nodes": [node, node], "edges": []}]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            nodes_df = SpannerMixin.get_nodes_df(json_data)

        setting_warnings = [
            w for w in caught if w.category.__name__ == "SettingWithCopyWarning"
        ]
        assert setting_warnings == []
        assert len(nodes_df) == 1
        assert nodes_df["type"].tolist() == ["Account"]
        assert nodes_df["type_"].tolist() == ["checking"]
        assert nodes_df["tags"].tolist() == [["a", "b"]]
        assert nodes_df["pair"].tolist() == [(1, ["x"])]
        assert nodes_df["groups"].tolist() == [{"g1", "g2"}]
        assert nodes_df["mixed"].tolist() == [{1: "int_key", "a": "str_key"}]

    def test_unhashable_dedup_bool_int_nan_and_custom_objects(self):
        import numpy as np

        class UnhashableWithSameRepr:
            __hash__ = None  # type: ignore[assignment]

            def __init__(self, payload: int):
                self.payload = payload

            def __repr__(self) -> str:
                return "UnhashableWithSameRepr(...)"

        arr_a = np.arange(2000)
        arr_b = np.arange(2000)
        arr_b[1000] = -1
        obj_a = UnhashableWithSameRepr(1)
        obj_b = UnhashableWithSameRepr(2)

        json_data = [{
            "nodes": [
                # bool vs int inside nested containers must not collide
                {"label": "Account", "identifier": "n_bool_int", "properties": {"vals": [1]}},
                {"label": "Account", "identifier": "n_bool_int", "properties": {"vals": [True]}},
                {"label": "Account", "identifier": "n_bool_int", "properties": {"vals": [0]}},
                {"label": "Account", "identifier": "n_bool_int", "properties": {"vals": [False]}},
                # nested NaN rows should deduplicate
                {"label": "Account", "identifier": "n_nan", "properties": {"vals": [float("nan")]}},
                {"label": "Account", "identifier": "n_nan", "properties": {"vals": [float("nan")]}},
                # large np.ndarray whose repr() truncates with '...' must not collapse distinct rows
                {"label": "Account", "identifier": "n_arr", "properties": {"vals": arr_a}},
                {"label": "Account", "identifier": "n_arr", "properties": {"vals": arr_a.copy()}},
                {"label": "Account", "identifier": "n_arr", "properties": {"vals": arr_b}},
                # custom unhashable objects with identical repr() must not collapse distinct rows
                {"label": "Account", "identifier": "n_obj", "properties": {"vals": obj_a}},
                {"label": "Account", "identifier": "n_obj", "properties": {"vals": obj_b}},
            ],
            "edges": [],
        }]

        nodes_df = SpannerMixin.get_nodes_df(json_data)

        assert len(nodes_df[nodes_df["identifier"] == "n_bool_int"]) == 4
        assert len(nodes_df[nodes_df["identifier"] == "n_nan"]) == 1
        assert len(nodes_df[nodes_df["identifier"] == "n_arr"]) == 2
        assert len(nodes_df[nodes_df["identifier"] == "n_obj"]) == 2
