import pandas as pd
import graphistry


def _optional_graph():
    nodes = pd.DataFrame({
        "id": ["source", "target", "isolated"],
        "num": [10, -5, 0],
        "tags": [["a", "b"], ["c"], []],
    })
    edges = pd.DataFrame({
        "src": ["source"],
        "dst": ["target"],
        "edge_id": ["e1"],
    })
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="edge_id")


def test_size_over_optional_match_preserves_nullable_int_on_pandas() -> None:
    g = _optional_graph()

    res_str = g.gfql("MATCH (n) OPTIONAL MATCH (n)-[e]->(m) RETURN n.id, size(m.id) AS s")
    df_str = res_str._nodes.set_index("n.id")
    assert pd.api.types.is_integer_dtype(df_str["s"].dtype)
    assert df_str.loc["source", "s"] == 6
    assert pd.isna(df_str.loc["target", "s"])
    assert pd.isna(df_str.loc["isolated", "s"])

    res_list = g.gfql("MATCH (n) OPTIONAL MATCH (n)-[e]->(m) RETURN n.id, size(m.tags) AS st")
    df_list = res_list._nodes.set_index("n.id")
    assert pd.api.types.is_integer_dtype(df_list["st"].dtype)
    assert df_list.loc["source", "st"] == 1
    assert pd.isna(df_list.loc["target", "st"])
    assert pd.isna(df_list.loc["isolated", "st"])


def test_sign_over_optional_match_preserves_nullable_int_on_pandas() -> None:
    g = _optional_graph()

    res = g.gfql("MATCH (n) OPTIONAL MATCH (n)-[e]->(m) RETURN n.id, sign(m.num) AS sg")
    df = res._nodes.set_index("n.id")
    assert pd.api.types.is_integer_dtype(df["sg"].dtype)
    assert df.loc["source", "sg"] == -1
    assert pd.isna(df.loc["target", "sg"])
    assert pd.isna(df.loc["isolated", "sg"])
