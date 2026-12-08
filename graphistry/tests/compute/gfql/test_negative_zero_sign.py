import math

import pandas as pd

import graphistry


def _sign(value: float) -> float:
    return math.copysign(1.0, value)


def test_unary_minus_keeps_sign_of_zero_on_pandas() -> None:
    g = graphistry.nodes(pd.DataFrame({'id': [1], 'x': [0.0]}), 'id')
    out = g.gfql('MATCH (n) RETURN -n.x AS v, -0.0 AS lit')._nodes
    assert _sign(out['v'].iloc[0]) == -1.0
    assert _sign(out['lit'].iloc[0]) == -1.0
