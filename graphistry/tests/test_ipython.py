import graphistry, IPython
import pytest
from common import NoAuthTestCase
from unittest.mock import patch
from graphistry.render.resolve_render_mode import resolve_cascaded
from graphistry.tests.test_plotter import Fake_Response, triangleEdges
from graphistry.util import make_iframe


@patch("webbrowser.open")
@patch("requests.post", return_value=Fake_Response())
class TestPlotterReturnValue(NoAuthTestCase):

    @patch("graphistry.render.resolve_render_mode.in_ipython")
    def test_no_ipython(self, mock_in_ipython, mock_post, mock_open):
        resolve_cascaded.cache_clear()
        mock_in_ipython.return_value = False
        url = graphistry.bind(source="src", destination="dst").plot(triangleEdges, render="browser")
        self.assertIn("fakedatasetname", url)
        # API v3 generates viztoken client-side (UUID), so we check it's present rather than value
        self.assertIn("viztoken=", url)
        self.assertTrue(mock_open.called)
        self.assertTrue(mock_post.called)

    @patch("graphistry.render.resolve_render_mode.in_ipython")
    def test_ipython(self, mock_in_ipython, mock_post, mock_open):
        resolve_cascaded.cache_clear()
        mock_in_ipython.return_value = True

        # The setUpClass in NoAuthTestCase only run once, so, reset the _is_authenticated to True here
        graphistry.pygraphistry.PyGraphistry._is_authenticated = True

        widget = graphistry.bind(source="src", destination="dst").plot(triangleEdges)
        self.assertIsInstance(widget, IPython.core.display.HTML)

        widget = graphistry.bind(source="src", destination="dst").plot(triangleEdges, render="ipython")
        self.assertIsInstance(widget, IPython.core.display.HTML)


def test_http_iframe_warns_in_https_notebooks():
    url = "http://viz.example.org:8080/graph?dataset=example"
    with patch("graphistry.util.uuid.uuid4", return_value="plot-id"):
        html = make_iframe(url, 400)
    assert 'class="graphistry-warning-plot-id" role="alert" hidden' in html
    assert "getElementsByClassName('graphistry-warning-plot-id')" in html
    assert "warning.hidden = false" in html
    assert "mixed content" in html
    assert "window.location.protocol === 'https:'" in html
    assert f'src="{url}"' in html
    assert html.count(url) == 1


@pytest.mark.parametrize("url", [
    "https://viz.example.org/graph",
    "//viz.example.org/graph",
    "http://localhost:8080/graph",
    "http://viz.localhost/graph",
    "http://127.0.0.2/graph",
    "http://[::1]/graph",
])
def test_iframe_without_mixed_content(url):
    html = make_iframe(url, 400)
    assert "mixed content" not in html
    assert f'src="{url}"' in html
