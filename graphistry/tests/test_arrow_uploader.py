# -*- coding: utf-8 -*-

import base64, graphistry, json, pandas as pd, pytest, unittest
try:
    import mock  # type: ignore
except ImportError:  # pragma: no cover - fallback for stdlib-only envs
    from unittest import mock

from graphistry import ArrowUploader
from graphistry.pygraphistry import PyGraphistry
from graphistry.exceptions import SsoPendingException

# TODO mock requests for testing actual effectful code


class TestArrowUploader_Core(unittest.TestCase):
    def test_au_init_plain(self):
        au = ArrowUploader()
        with pytest.raises(Exception):
            au.token
        with pytest.raises(Exception):
            au.dataset_id
        assert au.edges is None
        assert au.nodes is None
        assert au.node_encodings == {"bindings": {}}
        assert au.edge_encodings == {"bindings": {}}
        assert len(au.name) > 0
        assert not (au.metadata is None)

    def test_au_init_args(self):
        n = pd.DataFrame({"n": []})
        e = pd.DataFrame({"e": []})
        sbp = "s"
        vbp = "v"
        name = "n"
        des = "d"
        t = "t"
        d = "d"
        ne = {"point_color": "c"}
        ee = {"edge_color": "c"}
        m = {"n": "n"}
        ce = False
        au = ArrowUploader(
            server_base_path=sbp,
            view_base_path=vbp,
            name=name,
            description=des,
            edges=e,
            nodes=n,
            node_encodings=ne,
            edge_encodings=ee,
            token=t,
            dataset_id=d,
            metadata=m,
            certificate_validation=ce,
        )
        assert au.server_base_path == sbp
        assert au.view_base_path == vbp
        assert au.name == name
        assert au.description == des
        assert au.edges is e
        assert au.nodes is n
        assert au.edge_encodings == ee
        assert au.node_encodings == ne
        assert au.token == t
        assert au.dataset_id == d
        assert au.certificate_validation == ce

    def test_au_n_enc_mt(self):
        g = graphistry.bind()
        au = ArrowUploader()
        assert au.g_to_node_encodings(g) == {"bindings": {}}

    def test_au_n_enc_full(self):
        g = graphistry.bind(
            node="n",
            point_color="c",
            point_size="s",
            point_title="t",
            point_label="l",
            point_weight="w",
            point_opacity="o",
            point_icon="i",
            point_x="x",
            point_y="y",
        )
        g = g.encode_point_color("c", ["green"], as_categorical=True)
        au = ArrowUploader()
        assert au.g_to_node_encodings(g) == {
            "bindings": {
                "node": "n",
                "node_color": "c",
                "node_size": "s",
                "node_title": "t",
                "node_label": "l",
                "node_weight": "w",
                "node_opacity": "o",
                "node_icon": "i",
                "node_x": "x",
                "node_y": "y",
            },
            "complex": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "c",
                        "variation": "categorical",
                        "colors": ["green"],
                    }
                }
            },
        }

    def test_au_e_enc_mt(self):
        g = graphistry.bind()
        au = ArrowUploader()
        assert au.g_to_edge_encodings(g) == {"bindings": {}}

    def test_au_e_enc_full(self):
        g = graphistry.bind(
            source="s",
            destination="d",
            edge_color="c",
            edge_title="t",
            edge_label="l",
            edge_weight="w",
            edge_opacity="o",
            edge_icon="i",
            edge_size="s",
            edge_source_color="sc",
            edge_destination_color="dc",
        )
        g = g.encode_edge_color("c", ["green"], as_categorical=True)
        au = ArrowUploader()
        assert au.g_to_edge_encodings(g) == {
            "bindings": {
                "source": "s",
                "destination": "d",
                "edge_color": "c",
                "edge_title": "t",
                "edge_label": "l",
                "edge_weight": "w",
                "edge_opacity": "o",
                "edge_icon": "i",
                "edge_size": "s",
                "edge_source_color": "sc",
                "edge_destination_color": "dc",
            },
            "complex": {
                "default": {
                    "edgeColorEncoding": {
                        "graphType": "edge",
                        "encodingType": "color",
                        "attribute": "c",
                        "variation": "categorical",
                        "colors": ["green"],
                    }
                }
            },
        }

    def test_cascade_privacy_settings_default_global(self):
        PyGraphistry.session.privacy = None
        PyGraphistry.privacy()
        au = ArrowUploader()
        assert au.cascade_privacy_settings() == ('private', False, [], '20', '')

    def test_cascade_privacy_settings_global_override(self):
        PyGraphistry.session.privacy = None
        PyGraphistry.privacy(mode="public", notify=True)
        au = ArrowUploader()
        assert au.cascade_privacy_settings() == ('public', True, [], '10', '')

    def test_cascade_privacy_settings_local_override(self):
        PyGraphistry.session.privacy = None
        g = graphistry.bind().privacy(mode="public", notify=True)
        au = ArrowUploader()
        assert au.cascade_privacy_settings(**g._privacy) == ('public', True, [], '10', '')

    def test_cascade_privacy_settings_local_override_cascade(self):
        PyGraphistry.session.privacy = None
        PyGraphistry.privacy()
        g = graphistry.bind().privacy(mode="public", notify=True)
        au = ArrowUploader()
        assert au.cascade_privacy_settings(**g._privacy) == ('public', True, [], '10', '')


class TestArrowUploader_Comms(unittest.TestCase):
    def _mock_response(
        self, status=200, content="CONTENT", json_data=None, raise_for_status=None
    ):

        mock_resp = mock.Mock()
        # mock raise_for_status call w/optional error
        mock_resp.raise_for_status = mock.Mock()
        if raise_for_status:
            mock_resp.raise_for_status.side_effect = raise_for_status
        # set status code and content
        mock_resp.status_code = status
        mock_resp.content = content
        # add json data if provided
        if json_data:
            mock_resp.json = mock.Mock(return_value=json_data)
        return mock_resp

    @mock.patch("requests.post")
    def test_login(self, mock_post):

        mock_resp = self._mock_response(json_data={"token": "123"})
        mock_post.return_value = mock_resp

        au = ArrowUploader()
        tok = au.login(username="u", password="p").token

        assert tok == "123"

    @mock.patch("graphistry.arrow_uploader.inject_trace_headers")
    @mock.patch("requests.post")
    def test_create_dataset_injects_traceparent(self, mock_post, mock_inject):
        traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
        mock_inject.side_effect = lambda headers: {**headers, "traceparent": traceparent}
        mock_post.return_value = self._mock_response(json_data={"success": True, "data": {"dataset_id": "ds1"}})

        au = ArrowUploader(token="tok")
        au.create_dataset(
            {
                "node_encodings": {"bindings": {}},
                "edge_encodings": {"bindings": {"source": "src", "destination": "dst"}},
                "metadata": {},
                "name": "n",
                "description": "d",
            }
        )

        headers = mock_post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer tok"
        assert headers["traceparent"] == traceparent

    @mock.patch("graphistry.arrow_uploader.inject_trace_headers")
    @mock.patch("requests.post")
    def test_post_arrow_generic_injects_traceparent(self, mock_post, mock_inject):
        import pyarrow as pa

        traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
        mock_inject.side_effect = lambda headers: {**headers, "traceparent": traceparent}
        mock_resp = mock.Mock()
        mock_resp.status_code = 200
        mock_post.return_value = mock_resp

        au = ArrowUploader(token="tok", server_base_path="http://test")
        table = pa.Table.from_pydict({"src": [1], "dst": [2]})
        au.post_arrow_generic("api/v2/upload/datasets/ds/edges/arrow", "tok", table)

        headers = mock_post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer tok"
        assert headers["traceparent"] == traceparent


    @mock.patch('requests.post')
    def test_login_with_org_success(self, mock_post):

        mock_resp = self._mock_response(
            json_data={
                'token': '123',
                'active_organization': {
                    "slug": "mock-org",
                    'is_found': True,
                    'is_member': True,
                },
            }
        )
        mock_post.return_value = mock_resp

        au = ArrowUploader()
        response = au.login(username="u", password="p", org_name="mock-org")
        tok = response.token
        assert tok == "123"
        assert PyGraphistry.org_name() == "mock-org"

    @mock.patch('graphistry.arrow_uploader.ArrowUploader._switch_org')
    @mock.patch('requests.post')
    def test_login_invokes_switch_org(self, mock_post, mock_switch):

        mock_resp = self._mock_response(
            json_data={
                'token': '123',
                'active_organization': {
                    "slug": "mock-org",
                    'is_found': True,
                    'is_member': True
                }
        })
        mock_post.return_value = mock_resp

        au = ArrowUploader()
        au.login(username="u", password="p", org_name="mock-org")

        mock_switch.assert_called_once_with("mock-org", "123")

    @mock.patch('requests.post')
    def test_login_with_org_updates_client_session(self, mock_post):

        mock_resp = self._mock_response(
            json_data={
                'token': '123',
                'active_organization': {
                    "slug": "mock-org",
                    'is_found': True,
                    'is_member': True,
                },
            }
        )
        mock_post.return_value = mock_resp

        client = graphistry.client()
        client.session.org_name = None
        PyGraphistry.session.org_name = None

        au = ArrowUploader(client_session=client.session)
        au.login(username="u", password="p", org_name="mock-org")

        assert client.session.org_name == "mock-org"
        assert PyGraphistry.org_name() == "mock-org"

    @mock.patch('graphistry.arrow_uploader.ArrowUploader._switch_org')
    @mock.patch('requests.get')
    def test_pkey_login_invokes_switch_org(self, mock_get, mock_switch):

        mock_resp = self._mock_response(
            json_data={
                'token': '123',
                'active_organization': {
                    "slug": "mock-org",
                    'is_found': True,
                    'is_member': True,
                },
            }
        )
        mock_get.return_value = mock_resp

        au = ArrowUploader()
        au.pkey_login('id', 'secret', org_name="mock-org")

        mock_switch.assert_called_once_with("mock-org", "123")

    @mock.patch('requests.post')
    def test_login_with_org_old_server(self, mock_post):

        mock_resp = self._mock_response(json_data={'token': '123'})
        mock_post.return_value = mock_resp

        au = ArrowUploader()

        with pytest.raises(Exception):
            au.login(username="u", password="p", org_name="mock-org")

        with pytest.raises(Exception):
            au.token

    @mock.patch('requests.post')
    def test_login_with_org_invalid_org_name(self, mock_post):

        mock_resp = self._mock_response(
            json_data={
                'token': '123',
                'active_organization': {
                    "slug": "default-org",
                    'is_found': False,
                    'is_member': False
                }
        })
        mock_post.return_value = mock_resp

        au = ArrowUploader()

        with pytest.raises(Exception):
            au.login(username="u", password="p", org_name="mock-org")

        with pytest.raises(Exception):
            au.token

    @mock.patch('requests.post')
    def test_login_with_org_valid_org_name_not_member(self, mock_post):

        mock_resp = self._mock_response(
            json_data={
                'token': '123',
                'active_organization': {
                    "slug": "mock-org",
                    'is_found': True,
                    'is_member': False
                }
        })
        mock_post.return_value = mock_resp

        au = ArrowUploader()

        with pytest.raises(Exception):
            au.login(username="u", password="p", org_name="mock-org")

        with pytest.raises(Exception):
            au.token

    @mock.patch('requests.post')
    def test_sso_login_when_required_authentication(self, mock_post):

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'Required login',
                'data': {
                    'auth_url': 'https://sso-idp-host/authorize?state=xxuixld',
                    'state': 'xxuixld'
                }
        })
        mock_post.return_value = mock_resp

        au = ArrowUploader()

        au.sso_login(org_name="mock-org", idp_name="mock-idp")

        au.sso_state == 'xxuixld'
        au.sso_auth_url == 'https://sso-idp-host/authorize?state=xxuixld'

        with pytest.raises(Exception):
            au.token

    @mock.patch('requests.post')
    def test_sso_login_when_already_authenticated(self, mock_post):

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'User already authenticated',
                'data': {
                    #'state': 'xxuixld',
                    'token': '123',
                }
        })
        mock_post.return_value = mock_resp

        au = ArrowUploader()

        au.sso_login(org_name="mock-org", idp_name="mock-idp")
        #assert au.sso_state == 'xxuixld'
        assert au.token == '123'

    @mock.patch('requests.get')
    def test_sso_login_get_sso_token_ok(self, mock_get):

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': {
                        "slug": "mock-org",
                        'is_found': True,
                        'is_member': True
                    }
                }
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader()

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == 'mock-org'
        mock_switch.assert_called_once_with('mock-org', '123')

    @mock.patch('requests.get')
    def test_sso_get_token_state_not_ready_raises_pending(self, mock_get):
        # The endpoint answers status != OK on every poll until the browser
        # login completes. Must be typed retryable, not a generic failure --
        # the poll loop keys off SsoPendingException to keep waiting.
        mock_get.return_value = self._mock_response(
            json_data={'status': 'Failed', 'message': 'State is invalid'}
        )

        au = ArrowUploader()

        with self.assertRaises(SsoPendingException) as cm:
            au.sso_get_token(state='not-ready-yet')
        assert 'State is invalid' in str(cm.exception)

    @mock.patch('requests.get')
    def test_sso_get_token_status_less_body_raises_value_error(self, mock_get):
        # Proxy/DRF error body with no 'status' key is not "pending": it must reach the poll loop's
        # consecutive-error limit (ValueError) instead of retrying silently for the whole timeout.
        mock_get.return_value = self._mock_response(json_data={'detail': 'Not found.'})

        au = ArrowUploader()

        with self.assertRaises(ValueError) as cm:
            au.sso_get_token(state='ignored')
        assert not isinstance(cm.exception, SsoPendingException)

    @mock.patch('requests.get')
    def test_sso_get_token_missing_active_organization_no_caller_org(self, mock_get):
        # Site-wide SSO: server omits active_organization, caller passed no
        # org_name. Expect graceful fallback: no crash, org stays unset, no
        # _switch_org call. Also pin the observability contract: an INFO log
        # from this module fires on the fallback path.

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                }
        })
        mock_get.return_value = mock_resp

        client = PyGraphistry.client()
        client.session.org_name = None
        PyGraphistry.session.org_name = None

        au = ArrowUploader(client_session=client.session)

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            with self.assertLogs('graphistry.arrow_uploader', level='INFO') as log_ctx:
                au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name is None
        mock_switch.assert_not_called()
        assert any(
            'active_organization' in record.getMessage()
            for record in log_ctx.records
        ), "Expected an INFO log mentioning active_organization on the fallback path"

    @mock.patch('requests.get')
    def test_sso_get_token_missing_active_organization_preserves_caller_org(self, mock_get):
        # Layer 2: server silent + caller passed org_name. Caller-supplied
        # value is preserved; _switch_org IS called (best-effort; server didn't bind
        # us — caller value is just intent, validated lazily by next request).
        # Logged at WARNING because the asymmetric "caller asked, server
        # didn't bind" outcome is operationally interesting.

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                }
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader(org_name="caller-org")

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            with self.assertLogs('graphistry.arrow_uploader', level='WARNING') as log_ctx:
                au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == "caller-org"
        mock_switch.assert_called_once_with('caller-org', '123')  # Layer 2 now requests the switch itself
        assert any(
            record.levelname == 'WARNING' and 'caller-org' in record.getMessage()
            for record in log_ctx.records
        ), "Expected a WARNING log surfacing the caller-supplied org_name on the Layer-2 path"

    @mock.patch('requests.get')
    def test_sso_get_token_null_active_organization_falls_back(self, mock_get):
        # Server returns active_organization: None (vs absent). Same
        # graceful fallback path.

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': None,
                }
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader(org_name="caller-org")

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == "caller-org"
        mock_switch.assert_called_once_with('caller-org', '123')  # Layer 2 now requests the switch itself

    @mock.patch('requests.get')
    def test_sso_get_token_empty_slug_active_organization_falls_back(self, mock_get):
        # Server returns active_organization with an empty slug. Falsy slug
        # must NOT corrupt self.org_name (caller's value preserved) and must
        # NOT trigger _switch_org. Pins the `if slug:` falsy-guard contract
        # against future refactors that flip it to `if slug is not None:`.

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': {'slug': ''},
                }
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader(org_name="caller-org")

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == "caller-org"
        mock_switch.assert_called_once_with('caller-org', '123')  # Layer 2 now requests the switch itself

    @mock.patch('requests.get')
    def test_sso_get_token_non_dict_active_organization_falls_back(self, mock_get):
        # Defensive shape guard: if the server returns a non-dict value for
        # active_organization (string, list, scalar — never expected, but
        # defends against shape drift), the isinstance check must route to
        # the fallback path instead of crashing on .get('slug').

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': 'unexpected-string-shape',
                }
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader(org_name="caller-org")

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == "caller-org"
        mock_switch.assert_called_once_with('caller-org', '123')  # Layer 2 now requests the switch itself

    @mock.patch('requests.get')
    def test_sso_get_token_layer1_caller_server_mismatch_raises(self, mock_get):
        # Layer 1: server returned slug="server-bound" but caller asked for
        # "caller-acme". Strict raise — symmetric with username/password's
        # _finalize_login mismatch behavior. Avoids silent data-routing to
        # the wrong org.

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': {'slug': 'server-bound', 'is_found': True, 'is_member': True},
                }
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader(org_name="caller-acme")

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            with pytest.raises(Exception) as exc_info:
                au.sso_get_token(state='ignored-valid')

        assert 'server-bound' in str(exc_info.value)
        assert 'caller-acme' in str(exc_info.value)
        mock_switch.assert_not_called()

    @mock.patch('requests.get')
    def test_sso_get_token_layer1_caller_server_match_proceeds(self, mock_get):
        # Layer 1: caller and server agree on the org. No raise; the Hub already
        # bound it, so it is recorded verified and /switch/ is skipped.

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': {'slug': 'mock-org', 'is_found': True, 'is_member': True},
                }
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader(org_name="mock-org")

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == 'mock-org'
        mock_switch.assert_not_called()
        assert au._client_session.is_org_verified('123', 'mock-org')

    @mock.patch('requests.get')
    def test_sso_get_token_site_wide_slug_falls_back_to_personal_org(self, mock_get):
        # Defense-in-depth for the nexus SSO claim-to-org resolver bug: server
        # binds active_organization to the reserved site-wide sentinel org
        # (slug 'SITE') instead of a real org or nothing. No dataset can ever
        # be created under that org (server-side 403), so the client must NOT
        # accept it — treat as unbound and fall back to the server-confirmed
        # personal org (via GET /api/v2/my/organizations/), same as the
        # Layer-3 no-org-at-all path.

        sso_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': {'slug': 'SITE', 'is_found': True, 'is_member': True},
                }
        })
        orgs_resp = self._mock_response(json_data={
            'results': [
                {'slug': 'acme-team', 'is_personal': False},
                {'slug': 'site-user-personal', 'is_personal': True},
            ]
        })

        def _route(url, *args, **kwargs):
            return orgs_resp if '/api/v2/my/organizations/' in url else sso_resp
        mock_get.side_effect = _route

        client = PyGraphistry.client()
        client.session.org_name = None
        PyGraphistry.session.org_name = None

        au = ArrowUploader(client_session=client.session)

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            with self.assertLogs('graphistry.arrow_uploader', level='WARNING') as log_ctx:
                au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == 'site-user-personal'
        mock_switch.assert_called_once_with('site-user-personal', '123')
        assert any(
            record.levelname == 'WARNING' and 'SITE' in record.getMessage()
            for record in log_ctx.records
        ), "Expected a WARNING log surfacing the rejected site-wide org slug"

    @mock.patch('requests.get')
    def test_sso_get_token_site_wide_slug_case_insensitive(self, mock_get):
        # Server-side matching is case-insensitive (slug__iexact), so the
        # client-side guard must be too.

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {
                    'token': '123',
                    'active_organization': {'slug': 'site', 'is_found': True, 'is_member': True},
                }
        })
        mock_get.return_value = mock_resp

        client = PyGraphistry.client()
        client.session.org_name = None
        PyGraphistry.session.org_name = None

        au = ArrowUploader(client_session=client.session)

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name is None
        mock_switch.assert_not_called()

    @mock.patch('requests.get')
    def test_sso_get_token_layer3_personal_org_api_fallback(self, mock_get):
        # Layer 3: caller passed nothing, server didn't bind — server-confirmed
        # personal-org slug (via GET /api/v2/my/organizations/) is used.
        # Replaces the old JWT-username-slugify reconstruction with a real
        # lookup filtered on is_personal.

        sso_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {'token': '123'},
        })
        orgs_resp = self._mock_response(json_data={
            'results': [
                {'slug': 'other-team', 'is_personal': False},
                {'slug': 'newuser', 'is_personal': True},
            ]
        })

        def _route(url, *args, **kwargs):
            return orgs_resp if '/api/v2/my/organizations/' in url else sso_resp
        mock_get.side_effect = _route

        client = PyGraphistry.client()
        client.session.org_name = None
        PyGraphistry.session.org_name = None

        au = ArrowUploader(client_session=client.session)

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == '123'
        assert au.org_name == 'newuser'
        mock_switch.assert_called_once_with('newuser', '123')

    @mock.patch('requests.get')
    def test_sso_get_token_layer2_takes_precedence_over_layer3(self, mock_get):
        # Layer 2 must precede Layer 3: caller passed org_name AND JWT carries
        # a username — caller intent wins; do NOT silently fall back to JWT
        # username (that would re-introduce the BLOCKER B-1 surprise that
        # PR #1230 had).

        payload_dict = {'username': 'jwt-derived', 'exp': 9999999999}
        payload_b64 = base64.urlsafe_b64encode(
            json.dumps(payload_dict).encode()
        ).rstrip(b'=').decode()
        fake_jwt = f"eyJhbGciOiJIUzI1NiJ9.{payload_b64}.placeholder-signature"

        mock_resp = self._mock_response(
            json_data={
                'status': 'OK',
                'message': 'State is valid',
                'data': {'token': fake_jwt},
        })
        mock_get.return_value = mock_resp

        au = ArrowUploader(org_name="caller-acme")

        with mock.patch.object(ArrowUploader, "_switch_org") as mock_switch:
            au.sso_get_token(state='ignored-valid')

        assert au.token == fake_jwt
        assert au.org_name == 'caller-acme'  # NOT 'jwt-derived'
        mock_switch.assert_called_once_with('caller-acme', fake_jwt)  # Layer 2 now requests the switch itself


class TestPersonalOrgFromApi(unittest.TestCase):
    """Unit tests for ArrowUploader._personal_org_from_api — exercises the
    GET /api/v2/my/organizations/ lookup in isolation, separately from the
    sso_get_token integration tests."""

    def _mock_response(self, json_data, status_code=200):
        mock_resp = mock.Mock()
        mock_resp.status_code = status_code
        mock_resp.json.return_value = json_data
        mock_resp.text = json.dumps(json_data)
        return mock_resp

    @mock.patch('requests.get')
    def test_returns_slug_of_is_personal_org(self, mock_get):
        mock_get.return_value = self._mock_response({
            'results': [
                {'slug': 'acme-team', 'is_personal': False},
                {'slug': 'alice-personal', 'is_personal': True},
            ]
        })
        au = ArrowUploader()
        assert au._personal_org_from_api('tok') == 'alice-personal'

    @mock.patch('requests.get')
    def test_non_paginated_list_response(self, mock_get):
        # Defensive shape guard: tolerate a plain list too (no 'results' key).
        mock_get.return_value = self._mock_response([
            {'slug': 'alice-personal', 'is_personal': True},
        ])
        au = ArrowUploader()
        assert au._personal_org_from_api('tok') == 'alice-personal'

    @mock.patch('requests.get')
    def test_no_personal_org_in_results_returns_none(self, mock_get):
        mock_get.return_value = self._mock_response({
            'results': [{'slug': 'acme-team', 'is_personal': False}]
        })
        au = ArrowUploader()
        assert au._personal_org_from_api('tok') is None

    @mock.patch('requests.get')
    def test_empty_results_returns_none(self, mock_get):
        mock_get.return_value = self._mock_response({'results': []})
        au = ArrowUploader()
        assert au._personal_org_from_api('tok') is None

    @mock.patch('requests.get')
    def test_non_200_status_returns_none(self, mock_get):
        mock_get.return_value = self._mock_response({'detail': 'unauthorized'}, status_code=401)
        au = ArrowUploader()
        assert au._personal_org_from_api('tok') is None

    @mock.patch('requests.get')
    def test_unexpected_shape_returns_none(self, mock_get):
        mock_get.return_value = self._mock_response({'results': 'not-a-list'})
        au = ArrowUploader()
        assert au._personal_org_from_api('tok') is None

    @mock.patch('requests.get')
    def test_request_exception_returns_none(self, mock_get):
        mock_get.side_effect = Exception('connection error')
        au = ArrowUploader()
        assert au._personal_org_from_api('tok') is None
