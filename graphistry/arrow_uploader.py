from typing import List, Optional, Dict, Any

import base64, io, json, pyarrow as pa, requests, sys

from graphistry.privacy import Mode, Privacy, ModeAction
from graphistry.otel import inject_trace_headers

from .client_session import ClientSession
from .ArrowFileUploader import ArrowFileUploader
from .io.metadata import (
    serialize_node_bindings,
    serialize_edge_bindings,
    serialize_node_encodings,
    serialize_edge_encodings
)

from .exceptions import TokenExpireException
from .validate.validate_encodings import validate_encodings
from .utils.requests import explain_connection_error, log_requests_error
from .util import setup_logger
from graphistry.models.types import ValidationParam
logger = setup_logger(__name__)


def _personal_org_from_jwt(token: str) -> Optional[str]:
    """Extract the username claim from a JWT payload, used as a personal-org slug.

    Trust chain: callers pass a JWT just received from the authenticated
    /api/v2/o/sso/oidc/jwt/{state}/ endpoint in the same exchange, so we decode
    the payload without local signature verification. The server re-validates
    the token signature on every subsequent request — an incorrect username
    can at worst route the session to an org the user isn't a member of (server
    rejects), not grant unauthorized access. Do NOT reuse this helper for
    tokens received from outside that trust chain.

    Server contract: ``personal_org.slug == jwt_payload.username`` for users
    auto-provisioned via SSO.

    Returns None on any decode/parse failure or missing/non-string username.
    """
    try:
        parts = token.split('.')
        if len(parts) < 2:
            return None
        # base64 padding: only the missing chars (0, 2, or 3); never extra.
        # Inputs whose stripped length is 1 mod 4 are invalid b64; the decode
        # call below will raise and the caller-level except returns None.
        segment = parts[1] + '=' * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(segment))
        if not isinstance(payload, dict):
            return None
        username = payload.get('username')
        return username if isinstance(username, str) and username else None
    except Exception as exc:
        logger.debug("@_personal_org_from_jwt: failed to extract username: %s", exc)
        return None


class ArrowUploader:

    def __init__(
        self,
        server_base_path: str = "http://nginx",
        view_base_path: str = "http://localhost",
        name: Optional[str] = None,
        description: Optional[str] = None,
        edges: Optional[pa.Table] = None,
        nodes: Optional[pa.Table] = None,
        node_encodings: Optional[Dict[str, Any]] = None,
        edge_encodings: Optional[Dict[str, Any]] = None,
        token: Optional[str] = None,
        dataset_id: Optional[str] = None,
        nodes_file_id: Optional[str] = None,
        edges_file_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        certificate_validation: bool = True,
        org_name: Optional[str] = None,
        client_session: Optional[ClientSession] = None,
    ) -> None:
        # NOTE: The global is used in standalone tests
        # in pygraphistry.py the client session is set from the caller
        if client_session is None:
            from .pygraphistry import PyGraphistry
            client_session = PyGraphistry.session

        self._client_session = client_session
        
        self.__name = name
        self.__description = description
        self.__server_base_path = server_base_path
        self.__view_base_path = view_base_path
        self.__token = token
        self.__dataset_id = dataset_id
        self.__nodes_file_id = nodes_file_id
        self.__edges_file_id = edges_file_id
        self.__edges = edges
        self.__nodes = nodes
        self.__node_encodings = node_encodings
        self.__edge_encodings = edge_encodings
        self.__metadata = metadata
        self.__certificate_validation = certificate_validation
        self.__org_name = org_name or self._client_session.org_name

        self.sso_auth_url: Optional[str] = None

        logger.debug("2. @ArrowUploader.__init__: After set self.org_name: %s, self.__org_name : %s", self.org_name, self.__org_name)
    
    @property
    def token(self) -> str:
        if self.__token is None:
            raise Exception("Not logged in")
        return self.__token

    @token.setter
    def token(self, token: Optional[str]):
        self.__token = token

    @property
    def org_name(self) -> Optional[str]:
        return self.__org_name

    @org_name.setter
    def org_name(self, org_name: str) -> None:
        self.__org_name = org_name

    @property
    def dataset_id(self) -> str:
        if self.__dataset_id is None:
            raise Exception("Must first create a dataset")
        return self.__dataset_id

    @dataset_id.setter
    def dataset_id(self, dataset_id: str):
        self.__dataset_id = dataset_id

    @property
    def nodes_file_id(self) -> str:
        if self.__nodes_file_id is None:
            raise Exception("Must first create a node file")
        return self.__nodes_file_id

    @nodes_file_id.setter
    def nodes_file_id(self, nodes_file_id: str):
        self.__nodes_file_id = nodes_file_id

    @property
    def edges_file_id(self) -> str:
        if self.__edges_file_id is None:
            raise Exception("Must first create an edges file")
        return self.__edges_file_id

    @edges_file_id.setter
    def edges_file_id(self, edges_file_id: str):
        self.__edges_file_id = edges_file_id

    @property
    def server_base_path(self) -> str:
        return self.__server_base_path

    @server_base_path.setter
    def server_base_path(self, server_base_path: str):
        self.__server_base_path = server_base_path

    @property
    def view_base_path(self) -> str:
        return self.__view_base_path

    @view_base_path.setter
    def view_base_path(self, view_base_path: str):
        self.__view_base_path = view_base_path

    @property
    def edges(self) -> Optional[pa.Table]:
        return self.__edges

    @edges.setter
    def edges(self, edges: Optional[pa.Table]):
        self.__edges = edges

    @property
    def nodes(self) -> Optional[pa.Table]:
        return self.__nodes

    @nodes.setter
    def nodes(self, nodes: Optional[pa.Table]):
        self.__nodes = nodes

    @property
    def node_encodings(self):
        if self.__node_encodings is None:
            return {'bindings': {}}
        return self.__node_encodings

    @node_encodings.setter
    def node_encodings(self, node_encodings):
        self.__node_encodings = node_encodings

    @property
    def edge_encodings(self):
        if self.__edge_encodings is None:
            return {'bindings': {}}
        return self.__edge_encodings
    
    @edge_encodings.setter
    def edge_encodings(self, edge_encodings):
        self.__edge_encodings = edge_encodings

    @property
    def name(self) -> str:
        if self.__name is None:
            return "untitled"
        return self.__name

    @name.setter
    def name(self, name):
        self.__name = name

    @property
    def description(self) -> str:
        if self.__description is None:
            return ""
        return self.__description

    @description.setter
    def description(self, description):
        self.__description = description


    @property
    def metadata(self):
        return {
            #'usertag': PyGraphistry._tag,
            'agent': 'pygraphistry',
            'apiversion' : '3',
            'agentversion': sys.modules['graphistry'].__version__,
            **(self.__metadata if not (self.__metadata is None) else {})
        }
    
    @metadata.setter
    def metadata(self, metadata):
        self.__metadata = metadata

    #########################################################################

    @property
    def certificate_validation(self):
        return self.__certificate_validation
    
    @certificate_validation.setter
    def certificate_validation(self, certificate_validation):
        self.__certificate_validation = certificate_validation


    ########################################################################3

    # @property
    # def sso_state(self) -> str:
    #     return getattr(self, '__sso_state', "")

    ########################################################################3

    # @property
    # def sso_auth_url(self) -> str:
    #     return getattr(self, '__sso_auth_url')

    ########################################################################3


    def _switch_org(self, org_name: Optional[str], token: Optional[str]) -> bool:
        """
        Ask the server to make org_name the session's active organization.

        Returns True when the server accepted the switch, False otherwise. A rejected
        or failed switch is not recorded, so a later call retries instead of silently
        skipping. Callers must not treat False as fatal: not every deployment exposes
        the switch endpoint, and login should still succeed.
        """
        if not org_name or not token:
            return False
        last = self._client_session._last_switched_org_token
        if last == (org_name, token):
            return True

        switch_url = f"{self.server_base_path}/api/v2/o/{org_name}/switch/"
        try:
            response = requests.post(
                switch_url,
                data={'slug': org_name},
                headers=inject_trace_headers({'Authorization': f'Bearer {token}'}),
                verify=self.certificate_validation,
            )
        except Exception as exc:
            logger.warning("Failed to switch organization %s: %s", org_name, exc)
            return False

        log_requests_error(response)
        if not (200 <= response.status_code < 300):
            logger.warning(
                "Server rejected switch to organization %s with HTTP %s; "
                "the session may remain bound to a different organization",
                org_name, response.status_code)
            return False

        self._client_session._last_switched_org_token = (org_name, token)
        from .pygraphistry import PyGraphistry
        if PyGraphistry.session is self._client_session:
            PyGraphistry.session._last_switched_org_token = (org_name, token)
        return True


    def login(self, username, password, org_name=None):
        # base_path = self.server_base_path

        json_data = {'username': username, 'password': password}
        if org_name:
            json_data.update({"org_name": org_name})

        url = f'{self.server_base_path}/api-token-auth/'
        with explain_connection_error(url):
            out = requests.post(
                url,
                verify=self.certificate_validation,
                headers=inject_trace_headers({}),
                json=json_data)
        log_requests_error(out)

        return self._finalize_login(out, org_name)

    def pkey_login(self, personal_key_id: str, personal_key_secret: str, org_name: Optional[str] = None) -> 'ArrowUploader':
        # json_data = {'personal_key_id': personal_key_id, 'personal_key_secret': personal_key}
        json_data = {}
        if org_name:
            json_data.update({"org_name": org_name})

        headers = {"Authorization": f'PersonalKey {personal_key_id}:{personal_key_secret}'}
        
        url = f'{self.server_base_path}/api/v2/auth/pkey/jwt/'

        with explain_connection_error(url):
            out = requests.get(
                url,
                verify=self.certificate_validation,
                json=json_data, headers=inject_trace_headers(headers))
        log_requests_error(out)
        return self._finalize_login(out, org_name)

    def _finalize_login(self, out: requests.Response, org_name: Optional[str]) -> 'ArrowUploader':
        from .pygraphistry import PyGraphistry
        json_response = None
        try:
            # Check HTTP status before parsing
            if not (200 <= out.status_code < 300):
                raise Exception(f"Login failed with HTTP {out.status_code}: {out.text}")
            
            json_response = out.json()
            token_value = json_response.get('token', None)
            if not token_value:
                raise Exception(
                    f"Server login response successful (HTTP {out.status_code}) but unexpected return format: "
                    f"missing 'token' key in response. Response content: {out.text}"
                )

            # A server may omit active_organization, send null, or send a non-dict.
            # All three mean "no organization bound". The dict default alone does not
            # cover a present-but-null key, which would raise AttributeError below.
            org = json_response.get('active_organization', None)
            if not isinstance(org, dict):
                org = {}
            logged_in_org_name = org.get('slug', None)
            if org_name:  # caller pass in org_name
                if not logged_in_org_name:  # no active_organization in JWT payload
                    raise Exception("You are not authorized to the organization '{}', or server does not support organization, please omit org_name parameter".format(org_name))
                else:
                    # if JWT response with org_name different than the pass in org_name
                    # => org_name not found and return default organization (currently is personal org)
                    if logged_in_org_name != org_name:
                        raise Exception("Login Organization is not found in your organization")

                is_found = org.get('is_found', None)
                is_member = org.get('is_member', None)

                if not is_found:
                    raise Exception("Organization {} is not found".format(org_name))
                
                if not is_member: 
                    raise Exception("You are not authorized or not a member of {}".format(org_name))

            if logged_in_org_name is None and org_name is None:
                if self._client_session.org_name is not None:
                    self._client_session.org_name = None
                if PyGraphistry.session.org_name is not None:
                    PyGraphistry.session.org_name = None
            else:
                if PyGraphistry.session.org_name is not None:
                    logger.debug("@ArrowUploder, handle login reponse, org_name: %s", PyGraphistry.session.org_name)
                self._client_session.org_name = logged_in_org_name
                PyGraphistry.session.org_name = logged_in_org_name 
                # PyGraphistry.org_name(logged_in_org_name)

            if logged_in_org_name:
                # Hashlink: graphistry/graphistry#2933 — Hub only honors org_name once /switch/ runs
                self._switch_org(logged_in_org_name, token_value)
        except Exception:
            logger.error('Error: %s', out, exc_info=True)
            raise
            
        self.token = token_value
        return self

    def sso_login(self, org_name: Optional[str] = None, idp_name: Optional[str] = None) -> 'ArrowUploader':
        """
        Koa, 04 May 2022    Get SSO login auth_url or token
        """
        # from .pygraphistry import PyGraphistry
        base_path = self.server_base_path

        if org_name is None and idp_name is None:
            logger.info("Login to site wide SSO")
            url = f'{base_path}/api/v2/g/sso/oidc/login/'
        elif org_name is not None and idp_name is None:
            logger.info("Login to %s organization level SSO", org_name)
            url = f'{base_path}/api/v2/o/{org_name}/sso/oidc/login/'
        elif org_name is not None and idp_name is not None:
            logger.info("Login to %s idp %s SSO", org_name, idp_name)
            url = f'{base_path}/api/v2/o/{org_name}/sso/oidc/login/{idp_name}/'
        else:
            raise ValueError("idp_name requires org_name for SSO login")

        # print("url : {}".format(url))
        with explain_connection_error(url):
            out = requests.post(
                url, data={'client-type': 'pygraphistry'},
                verify=self.certificate_validation,
                headers=inject_trace_headers({})
            )
        log_requests_error(out)

        json_response = None
        try:
            logger.debug("@ArrowUploader.sso_login, out.text: %s", out.text)
            json_response = out.json()
            logger.debug("@ArrowUploader.sso_login, json_response: %s", json_response)
            self.token = None  # type: ignore[assignment, unused-ignore]
            if not ('status' in json_response):
                raise Exception(out.text)
            else:
                if json_response['status'] == 'OK':
                    logger.debug("@ArrowUploader.sso_login, json_data : %s", json_response['data'])
                    if 'state' in json_response['data']:
                        self.sso_state = json_response['data']['state']
                        self.sso_auth_url = json_response['data']['auth_url']
                    else:
                        self.token = json_response['data']['token']
                elif json_response['status'] == 'ERR':
                    raise Exception(json_response['message'])

        except Exception:
            logger.error('Error: %s', out, exc_info=True)
            logger.error("There is error with the SSO login, please check your SSO and IDP configuration")
            raise
            
        return self

    def sso_get_token(self, state):
        """
        Koa, 04 May 2022    Use state to get token
        """

        # from .pygraphistry import PyGraphistry

        base_path = self.server_base_path
        url = f'{base_path}/api/v2/o/sso/oidc/jwt/{state}/'
        with explain_connection_error(url):
            out = requests.get(
                url,
                verify=self.certificate_validation,
                headers=inject_trace_headers({})
            )
        log_requests_error(out)
        json_response = None
        try:
            json_response = out.json()
            self.token = None
            if 'status' not in json_response:
                raise Exception(out.text)

            if json_response['status'] != 'OK':
                raise Exception(json_response.get('message', out.text))

            data = json_response.get('data', {})
            token_value = data.get('token')
            if not token_value:
                raise Exception("SSO response missing JWT token; cannot complete login")
            self.token = token_value

            active_org = data.get('active_organization')
            slug = active_org.get('slug') if isinstance(active_org, dict) else None

            if slug:
                # Layer 1: server-bound active_organization. Caller's intent
                # (self.org_name from register(org_name=...) or session) must
                # MATCH or be ABSENT. Symmetric with _finalize_login's strict
                # check for username/password (line ~309-316).
                if self.org_name and self.org_name != slug:
                    raise Exception(
                        f"SSO returned active_organization={slug!r}, but caller "
                        f"requested org_name={self.org_name!r}. To use the "
                        f"server-bound org, omit org_name from register(). To "
                        f"require {self.org_name!r}, configure per-org SSO "
                        f"routing for it server-side."
                    )
                logger.debug("@ArrowUploader.sso_get_token, org_name: %s", slug)
                self.org_name = slug
                self._switch_org(slug, token_value)
            elif self.org_name:
                # Layer 2: caller-supplied, server silent. Preserve caller
                # intent — subsequent authenticated requests will validate org
                # membership lazily. WARNING because the asymmetric outcome
                # (caller asked, server didn't bind) is operationally
                # interesting and worth investigating per-org SSO config.
                logger.warning(
                    "SSO did not bind active_organization but caller requested "
                    "org_name=%s; preserving caller value. Subsequent requests "
                    "will validate. Verify server-side per-org SSO config if "
                    "unintended.",
                    self.org_name
                )
            else:
                # Layer 3: caller didn't ask, server didn't bind. Try
                # JWT-derived personal-org fallback for first-login UX. See
                # _personal_org_from_jwt for the trust-chain rationale.
                fallback = _personal_org_from_jwt(token_value)
                if fallback:
                    logger.info(
                        "SSO did not bind active_organization; falling back to "
                        "JWT-derived personal org=%s", fallback
                    )
                    self.org_name = fallback
                    self._switch_org(fallback, token_value)
                else:
                    # Layer 4: nothing claimed, nothing bound, nothing inferable.
                    logger.info(
                        "SSO did not bind active_organization and no JWT "
                        "username present; site-wide SSO login completes with "
                        "no org binding."
                    )

        except Exception as e:
            logger.error('Unexpected SSO authentication error: %s', out, exc_info=True)
            raise e
            
        return self


    def refresh(self, token=None):
        if token is None:
            token = self.token

        base_path = self.server_base_path
        url = f'{base_path}/api/v2/auth/token/refresh'
        with explain_connection_error(url):
            out = requests.post(
                url,
                verify=self.certificate_validation,
                headers=inject_trace_headers({}),
                json={'token': token})
        log_requests_error(out)
        json_response = None
        try:
            json_response = out.json()
            if not ('token' in json_response):
                if (
                    "non_field_errors" in json_response and "Token has expired." in json_response["non_field_errors"]
                ):
                    raise TokenExpireException(out.text)
                raise Exception(out.text)
        except Exception as e:
            logger.error('Error: %s', out, exc_info=True)
            raise e
            
        self.token = out.json()['token']        
        return self
    
    def verify(self, token=None) -> bool:
        if token is None:
            token = self.token

        base_path = self.server_base_path
        url = f'{base_path}/api-token-verify/'
        with explain_connection_error(url):
            out = requests.post(
                url,
                verify=self.certificate_validation,
                headers=inject_trace_headers({}),
                json={'token': token})
        log_requests_error(out)
        return 200 <= out.status_code < 300

    def create_dataset(self, json, validate: ValidationParam = 'autofix', warn: bool = True):  # noqa: F811
        """Create dataset with optional encoding validation.

        Args:
            json: Dataset JSON payload
            validate: 'autofix' (continue), 'strict'/'strict-fast' (raise); True maps to 'strict', False maps to 'autofix'
            warn: If True and validate='autofix', emit warnings on validation errors. validate=False forces warn=False.
        """
        # Normalize validate parameter
        if validate is True:
            validate = 'strict'
        elif validate is False:
            validate = 'autofix'
            warn = False

        if validate in ('strict', 'strict-fast', 'autofix'):
            try:
                validate_encodings(
                    json.get('node_encodings', {}),
                    json.get('edge_encodings', {}),
                    self.nodes.column_names if self.nodes is not None else None,
                    self.edges.column_names if self.edges is not None else None)
            except ValueError as e:
                if validate in ('strict', 'strict-fast'):
                    # Strict mode: re-raise the exception
                    raise
                elif warn:
                    # Autofix + warn=True: emit warning, continue
                    from graphistry.util import warn as emit_warn
                    emit_warn(f"Encoding validation warning: {e}")
                # else: warn=False means silent, continue anyway
        tok = self.token
        if self.org_name: 
            json['org_name'] = self.org_name
        logger.debug("@ArrowUploder create_dataset json: %s", json)
        url = self.server_base_path + '/api/v2/upload/datasets/'
        with explain_connection_error(url):
            res = requests.post(
                url,
                verify=self.certificate_validation,
                headers=inject_trace_headers({'Authorization': f'Bearer {tok}'}),
                json=json)
        log_requests_error(res)
        try: 
            out = res.json()
            if not out['success']:
                raise Exception(out)
        except Exception as e:
            logger.error('Failed creating dataset: %s', res.text, exc_info=True)
            raise e
        
        self.dataset_id = out['data']['dataset_id']

        return out
        
    #PyArrow's table.getvalues().to_pybytes() fails to hydrate some reason, 
    #  so work around by consolidate into a virtual file and sending that
    def arrow_to_buffer(self, table: pa.Table):
        b = io.BytesIO()
        writer = pa.RecordBatchFileWriter(b, table.schema)
        writer.write_table(table)
        writer.close()
        return b.getvalue()


    def g_to_node_bindings(self, g):
        return serialize_node_bindings(g)

    def g_to_node_encodings(self, g):
        return serialize_node_encodings(g)

    def g_to_edge_bindings(self, g):
        return serialize_edge_bindings(g)

    def g_to_edge_encodings(self, g):
        return serialize_edge_encodings(g)


    def post(
        self,
        as_files: bool = True,
        memoize: bool = True,
        validate: ValidationParam = 'autofix',
        warn: bool = True,
        erase_files_on_fail: bool = True
    ) -> 'ArrowUploader':
        """Upload data to Graphistry server.

        Note: likely want to pair with self.maybe_post_share_link(g)

        Args:
            as_files: Upload as separate files (default True)
            memoize: Memoize conversions and reuse of previously uploaded files (default True)
            validate: 'autofix' (continue), 'strict'/'strict-fast' (raise); True maps to 'strict', False maps to 'autofix'
            warn: If True and validate='autofix', emit warnings on validation errors. validate=False forces warn=False.
            erase_files_on_fail: Clean up files on failure (default True)
        """
        logger.debug("@ArrowUploader.post, self.org_name : %s", self.org_name)
        if as_files:

            file_uploader = ArrowFileUploader(self)
            file_opts = {'name': self.name + ' edges'}
            if self.org_name:
                file_opts['org_name'] = self.org_name
            upload_url_opts = 'erase=true' if erase_files_on_fail else 'erase=false'

            if self.edges is None:
                raise ValueError("edges table is None")
            e_file_id, _ = file_uploader.create_and_post_file(
                self.edges, file_opts=file_opts, upload_url_opts=upload_url_opts, memoize=memoize
            )
            self.edges_file_id = e_file_id

            if not (self.nodes is None):
                n_file_id, _ = file_uploader.create_and_post_file(
                    self.nodes, file_opts=file_opts, upload_url_opts=upload_url_opts, memoize=memoize
                )
                self.nodes_file_id = n_file_id

            self.create_dataset({
                "node_encodings": self.node_encodings,
                "edge_encodings": self.edge_encodings,
                "metadata": self.metadata,
                "name": self.name,
                "description": self.description,
                "edge_files": [ e_file_id ],
                **({"node_files": [ n_file_id ] if not (self.nodes is None) else []})
            }, validate=validate, warn=warn)

        else:

            self.create_dataset({
                "node_encodings": self.node_encodings,
                "edge_encodings": self.edge_encodings,
                "metadata": self.metadata,
                "name": self.name,
                "description": self.description
            }, validate=validate, warn=warn)

            self.post_edges_arrow()

            if not (self.nodes is None):
                self.post_nodes_arrow()

        return self


    ###########################################


    def cascade_privacy_settings(
        self,
        mode: Optional[Mode] = None,
        notify: Optional[bool] = None,
        invited_users: Optional[List[str]] = None,
        mode_action: Optional[ModeAction] = None,
        message: Optional[str] = None
    ):
        """
        Cascade:
            - local (passed in)
            - session
            - hard-coded
        """

        session_privacy = self._client_session.privacy
        if session_privacy is not None:
            if mode is None:
                mode = session_privacy.get('mode')
            if notify is None:
                notify = session_privacy.get('notify')
            if invited_users is None:
                invited_users = session_privacy.get('invited_users')
            if mode_action is None:
                mode_action = session_privacy.get('mode_action')
            if message is None:
                message = session_privacy.get('message')

        if mode is None:
            mode = 'private'
        if notify is None:
            notify = False
        if invited_users is None:
            invited_users = []
        if mode_action is None:
            if mode == 'private':
                mode_action = '20'  # send default as 'edit'
            else:
                mode_action = '10'
        if message is None:
            message = ''

        return mode, notify, invited_users, mode_action, message


    def post_share_link(
        self,
        obj_pk: str,
        obj_type: str = 'dataset',
        privacy: Optional[Privacy] = None
    ):
        """
        Set sharing settings. Any settings not passed here will cascade from PyGraphistry or defaults
        """

        mode, notify, invited_users, mode_action, message = self.cascade_privacy_settings(**(privacy or {}))

        path = self.server_base_path + '/api/v2/share/link/'
        tok = self.token
        with explain_connection_error(path):
            res = requests.post(
                path,
                verify=self.certificate_validation,
                headers=inject_trace_headers({'Authorization': f'Bearer {tok}'}),
                json={
                    'obj_pk': obj_pk,
                    'obj_type': obj_type,
                    'mode': mode,
                    'notify': notify,
                    'invited_users': invited_users,
                    'mode_action': mode_action,
                    'message': message
                })
        log_requests_error(res)

        if res.status_code != requests.codes.ok:
            logger.error('Failed setting sharing status (code %s): %s', res.status_code, res.text, exc_info=True)

        if res.status_code == 404:
            raise Exception(f'Code not find resource {path}; is your server location correct and does it support sharing?')

        if res.status_code == 403:
            raise Exception(f'Permission denied ({path}); do you have edit access and does your account having sharing enabled?')

        try:
            out = res.json()
            logger.debug('Server create file response: %s', out)
            if res.status_code != requests.codes.ok:
                res.raise_for_status()
        except Exception as e:
            logger.error('Unexpected error setting sharing settings: %s', res.text, exc_info=True)
            raise e

        logger.debug('Set privacy: mode %s, notify %s, users %s, mode_action %s, message: %s', mode, notify, invited_users, mode_action, message)
        
        return out


    ###########################################


    def post_edges_arrow(self, arr: Optional[pa.Table] = None, opts=''):
        if arr is None:
            arr = self.edges
        if arr is None:
            raise ValueError("edges table is None")
        return self.post_arrow(arr, 'edges', opts) 

    def post_nodes_arrow(self, arr: Optional[pa.Table] = None, opts=''):
        if arr is None:
            arr = self.nodes
        if arr is None:
            raise ValueError("nodes table is None")
        return self.post_arrow(arr, 'nodes', opts) 

    def post_arrow(self, arr: pa.Table, graph_type: str, opts: str = ''):
        dataset_id = self.dataset_id
        tok = self.token
        sub_path = f'api/v2/upload/datasets/{dataset_id}/{graph_type}/arrow'

        try:
            resp = self.post_arrow_generic(sub_path, tok, arr, opts)
            out = resp.json()
            if not ('success' in out) or not out['success']:
                raise Exception('No success indicator in server response')
            return out
        except requests.exceptions.HTTPError as e:
            logger.error('Failed to post arrow to %s (%s)', sub_path, "{}/{}{}".format(self.server_base_path, sub_path, f"?{opts}" if len(opts) > 0 else ""), exc_info=True)
            logger.error('%s', e)
            logger.error('%s', e.response.text if e.response else None)
            raise e
        except Exception as e:
            logger.error('Failed to post arrow to %s', sub_path, exc_info=True)
            raise e

    def post_arrow_generic(self, sub_path: str, tok: str, arr: pa.Table, opts='') -> requests.Response:
        buf = self.arrow_to_buffer(arr)

        base_path = self.server_base_path

        url = f'{base_path}/{sub_path}'
        if len(opts) > 0:
            url = f'{url}?{opts}'
        with explain_connection_error(url):
            resp = requests.post(
                url,
                verify=self.certificate_validation,
                headers=inject_trace_headers({'Authorization': f'Bearer {tok}'}),
                data=buf)
        log_requests_error(resp)

        if resp.status_code != requests.codes.ok:

            log_requests_error(resp)
            resp.raise_for_status()

        return resp
    ###########################################


    #TODO refactor to be part of post()
    def maybe_post_share_link(self, g) -> bool:
        """
            Skip if never called .privacy()
            Return True/False based on whether called
        """
        session_privacy = self._client_session.privacy
        logger.debug('Privacy: global (%s), local (%s)', session_privacy or 'None', g._privacy or 'None')
        if session_privacy is not None or g._privacy is not None:
            self.post_share_link(self.dataset_id, 'dataset', g._privacy)
            return True

        return False


    def post_g(self, g, name=None, description=None):
        """
        Warning: main post() does not call this
        """

        self.edge_encodings = self.g_to_edge_encodings(g)
        self.node_encodings = self.g_to_node_encodings(g)
        if not (name is None):
            self.name = name
        if not (description is None):
            self.description = description

        self.edges = pa.Table.from_pandas(g._edges, preserve_index=False).replace_schema_metadata({})
        if not (g._nodes is None):
            self.nodes = pa.Table.from_pandas(g._nodes, preserve_index=False).replace_schema_metadata({})

        out = self.post()
        self.maybe_post_share_link(g)

        return out
    
    def post_edges_file(self, file_path, file_type='csv'):
        return self.post_file(file_path, 'edges', file_type)

    def post_nodes_file(self, file_path, file_type='csv'):
        return self.post_file(file_path, 'nodes', file_type)

    def post_file(self, file_path, graph_type='edges', file_type='csv'):

        dataset_id = self.dataset_id
        tok = self.token
        base_path = self.server_base_path
        
        url = f'{base_path}/api/v2/upload/datasets/{dataset_id}/{graph_type}/{file_type}'
        with open(file_path, 'rb') as file, explain_connection_error(url):
            out = requests.post(
                url,
                verify=self.certificate_validation,
                headers=inject_trace_headers({'Authorization': f'Bearer {tok}'}),
                data=file.read()).json()
            log_requests_error(out)
            if not out['success']:
                raise Exception(out)
            
            return out
