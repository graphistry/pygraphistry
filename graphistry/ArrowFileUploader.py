import sys, threading, hashlib, base64, json, copy
from collections import OrderedDict
from typing import Any, Optional, Tuple, Protocol
from urllib.parse import urlsplit, urlunsplit
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import requests

from graphistry.utils.requests import log_requests_error
from graphistry.otel import inject_trace_headers
from .util import setup_logger

logger = setup_logger(__name__)


class _UploadScope(Protocol):
    server_base_path: str
    org_name: Optional[str]
    token: str

# (server, org, principal kind/value, metadata hash) -> full hash -> result.
_CACHE: "OrderedDict[Tuple[str, Optional[str], str, str, int], OrderedDict[int, Tuple[str, dict]]]" = OrderedDict()
_CACHE_LOCK = threading.RLock()
_MAX_CACHE_ENTRIES = 1024
_MAX_SAMPLE_COLS = 20  # cap for cheap sampling


def _canonical_server_base_path(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parts = urlsplit(value.strip())
        scheme = parts.scheme.lower()
        host = parts.hostname
        if (
            scheme not in ("http", "https") or not host
            or parts.username is not None or parts.password is not None
        ):
            return None
        if parts.query or parts.fragment:
            return None
        port = parts.port
        host = host.lower()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
            host = f"{host}:{port}"
        path = parts.path.rstrip("/")
        return urlunsplit((scheme, host, path, "", ""))
    except (TypeError, ValueError):
        return None


def _principal_from_jwt(token: Optional[str]) -> Optional[Tuple[str, str]]:
    """Return a namespaced principal claim, or None when it cannot be derived."""
    if not isinstance(token, str):
        return None
    try:
        # Unverified claims only partition identical content; the server still authorizes each file ID use.
        parts = token.split(".")
        if len(parts) != 3 or not parts[1]:
            return None
        segment = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(segment))
        if not isinstance(payload, dict):
            return None
        user_id = payload.get("user_id")
        if user_id is not None:
            if isinstance(user_id, bool) or not isinstance(user_id, (str, int)):
                return None
            value = str(user_id)
            return ("user_id", value) if value else None
        username = payload.get("username")
        return ("username", username) if isinstance(username, str) and username else None
    except Exception:
        return None


def _cache_scope(
    uploader: _UploadScope, token: Optional[str]
) -> Optional[Tuple[str, Optional[str], str, str]]:
    """Read scope from this uploader; malformed or incomplete scope disables reuse."""
    try:
        server = _canonical_server_base_path(uploader.server_base_path)
        org = uploader.org_name
        if org is not None and not isinstance(org, str):
            return None
        principal = _principal_from_jwt(token)
        if server is None or principal is None:
            return None
        return server, org or None, principal[0], principal[1]
    except Exception:
        return None


class ArrowFileUploader():
    """
        Implement file API with focus on Arrow support

        Upload reuse is content-based and held in a bounded process-wide cache scoped
        to server, organization, and the authenticated principal. Each hit returns a
        copy of the cached response.

        Example: Upload files with scoped content reuse
            uploader : ArrowUploader
            arr : pa.Table
            afu = ArrowFileUploader(uploader)

            file1_id = afu.create_and_post_file(arr)[0]
            file2_id = afu.create_and_post_file(arr)[0]

            assert file1_id == file2_id # memoizes by default for equal table contents

        Example: Explicitly create a file and upload data for it
            uploader : ArrowUploader
            arr : pa.Table
            afu = ArrowFileUploader(uploader)

            file1_id = afu.create_file()
            afu.post_arrow(arr, file_id)

            file2_id = afu.create_file()
            afu.post_arrow(arr, file_id)

            assert file1_id != file2_id

    """

    uploader : Any = None  # ArrowUploader, circular

    def __init__(self, uploader) -> None:
        self.uploader = uploader


    def create_file(self, file_opts: dict = {}) -> str:
        """
            Creates File and returns file_id str.
            
            Defauls:
              - file_type: 'arrow'

            See File REST API for file_opts
        """

        tok = self.uploader.token

        json_extended = {
            'file_type': 'arrow',
            'agent_name': 'pygraphistry',
            'agent_version': sys.modules['graphistry'].__version__,
            **file_opts
        }

        res = requests.post(
            self.uploader.server_base_path + '/api/v2/files/',
            verify=self.uploader.certificate_validation,
            headers=inject_trace_headers({'Authorization': f'Bearer {tok}'}),
            json=json_extended)
        log_requests_error(res)

        try:
            out = res.json()
            logger.debug('Server create file response: %s', out)
            if res.status_code != requests.codes.ok:
                res.raise_for_status()
        except Exception as e:
            logger.error('Failed creating file: %s', res.text, exc_info=True)
            raise e
        
        return out['file_id']

    def post_arrow(self, arr: pa.Table, file_id: str, url_opts: str = 'erase=true') -> dict:
        """
            Upload new data to existing file id

            Default url_opts='erase=true' throws exceptions on parse errors and deletes upload.

            See File REST API for url_opts (file upload)
        """

        sub_path = f'api/v2/upload/files/{file_id}'
        tok = self.uploader.token

        res = self.uploader.post_arrow_generic(sub_path, tok, arr, url_opts)

        try:
            out = res.json()
            logger.debug('Server upload file response: %s', out)
            if not out['is_valid']:
                if out['is_uploaded']:
                    raise RuntimeError("Uploaded file contents but cannot parse (file_id still valid), see errors", out['errors'])
                else:
                    raise RuntimeError("Erased uploaded file contents upon failure (file_id still valid), see errors", out['errors'])
            return out
        except Exception as e:
            logger.error('Failed uploading file: %s', res.text, exc_info=True)
            raise e

    ###

    def create_and_post_file(
        self,
        arr: pa.Table,
        file_id: Optional[str] = None,
        file_opts: dict = {},
        upload_url_opts: str = "erase=true",
        memoize: bool = True,
    ) -> Tuple[str, dict]:
        """
        Create a new file (unless `file_id` supplied) and upload `arr`.

        If `memoize` is True (default):

        * Returns a cached `file_id` when there is a hash match for the table,
          in the file_id cache.
        """
        cache_token: Optional[str] = None
        if memoize:
            try:
                cache_token = self.uploader.token
            except Exception:
                pass
        scope = _cache_scope(self.uploader, cache_token) if memoize else None
        cache_prefix = (*scope, _hash_metadata(arr)) if scope is not None else None
        bucket: Optional[OrderedDict[int, Tuple[str, dict]]] = None
        full_hash: Optional[int] = None
        if cache_prefix is not None:
            with _CACHE_LOCK:
                bucket = _CACHE.get(cache_prefix)
                if bucket is not None:
                    _CACHE.move_to_end(cache_prefix)

            if bucket is not None:
                full_hash = _hash_full_table(arr)
                with _CACHE_LOCK:
                    bucket = _CACHE.get(cache_prefix)
                    cached = bucket.get(full_hash) if bucket is not None else None
                    if cached is not None and bucket is not None:
                        bucket.move_to_end(full_hash)
                        _CACHE.move_to_end(cache_prefix)
                        logger.debug("Memoisation hit (md=%s, full=%s)", cache_prefix[-1], full_hash)
                        return cached[0], copy.deepcopy(cached[1])

        # Fresh upload
        if file_id is None:
            file_id = self.create_file(file_opts)

        # Upload
        resp = self.post_arrow(arr, file_id, upload_url_opts)

        if cache_prefix is not None and (
            cache_token is None or cache_token not in repr(resp)
        ):
            full_hash = _hash_full_table(arr) if full_hash is None else full_hash
            with _CACHE_LOCK:
                bucket = _CACHE.get(cache_prefix)
                if bucket is None:
                    bucket = OrderedDict()
                    _CACHE[cache_prefix] = bucket
                bucket[full_hash] = (file_id, copy.deepcopy(resp))
                bucket.move_to_end(full_hash)
                _CACHE.move_to_end(cache_prefix)
                while sum(len(items) for items in _CACHE.values()) > _MAX_CACHE_ENTRIES:
                    oldest_prefix = next(iter(_CACHE))
                    oldest_bucket = _CACHE[oldest_prefix]
                    oldest_bucket.popitem(last=False)
                    if not oldest_bucket:
                        del _CACHE[oldest_prefix]
                logger.debug("Memoised new upload (md=%s, full=%s)", cache_prefix[-1], full_hash)

        return file_id, resp


def _hash_metadata(table: pa.Table, max_cols: int = _MAX_SAMPLE_COLS) -> int:
    """
    Fast, approximate 64-bit digest of *shape*:
        schema + metadata + col order + bytes + rows + sampled values
    """
    digest = hashlib.sha256()

    schema_str = str(table.schema)
    meta_items = tuple(sorted((table.schema.metadata or {}).items()))
    col_names = tuple(table.column_names)
    num_rows = table.num_rows

    # total bytes – cheap property in >=1.0, fallback otherwise
    if hasattr(table, "nbytes"):
        nbytes = table.nbytes
    else:
        nbytes = 0

    digest.update(schema_str.encode())
    digest.update(str(meta_items).encode())
    digest.update(str(col_names).encode())
    digest.update(str(num_rows).encode())
    digest.update(str(nbytes).encode())

    # sample first / last row values (bulk, not scalar loop)
    if num_rows:
        ncols = min(len(col_names), max_cols)
        for i in range(ncols):
            col = table.column(i)
            try:
                first_v = col.slice(0, 1).to_pylist()[0]
                last_v = col.slice(num_rows - 1, 1).to_pylist()[0]
            except Exception:
                first_v = last_v = None
            digest.update(str(first_v).encode())
            digest.update(str(last_v).encode())

    return int.from_bytes(digest.digest()[:8], "big", signed=False)


class _DigestSink:
    """File-like sink that hashes IPC output without retaining serialized bytes."""

    def __init__(self) -> None:
        self.digest = hashlib.sha256()
        self.bytes_written = 0
        self.closed = False

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        self.bytes_written += len(data)
        return len(data)

    def flush(self) -> None:
        return None

    def tell(self) -> int:
        return self.bytes_written

    def writable(self) -> bool:
        return True

    def close(self) -> None:
        self.closed = True


def _hash_full_table(table: pa.Table) -> int:
    """Precise 64-bit digest of the table's logical Arrow IPC stream."""
    sink = _DigestSink()
    with pa.PythonFile(sink, mode="w") as output:
        with pa_ipc.new_stream(output, table.schema) as writer:
            writer.write_table(table)
    return int.from_bytes(sink.digest.digest()[:8], "big", signed=False)
