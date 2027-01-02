from typing import Any
import hashlib
import logging
import os
import pandas as pd
import pandas.util as putil
import platform as p
import random
import string
import sys
import uuid
import warnings
from functools import lru_cache
from ipaddress import IPv6Address, ip_address
from urllib.parse import urlsplit

from graphistry.models.ModelDict import ModelDict
from .constants import VERBOSE, CACHE_COERCION_SIZE, TRACE


# #####################################

@lru_cache(maxsize=1)
def get_handler(short=False):
    if short:
        formatter = logging.Formatter("%(filename)s:%(lineno)s %(message)s\n")
    else:
        formatter = logging.Formatter("\n[%(filename)s:%(lineno)s - %(funcName)20s() ]   %(message)s\n")
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    return handler

def setup_logger(name='', verbose=VERBOSE, fullpath=TRACE):
    logger = logging.getLogger(name)

    env_level_used = None
    if verbose is not None:
        # Explicit 'verbose' argument takes precedence over environment variables
        if verbose:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.ERROR)
        env_level_used = None
    else:
        # GRAPHISTRY_LOG_LEVEL takes precedence over LOG_LEVEL; empty strings are treated as unset
        env_level = os.environ.get('GRAPHISTRY_LOG_LEVEL', None)
        if not env_level:
            env_level = os.environ.get('LOG_LEVEL', None)
        if not env_level:
            env_level = None
        env_level_used = env_level
        if env_level is not None:
            # setLevel() requires an uppercase level name or int; uppercase a common lowercase value
            level = env_level.upper()
            if level == 'TRACE':
                logger.setLevel(logging.DEBUG)
            else:
                logger.setLevel(level)

    if (
        not bool(logging.getLogger().handlers)
        and not logger.hasHandlers()  # don't double-attach (checks parent loggers too)
        and (verbose is not None or env_level_used)
    ):
        logger.addHandler(get_handler(short=False))

    logger.propagate = True
    return logger


# #####################################
# Caching utils

_cache_coercion_val = None


@lru_cache(maxsize=CACHE_COERCION_SIZE)
def cache_coercion_helper(k):
    return _cache_coercion_val


def cache_coercion(k, v):
    """
    Holds references to last 100 used coercions
    Use with weak key/value dictionaries for actual lookups
    """
    global _cache_coercion_val
    _cache_coercion_val = v

    out = cache_coercion_helper(k)
    _cache_coercion_val = None
    return out


class WeakValueWrapper:
    def __init__(self, v):
        self.v = v


def _hash_pdf_values(df: pd.DataFrame, *, index: bool = True) -> str:
    # can be 20% faster via to_parquet (see lmeyerov issue in pandas gh), but unclear if always available
    return hashlib.sha256(putil.hash_pandas_object(df, index=index).to_numpy().tobytes()).hexdigest()


def hash_pdf(df: pd.DataFrame) -> str:
    return _hash_pdf_values(df) + hashlib.sha256(str(df.columns).encode("utf-8")).hexdigest()


def hash_pdf_for_arrow(df: pd.DataFrame) -> str:
    """Include the schema information omitted by pandas row hashes and truncated Index displays."""
    schema = []
    encoded_positions = set()
    for pos, (name, column) in enumerate(df.items()):
        dtype = column.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            # Arrow preserves even unused dictionary entries and their order.
            categories = dtype.categories
            short = categories.tolist() if len(categories) <= 256 and categories.inferred_type == "string" else None
            if short is not None and sum(map(len, short)) <= 2048:
                detail = repr((dtype.ordered, categories.dtype, "strings", tuple(short)))
            else:
                hashes = putil.hash_pandas_object(categories, categorize=False)
                dictionary = hashlib.sha256(hashes.to_numpy().tobytes()).hexdigest()
                detail = repr((dtype.ordered, categories.dtype, categories.inferred_type, dictionary))
            # The ordered dictionary plus row codes fully determine a categorical column.
            detail += hashlib.sha256(column.cat.codes.to_numpy(copy=False).tobytes()).hexdigest()
            encoded_positions.add(pos)
        elif pd.api.types.is_object_dtype(dtype):
            # pandas can hash [1, "x"] and ["1", "x"] identically.
            kind = pd.api.types.infer_dtype(column, skipna=True)
            detail = f"object:{kind}"
            if kind in ("string", "bytes"):
                # Hash repeated text once per distinct value, retaining nulls and row order via codes.
                codes, labels = pd.factorize(column.to_numpy(copy=False))
                label_hashes = putil.hash_array(labels, categorize=False)
                detail += hashlib.sha256(codes.tobytes()).hexdigest()
                detail += hashlib.sha256(label_hashes.tobytes()).hexdigest()
                encoded_positions.add(pos)
        else:
            detail = repr(dtype)
        schema.append((name, detail))
    # Arrow discards the index. pandas needs it to hash frames with no columns.
    if encoded_positions:
        other = [i for i in range(len(schema)) if i not in encoded_positions]
        values = _hash_pdf_values(df.iloc[:, other], index=False) if other else ""
    else:
        values = _hash_pdf_values(df, index=not schema)
    return values + hashlib.sha256(repr(schema).encode("utf-8")).hexdigest()


def hash_memoize_helper(v: Any) -> str:

    if isinstance(v, dict):
        rolling = "{"
        for k2, v2 in v.items():
            rolling += f"{k2}:{hash_memoize_helper(v2)},"
        rolling += "}"
    elif isinstance(v, ModelDict):
        rolling = "{"
        for k2, v2 in v.items():
            rolling += f"{k2}:{hash_memoize_helper(v2)},"
        rolling += "}"
    elif isinstance(v, list):
        rolling = "["
        for i in v:
            rolling += f"{hash_memoize_helper(i)},"
        rolling += "]"
    elif isinstance(v, tuple):
        rolling = "("
        for i in v:
            rolling += f"{hash_memoize_helper(i)},"
        rolling += ")"
    elif isinstance(v, bool):
        rolling = "T" if v else "F"
    elif isinstance(v, int):
        rolling = str(v)
    elif isinstance(v, float):
        rolling = str(v)
    elif isinstance(v, str):
        rolling = v
    elif v is None:
        rolling = "N"
    elif isinstance(v, pd.DataFrame):
        rolling = hash_pdf(v)
    else:
        raise TypeError(f"Unsupported memoization type: {type(v)}")

    return rolling


def hash_memoize(v: Any) -> str:
    return hashlib.sha256(hash_memoize_helper(v).encode("utf-8")).hexdigest()





def _is_remote_http(url: str) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "http" or not parsed.hostname:
        return False
    host = parsed.hostname.rstrip(".")
    try:
        address = ip_address(host)
    except ValueError:
        return host != "localhost" and not host.endswith(".localhost")
    if isinstance(address, IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return not address.is_loopback


def make_iframe(url, height, extra_html="", override_html_style=None):
    id = uuid.uuid4()

    height_str = (
        f"{height}px"
        if isinstance(height, int) or isinstance(height, float)
        else str(height)
    )

    scrollbug_workaround = (
        """
            <script>
                try {
                  $("#%s").bind('mousewheel', function(e) { e.preventDefault(); });
                } catch (e) { console.error('exn catching scroll', e); }
            </script>
        """
        % id
    )

    style = None
    if override_html_style is not None:
        style = override_html_style
    else:
        style = (
            "width:100%%; height:%s; border: 1px solid #DDD; overflow: hidden"
            % height_str
        )

    iframe = """
            <iframe id="%s" src="%s"
                    allowfullscreen="true" webkitallowfullscreen="true" mozallowfullscreen="true"
                    oallowfullscreen="true" msallowfullscreen="true"
                    style="%s"
                    %s
            >
            </iframe>
        """ % (
        id,
        url,
        style,
        extra_html,
    )

    if _is_remote_http(url):
        iframe = f"""
            <div class="graphistry-warning-{id}" role="alert" hidden>
                This HTTPS notebook may block the HTTP plot as mixed content.
                Use an HTTPS URL for your Graphistry server.
            </div>
            <script>
                (() => {{
                    const {{protocol, origin, ancestorOrigins}} = window.location;
                    const isHttps = value => value.startsWith('https:');
                    if (protocol !== 'https:' && !isHttps(origin) &&
                            !Array.from(ancestorOrigins || []).some(isHttps)) {{
                        try {{
                            if (window.top.location.protocol !== 'https:') return;
                        }} catch {{
                            // A cross-origin sandbox may hide both the ancestors and top URL.
                            return;
                        }}
                    }}
                    for (const warning of document.getElementsByClassName('graphistry-warning-{id}')) {{
                        warning.hidden = false;
                    }}
                }})();
            </script>
        """ + iframe

    return iframe + scrollbug_workaround


def fingerprint() -> str:
    md5 = hashlib.md5()
    # Hostname, OS, CPU, MAC,
    data = [p.node(), p.system(), p.machine(), str(uuid.getnode())]
    md5.update("".join(data).encode("utf8"))

    from ._version import get_versions

    __version__ = get_versions()["version"]

    return "%s-pygraphistry-%s" % (md5.hexdigest()[:8], __version__)


def random_string(length):
    gibberish = [
        random.choice(string.ascii_uppercase + string.digits) for _ in range(length)
    ]
    return "".join(gibberish)


def in_ipython() -> bool:
    # Constraint: a running kernel has already imported IPython; importing it here is slow on the first call.
    if "IPython" not in sys.modules:
        return False
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and "IPKernelApp" in shell.config
    except Exception:  # a broken or mismatched IPython install must not break graphistry
        setup_logger(__name__).debug("IPython is imported but unusable; treating this as no notebook", exc_info=True)
        return False


def in_databricks():
    # FIXME: this is a hack
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        return True
    return False


def warn(msg):
    try:
        if in_ipython():
            import IPython

            IPython.utils.warn.warn(msg)
            return
    except:
        "ok"
    warnings.warn(RuntimeWarning(msg))


def error(msg):
    raise ValueError(msg)


def merge_two_dicts(a, b):
    c = a.copy()
    c.update(b)
    return c


def deprecated(message):
    """
    Marks a method as deprecated.

    :param message: Info regarding the deprecation.
    """

    def deprecated_decorator(func):
        def deprecated_func(*args, **kwargs):
            warnings.warn(
                "{} is a deprecated function. {}".format(func.__name__, message),
                category=DeprecationWarning,
                stacklevel=2,
            )
            warnings.simplefilter("default", DeprecationWarning)
            return func(*args, **kwargs)

        return deprecated_func

    return deprecated_decorator


# #############################################################################

def is_notebook():
    """Check if running in a notebook"""
    try:
        from IPython import get_ipython

        if "IPKernelApp" not in get_ipython().config:  # pragma: no cover
            raise ImportError("console")
            return False
        if "VSCODE_PID" in os.environ:  # pragma: no cover
            raise ImportError("vscode")
            return False
    except:
        return False
    else:  # pragma: no cover
        return True
    
    
def printmd(string, color=None, size=20):
    """Print markdown string in notebook"""
    from IPython.display import Markdown, display
    colorstr = "<span style='color:{};font-weight:200;font-size:{}px'>{}</span>".format(color, size, string)
    display(Markdown(colorstr))
