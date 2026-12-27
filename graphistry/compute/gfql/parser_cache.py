import hashlib
import json
import os
import stat
import sys
import uuid
from typing import BinaryIO, Mapping, Optional, Protocol, TypeVar, Union

_CACHE_FORMAT = 1
_ENV_SWITCH = "GRAPHISTRY_GFQL_PARSER_CACHE"
_ENV_DIR = "GRAPHISTRY_GFQL_PARSER_CACHE_DIR"
_DISABLE_VALUES = frozenset({"0", "false", "off"})

_ParserT_co = TypeVar("_ParserT_co", bound="_SaveableParser", covariant=True)
_OptionValue = Union[bool, int, str, None]


class _SaveableParser(Protocol):
    def save(self, f: BinaryIO) -> None:
        ...


class _LarkClass(Protocol[_ParserT_co]):
    def __call__(self, grammar: str, **options: _OptionValue) -> _ParserT_co:
        ...

    def load(self, f: BinaryIO) -> _ParserT_co:
        ...


def _base_dir() -> Optional[str]:
    override = os.environ.get(_ENV_DIR)
    if override:
        return override if os.path.isabs(override) else None
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA", "")
    elif sys.platform == "darwin":
        root = os.path.expanduser("~/Library/Caches")
    else:
        root = os.environ.get("XDG_CACHE_HOME", "")
        if not os.path.isabs(root):
            root = os.path.expanduser("~/.cache")
    return os.path.join(root, "graphistry", "gfql-lark") if os.path.isabs(root) else None


def _mine(st: os.stat_result, forbidden_bits: int) -> bool:
    if sys.platform == "win32":
        return True
    return st.st_uid == os.getuid() and not (st.st_mode & forbidden_bits)


def _parent_safe(parent_path: str) -> bool:
    st = os.lstat(parent_path)
    if not stat.S_ISDIR(st.st_mode):
        return False
    if sys.platform != "win32" and (st.st_mode & 0o022) and not (st.st_mode & stat.S_ISVTX):
        return False
    return True


def _usable_dir() -> Optional[str]:
    if os.environ.get(_ENV_SWITCH, "").strip().lower() in _DISABLE_VALUES:
        return None
    path = _base_dir()
    if path is None:
        return None
    parent = os.path.dirname(path)
    try:
        if os.path.lexists(parent) and not _parent_safe(parent):
            return None
        os.makedirs(parent, mode=0o700, exist_ok=True)
        os.makedirs(path, mode=0o700, exist_ok=True)
        if not _parent_safe(parent):
            return None
        st = os.lstat(path)
    except OSError:
        return None
    return path if stat.S_ISDIR(st.st_mode) and _mine(st, 0o077) else None


def _discard(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _open_private_read(path: str) -> Optional[BinaryIO]:
    flags = os.O_RDONLY
    if sys.platform != "win32":
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not (stat.S_ISREG(st.st_mode) and _mine(st, 0o022)):
            os.close(fd)
            return None
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        return None


def build_lalr(
    lark_cls: _LarkClass[_ParserT_co],
    lark_version: str,
    grammar: str,
    start: str,
    options: Mapping[str, _OptionValue],
) -> _ParserT_co:
    """Build a Lark LALR(1) parser backed by an own-user on-disk table cache.

    Falls back to an in-memory build on any cache, permission, or corruption
    error while allowing real grammar errors from the in-memory build to raise.
    """

    def plain() -> _ParserT_co:
        return lark_cls(grammar, start=start, parser="lalr", **options)

    directory = _usable_dir()
    if directory is None:
        return plain()

    try:
        from graphistry import __version__
    except ImportError:  # Package initialization may still be in progress.
        return plain()

    key = json.dumps(
        [
            hashlib.sha256(grammar.encode("utf-8")).hexdigest(),
            lark_version,
            _CACHE_FORMAT,
            __version__,
            sys.implementation.name,
            list(sys.version_info),
            start,
            "lalr",
            dict(options),
        ],
        sort_keys=True,
    )
    final = os.path.join(
        directory,
        hashlib.sha256(key.encode("utf-8")).hexdigest()[:40] + ".lark",
    )

    if os.path.lexists(final):
        fh = _open_private_read(final)
        if fh is None:
            return plain()
        try:
            with fh:
                return lark_cls.load(fh)
        except Exception:
            _discard(final)
            return plain()

    parser = plain()
    tmp = "%s.%s.tmp" % (final, uuid.uuid4().hex)
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as out:
            parser.save(out)
        os.replace(tmp, final)
    except Exception:
        pass
    finally:
        _discard(tmp)
    return parser
