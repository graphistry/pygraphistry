"""Prebuilt LALR tables for the GFQL grammars, one module per parser.

A table is used only if the installed ``lark`` is the version that built it and it was built from this grammar with
these options; otherwise the parser is built from the grammar. Nothing is written at run time.
Regenerate with ``python -m graphistry.compute.gfql.grammar_tables`` after changing a grammar, a parser's options or
``TABLE_LARK_VERSION``.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import logging
import pickle
import sys
from typing import TYPE_CHECKING, Dict, Union

if TYPE_CHECKING:
    from lark import Lark

logger = logging.getLogger(__name__)

ParserOptions = Dict[str, Union[str, bool]]

TABLE_LARK_VERSION = "1.3.1"  # the lark the committed tables are built with; the generator refuses any other


def grammar_digest(grammar: str, options: ParserOptions) -> str:
    text = grammar + repr(sorted(options.items()))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_or_build(name: str, grammar: str, options: ParserOptions) -> "Lark":
    """The LALR parser for ``grammar``, loaded from the table module ``name`` when that table is current."""
    import lark

    module_name = f"{__name__}.{name}"
    try:
        table = importlib.import_module(module_name)
        if table.LARK_VERSION == lark.__version__ and table.GRAMMAR_SHA256 == grammar_digest(grammar, options):
            # Lark.load reads its own serialized form; the bytes are made here from the literal in the package
            return lark.Lark.load(io.BytesIO(pickle.dumps(table.TABLE, protocol=4)))
    except Exception:  # a table is only a shortcut: whatever is wrong with it, the grammar still builds
        logger.debug("Prebuilt grammar table %r not used", name, exc_info=True)
    finally:  # the parser keeps nothing of the table literal, which is megabytes of objects
        sys.modules.pop(module_name, None)
        globals().pop(name, None)
    return lark.Lark(grammar, parser="lalr", **options)
