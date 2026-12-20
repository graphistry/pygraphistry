from typing import NamedTuple, Optional, Tuple, Union
from weakref import WeakValueDictionary
from graphistry.Plottable import Plottable
from graphistry.util import hash_memoize, cache_coercion, WeakValueWrapper, setup_logger


class MemoizeSlot(NamedTuple):
    """Where to store a result once it has been computed, see :func:`set_memoize`"""
    cache: WeakValueDictionary
    key: str


def check_memoize(
    g: Plottable, metadata, attribute: str, name: str = "", memoize: bool = True
) -> Tuple[Union[bool, Plottable], Optional[MemoizeSlot]]:
    """
    Helper Memoize function that checks if metadata args have changed for object g -- which is unconstrained save
    for the fact that it must have `attribute`. If they have not changed, will return memoized version,
    if False, will continue with whatever pipeline it is in front.

    Nothing is stored here: on a miss, pass the returned slot to :func:`set_memoize` after the
    computation succeeds, so an interrupted or failed run is not reused later.
    """

    logger = setup_logger(f"{__name__}.memoization")

    if not memoize:
        logger.debug("Memoization disabled")
        return False, None

    hashed = None
    weakref = getattr(g, attribute)
    try:
        hashed = hash_memoize(dict(data=metadata))
    except TypeError:
        logger.warning(
            f"! Failed {name} speedup attempt. Continuing without memoization speedups."
        )
    try:
        if hashed in weakref:
            logger.debug(f"{name} memoization hit: %s", hashed)
            return weakref[hashed].v, None
        else:
            logger.debug(
                f"{name} memoization miss for id (of %s): %s", len(weakref), hashed
            )
    except:
        logger.debug(f"Failed to hash {name} kwargs", exc_info=True)
        pass

    if hashed is None:
        return False, None
    return False, MemoizeSlot(weakref, hashed)


def set_memoize(slot: Optional[MemoizeSlot], g: Plottable) -> None:
    """Memoize a completed result g in the slot returned by :func:`check_memoize`"""
    if slot is None:
        return
    w = WeakValueWrapper(g)
    cache_coercion(slot.key, w)
    slot.cache[slot.key] = w
