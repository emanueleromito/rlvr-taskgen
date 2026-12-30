"""Strings whose hash is the one CPython gives under PYTHONHASHSEED=0.

Upstream tasks iterate over sets of strings, so their output depends on the process's string hash
seed. The pinned upstream copy is compared with the fork under PYTHONHASHSEED=0. A `PinnedStr`
hashes as a plain `str` does under that seed (SipHash with an all-zero key, the algorithm named by
`sys.hash_info.algorithm`), whatever the real seed is. Sets and dicts of pinned strings therefore
iterate in the order upstream gets under PYTHONHASHSEED=0 on the same CPython build (64-bit).

A pinned string and a plain string with the same text are equal but hash differently, so they must
not be mixed as keys of one set or dict. Convert with `str(x)` at the boundary.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from typing import Iterable

_M = (1 << 64) - 1


def _rotl(x: int, b: int) -> int:
    return ((x << b) & _M) | (x >> (64 - b))


def _siphash_zero_key(data: bytes, c_rounds: int, d_rounds: int) -> int:
    v0, v1, v2, v3 = 0x736F6D6570736575, 0x646F72616E646F6D, 0x6C7967656E657261, 0x7465646279746573

    def rounds(v0, v1, v2, v3, n):
        for _ in range(n):
            v0 = (v0 + v1) & _M
            v2 = (v2 + v3) & _M
            v1 = _rotl(v1, 13)
            v3 = _rotl(v3, 16)
            v1 ^= v0
            v3 ^= v2
            v0 = _rotl(v0, 32)
            v2 = (v2 + v1) & _M
            v0 = (v0 + v3) & _M
            v1 = _rotl(v1, 17)
            v3 = _rotl(v3, 21)
            v1 ^= v2
            v3 ^= v0
            v2 = _rotl(v2, 32)
        return v0, v1, v2, v3

    n = len(data)
    full = n - n % 8
    for i in range(0, full, 8):
        m = int.from_bytes(data[i : i + 8], "little")
        v3 ^= m
        v0, v1, v2, v3 = rounds(v0, v1, v2, v3, c_rounds)
        v0 ^= m
    t = ((n & 0xFF) << 56) | int.from_bytes(data[full:], "little")
    v3 ^= t
    v0, v1, v2, v3 = rounds(v0, v1, v2, v3, c_rounds)
    v0 ^= t
    v2 ^= 0xFF
    v0, v1, v2, v3 = rounds(v0, v1, v2, v3, d_rounds)
    return v0 ^ v1 ^ v2 ^ v3


@lru_cache(maxsize=None)
def seed0_hash(s: str) -> int:
    """`hash(s)` of CPython (64-bit) started with PYTHONHASHSEED=0."""
    if sys.hash_info.algorithm == "siphash13":
        c, d = 1, 3
    elif sys.hash_info.algorithm == "siphash24":
        c, d = 2, 4
    else:
        raise RuntimeError(f"cannot pin string hashes: hash algorithm {sys.hash_info.algorithm!r}")
    if sys.hash_info.width != 64:
        raise RuntimeError("cannot pin string hashes on a non-64-bit build")
    if not s:
        return 0
    top = max(map(ord, s))
    width = 1 if top < 0x100 else 2 if top < 0x10000 else 4
    data = b"".join(ord(ch).to_bytes(width, "little") for ch in s)
    x = _siphash_zero_key(data, c, d)
    if x >= 1 << 63:
        x -= 1 << 64
    return -2 if x == -1 else x


class PinnedStr(str):
    """A `str` with the hash it has under PYTHONHASHSEED=0."""

    __slots__ = ()

    def __hash__(self) -> int:
        return seed0_hash(str(self))


def seed0_set_order(items: Iterable[str]) -> list[str]:
    """Plain strings in the order a `set` built by adding `items` one by one iterates under
    PYTHONHASHSEED=0."""
    s = set()
    for x in items:
        s.add(PinnedStr(x))
    return [str(x) for x in s]
