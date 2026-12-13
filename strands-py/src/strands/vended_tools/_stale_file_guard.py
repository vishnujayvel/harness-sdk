"""Opt-in guard that refuses edits and writes to files changed since the agent last read them."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


class StaleFileGuard:
    """Refuse an ``edit`` or ``write`` to a file that changed since the agent last read it.

    Share one guard between the ``read``, ``edit``, and ``write`` tools of one agent. ``read``
    remembers a hash of each file it returns (any successful read counts, including a partial
    one), and ``edit`` and ``write`` remember the content they write. Before an edit or an
    overwrite, the tool compares the file's current bytes with that hash and refuses when they
    differ, so a change made by a user, another process, or a shell command is far less likely
    to be overwritten unseen. The model is told to read the file again. Edits and writes to one
    path through the same guard run one at a time, so parallel tool calls cannot lose each
    other's changes.

    Paths are compared as spelled, after removing repeated separators and ``.`` segments, so
    use one guard per agent and sandbox. The tools a sandbox vends from ``get_tools()`` have no
    guard; build them with :func:`make_read`, :func:`make_edit`, and :func:`make_write` to opt in.

    Example:
        ```python
        from strands import Agent
        from strands.vended_tools import StaleFileGuard, make_edit, make_read, make_write

        guard = StaleFileGuard()
        agent = Agent(
            tools=[
                make_read(stale_file_guard=guard),
                make_edit(stale_file_guard=guard),
                make_write(stale_file_guard=guard),
            ]
        )
        ```
    """

    def __init__(self, *, require_read: bool = True) -> None:
        """Create a guard.

        Args:
            require_read: Also refuse to edit or overwrite an existing file the agent has not
                read yet. Creating a new file is always allowed.
        """
        self._require_read = require_read
        self._hashes: dict[str, str] = {}
        self._locks: dict[str, _PathLock] = {}

    @property
    def require_read(self) -> bool:
        """Whether an existing file the agent has not read is refused."""
        return self._require_read

    def _remember(self, path: str, data: bytes) -> None:
        self._hashes[_key(path)] = hashlib.sha256(data).hexdigest()

    def _needs_current(self, path: str) -> bool:
        """Whether checking ``path`` needs its current content."""
        return self._require_read or _key(path) in self._hashes

    def _check(self, path: str, current: bytes, action: str) -> None:
        """Raise ``ValueError`` when ``current`` is not the version of ``path`` the agent last saw."""
        seen = self._hashes.get(_key(path))
        if seen is None:
            if self._require_read:
                raise ValueError(f"{path} has not been read yet. Read it before {action} it.")
            return
        if hashlib.sha256(current).hexdigest() != seen:
            raise ValueError(
                f"{path} changed since it was last read. Read it again before {action} it, "
                f"so that the changes are not overwritten."
            )

    @asynccontextmanager
    async def _locked(self, path: str) -> AsyncIterator[None]:
        """Hold the lock for ``path``; the entry is dropped once unused so no lock outlives its event loop."""
        key = _key(path)
        entry = self._locks.setdefault(key, _PathLock())
        entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.users -= 1
            if entry.users == 0:
                del self._locks[key]


@dataclass
class _PathLock:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


def _key(path: str) -> str:
    """Spell a path one way, so ``/a//b``, ``/a/./b`` and ``/a/b/`` share one entry."""
    root, *segments = re.split(r"[/\\]", path)
    return "/".join([root, *(segment for segment in segments if segment not in ("", "."))])
