"""Per-build reentrant memo scope, stdlib only.

Holds a single-build memo dictionary in a ``ContextVar`` for the duration of
``build_model_options_payload`` / ``build_models_payload``.

Invariants:
- Reentrant: nested ``build_memo_scope()`` blocks reuse the active outer scope.
- Expiring: leaving the outermost scope sets ``_expired = True`` and clears the
  store, so background threads spawned via ``copy_context()`` never read or
  retain a stale memo after the build finishes.
- Exception-safe: raised errors propagate without being stored.
- Thread-safe: a single lock guards memo reads, writes, and invalidations;
  compute callbacks run outside the lock so nested memo lookups never deadlock.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import threading
from typing import Any, Callable, Iterator, Optional, TypeVar

T = TypeVar("T")

_KEY_RESOLVE_ERRORS = (OSError, RuntimeError, ImportError, AttributeError, ValueError)


class BuildMemo:
    """Thread-safe, expiring memo store scoped to one model-options/models build."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._expired = False
        self._buckets: dict[str, dict[Any, Any]] = {}
        self._generations: dict[str, int] = {}
        self._object_tokens: dict[int, tuple[Any, int]] = {}

    def is_active(self) -> bool:
        """Return True while this build scope has not expired."""
        return not self._expired

    def expire(self) -> None:
        """Mark this scope expired and release all memoized values."""
        with self._lock:
            self._expired = True
            self._buckets.clear()
            self._object_tokens.clear()

    def object_token(self, obj: Any) -> int:
        """Stable per-build integer token for an object identity without id() reuse."""
        if obj is None:
            return 0
        with self._lock:
            if self._expired:
                return 0
            oid = id(obj)
            existing = self._object_tokens.get(oid)
            if existing is not None and existing[0] is obj:
                return existing[1]
            token = len(self._object_tokens) + 1
            # Keep a strong reference until expire() so Python cannot reuse oid.
            self._object_tokens[oid] = (obj, token)
            return token

    def get(self, namespace: str, key: Any) -> tuple[bool, Any, int]:
        """Return ``(hit, value, generation)`` for ``(namespace, key)``."""
        with self._lock:
            if self._expired:
                return False, None, -1
            bucket = self._buckets.get(namespace)
            if bucket is not None and key in bucket:
                return True, bucket[key], self._generations.get(namespace, 0)
            return False, None, self._generations.get(namespace, 0)

    def put_if_unchanged(self, namespace: str, key: Any, gen: int, value: Any) -> bool:
        """Store *value* when active and *namespace*'s generation is still *gen*."""
        with self._lock:
            if self._expired or gen < 0 or self._generations.get(namespace, 0) != gen:
                return False
            self._buckets.setdefault(namespace, {})[key] = value
            return True

    def get_or_compute(
        self,
        namespace: str,
        key: Any,
        compute: Callable[[], T],
        *,
        copy_fn: Optional[Callable[[T], T]] = None,
    ) -> T:
        """Return the memoized value for ``(namespace, key)``, or compute and store it.

        If the scope is expired or invalidated while ``compute()`` is running, the
        fresh value is returned without being stored. Exceptions from ``compute()``
        are never cached.
        """
        hit, cached, gen = self.get(namespace, key)
        if hit:
            return copy_fn(cached) if copy_fn is not None else cached
        if gen < 0:
            return compute()

        value = compute()
        stored = self.put_if_unchanged(namespace, key, gen, value)
        if stored and copy_fn is not None:
            return copy_fn(value)
        return value

    def get_env_value(
        self,
        key: str,
        scope_key: Any,
        load_snapshot_fn: Callable[[], Any],
        lookup_fn: Callable[[str, Any, Callable[[str], Optional[str]]], Optional[str]],
        env_getter_fn: Callable[[str], Optional[str]],
    ) -> Optional[str]:
        """Memoize per-build profile secret snapshot + per-key env lookup."""

        def _compute() -> Optional[str]:
            snapshot = self.get_or_compute("secret_snapshot", scope_key, load_snapshot_fn)
            return lookup_fn(key, snapshot.values, env_getter_fn)

        return self.get_or_compute("env", (scope_key, key), _compute)

    def invalidate(self, *namespaces: str) -> None:
        """Drop all memoized entries in *namespaces* and bump their generations."""
        with self._lock:
            if self._expired:
                return
            for namespace in namespaces:
                self._generations[namespace] = self._generations.get(namespace, 0) + 1
                self._buckets.pop(namespace, None)

    def invalidate_matching(self, namespace: str, predicate: Callable[[Any], bool]) -> None:
        """Drop entries in *namespace* whose keys satisfy *predicate* and bump generation."""
        with self._lock:
            if self._expired:
                return
            self._generations[namespace] = self._generations.get(namespace, 0) + 1
            bucket = self._buckets.get(namespace)
            if bucket is None:
                return
            for key in [k for k in bucket if predicate(k)]:
                bucket.pop(key, None)


_CURRENT_BUILD_MEMO: ContextVar[Optional[BuildMemo]] = ContextVar(
    "_current_build_memo",
    default=None,
)


def current_build_memo() -> Optional[BuildMemo]:
    """Return the active ``BuildMemo`` for the current context, or None."""
    memo = _CURRENT_BUILD_MEMO.get()
    if memo is not None and memo.is_active():
        return memo
    return None


@contextmanager
def build_memo_scope() -> Iterator[BuildMemo]:
    """Enter a per-build memo scope; nested entries reuse the active outer scope."""
    existing = _CURRENT_BUILD_MEMO.get()
    if existing is not None and existing.is_active():
        yield existing
        return
    memo = BuildMemo()
    token = _CURRENT_BUILD_MEMO.set(memo)
    try:
        yield memo
    finally:
        memo.expire()
        _CURRENT_BUILD_MEMO.reset(token)


def invalidate_build_memo(*namespaces: str) -> None:
    """Invalidate *namespaces* in the active build memo, if one is open."""
    memo = current_build_memo()
    if memo is not None:
        memo.invalidate(*namespaces)


def invalidate_build_memo_matching(
    namespace: str, predicate: Callable[[Any], bool]
) -> None:
    """Invalidate matching keys in *namespace* in the active build memo, if open."""
    memo = current_build_memo()
    if memo is not None:
        memo.invalidate_matching(namespace, predicate)


def safe_hermes_home_key(home_key_fn: Callable[[], str]) -> str:
    """Resolve the active HERMES_HOME key without raising on transient lookup errors."""
    try:
        return home_key_fn()
    except _KEY_RESOLVE_ERRORS:
        return ""


def memo_path_key(
    target: Path,
    resolve_fn: Callable[[Path], str],
    home_key_fn: Callable[[], str],
) -> tuple[str, str]:
    """Build a profile-aware normalized path key for store memoization."""
    return (os.path.normcase(resolve_fn(target)), safe_hermes_home_key(home_key_fn))


def secret_scope_memo_key(memo: BuildMemo, home_key_fn: Callable[[], str]) -> tuple:
    """Build a memo key covering HERMES_HOME and active secret scope state."""
    home_key = safe_hermes_home_key(home_key_fn)
    try:
        from agent.secret_scope import (
            current_secret_scope,
            current_secret_scope_home,
            is_multiplex_active,
        )

        scope_home = str(current_secret_scope_home() or "")
        multiplex = is_multiplex_active()
        scope_tok = memo.object_token(current_secret_scope())
    except _KEY_RESOLVE_ERRORS:
        scope_home, multiplex, scope_tok = "", False, 0
    return (home_key, multiplex, scope_home, scope_tok)
