"""Explicit, default-deny authorization for opening person-level records.

Phase 2B rule.  Person-level records of a source may be extracted or parsed only
through a :class:`PanelAccessGrant`, and a grant can be obtained only from an
:class:`AccessPolicy` that

* knows the source and its **role** (``development``, ``holdout`` or
  ``candidate_not_approved``),
* was explicitly told which sources to authorize (the default is *none*), and
* **never** authorizes a ``holdout`` source, whatever the caller asks for.

Unsealing the holdout is therefore not a runtime option: it would require a
reviewed change to this module and to the proposed specification, after the
human approval that the research protocol demands.  Listing archive metadata and
verifying checksums read no person-level record and need no grant.

This is a guard against *accidental* access in a cooperative codebase, not a
security boundary against deliberate circumvention.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

ROLE_DEVELOPMENT: Final = "development"
ROLE_HOLDOUT: Final = "holdout"
ROLE_CANDIDATE: Final = "candidate_not_approved"
VALID_ROLES: Final = frozenset({ROLE_DEVELOPMENT, ROLE_HOLDOUT, ROLE_CANDIDATE})

PURPOSES: Final = frozenset({"extract", "parse"})

_TOKEN: Final = object()


class AccessDeniedError(PermissionError):
    """Person-level access to a source was not authorized."""


class SealedHoldoutError(AccessDeniedError):
    """An attempt was made to open sealed holdout records."""


@dataclass(frozen=True)
class PanelAccessGrant:
    """Capability to open person-level records of exactly one source.

    Instances can only be created by :meth:`AccessPolicy.grant`.
    """

    source_id: str
    purpose: str
    _token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._token is not _TOKEN:
            raise AccessDeniedError(
                "PanelAccessGrant can only be issued by AccessPolicy.grant()"
            )

    def require(self, source_id: str, purpose: str) -> None:
        """Raise unless this grant covers ``source_id`` for ``purpose``."""
        if self.source_id != source_id:
            raise AccessDeniedError(
                f"grant for {self.source_id} cannot be used for {source_id}"
            )
        if self.purpose != purpose:
            raise AccessDeniedError(
                f"grant for '{self.purpose}' cannot be used for '{purpose}'"
            )


class AccessPolicy:
    """Maps each known source to a role and issues grants for explicit sources."""

    def __init__(
        self, roles: Mapping[str, str], authorized: Iterable[str] = ()
    ) -> None:
        cleaned: dict[str, str] = {}
        for source_id, role in roles.items():
            if not isinstance(source_id, str) or not source_id:
                raise ValueError("source ids must be non-empty strings")
            if role not in VALID_ROLES:
                raise ValueError(f"{source_id}: unknown role {role!r}")
            cleaned[source_id] = role
        self._roles = cleaned
        approved: set[str] = set()
        for source_id in authorized:
            self._check_authorizable(source_id)
            approved.add(source_id)
        self._authorized = frozenset(approved)

    def _check_authorizable(self, source_id: str) -> None:
        role = self._roles.get(source_id)
        if role is None:
            raise AccessDeniedError(f"unknown source {source_id!r}: denied")
        if role == ROLE_HOLDOUT:
            raise SealedHoldoutError(
                f"{source_id} is a sealed holdout; person-level access is denied"
            )
        if role != ROLE_DEVELOPMENT:
            raise AccessDeniedError(
                f"{source_id} has role {role!r}; person-level access is denied"
            )

    @classmethod
    def from_sources_config(
        cls, config: Mapping[str, Any], authorized: Iterable[str] = ()
    ) -> AccessPolicy:
        """Build a policy from ``configs/data_sources.json`` (role per source).

        A source without a ``role`` is treated as ``candidate_not_approved``
        (default deny).
        """
        roles = {
            s["source_id"]: s.get("role", ROLE_CANDIDATE) for s in config["sources"]
        }
        return cls(roles, authorized)

    @property
    def authorized_sources(self) -> frozenset[str]:
        return self._authorized

    def role_of(self, source_id: str) -> str:
        try:
            return self._roles[source_id]
        except KeyError:
            raise AccessDeniedError(f"unknown source {source_id!r}: denied") from None

    def grant(self, source_id: str, purpose: str) -> PanelAccessGrant:
        """Return a grant for ``source_id`` or raise (default deny)."""
        if purpose not in PURPOSES:
            raise ValueError(f"unknown purpose {purpose!r}")
        self._check_authorizable(source_id)
        if source_id not in self._authorized:
            raise AccessDeniedError(
                f"{source_id} was not explicitly authorized for this run"
            )
        return PanelAccessGrant(source_id, purpose, _TOKEN)
