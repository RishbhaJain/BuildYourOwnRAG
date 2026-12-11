"""Bearer-token authentication for the paid inference route."""

from __future__ import annotations

import secrets


class BearerTokenAuthenticator:
    """Validate one configured bearer token without timing-leaky equality."""

    def __init__(self, token: str | None) -> None:
        if token == "":
            token = None
        if token is not None and token != token.strip():
            raise ValueError("RAG_API_KEY must not have surrounding whitespace")
        self._token = token

    @property
    def enabled(self) -> bool:
        return self._token is not None

    def is_authorized(self, authorization: str | None) -> bool:
        """Allow all callers when disabled, otherwise require an exact bearer token."""
        if self._token is None:
            return True
        if authorization is None:
            return False

        scheme, separator, credential = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or not credential:
            return False
        return secrets.compare_digest(credential, self._token)
