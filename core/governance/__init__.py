
"""Module de gouvernance MaintiDoc SAN."""

from .policy import (
    Classification,
    GovernanceError,
    validate_classification,
    can_access_document,
    require_document_access,
    filter_authorized_documents,
)

__all__ = [
    "Classification",
    "GovernanceError",
    "validate_classification",
    "can_access_document",
    "require_document_access",
    "filter_authorized_documents",
]

from .metadata import (
    set_document_metadata,
    get_document_metadata,
    list_document_metadata,
    enrich_document,
)

__all__ += [
    "set_document_metadata",
    "get_document_metadata",
    "list_document_metadata",
    "enrich_document",
]

from .retention import (
    expiration_date,
    retention_status,
    retention_report,
    get_expired_documents,
)

__all__ += [
    "expiration_date",
    "retention_status",
    "retention_report",
    "get_expired_documents",
]
from .access import (
    check_document_access,
    get_authorized_documents,
)

__all__ += [
    "check_document_access",
    "get_authorized_documents",
]