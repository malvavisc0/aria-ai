"""Native conversation persistence for Aria.

This package replaces the Chainlit-shaped ``threads``/``steps``/``elements``
schema with a small, purpose-built store. It has no migration path: the new
release refuses to start on a legacy database.
"""

from __future__ import annotations

from aria.core.store.models import (
    Artifact,
    Base,
    Conversation,
    Feedback,
    Message,
    ToolRun,
    User,
)
from aria.core.store.store import (
    ArtifactRecord,
    ConversationRecord,
    ConversationStore,
    LegacyDatabaseError,
    MessageRecord,
    ToolRunRecord,
    UserRecord,
)

__all__ = [
    "Artifact",
    "ArtifactRecord",
    "Base",
    "Conversation",
    "ConversationRecord",
    "ConversationStore",
    "Feedback",
    "LegacyDatabaseError",
    "Message",
    "MessageRecord",
    "ToolRun",
    "ToolRunRecord",
    "User",
    "UserRecord",
]
