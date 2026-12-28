"""Server management module for the Aria application.

This module provides:
- ``ServerManager``: controls the API service lifecycle (start, stop, restart, status)

Example:
    ```python
    from aria.server import ServerManager

    manager = ServerManager()
    manager.run()  # blocking
    ```
"""

from aria.server.manager import ServerManager, ServerStatus

__all__ = [
    "ServerManager",
    "ServerStatus",
]
