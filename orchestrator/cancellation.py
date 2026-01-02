"""
Cancellation Token System

Provides thread-safe cancellation mechanism for interrupting
long-running operations in the orchestrator voice assistant.

Responsibilities:
- Thread-safe cancellation signaling
- Simple API for checking and setting cancellation state
- Reset capability for token reuse
"""

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)


class CancellationToken:
    """
    Thread-safe cancellation token for interrupting operations.

    Used to signal cancellation across threads in the orchestrator pipeline.
    Operations check this token periodically and abort if cancelled.
    """

    def __init__(self):
        """Initialize a new cancellation token in non-cancelled state."""
        self._event = threading.Event()

    def cancel(self) -> None:
        """
        Signal cancellation.

        This sets the internal event, causing is_cancelled() to return True.
        Thread-safe and can be called from any thread.
        """
        self._event.set()
        logger.debug("Cancellation token set")

    def is_cancelled(self) -> bool:
        """
        Check if cancellation has been requested.

        Returns:
            True if cancel() has been called, False otherwise
        """
        return self._event.is_set()

    def reset(self) -> None:
        """
        Reset the cancellation token to non-cancelled state.

        Allows reuse of the same token instance for multiple operations.
        """
        self._event.clear()
        logger.debug("Cancellation token reset")

    def wait(self, timeout: Optional[float] = None) -> bool:
        """
        Block until cancellation is signaled or timeout expires.

        Args:
            timeout: Maximum time to wait in seconds (None = wait forever)

        Returns:
            True if cancellation was signaled, False if timeout expired
        """
        return self._event.wait(timeout=timeout)

    def __enter__(self):
        """Context manager entry - reset token."""
        self.reset()
        return self

    def __exit__(self, exc_type: Optional[type[BaseException]], exc_val: Optional[BaseException], exc_tb: Optional[object]) -> None:
        """Context manager exit - no cleanup needed."""
        pass
