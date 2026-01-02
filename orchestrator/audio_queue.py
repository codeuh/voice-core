"""
Audio Queue Manager for Orchestrator Pipeline

Provides a thread-safe queue for managing audio chunks between the
processor (synthesis) and playback threads. Supports streaming
synthesis and playback.

Responsibilities:
- Thread-safe audio chunk queuing
- Synchronization between synthesis and playback
- Queue size management (depth control)
- Metrics for queue utilization
"""

import logging
import queue
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AudioQueue:
    """
    Thread-safe queue for audio chunks.

    Used in the orchestrator pipeline to pass synthesized audio from
    the processor thread to the playback worker thread.
    """

    def __init__(self, max_depth: int = 10):
        """
        Initialize audio queue.

        Args:
            max_depth: Maximum number of chunks to buffer (prevents unbounded growth)
        """
        self.max_depth = max_depth
        self._queue = queue.Queue(maxsize=max_depth)
        self._total_put = 0
        self._total_get = 0

        logger.debug(f"AudioQueue initialized with max_depth={max_depth}")

    def put_audio_chunk(
        self,
        audio: Optional[np.ndarray],
        metadata: Optional[Dict[str, Any]] = None,
        block: bool = True,
        timeout: Optional[float] = None,
    ) -> bool:
        """
        Put an audio chunk into the queue.

        Args:
            audio: Audio buffer as numpy array, or None to signal end of stream
            metadata: Optional metadata dictionary for this chunk
            block: If True, block if queue is full
            timeout: Maximum time to wait if blocking (None = wait forever)

        Returns:
            True if chunk was successfully queued, False if queue was full (non-blocking mode)

        Raises:
            queue.Full: If queue is full and timeout expires (blocking mode)
        """
        if metadata is None:
            metadata = {}

        chunk = {"audio": audio, "metadata": metadata}

        try:
            self._queue.put(chunk, block=block, timeout=timeout)
            self._total_put += 1

            if audio is not None:
                logger.debug(f"Queued audio chunk {self._total_put} (queue depth: {self.depth()})")
            else:
                logger.debug("Queued end-of-stream marker")

            return True

        except queue.Full:
            if not block:
                logger.warning(f"Audio queue full ({self.max_depth}), dropping chunk")
                return False
            else:
                logger.error(f"Audio queue full ({self.max_depth}), timeout expired")
                raise

    def get_audio_chunk(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """
        Get the next audio chunk from the queue (blocking).

        Args:
            timeout: Maximum time to wait for a chunk (None = wait forever)

        Returns:
            Dictionary with 'audio' (numpy array or None) and 'metadata' (dict),
            or None if timeout expires

        Note:
            Returns {'audio': None, 'metadata': {...}} for end-of-stream marker
        """
        try:
            chunk = self._queue.get(block=True, timeout=timeout)
            self._total_get += 1

            if chunk["audio"] is not None:
                logger.debug(
                    f"Dequeued audio chunk {self._total_get} (queue depth: {self.depth()})"
                )
            else:
                logger.debug("Dequeued end-of-stream marker")

            return chunk

        except queue.Empty:
            # Timeout expired, no chunk available
            return None

    def clear(self) -> int:
        """
        Clear all pending chunks from the queue.

        Returns:
            Number of chunks that were cleared
        """
        cleared_count = 0

        while True:
            try:
                self._queue.get_nowait()
                cleared_count += 1
            except queue.Empty:
                break

        if cleared_count > 0:
            logger.info(f"Cleared {cleared_count} pending audio chunks from queue")

        return cleared_count

    def depth(self) -> int:
        """
        Get the current queue depth.

        Returns:
            Number of chunks currently in the queue
        """
        return self._queue.qsize()

    def is_empty(self) -> bool:
        """
        Check if the queue is empty.

        Returns:
            True if queue has no pending chunks
        """
        return self._queue.empty()

    def is_full(self) -> bool:
        """
        Check if the queue is at max capacity.

        Returns:
            True if queue is full
        """
        return self._queue.full()

    def get_stats(self) -> Dict[str, int]:
        """
        Get queue statistics.

        Returns:
            Dictionary with 'total_put', 'total_get', 'current_depth'
        """
        return {
            "total_put": self._total_put,
            "total_get": self._total_get,
            "current_depth": self.depth(),
            "max_depth": self.max_depth,
        }

    def reset_stats(self) -> None:
        """Reset statistics counters."""
        self._total_put = 0
        self._total_get = 0
        logger.debug("Audio queue stats reset")
