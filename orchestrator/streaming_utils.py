"""
Streaming Utilities for Orchestrator Pipeline

Provides utilities for processing streaming LLM responses,
particularly sentence boundary detection for streaming TTS.

Responsibilities:
- Sentence boundary detection in streaming text
- Handling of common abbreviations and edge cases
- Buffering and yielding complete sentences
"""

import logging
from typing import Iterator

from voice.text_utils import clean_markdown

logger = logging.getLogger(__name__)


class SentenceSplitter:
    """
    Streaming sentence splitter with abbreviation handling.

    Buffers incoming text chunks and yields complete sentences when
    sentence-ending punctuation is detected. Handles common abbreviations
    to avoid premature splitting.

    Falls back to word-boundary chunking when text exceeds max_chars
    to prevent TTS model overflow (kokoro-onnx has 510 phoneme limit).
    """

    # Common abbreviations that shouldn't trigger sentence splits
    ABBREVIATIONS = {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "vs",
        "etc",
        "i.e",
        "e.g",
        "a.m",
        "p.m",
        "u.s",
        "u.k",
        "ph.d",
        "m.d",
        "b.a",
        "m.a",
        "inc",
        "ltd",
        "corp",
        "co",
    }

    # Sentence-ending punctuation
    SENTENCE_ENDERS = {".", "!", "?"}

    # Fallback split characters (in priority order)
    FALLBACK_SPLITS = [",", ";", ":", " "]

    def __init__(self, min_tokens: int = 5, max_chars: int = 200):
        """
        Initialize sentence splitter.

        Args:
            min_tokens: Minimum number of tokens before considering a sentence split
            max_chars: Maximum characters before forcing a split (prevents TTS overflow)
        """
        self.min_tokens = min_tokens
        self.max_chars = max_chars
        self.buffer = ""
        self._sentence_count = 0

    def feed_chunk(self, text: str) -> None:
        """
        Add a text chunk to the buffer.

        Args:
            text: Text chunk from streaming LLM response
        """
        if text:
            self.buffer += text

    def get_complete_sentences(self) -> Iterator[str]:
        """
        Yield complete sentences from the buffer.

        Checks for sentence-ending punctuation and yields sentences
        when found, handling abbreviations to avoid premature splits.

        Yields:
            Complete sentences with trailing punctuation
        """
        while True:
            sentence = self._extract_next_sentence()
            if sentence is None:
                break

            # Clean markdown from the extracted sentence
            cleaned_sentence = clean_markdown(sentence)

            if not cleaned_sentence:
                continue

            self._sentence_count += 1
            logger.debug(
                f"Extracted sentence {self._sentence_count}: '{cleaned_sentence[:50]}...' (original: '{sentence[:50]}...')"
            )
            yield cleaned_sentence

    def _extract_next_sentence(self) -> str | None:
        """
        Extract the next complete sentence from the buffer.

        Returns:
            Next sentence if found, None if buffer doesn't contain a complete sentence
        """
        if not self.buffer:
            return None

        # Check if buffer has minimum token count
        token_count = len(self.buffer.split())
        if token_count < self.min_tokens:
            # But if buffer is getting too long, force a split anyway
            if len(self.buffer) >= self.max_chars:
                logger.warning(
                    f"Buffer ({len(self.buffer)} chars) exceeds max_chars but below min_tokens - forcing split"
                )
                return self._force_split_at_boundary()
            return None

        # Check if buffer exceeds maximum character limit (prevents TTS overflow)
        if len(self.buffer) >= self.max_chars:
            logger.info(
                f"Buffer ({len(self.buffer)} chars) exceeds max_chars ({self.max_chars}) - forcing split at word boundary"
            )
            return self._force_split_at_boundary()

        # Find sentence-ending punctuation
        for i, char in enumerate(self.buffer):
            if char in self.SENTENCE_ENDERS:
                # Check if this is likely an abbreviation
                if self._is_likely_abbreviation(i):
                    continue

                # Extract sentence including the punctuation
                sentence = self.buffer[: i + 1].strip()

                # Update buffer to remove extracted sentence
                self.buffer = self.buffer[i + 1 :].lstrip()

                return sentence

        return None

    def _is_likely_abbreviation(self, period_index: int) -> bool:
        """
        Check if a period is likely part of an abbreviation.

        Args:
            period_index: Index of the period in the buffer

        Returns:
            True if likely an abbreviation, False otherwise
        """
        # Only check periods
        if self.buffer[period_index] != ".":
            return False

        # Get context before the period
        before = self.buffer[:period_index].lower()

        # Extract the last word (potential abbreviation)
        words = before.split()
        if not words:
            return False

        last_word = words[-1]

        # Check against known abbreviations
        if last_word in self.ABBREVIATIONS:
            logger.debug(f"Detected abbreviation: {last_word}")
            return True

        # Check for single letter followed by period (e.g., "A. Smith")
        if len(last_word) == 1 and last_word.isalpha():
            return True

        # Check for all-caps abbreviation (e.g., "U.S.A.")
        if last_word.isupper() and len(last_word) <= 4:
            return True

        return False

    def _force_split_at_boundary(self) -> str:
        """
        Force a split at a word or punctuation boundary when buffer is too long.

        This is a fallback mechanism for LLM responses without punctuation
        that would otherwise exceed the TTS model's phoneme limit.

        Returns:
            Text chunk up to the split point
        """
        # Search for a good split point within max_chars
        # Try split characters in priority order (comma, semicolon, colon, space)
        search_end = min(self.max_chars, len(self.buffer))

        for split_char in self.FALLBACK_SPLITS:
            # Search backwards from max_chars to find the last occurrence
            split_index = self.buffer[:search_end].rfind(split_char)

            if split_index > 0:
                # Found a split point - extract up to and including the split char
                # (unless it's a space, then exclude it)
                if split_char == " ":
                    chunk = self.buffer[:split_index].strip()
                    self.buffer = self.buffer[split_index:].lstrip()
                else:
                    chunk = self.buffer[: split_index + 1].strip()
                    self.buffer = self.buffer[split_index + 1 :].lstrip()

                logger.debug(f"Forced split at '{split_char}' -> chunk length: {len(chunk)} chars")
                return chunk

        # No good split point found - just split at max_chars
        logger.warning(f"No good split point found - hard splitting at {self.max_chars} chars")
        chunk = self.buffer[: self.max_chars].strip()
        self.buffer = self.buffer[self.max_chars :].lstrip()
        return chunk

    def flush(self) -> str:
        """
        Get any remaining text in the buffer.

        Returns:
            Remaining buffered text, or empty string if buffer is empty
        """
        remaining = self.buffer.strip()
        self.buffer = ""

        if remaining:
            # Clean markdown from the remaining text
            cleaned_remaining = clean_markdown(remaining)
            logger.debug(
                f"Flushing remaining text: '{cleaned_remaining[:50]}...' (original: '{remaining[:50]}...')"
            )
            return cleaned_remaining

        return ""

    def reset(self) -> None:
        """Reset the splitter state."""
        self.buffer = ""
        self._sentence_count = 0

    def get_buffer_size(self) -> int:
        """
        Get the current buffer size.

        Returns:
            Number of characters in the buffer
        """
        return len(self.buffer)

    def has_buffered_content(self) -> bool:
        """
        Check if there is any content in the buffer.

        Returns:
            True if buffer is non-empty, False otherwise
        """
        return bool(self.buffer.strip())
