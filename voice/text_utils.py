"""
Text processing utilities for the Voice AI assistant.

Provides functions for cleaning and normalizing text before it is
sent to the TTS engine, ensuring better prosody and avoiding
the reading of markdown syntax.
"""

import logging
import re

logger = logging.getLogger(__name__)


def clean_markdown(text: str) -> str:
    """
    Remove markdown syntax from text to make it suitable for TTS.

    Args:
        text: Input text containing potential markdown

    Returns:
        Cleaned text with markdown syntax removed or expanded
    """
    if not text:
        return ""

    # 1. Remove code blocks (usually too long/unreadable for voice)
    text = re.sub(r"```[\s\S]*?```", "[code block]", text)

    # 2. Remove inline code
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # 3. Remove headers (e.g., # Header, ## Header) - Do this before bold/italic
    text = re.sub(r"^#+\s+", "", text, flags=re.MULTILINE)

    # 4. Clean up links: [text](url) -> text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # 5. Clean up list markers - Do this before bold/italic to avoid confusion
    # Replace "* item" or "- item" with just "item"
    text = re.sub(r"^[ \t]*[\*\-\+]\s+", "", text, flags=re.MULTILINE)
    # Replace "1. item" with just "item"
    text = re.sub(r"^[ \t]*\d+\.\s+", "", text, flags=re.MULTILINE)

    # 6. Remove blockquote markers
    text = re.sub(r"^[\s]*>\s+", "", text, flags=re.MULTILINE)

    # 7. Remove bold and italic (both * and _)
    # Use non-greedy matching. We handle these after lists to avoid markers
    # being caught as part of an italicized block.
    text = re.sub(r"\*\*\*([^\n]+?)\*\*\*", r"\1", text)
    text = re.sub(r"\*\*([^\n]+?)\*\*", r"\1", text)
    text = re.sub(r"\*([^\n]+?)\*", r"\1", text)
    text = re.sub(r"___([^\n]+?)___", r"\1", text)
    text = re.sub(r"__([^\n]+?)__", r"\1", text)
    text = re.sub(r"_([^_\n]+?)_", r"\1", text)

    # 8. Clean up extra whitespace from removals
    text = re.sub(r"[ \t]+", " ", text)
    text = text.strip()

    return text
