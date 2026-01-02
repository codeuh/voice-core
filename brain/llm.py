"""
Brain (LLM) Module using Ollama

Responsibilities:
- Maintain conversation context and history
- Format prompts with system instructions
- Communicate with Ollama API endpoint
- Handle streaming responses for reduced latency
- Support cancellation for interruptible responses
- Error handling and fallback responses
"""

import logging
import threading
from datetime import datetime
from typing import Iterator, Optional

import ollama

logger = logging.getLogger(__name__)


class BrainModule:
    """Language model interface using Ollama for conversational AI."""

    def __init__(
        self,
        model: str = "llama3.2:latest",
        host: str = "http://localhost:11434",
        system_prompt: Optional[str] = None,
        max_history: int = 10,
        temperature: float = 0.7,
    ):
        """
        Initialize the Brain module with Ollama client.

        Args:
            model: Ollama model name (e.g., 'llama3.2:latest', 'mistral:latest', etc.)
            host: Ollama API endpoint URL
            system_prompt: Custom system prompt for personality/behavior
            max_history: Maximum number of conversation turns to maintain
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
        """
        self.model = model
        self.host = host
        self.temperature = temperature
        self.max_history = max_history

        # Default system prompt
        if system_prompt is None:
            self.system_prompt = (
                "You are a helpful and concise voice AI assistant. "
                "Your responses will be read aloud via Text-to-Speech. "
                "CRITICAL: Use ONLY plain text. Never use markdown (no **, ##, `, etc.), "
                "no bullet points, no numbered lists, and no code blocks. "
                "Speak in natural, conversational sentences. For emphasis, use descriptive words "
                "rather than punctuation or formatting. Keep responses brief."
            )
        else:
            self.system_prompt = system_prompt

        # Conversation history: list of {role: str, content: str} dicts
        self.conversation_history: list[dict[str, str]] = []

        # Request serialization (protects against concurrent LLM requests)
        self._generation_lock = threading.Lock()
        self._active_request_id = None  # For debugging

        # Create persistent Ollama client (reused across requests for performance)
        self.client = ollama.Client(host=self.host)

        logger.info(f"Initializing Brain module with model={model}, host={host}")

        # Test connection to Ollama
        try:
            self._test_connection()
            logger.info("Brain module initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Brain module: {e}")
            raise

    def _test_connection(self) -> None:
        """Test connection to Ollama API and verify model availability."""
        try:
            # List available models using persistent client
            models = self.client.list()
            available_models = [m.model for m in models.models]

            logger.info(f"Connected to Ollama. Available models: {available_models}")

            # Check if requested model is available
            if self.model not in available_models:
                logger.warning(
                    f"Model '{self.model}' not found. Available: {available_models}. "
                    f"Ollama will attempt to pull it on first use."
                )

        except Exception as e:
            logger.error(f"Failed to connect to Ollama at {self.host}: {e}")
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.host}. "
                f"Ensure Ollama is running (e.g., via Podman)."
            ) from e

    def generate_response_stream_cancellable(
        self, user_input: str, cancellation_token
    ) -> Iterator[str]:
        """
        Generate a streaming response with cancellation support.

        This allows interruption of LLM generation mid-stream. The conversation
        history is only updated if the generation completes successfully.

        Args:
            user_input: Transcribed user speech
            cancellation_token: Token to check for cancellation requests

        Yields:
            Response chunks as they are generated

        Note:
            If cancelled, the partial response is NOT added to conversation history
        """
        if not user_input or not user_input.strip():
            logger.warning("Empty user input provided")
            return

        logger.debug(f"Generating cancellable streaming response for: '{user_input[:50]}...'")

        # Non-blocking lock acquisition (fail-fast for concurrent requests)
        acquired = self._generation_lock.acquire(blocking=False)
        if not acquired:
            logger.error(
                f"RACE CONDITION DETECTED: Concurrent LLM request attempted while "
                f"request {self._active_request_id} is still active!"
            )
            raise RuntimeError(
                "Concurrent LLM generation detected. This indicates a bug in the orchestrator."
            )

        request_id = id(cancellation_token)
        self._active_request_id = request_id
        logger.debug(f"LLM request {request_id} started")

        # Add user message to history immediately (always committed)
        self.conversation_history.append({"role": "user", "content": user_input})

        try:
            # Build messages list
            messages = [{"role": "system", "content": self.system_prompt}]
            messages.extend(self.conversation_history[-self.max_history * 2 :])

            # Generate streaming response using persistent client
            stream = self.client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature": self.temperature,
                },
            )

            # Accumulate full response
            response_chunks = []
            chunk_count = 0

            for chunk in stream:
                # Check for cancellation
                if cancellation_token.is_cancelled():
                    full_response = "".join(response_chunks)
                    logger.info(
                        f"LLM generation cancelled after {chunk_count} chunks ({len(full_response)} chars)"
                    )
                    # Remove user message from history since response was interrupted
                    if (
                        self.conversation_history
                        and self.conversation_history[-1]["role"] == "user"
                    ):
                        self.conversation_history.pop()
                    return

                content = chunk.message.content
                response_chunks.append(content)
                chunk_count += 1
                yield content

            # Combine chunks efficiently (O(N) instead of O(N²))
            full_response = "".join(response_chunks)

            # Stream complete - release lock IMMEDIATELY before history processing
            # This allows next request to start while we clean up
            self._active_request_id = None
            self._generation_lock.release()
            logger.debug(f"LLM request {request_id} stream complete, lock released")

            # Only add to history if generation completed successfully
            self.conversation_history.append({"role": "assistant", "content": full_response})

            logger.info(
                f"Completed streaming response: '{full_response[:50]}...' "
                f"(length: {len(full_response)} chars, {chunk_count} chunks)"
            )

            # Trim history
            if len(self.conversation_history) > self.max_history * 2:
                self.conversation_history = self.conversation_history[-(self.max_history * 2) :]

        except Exception as e:
            logger.error(f"Failed to generate cancellable streaming response: {e}")
            # Remove user message from history on error
            if self.conversation_history and self.conversation_history[-1]["role"] == "user":
                self.conversation_history.pop()
            fallback = self._get_fallback_response()
            if fallback:
                yield fallback

        finally:
            # Ensure lock is released even if exception occurred during streaming
            # (if stream completed successfully, lock was already released above)
            if self._generation_lock.locked():
                self._active_request_id = None
                self._generation_lock.release()
                logger.debug(f"LLM request {request_id} lock released in finally block")

    def generate_response(self, user_input: str, update_history: bool = True) -> str:
        """
        Generate a simple non-streaming response.

        This is useful for one-off requests like title generation where
        streaming is not needed.

        Args:
            user_input: Input prompt for the LLM
            update_history: Whether to add this exchange to conversation history

        Returns:
            Complete response text
        """
        if not user_input or not user_input.strip():
            logger.warning("Empty user input provided")
            return ""

        logger.debug(f"Generating non-streaming response for: '{user_input[:50]}...'")

        # Build messages list (with or without history depending on update_history)
        messages = [{"role": "system", "content": self.system_prompt}]
        if update_history:
            messages.extend(self.conversation_history[-self.max_history * 2 :])
        messages.append({"role": "user", "content": user_input})

        try:
            # Generate non-streaming response using persistent client
            response = self.client.chat(
                model=self.model,
                messages=messages,
                stream=False,
                options={
                    "temperature": self.temperature,
                },
            )

            full_response = response.message.content

            # Update history if requested
            if update_history:
                self.conversation_history.append({"role": "user", "content": user_input})
                self.conversation_history.append({"role": "assistant", "content": full_response})

                # Trim history
                if len(self.conversation_history) > self.max_history * 2:
                    self.conversation_history = self.conversation_history[-(self.max_history * 2) :]

            logger.info(
                f"Generated response: '{full_response[:50]}...' (length: {len(full_response)} chars)"
            )
            return full_response

        except Exception as e:
            logger.error(f"Failed to generate response: {e}")
            return self._get_fallback_response()

    def _get_fallback_response(self) -> str:
        """
        Get a fallback response when generation fails.

        Returns:
            Fallback response text
        """
        fallbacks = [
            "I'm sorry, I'm having trouble processing that right now.",
            "My apologies, I encountered an error. Could you try again?",
            "I didn't quite catch that. Could you rephrase?",
        ]
        # Simple rotation based on history length
        return fallbacks[len(self.conversation_history) % len(fallbacks)]

    def clear_history(self) -> None:
        """Clear conversation history."""
        logger.info("Clearing conversation history")
        self.conversation_history = []

    def reload_model(self, model: Optional[str] = None, host: Optional[str] = None) -> bool:
        """
        Reload LLM model with new parameters.

        This tests the connection to Ollama with new parameters.
        Conversation history is preserved.

        Args:
            model: New model name (None = keep current)
            host: New Ollama host URL (None = keep current)

        Returns:
            True if reload successful, False otherwise
        """
        # Use current values if not specified
        new_model = model or self.model
        new_host = host or self.host

        logger.info(f"Reloading LLM: model={new_model}, host={new_host}")

        try:
            # Test connection with new parameters
            client = ollama.Client(host=new_host)

            # List available models
            models = client.list()
            available_models = [m.model for m in models.models]

            logger.info(f"Connected to Ollama at {new_host}. Available models: {available_models}")

            # Check if requested model is available
            if new_model not in available_models:
                logger.warning(
                    f"Model '{new_model}' not found. Available: {available_models}. "
                    f"Ollama will attempt to pull it on first use."
                )

            # Update instance variables
            self.model = new_model
            self.host = new_host
            # Update persistent client with new host (reuse the test client)
            self.client = client

            logger.info("LLM model reloaded successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to reload LLM model: {e}")
            return False


def test_brain_module():
    """Simple test function for the Brain module."""
    import sys
    from pathlib import Path

    # Add src to path for imports
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from orchestrator.cancellation import CancellationToken

    # Configure logging
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Initialize brain module
    brain = BrainModule(model="llama3.2:latest", host="http://localhost:11434")

    # Test conversation
    test_inputs = [
        "Hello! What's your name?",
        "Can you help me with a Python question?",
        "What did we just talk about?",
    ]

    for user_input in test_inputs:
        print(f"\nUser: {user_input}")

        # Create cancellation token for this request
        cancellation_token = CancellationToken()

        # Collect streaming response
        response_chunks = []
        for chunk in brain.generate_response_stream_cancellable(user_input, cancellation_token):
            response_chunks.append(chunk)
            print(chunk, end="", flush=True)

        response = "".join(response_chunks)
        print()  # New line after streaming complete

    # Export conversation
    print("\n" + brain.export_conversation())


if __name__ == "__main__":
    test_brain_module()
