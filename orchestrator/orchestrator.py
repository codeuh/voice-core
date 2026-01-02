"""
Minimal Orchestrator - Continuous Listening with Interruption

Core functionality only:
- Continuous background listening (always ready for input)
- Concurrent processing and streaming TTS playback
- Interruption support (cancel ongoing operations on new input)
- Streaming TTS (start speaking while LLM generates)
"""

import logging
import queue
import threading
import time
from typing import Any, Optional, Tuple

import numpy as np

from ears.stt import EarsModule
from brain.llm import BrainModule
from voice.tts import VoiceModule
from .audio_queue import AudioQueue
from .cancellation import CancellationToken
from .constants import SENTENCE_QUEUE_MAX_SIZE
from .streaming_utils import SentenceSplitter

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Minimal orchestrator with continuous listening and interruption support.

    Threading model:
    - Main thread: Controls startup/shutdown
    - Listener thread: Continuous VAD-based listening, spawns processor threads
    - Processor threads: Per-request, handles LLM + TTS streaming
    - Playback workers: Per-request, consumes audio queue and plays chunks
    """

    def __init__(
        self,
        ears: EarsModule,
        brain: BrainModule,
        voice: VoiceModule,
        sentence_min_tokens: int = 5,
        audio_queue_depth: int = 10,
    ):
        """
        Initialize the orchestrator.

        Args:
            ears: EarsModule instance
            brain: BrainModule instance
            voice: VoiceModule instance
            sentence_min_tokens: Minimum tokens before sentence split
            audio_queue_depth: Maximum audio chunks to buffer
        """
        self.ears = ears
        self.brain = brain
        self.voice = voice
        self.sentence_min_tokens = sentence_min_tokens

        # State management
        self.state_lock = threading.Lock()
        self.current_processor_id: Optional[int] = None
        self.processor_generation = 0
        self.current_cancellation_token: Optional[CancellationToken] = None

        # Echo prevention
        self.is_speaking_flag = threading.Event()

        # Sentence queue for streaming TTS
        self.sentence_queue: queue.Queue[Tuple[Optional[str], dict[str, Any]]] = queue.Queue(maxsize=SENTENCE_QUEUE_MAX_SIZE)

        # Audio queue for streaming TTS
        self.audio_queue = AudioQueue(max_depth=audio_queue_depth)

        # Thread state
        self.running = False
        self.listener_thread: Optional[threading.Thread] = None
        self.listener_cancellation_token = CancellationToken()

        logger.info("Orchestrator initialized")

    def start(self) -> None:
        """Start the voice assistant."""
        logger.info("Starting voice assistant...")
        self.running = True
        self._start_listener()
        logger.info("Assistant active - always listening")

        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.stop()

    def _start_listener(self) -> None:
        """Start the continuous listener thread."""
        if self.listener_thread and self.listener_thread.is_alive():
            logger.warning("Listener thread already running")
            return

        self.listener_cancellation_token = CancellationToken()
        self.listener_thread = threading.Thread(
            target=self._listener_loop,
            name="ContinuousListener",
            daemon=True
        )
        self.listener_thread.start()
        logger.info("Listener started")

    def _stop_listener(self) -> None:
        """Stop the continuous listener thread."""
        if not self.listener_thread or not self.listener_thread.is_alive():
            return

        logger.info("Stopping listener...")
        self.listener_cancellation_token.cancel()
        self.listener_thread.join(timeout=2.0)
        self.listener_thread = None
        logger.info("Listener stopped")

    def stop(self) -> None:
        """Stop the voice assistant."""
        logger.info("Stopping voice assistant...")
        self.running = False
        self._stop_listener()

        # Cancel any ongoing operation
        with self.state_lock:
            if self.current_cancellation_token is not None:
                self.current_cancellation_token.cancel()

        logger.info("Voice assistant stopped")

    def _allocate_processor_id(self) -> int:
        """Allocate a new processor ID (thread-safe)."""
        with self.state_lock:
            self.processor_generation += 1
            self.current_processor_id = self.processor_generation
            return self.current_processor_id

    def _check_is_current_processor(self, processor_id: int) -> bool:
        """Check if given processor is still current (thread-safe)."""
        with self.state_lock:
            return self.current_processor_id == processor_id

    def _interrupt_current_operation(self) -> None:
        """Interrupt the current processor/playback operation."""
        with self.state_lock:
            if self.current_cancellation_token is not None:
                logger.info("Cancelling current operation")
                self.current_cancellation_token.cancel()
                self.current_cancellation_token = None

        # Clear queues
        self.audio_queue.clear()
        while not self.sentence_queue.empty():
            try:
                self.sentence_queue.get_nowait()
            except queue.Empty:
                break

    def _listener_loop(self) -> None:
        """
        Continuous listener thread main loop.

        Runs VAD-based listening and spawns processor threads when voice detected.
        """
        logger.info("Listener thread started")

        def on_voice_detected(audio: np.ndarray, cached_text: Optional[str], streaming_metrics: dict[str, Any]) -> None:
            """Callback invoked when voice is detected."""
            # Try to use cached transcription first, otherwise transcribe
            if cached_text:
                text = cached_text
                logger.info(f"Using cached transcription")
            else:
                text = self.ears.transcribe(audio)

            if text:
                logger.info(f'User: "{text}"')

                # Interrupt any ongoing operation
                self._interrupt_current_operation()

                # Assign processor ID atomically before spawning thread
                processor_id = self._allocate_processor_id()
                logger.debug(f"Spawning processor {processor_id}")

                # Spawn processor thread for this request
                processor_thread = threading.Thread(
                    target=self._process_and_respond,
                    args=(text, processor_id),
                    name=f"Processor-{processor_id}",
                    daemon=True,
                )
                processor_thread.start()
            else:
                logger.warning("Transcription failed or was empty")

        try:
            # Run continuous listening with callback
            self.ears.listen_continuous(
                audio_callback=on_voice_detected,
                cancellation_token=self.listener_cancellation_token,
                is_speaking_flag=self.is_speaking_flag,
            )
        except Exception as e:
            if self.running:
                logger.error(f"Listener thread error: {e}", exc_info=True)

        logger.info("Listener thread exited")

    def _process_and_respond(self, user_input: str, processor_id: int) -> None:
        """
        Process user input and generate streaming response.

        Args:
            user_input: Transcribed user speech
            processor_id: Unique ID for this processor instance
        """
        # Create cancellation token for this operation
        cancellation = CancellationToken()

        # Check if we're still the current processor
        if not self._check_is_current_processor(processor_id):
            logger.info(f"Processor {processor_id} aborted before start (superseded)")
            return

        # Store cancellation token
        with self.state_lock:
            self.current_cancellation_token = cancellation

        try:
            # Stream LLM response with cancellation support
            llm_stream = self.brain.generate_response_stream_cancellable(user_input, cancellation)

            # Sentence splitter for streaming TTS
            splitter = SentenceSplitter(min_tokens=self.sentence_min_tokens)

            # Clear queues
            self.audio_queue.clear()
            while not self.sentence_queue.empty():
                try:
                    self.sentence_queue.get_nowait()
                except queue.Empty:
                    break

            # Start TTS worker thread
            tts_thread = threading.Thread(
                target=self._tts_worker,
                args=(processor_id, cancellation),
                name=f"TTSWorker-{processor_id}",
                daemon=True,
            )
            tts_thread.start()

            # Start playback worker thread
            playback_thread = threading.Thread(
                target=self._playback_worker,
                args=(processor_id, cancellation),
                name=f"PlaybackWorker-{processor_id}",
                daemon=True,
            )
            playback_thread.start()

            # Process LLM stream
            accumulated_text = ""
            sentence_count = 0

            for chunk in llm_stream:
                if cancellation.is_cancelled():
                    logger.info("Processing cancelled during LLM streaming")
                    break

                accumulated_text += chunk
                splitter.feed_chunk(chunk)

                # Check for complete sentences
                for sentence in splitter.get_complete_sentences():
                    if cancellation.is_cancelled():
                        break

                    sentence_count += 1
                    logger.debug(f"Queuing sentence {sentence_count}: '{sentence[:50]}...'")

                    try:
                        self.sentence_queue.put((sentence, {}), block=True, timeout=5.0)
                    except queue.Full:
                        logger.warning(f"Sentence queue full, dropping sentence {sentence_count}")

            # Get remaining text from buffer
            remaining = splitter.flush()
            if remaining and not cancellation.is_cancelled():
                sentence_count += 1
                logger.debug(f"Queuing final sentence: '{remaining[:50]}...'")
                try:
                    self.sentence_queue.put((remaining, {}), block=True, timeout=5.0)
                except queue.Full:
                    logger.warning("Sentence queue full, dropping final sentence")

            # Signal end of sentences
            try:
                self.sentence_queue.put((None, {}), block=True, timeout=1.0)
            except queue.Full:
                logger.warning("Failed to send end-of-stream sentinel")

            # Log response
            if accumulated_text and not cancellation.is_cancelled():
                logger.info(f'Assistant: "{accumulated_text}"')

            # Wait for threads to complete
            tts_thread.join(timeout=30.0)
            playback_thread.join(timeout=30.0)

        except Exception as e:
            logger.error(f"Error in processor {processor_id}: {e}", exc_info=True)
            cancellation.cancel()

        finally:
            # Clear cancellation token if we're still current
            with self.state_lock:
                if self.current_cancellation_token == cancellation:
                    self.current_cancellation_token = None

    def _tts_worker(self, processor_id: int, cancellation: CancellationToken) -> None:
        """
        TTS worker thread - consumes sentences and produces audio chunks.

        Args:
            processor_id: Processor ID for tracking
            cancellation: Cancellation token
        """
        logger.debug(f"TTS worker {processor_id} started")

        try:
            while True:
                if cancellation.is_cancelled():
                    logger.debug(f"TTS worker {processor_id} cancelled")
                    break

                try:
                    item = self.sentence_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                sentence, metadata = item

                # Check for end-of-stream
                if sentence is None:
                    logger.debug(f"TTS worker {processor_id} received end-of-stream")
                    # Send end-of-stream to audio queue
                    self.audio_queue.put_audio_chunk(None, metadata={})
                    break

                if cancellation.is_cancelled():
                    break

                # Synthesize speech
                try:
                    audio = self.voice.synthesize(sentence)
                    if audio is not None and not cancellation.is_cancelled():
                        self.audio_queue.put_audio_chunk(audio, metadata=metadata)
                except Exception as e:
                    logger.error(f"TTS synthesis error: {e}")

        except Exception as e:
            logger.error(f"TTS worker {processor_id} error: {e}", exc_info=True)

        logger.debug(f"TTS worker {processor_id} exited")

    def _playback_worker(self, processor_id: int, cancellation: CancellationToken) -> None:
        """
        Playback worker thread - consumes audio chunks and plays them.

        Args:
            processor_id: Processor ID for tracking
            cancellation: Cancellation token
        """
        logger.debug(f"Playback worker {processor_id} started")

        try:
            while True:
                if cancellation.is_cancelled():
                    logger.debug(f"Playback worker {processor_id} cancelled")
                    break

                chunk = self.audio_queue.get_audio_chunk(timeout=0.5)
                if chunk is None:
                    continue

                audio = chunk["audio"]

                # Check for end-of-stream
                if audio is None:
                    logger.debug(f"Playback worker {processor_id} received end-of-stream")
                    break

                if cancellation.is_cancelled():
                    break

                # Play audio chunk
                try:
                    # Set speaking flag for echo prevention
                    self.is_speaking_flag.set()

                    # Play the audio (interruptible)
                    completed = self.voice.play_audio_interruptible(audio, cancellation)
                    if not completed:
                        logger.debug("Audio playback interrupted")
                        break

                except Exception as e:
                    logger.error(f"Playback error: {e}")
                finally:
                    # Clear speaking flag
                    self.is_speaking_flag.clear()

        except Exception as e:
            logger.error(f"Playback worker {processor_id} error: {e}", exc_info=True)
        finally:
            self.is_speaking_flag.clear()

        logger.debug(f"Playback worker {processor_id} exited")
