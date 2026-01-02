"""
Ears (STT) Module using faster-whisper with VAD

Responsibilities:
- Continuous microphone input monitoring
- Voice Activity Detection (VAD) to identify speech segments
- Audio buffering and preprocessing
- Transcription using faster-whisper with GPU acceleration
- Audio quality normalization
"""

import ctypes
import ctypes.util
import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Dict, Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


class VADState(Enum):
    """Voice Activity Detection states for continuous listening."""

    SILENCE = auto()  # Waiting for speech to begin
    SPEECH = auto()  # Recording active speech
    COMPLETE = auto()  # Silence after speech, ready to deliver


def _check_cudnn_available() -> bool:
    """
    Check if cuDNN library is available.

    Returns:
        True if cuDNN can be loaded, False otherwise
    """
    try:
        # Try to find cuDNN library
        cudnn_lib = ctypes.util.find_library("cudnn")
        if cudnn_lib is None:
            # Try specific versions
            for version in ["9.1.0", "9.1", "9", "8"]:
                cudnn_lib = ctypes.util.find_library(f"cudnn_{version}")
                if cudnn_lib:
                    break

        if cudnn_lib:
            # Try to load it
            ctypes.CDLL(cudnn_lib)
            return True
        return False
    except Exception as e:
        logger.debug(f"cuDNN check failed: {e}")
        return False


@dataclass
class PartialTranscriptionCache:
    """Cache for partial transcription with validation metadata."""

    text: str = ""
    audio_length_samples: int = 0  # Audio length this transcription covers
    timestamp: float = 0.0  # When transcription was created
    is_valid: bool = False


class AudioSegmentBuffer:
    """Thread-safe buffer for accumulating audio segments with VAD state."""

    def __init__(self, enable_streaming=False, sample_rate=16000):
        self.buffer = []
        self.lock = threading.Lock()
        self.state = VADState.SILENCE
        self.silence_counter = 0
        self.segment_ready = threading.Event()
        self.enable_streaming = enable_streaming
        self.last_partial_transcription = ""
        self.speech_start_time = 0
        self.sample_rate = sample_rate

        # Caching infrastructure for streaming transcriptions
        self.partial_cache = PartialTranscriptionCache()
        self.streaming_transcription_time_ms = 0.0
        self.streaming_transcription_count = 0

    def append_chunk(self, chunk: np.ndarray) -> None:
        """Append audio chunk (called from audio callback thread)."""
        with self.lock:
            self.buffer.append(chunk)

    def update_partial_cache(self, text: str, audio_length_samples: int, timestamp: float) -> None:
        """Update the partial transcription cache with validation metadata."""
        with self.lock:
            self.partial_cache.text = text
            self.partial_cache.audio_length_samples = audio_length_samples
            self.partial_cache.timestamp = timestamp
            self.partial_cache.is_valid = True

    def extract_segment(self) -> tuple[Optional[np.ndarray], Optional[str], Dict[str, Any]]:
        """
        Extract complete segment and return (audio, cached_text, streaming_metrics).

        Cache is valid only if:
        1. Audio length matches cached length within tolerance (±0.5s allows for edge cases)
        2. Cache age < 5 seconds (fresh enough - should be <1s in normal operation)
        3. Cache covers ≥ 85% of final audio (lenient since we do final transcription on silence)
        """
        with self.lock:
            audio = np.concatenate(self.buffer, axis=0).flatten() if self.buffer else None
            cached_text = None

            # Validate cache if we have audio and a valid cache
            if audio is not None and self.partial_cache.is_valid:
                audio_length = len(audio)
                cache_length = self.partial_cache.audio_length_samples
                age = time.time() - self.partial_cache.timestamp
                coverage = cache_length / audio_length if audio_length > 0 else 0

                # Tolerance: ±0.5s (more lenient since we do final transcription before segment_ready)
                tolerance = int(self.sample_rate * 0.5)
                length_diff = abs(audio_length - cache_length)

                # Validate: length within tolerance, fresh enough, good coverage
                if length_diff <= tolerance and age <= 5.0 and coverage >= 0.85:
                    cached_text = self.partial_cache.text
                    logger.info(
                        f"✓ Cache HIT: saved re-transcription (length match: {cache_length}/{audio_length} samples, age: {age:.2f}s)"
                    )
                else:
                    logger.warning(
                        f"✗ Cache MISS: validation failed (diff: {length_diff} samples, age: {age:.2f}s, coverage: {coverage:.1%})"
                    )

            # Collect streaming metrics before clearing
            streaming_metrics = {
                "time_ms": self.streaming_transcription_time_ms,
                "count": self.streaming_transcription_count,
            }

            # Clear state
            self.buffer.clear()
            self.segment_ready.clear()
            self.state = VADState.SILENCE
            self.silence_counter = 0
            self.last_partial_transcription = ""
            self.partial_cache.is_valid = False
            self.streaming_transcription_time_ms = 0.0
            self.streaming_transcription_count = 0

            return audio, cached_text, streaming_metrics

    def get_current_audio(self) -> Optional[np.ndarray]:
        """Get current audio buffer without clearing (for streaming transcription)."""
        with self.lock:
            if self.buffer:
                return np.concatenate(self.buffer, axis=0).flatten()
            return None

    def finalize_cache(self, transcribe_fn: Callable, min_duration: float = 0.3) -> None:
        """
        Do final transcription and update cache (called from main loop, not audio callback).

        Args:
            transcribe_fn: Function to call for transcription
            min_duration: Minimum audio duration in seconds to transcribe
        """
        final_audio = self.get_current_audio()
        if final_audio is not None and len(final_audio) / self.sample_rate >= min_duration:
            try:
                start_time = time.time()
                final_text = transcribe_fn(final_audio)
                duration_ms = (time.time() - start_time) * 1000

                if final_text:
                    # Update cache with exact audio length
                    self.update_partial_cache(
                        text=final_text,
                        audio_length_samples=len(final_audio),
                        timestamp=time.time(),
                    )

                    # Track this final transcription in streaming metrics
                    with self.lock:
                        self.streaming_transcription_time_ms += duration_ms
                        self.streaming_transcription_count += 1

                    logger.debug(
                        f"Final cache update: {len(final_text)} chars, {len(final_audio)} samples ({duration_ms:.0f}ms)"
                    )
            except Exception as e:
                logger.debug(f"Error during final cache update: {e}")


class EarsModule:
    """Speech-to-Text module using faster-whisper with Voice Activity Detection."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cuda",
        compute_type: str = "float16",
        sample_rate: int = 16000,
        vad_threshold: float = 0.5,
        silence_duration: float = 1.5,
        echo_prevention_multiplier: float = 1.0,
        enable_streaming: bool = False,
        streaming_interval: float = 0.5,
    ):
        """
        Initialize the Ears module with faster-whisper.

        Args:
            model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large-v3')
            device: Device to use ('cuda', 'cpu')
            compute_type: Computation precision ('float16', 'int8', 'float32')
            sample_rate: Audio sample rate in Hz (Whisper expects 16kHz)
            vad_threshold: Voice activity detection threshold (0.0 - 1.0)
            silence_duration: Silence duration in seconds to stop recording
            echo_prevention_multiplier: Multiplier for VAD threshold during TTS playback (1.0 = disabled)
            enable_streaming: Enable real-time streaming transcription (default: False)
            streaming_interval: Interval in seconds between partial transcriptions (default: 0.5s)
        """
        self.model_size = model_size
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self.silence_duration = silence_duration
        self.echo_prevention_multiplier = echo_prevention_multiplier
        self.enable_streaming = enable_streaming
        self.streaming_interval = streaming_interval

        # Check if CUDA is requested but cuDNN is not available
        if device == "cuda" and not _check_cudnn_available():
            logger.warning("CUDA requested but cuDNN library not found. Falling back to CPU.")
            device = "cpu"
            compute_type = "int8"  # Use int8 for CPU efficiency

        # Set instance variables with potentially modified values
        self.device = device
        self.compute_type = compute_type

        logger.info(
            f"Initializing Ears module with model={model_size}, "
            f"device={device}, compute_type={compute_type}"
        )

        try:
            # Initialize faster-whisper model
            # This will download the model on first use if not cached
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                download_root="models/",  # Store models in local directory
            )

            # Enable VAD filter for better speech detection
            self.vad_filter = True

            logger.info("Ears module initialized successfully")

        except Exception as e:
            # If CUDA initialization fails (e.g., cuDNN issues), fall back to CPU
            if device == "cuda":
                logger.warning(f"GPU initialization failed: {e}")
                logger.warning("Falling back to CPU mode with int8 compute type")
                try:
                    self.device = "cpu"
                    self.compute_type = "int8"
                    self.model = WhisperModel(
                        model_size, device="cpu", compute_type="int8", download_root="models/"
                    )
                    self.vad_filter = True
                    logger.info("Ears module initialized successfully (CPU mode)")
                except Exception as cpu_error:
                    logger.error(f"Failed to initialize on CPU: {cpu_error}")
                    raise
            else:
                logger.error(f"Failed to initialize Ears module: {e}")
                raise

    def transcribe(self, audio: np.ndarray, language: Optional[str] = None) -> Optional[str]:
        """
        Transcribe audio to text.

        Args:
            audio: Audio buffer as numpy array (float32, mono)
            language: Language code (e.g., 'en', 'es') or None for auto-detect

        Returns:
            Transcribed text or None on failure
        """
        if audio is None or len(audio) == 0:
            logger.warning("Empty audio buffer provided")
            return None

        # Normalize audio to float32 in range [-1, 1]
        audio = self._normalize_audio(audio)

        logger.debug(
            f"Transcribing audio: {len(audio)} samples, {len(audio) / self.sample_rate:.2f}s"
        )

        try:
            # Transcribe with faster-whisper
            # Using VAD filter to improve accuracy and reduce hallucinations
            segments, info = self.model.transcribe(
                audio,
                language=language,
                vad_filter=self.vad_filter,
                vad_parameters={
                    "threshold": self.vad_threshold,
                },
            )

            # Combine all segments into full transcription
            transcription = " ".join(segment.text for segment in segments).strip()

            if transcription:
                logger.info(
                    f"Transcribed ({info.language}, "
                    f"confidence: {info.language_probability:.2f}): '{transcription}'"
                )
                return transcription
            else:
                logger.warning("Transcription resulted in empty text")
                return None

        except Exception as e:
            logger.error(f"Failed to transcribe audio: {e}")
            return None

    def listen_continuous(
        self,
        audio_callback: Callable[[np.ndarray], None],
        cancellation_token,
        is_speaking_flag: threading.Event,
    ) -> None:
        """
        Continuously listen for speech with a PERSISTENT microphone stream.

        This keeps the mic open throughout the entire method lifetime, eliminating
        the flashing indicator issue from repeated stream open/close cycles.

        Uses a VAD state machine to detect complete utterances (speech followed by
        silence) and invokes the callback with each detected audio segment.

        Args:
            audio_callback: Function to call with captured audio buffer
            cancellation_token: Token to check for cancellation requests
            is_speaking_flag: Threading event indicating if system is currently speaking

        Note:
            This method blocks until cancellation is requested
        """
        # Initialize segment buffer
        segment_buffer = AudioSegmentBuffer(
            enable_streaming=self.enable_streaming, sample_rate=self.sample_rate
        )
        silence_threshold = int(self.silence_duration * self.sample_rate / 512)

        # Streaming transcription state
        streaming_thread = None
        streaming_stop_event = threading.Event()

        def streaming_transcription_worker():
            """Background worker that periodically transcribes the buffer during speech."""
            logger.debug("Streaming transcription worker started")
            last_transcription = ""

            while not streaming_stop_event.is_set() and not cancellation_token.is_cancelled():
                # Wait for the streaming interval
                if streaming_stop_event.wait(timeout=self.streaming_interval):
                    break

                # Get current audio buffer (without clearing)
                current_audio = segment_buffer.get_current_audio()

                if current_audio is not None and len(current_audio) > 0:
                    # Only transcribe if we have enough audio (at least 0.3 seconds)
                    if len(current_audio) / self.sample_rate >= 0.3:
                        try:
                            # Transcribe the partial audio and measure timing
                            start_time = time.time()
                            partial_text = self.transcribe(current_audio)
                            duration_ms = (time.time() - start_time) * 1000

                            # Only emit if transcription changed
                            if partial_text and partial_text != last_transcription:
                                last_transcription = partial_text

                                # Update cache with audio length for validation
                                segment_buffer.update_partial_cache(
                                    text=partial_text,
                                    audio_length_samples=len(current_audio),
                                    timestamp=time.time(),
                                )

                                # Track cumulative streaming metrics
                                with segment_buffer.lock:
                                    segment_buffer.streaming_transcription_time_ms += duration_ms
                                    segment_buffer.streaming_transcription_count += 1

                                # Emit partial transcription event
                        except Exception as e:
                            logger.debug(f"Error during streaming transcription: {e}")

            logger.debug("Streaming transcription worker stopped")

        # Energy level tracking (for visualization)
        last_energy_emit_time = 0
        energy_emit_interval = 0.2  # Emit every 200ms (~5Hz)

        # Define streaming callback (runs in PortAudio thread)
        def audio_stream_callback(indata, frames, time_info, status):
            nonlocal last_energy_emit_time, streaming_thread, streaming_stop_event

            if status:
                logger.warning(f"Audio callback status: {status}")

            # Dynamic threshold for echo prevention during playback
            current_threshold = (
                self.vad_threshold * self.echo_prevention_multiplier
                if is_speaking_flag.is_set()
                else self.vad_threshold
            )

            # Calculate energy for VAD
            energy = np.sqrt(np.mean(indata**2))
            is_speech = energy >= current_threshold * 0.1

            # Emit audio energy level events (throttled to ~10Hz)
            current_time = time.time()
            # VAD state machine
            with segment_buffer.lock:
                if segment_buffer.state == VADState.SILENCE:
                    if is_speech:
                        logger.debug("Speech started")
                        segment_buffer.state = VADState.SPEECH
                        segment_buffer.buffer.append(indata.copy())
                        segment_buffer.silence_counter = 0
                        segment_buffer.speech_start_time = time.time()

                        # Emit VAD state change event
                        # Start streaming transcription thread if enabled
                        if self.enable_streaming and streaming_thread is None:
                            streaming_stop_event.clear()
                            streaming_thread = threading.Thread(
                                target=streaming_transcription_worker,
                                name="StreamingTranscription",
                                daemon=True,
                            )
                            streaming_thread.start()
                            logger.debug("Started streaming transcription thread")

                elif segment_buffer.state == VADState.SPEECH:
                    segment_buffer.buffer.append(indata.copy())

                    if is_speech:
                        segment_buffer.silence_counter = 0
                    else:
                        segment_buffer.silence_counter += 1

                    # Check for end of utterance
                    if segment_buffer.silence_counter >= silence_threshold:
                        duration = len(segment_buffer.buffer) * 512 / self.sample_rate
                        logger.debug(f"Speech ended ({duration:.2f}s)")

                        # Mark state as COMPLETE first to stop audio callback from appending more chunks
                        segment_buffer.state = VADState.COMPLETE

                        # Stop streaming transcription thread if running
                        if streaming_thread is not None:
                            logger.debug("Stopping streaming transcription thread")
                            streaming_stop_event.set()
                            streaming_thread.join(timeout=2.0)
                            streaming_thread = None

                        # Signal that segment is ready (final transcription will happen in main loop)
                        segment_buffer.segment_ready.set()

                        # Emit VAD state change event
            # Handle cancellation
            if cancellation_token.is_cancelled():
                raise sd.CallbackStop()

        logger.info("Starting continuous listening with persistent stream...")

        try:
            # Open stream ONCE - stays open until method exits
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.float32,
                blocksize=512,
                callback=audio_stream_callback,
            ):
                # Main loop - wait for complete segments
                while not cancellation_token.is_cancelled():
                    # Wait for segment (timeout for cancellation responsiveness)
                    if segment_buffer.segment_ready.wait(timeout=0.5):
                        # Do final transcription to populate cache (if streaming enabled)
                        if self.enable_streaming:
                            segment_buffer.finalize_cache(self.transcribe)

                        audio, cached_text, streaming_metrics = segment_buffer.extract_segment()

                        if audio is not None and not cancellation_token.is_cancelled():
                            try:
                                audio_callback(audio, cached_text, streaming_metrics)
                            except Exception as e:
                                logger.error(f"Error in audio callback: {e}")
        finally:
            # Ensure streaming thread is stopped on exit
            if streaming_thread is not None:
                logger.debug("Cleaning up streaming transcription thread")
                streaming_stop_event.set()
                streaming_thread.join(timeout=2.0)

        logger.info("Continuous listening stopped")

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to optimal range for Whisper.

        Args:
            audio: Raw audio buffer

        Returns:
            Normalized audio buffer (float32, mono, range [-1, 1])
        """
        # Convert to float32
        audio = audio.astype(np.float32)

        # Ensure mono
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)

        # Normalize to [-1, 1]
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val

        return audio

    def get_audio_devices(self) -> list[dict]:
        """
        Get list of available audio input devices.

        Returns:
            List of device information dictionaries
        """
        devices = sd.query_devices()
        input_devices = []

        for i, device in enumerate(devices):
            if device["max_input_channels"] > 0:
                input_devices.append(
                    {
                        "index": i,
                        "name": device["name"],
                        "channels": device["max_input_channels"],
                        "sample_rate": device["default_samplerate"],
                    }
                )

        return input_devices

    def test_microphone(self, duration: float = 3.0) -> bool:
        """
        Test microphone by recording and checking audio levels.

        Args:
            duration: Test recording duration in seconds

        Returns:
            True if microphone is working, False otherwise
        """
        logger.info(f"Testing microphone for {duration}s...")

        try:
            audio = self.listen(duration=duration)

            if audio is None:
                logger.error("Failed to record audio")
                return False

            # Check audio levels
            max_amplitude = np.abs(audio).max()
            rms = np.sqrt(np.mean(audio**2))

            logger.info(f"Audio test - Max amplitude: {max_amplitude:.4f}, RMS: {rms:.4f}")

            if max_amplitude < 0.001:
                logger.warning("Audio levels very low - check microphone connection")
                return False

            return True

        except Exception as e:
            logger.error(f"Microphone test failed: {e}")
            return False



def test_ears_module():
    """Simple test function for the Ears module."""
    import sys
    from pathlib import Path

    # Add src to path for imports
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from orchestrator.cancellation import CancellationToken

    # Configure logging
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Initialize ears module
    # Use CPU if GPU is not available
    try:
        ears = EarsModule(model_size="base", device="cuda")
    except Exception:
        logger.warning("CUDA not available, falling back to CPU")
        ears = EarsModule(model_size="base", device="cpu", compute_type="int8")

    # List available audio devices
    print("\nAvailable audio input devices:")
    devices = ears.get_audio_devices()
    for device in devices:
        print(f"  [{device['index']}] {device['name']} ({device['channels']} channels)")

    # Test microphone
    print("\nTesting microphone...")
    if ears.test_microphone(duration=2.0):
        print("Microphone test passed!")
    else:
        print("Microphone test failed - check your audio setup")
        return

    # Test continuous listening with transcription
    print("\nSpeak now (will capture one utterance)...")
    captured_audio = None
    cancellation_token = CancellationToken()
    is_speaking_flag = threading.Event()

    def audio_callback(audio: np.ndarray):
        nonlocal captured_audio
        captured_audio = audio
        # Cancel listening after capturing one segment
        cancellation_token.cancel()

    # Start continuous listening
    ears.listen_continuous(
        audio_callback=audio_callback,
        cancellation_token=cancellation_token,
        is_speaking_flag=is_speaking_flag,
    )

    if captured_audio is not None:
        print("Transcribing...")
        text = ears.transcribe(captured_audio)
        if text:
            print(f"Transcription: {text}")
        else:
            print("No speech detected")
    else:
        print("Failed to record audio")


if __name__ == "__main__":
    test_ears_module()
