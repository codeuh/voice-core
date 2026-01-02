"""
Voice (TTS) Module using kokoro-onnx

Responsibilities:
- Text preprocessing and normalization
- Audio synthesis via kokoro-onnx
- Configurable voice characteristics
- High-fidelity audio buffer generation
"""

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro

from .text_utils import clean_markdown

logger = logging.getLogger(__name__)


class VoiceModule:
    """Text-to-Speech module using kokoro-onnx for high-quality audio synthesis."""

    def __init__(
        self,
        voice: str = "af_sky",
        speed: float = 1.0,
        sample_rate: int = 24000,
        model_path: Optional[str] = None,
        voices_path: Optional[str] = None,
        device: str = "cpu",
        output_device: Optional[int] = None,
        latency: str = "high",
    ):
        """
        Initialize the Voice module with kokoro-onnx.

        Args:
            voice: Voice ID to use (e.g., 'af_sky', 'am_adam', 'bf_emma', etc.)
            speed: Speech rate multiplier (1.0 = normal speed)
            sample_rate: Output audio sample rate in Hz
            model_path: Path to kokoro ONNX model file (defaults to models/kokoro-v1.0.onnx)
            voices_path: Path to voices binary file (defaults to models/voices-v1.0.bin)
            device: Device to use ('cuda' or 'cpu')
            output_device: Audio output device index (None = use system default)
            latency: Latency mode ('low', 'high') - high uses larger buffers for robust concurrent playback
        """
        self.voice = voice
        self.speed = speed
        self.sample_rate = sample_rate
        self.device = device
        self.output_device = output_device
        self.latency = latency

        # Suppress ONNX Runtime warnings (like CUDA memcpy)
        try:
            ort.set_default_logger_severity(3)
        except Exception as e:
            logger.debug(f"Could not set ONNX Runtime log severity: {e}")

        logger.info(
            f"Initializing Voice module with voice={voice}, speed={speed}, sample_rate={sample_rate}, device={device}, output_device={output_device}, latency={latency}"
        )

        try:
            # Determine default model paths relative to project root
            if model_path is None:
                project_root = Path(__file__).parent.parent
                model_path = str(project_root / "models" / "kokoro-v1.0.onnx")

            if voices_path is None:
                project_root = Path(__file__).parent.parent
                voices_path = str(project_root / "models" / "voices-v1.0.bin")

            logger.debug(f"Loading Kokoro model from: {model_path}")
            logger.debug(f"Loading voices from: {voices_path}")

            # Configure device for onnxruntime via environment variable
            # This is how kokoro-onnx checks for provider override
            if device == "cuda":
                os.environ["ONNX_PROVIDER"] = "CUDAExecutionProvider"
                logger.debug("Attempting to use CUDAExecutionProvider for TTS")
            else:
                os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"

            try:
                # Initialize kokoro-onnx TTS engine
                self.tts = Kokoro(model_path, voices_path)
                logger.info("Voice module initialized successfully")
            finally:
                # Clean up environment variable to avoid side effects
                if "ONNX_PROVIDER" in os.environ:
                    del os.environ["ONNX_PROVIDER"]

        except Exception as e:
            logger.error(f"Failed to initialize Voice module: {e}")
            raise

    def synthesize(self, text: str) -> Optional[np.ndarray]:
        """
        Synthesize speech from text.

        Args:
            text: Input text to convert to speech

        Returns:
            Audio buffer as numpy array (float32, mono) or None on failure
        """
        if not text or not text.strip():
            logger.warning("Empty or whitespace-only text provided")
            return None

        # Preprocess text
        text = self._preprocess_text(text)

        logger.debug(f"Synthesizing text: '{text[:50]}...' (length: {len(text)} chars)")

        # Safety check: if text is too long, chunk it to prevent TTS overflow
        # Kokoro-onnx has a 510 phoneme limit (~250 characters as a safe estimate)
        MAX_SAFE_CHARS = 250
        if len(text) > MAX_SAFE_CHARS:
            logger.warning(f"Text too long ({len(text)} chars) - chunking to prevent TTS overflow")
            return self._synthesize_chunked(text, MAX_SAFE_CHARS)

        try:
            # Generate audio using kokoro-onnx
            # The Kokoro.create() method returns a tuple of (samples, sample_rate)
            audio_array, sr = self.tts.create(
                text=text, voice=self.voice, speed=self.speed, lang="en-us"
            )

            # Convert to numpy array if needed and ensure float32
            audio_array = np.array(audio_array, dtype=np.float32)

            logger.info(f"Synthesized {len(audio_array)} samples at {sr} Hz")

            # Resample if needed
            if sr != self.sample_rate:
                audio_array = self._resample(audio_array, sr, self.sample_rate)

            return audio_array

        except Exception as e:
            logger.error(f"Failed to synthesize speech: {e}")
            return None

    def _synthesize_chunked(self, text: str, max_chars: int) -> Optional[np.ndarray]:
        """
        Synthesize long text by chunking it into smaller pieces.

        This is a fallback for text that exceeds the TTS model's phoneme limit.

        Args:
            text: Text to synthesize
            max_chars: Maximum characters per chunk

        Returns:
            Concatenated audio buffer or None on failure
        """
        chunks = []
        current_pos = 0

        while current_pos < len(text):
            # Find a good split point within max_chars
            chunk_end = min(current_pos + max_chars, len(text))

            # If not at the end, try to split at a word boundary
            if chunk_end < len(text):
                # Look backwards for space, comma, or other punctuation
                for split_char in [" ", ",", ";", ":", ".", "!", "?"]:
                    split_pos = text.rfind(split_char, current_pos, chunk_end)
                    if split_pos > current_pos:
                        chunk_end = split_pos + 1
                        break

            chunk = text[current_pos:chunk_end].strip()
            if chunk:
                chunks.append(chunk)
            current_pos = chunk_end

        logger.info(f"Chunked text into {len(chunks)} parts for synthesis")

        # Synthesize each chunk
        audio_chunks = []
        for i, chunk in enumerate(chunks):
            logger.debug(f"Synthesizing chunk {i + 1}/{len(chunks)}: '{chunk[:50]}...'")
            try:
                audio_array, sr = self.tts.create(
                    text=chunk, voice=self.voice, speed=self.speed, lang="en-us"
                )
                audio_array = np.array(audio_array, dtype=np.float32)

                # Resample if needed
                if sr != self.sample_rate:
                    audio_array = self._resample(audio_array, sr, self.sample_rate)

                audio_chunks.append(audio_array)
            except Exception as e:
                logger.error(f"Failed to synthesize chunk {i + 1}: {e}")
                # Continue with other chunks rather than failing completely
                continue

        if not audio_chunks:
            logger.error("Failed to synthesize any chunks")
            return None

        # Concatenate all audio chunks
        concatenated = np.concatenate(audio_chunks)
        logger.info(
            f"Synthesized {len(concatenated)} total samples from {len(audio_chunks)} chunks"
        )

        return concatenated

    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess and normalize text for better TTS output.

        Args:
            text: Raw input text

        Returns:
            Preprocessed text
        """
        # Clean markdown syntax
        text = clean_markdown(text)

        # Remove excessive whitespace
        text = " ".join(text.split())

        # Ensure text ends with punctuation for better prosody
        if text and text[-1] not in ".!?":
            text += "."

        return text

    def _resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        Simple resampling using linear interpolation.

        Args:
            audio: Input audio array
            orig_sr: Original sample rate
            target_sr: Target sample rate

        Returns:
            Resampled audio array
        """
        from scipy import signal

        # Calculate resampling ratio
        num_samples = int(len(audio) * target_sr / orig_sr)

        # Use scipy's resample for high-quality resampling
        resampled = signal.resample(audio, num_samples)

        return resampled.astype(np.float32)

    def play_audio_interruptible(self, audio: np.ndarray, cancellation_token) -> bool:
        """
        Play synthesized audio with interruption support.

        Similar to play_audio() but checks a cancellation token during playback
        and stops immediately if cancellation is requested.

        Args:
            audio: Audio buffer to play (float32, mono)
            cancellation_token: Token to check for cancellation requests

        Returns:
            True if playback completed, False if interrupted

        Raises:
            Exception: If audio playback fails
        """
        import threading

        import sounddevice as sd

        if audio is None or len(audio) == 0:
            logger.warning("Empty audio buffer provided for interruptible playback")
            return True

        try:
            # Prepare audio for system compatibility
            device_info = sd.query_devices(self.output_device, "output")
            system_sample_rate = int(device_info["default_samplerate"])

            # Resample if needed
            if self.sample_rate != system_sample_rate:
                logger.debug(f"Resampling from {self.sample_rate}Hz to {system_sample_rate}Hz")
                audio = self._resample(audio, self.sample_rate, system_sample_rate)
                playback_rate = system_sample_rate
            else:
                playback_rate = self.sample_rate

            # Convert mono to stereo
            if audio.ndim == 1:
                audio = np.column_stack([audio, audio])

            # Track playback state
            current_frame = 0
            total_frames = len(audio)
            playback_finished = threading.Event()
            was_cancelled = False

            def callback(outdata, frames, time_info, status):
                nonlocal current_frame, was_cancelled

                # Check for cancellation
                if cancellation_token.is_cancelled():
                    logger.debug("Playback interrupted by cancellation")
                    was_cancelled = True
                    playback_finished.set()
                    raise sd.CallbackStop()

                if status:
                    logger.warning(f"Playback status: {status}")

                chunksize = min(total_frames - current_frame, frames)
                if chunksize > 0:
                    outdata[:chunksize] = audio[current_frame : current_frame + chunksize]
                    if chunksize < frames:
                        outdata[chunksize:] = 0
                    current_frame += chunksize
                else:
                    outdata[:] = 0
                    playback_finished.set()
                    raise sd.CallbackStop()

            # Calculate blocksize
            if self.latency == "low":
                block_duration = 0.05  # 50ms
            else:  # "high"
                block_duration = 0.2  # 200ms

            blocksize = int(playback_rate * block_duration)

            # Stream parameters
            stream_params = {
                "samplerate": playback_rate,
                "channels": 2,
                "callback": callback,
                "blocksize": blocksize,
                "finished_callback": lambda: playback_finished.set(),
                "prime_output_buffers_using_stream_callback": False,
            }

            if self.output_device is not None:
                stream_params["device"] = self.output_device

            # Play with interruption support
            with sd.OutputStream(**stream_params) as stream:
                # Wait for playback to finish or be cancelled
                playback_finished.wait(timeout=total_frames / playback_rate + 5)

            if was_cancelled:
                logger.info("Audio playback was interrupted")
                return False
            else:
                logger.debug("Audio playback completed successfully")
                return True

        except Exception as e:
            logger.error(f"Failed to play audio (interruptible): {e}")
            raise

    # ========================================================================
    # Runtime Settings Update Methods
    # ========================================================================

    def reload_voice(
        self,
        voice: Optional[str] = None,
        output_device: Optional[int] = None,
        latency: Optional[str] = None,
    ) -> bool:
        """
        Reload voice settings with new parameters.

        This method updates voice, output device, and latency settings.
        Note: The Kokoro TTS model itself doesn't need to be reloaded,
        but this method provides a unified interface for settings changes.

        Args:
            voice: New voice ID (None = keep current)
            output_device: New output device index (None = keep current)
            latency: New latency mode (None = keep current)

        Returns:
            True if reload successful, False otherwise
        """
        # Use current values if not specified
        new_voice = voice if voice is not None else self.voice
        new_output_device = output_device if output_device is not None else self.output_device
        new_latency = latency if latency is not None else self.latency

        logger.info(
            f"Reloading voice settings: voice={new_voice}, "
            f"output_device={new_output_device}, latency={new_latency}"
        )

        try:
            # Validate latency mode
            if new_latency not in ["low", "high"]:
                logger.error(f"Invalid latency mode '{new_latency}', must be 'low' or 'high'")
                return False

            # Validate voice exists
            available_voices = self.get_available_voices()
            if new_voice not in available_voices:
                logger.warning(
                    f"Voice '{new_voice}' not in known voices list: {available_voices}. "
                    f"Will attempt to use it anyway."
                )

            # Update instance variables
            self.voice = new_voice
            self.output_device = new_output_device
            self.latency = new_latency

            logger.info("Voice settings reloaded successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to reload voice settings: {e}")
            return False


def test_voice_module():
    """Simple test function for the Voice module."""
    import sys
    from pathlib import Path

    # Add src to path for imports
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from orchestrator.cancellation import CancellationToken

    # Configure logging
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Initialize voice module with high latency for robust concurrent playback
    voice = VoiceModule(voice="af_sky", speed=1.0, latency="high")

    # Test synthesis
    test_text = "Hello! This is a test of the voice synthesis module. How does it sound?"
    print(f"Synthesizing: {test_text}")

    audio = voice.synthesize(test_text)

    if audio is not None:
        print(
            f"Generated audio: {len(audio)} samples, {len(audio) / voice.sample_rate:.2f} seconds"
        )
        print("Playing audio...")

        # Create cancellation token for playback
        cancellation_token = CancellationToken()

        # Play audio with interruption support
        success = voice.play_audio_interruptible(audio, cancellation_token)

        if success:
            print("Playback complete!")
        else:
            print("Playback was interrupted")
    else:
        print("Failed to synthesize audio")


if __name__ == "__main__":
    test_voice_module()
