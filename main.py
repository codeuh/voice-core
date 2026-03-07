#!/usr/bin/env python3
"""
Minimal Voice AI Core - Continuous Listening Voice Assistant

Core functionality only:
- Continuous background listening with VAD
- Streaming STT (faster-whisper)
- Streaming LLM (Ollama)
- Streaming TTS (kokoro-onnx)
- Barge-in interruption support
"""

import sys
import logging
import argparse
from pathlib import Path
from ears import EarsModule
from brain import BrainModule
from voice import VoiceModule
from orchestrator.orchestrator import Orchestrator


def setup_logging(level: str = "INFO") -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    # Suppress verbose libraries
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)


def list_audio_devices() -> None:
    """List available audio devices."""
    import sounddevice as sd  # type: ignore[import-untyped]
    print("\nAvailable Audio Devices:")
    print(sd.query_devices())
    sys.exit(0)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Minimal Voice AI Core - Continuous Listening Voice Assistant',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Device selection
    parser.add_argument(
        '--device',
        type=str,
        choices=['gpu', 'cpu'],
        default='gpu',
        help='Device to use: gpu (CUDA + float16) or cpu (CPU + int8)'
    )

    # Audio settings
    parser.add_argument(
        '--input-device',
        type=int,
        default=None,
        help='Audio input device index (use --list-devices to see options)'
    )
    parser.add_argument(
        '--output-device',
        type=int,
        default=None,
        help='Audio output device index (use --list-devices to see options)'
    )
    parser.add_argument(
        '--list-devices',
        action='store_true',
        help='List available audio devices and exit'
    )

    # STT settings
    parser.add_argument(
        '--whisper-model',
        type=str,
        default='base',
        choices=['tiny', 'base', 'small', 'medium', 'large-v2', 'large-v3'],
        help='Whisper model size'
    )
    parser.add_argument(
        '--vad-threshold',
        type=float,
        default=0.5,
        help='Voice activity detection threshold (0.0-1.0)'
    )

    # LLM settings
    parser.add_argument(
        '--model',
        type=str,
        default='llama3.2:latest',
        help='Ollama model name'
    )
    parser.add_argument(
        '--ollama-host',
        type=str,
        default='http://localhost:11434',
        help='Ollama API endpoint'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.7,
        help='LLM temperature (0.0-1.0)'
    )

    # TTS settings
    parser.add_argument(
        '--voice',
        type=str,
        default='af_sky',
        help='Voice ID (e.g., af_sky, af_bella, am_adam, bf_emma)'
    )
    parser.add_argument(
        '--speed',
        type=float,
        default=1.0,
        help='Speech rate multiplier'
    )

    # Orchestrator settings
    parser.add_argument(
        '--sentence-min-tokens',
        type=int,
        default=5,
        help='Minimum tokens before sentence split'
    )

    # Logging
    parser.add_argument(
        '--log-level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level'
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Handle device listing
    if args.list_devices:
        list_audio_devices()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    # Map device flag to actual device and compute type
    if args.device == 'gpu':
        device = 'cuda'
        compute_type = 'float16'
    else:
        device = 'cpu'
        compute_type = 'int8'

    logger.info("=" * 60)
    logger.info("Minimal Voice AI Core - Continuous Listening Voice Assistant")
    logger.info("=" * 60)
    logger.info(f"Device: {device} ({compute_type})")
    logger.info(f"Whisper Model: {args.whisper_model}")
    logger.info(f"LLM Model: {args.model}")
    logger.info(f"Voice: {args.voice}")
    logger.info("=" * 60)

    # Check for required models
    models_dir = Path(__file__).parent / "models"
    kokoro_model = models_dir / "kokoro-v1.0.onnx"
    voices_bin = models_dir / "voices-v1.0.bin"

    if not kokoro_model.exists() or not voices_bin.exists():
        logger.error(f"Required TTS models not found in {models_dir}")
        logger.error("Please run: ./scripts/setup_models.sh")
        sys.exit(1)

    try:
        # Initialize modules
        logger.info("Initializing modules...")

        ears = EarsModule(
            model_size=args.whisper_model,
            device=device,
            compute_type=compute_type,
            vad_threshold=args.vad_threshold,
            enable_streaming=True,
        )

        brain = BrainModule(
            model=args.model,
            host=args.ollama_host,
            temperature=args.temperature,
        )

        voice = VoiceModule(
            voice=args.voice,
            speed=args.speed,
            device=device,
            output_device=args.output_device,
        )

        # Initialize orchestrator
        orchestrator = Orchestrator(
            ears=ears,
            brain=brain,
            voice=voice,
            sentence_min_tokens=args.sentence_min_tokens,
        )

        logger.info("All modules initialized successfully")
        logger.info("\nStarting continuous listening...")
        logger.info("Speak naturally - the system will automatically detect when you're done.")
        logger.info("You can interrupt the assistant at any time by speaking.")
        logger.info("Press Ctrl+C to exit.\n")

        # Start the orchestrator (blocks until interrupted)
        orchestrator.start()

    except KeyboardInterrupt:
        logger.info("\nShutting down...")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
