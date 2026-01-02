# Voice Core - AI Coding Agent Instructions

## Project Overview
A minimal **streaming voice assistant** with continuous listening, featuring VAD-based speech detection, real-time STT/LLM/TTS streaming, and barge-in interruption support. Think of it as a real-time conversational AI pipeline optimized for low-latency audio.

## Architecture: Streaming Pipeline with Concurrent Threading

### Core Components (Modular Design)
- **Ears** ([ears/stt.py](ears/stt.py)): Speech-to-text using `faster-whisper` with VAD (Voice Activity Detection)
- **Brain** ([brain/llm.py](brain/llm.py)): LLM interface to Ollama API with streaming support
- **Voice** ([voice/tts.py](voice/tts.py)): Text-to-speech using `kokoro-onnx` (ONNX Runtime)
- **Orchestrator** ([orchestrator/orchestrator.py](orchestrator/orchestrator.py)): Threading coordinator for the entire pipeline

### Threading Model (Critical for Understanding Control Flow)
The orchestrator manages **4 concurrent thread types** per conversation:

1. **Listener Thread** (`_listener_loop`): Always running, VAD-based voice detection
2. **Processor Thread** (`_process_and_respond`): Created per user input, coordinates response generation
3. **TTS Worker Thread** (`_tts_worker`): Consumes sentence queue, synthesizes audio chunks
4. **Playback Worker Thread** (`_playback_worker`): Consumes audio queue, plays chunks via sounddevice

**Key insight**: Threads communicate via thread-safe queues (`sentence_queue`, `audio_queue`) and are controlled by `CancellationToken` instances. Each processor thread gets a unique ID to detect supersession.

### Interruption (Barge-in) System
When new voice input is detected while assistant is speaking:
1. `_interrupt_current_operation()` cancels the current `CancellationToken`
2. All worker threads check `cancellation.is_cancelled()` in their loops and abort
3. Both `sentence_queue` and `audio_queue` are cleared
4. New `processor_id` is allocated, previous processor becomes invalid

**Pattern**: All long-running operations must accept a `CancellationToken` and check `is_cancelled()` periodically. See [brain/llm.py](brain/llm.py#L150-L180) for example.

### Echo Prevention
`is_speaking_flag` (threading.Event) signals when assistant is playing audio. The Ears module mutes microphone input during playback to prevent feedback loops ([ears/stt.py](ears/stt.py#L550-L560)).

## Development Patterns

### Streaming Text Processing
LLM responses are streamed token-by-token, then split into sentences via `SentenceSplitter` ([orchestrator/streaming_utils.py](orchestrator/streaming_utils.py)). Sentences are queued for TTS as soon as detected (not waiting for full response). 

- **Abbreviation handling**: "Mr.", "Dr.", etc. don't trigger sentence splits (see `ABBREVIATIONS` set)
- **Fallback splitting**: If text exceeds `max_chars=200`, force split at comma/semicolon/space to prevent TTS overflow (kokoro has 510 phoneme limit)

### Audio Queue Management
`AudioQueue` ([orchestrator/audio_queue.py](orchestrator/audio_queue.py)) is a thin wrapper around `queue.Queue` for numpy arrays with metadata. Key methods:
- `put_audio_chunk(audio, metadata)`: Blocks if queue is full (max_depth=10)
- `get_audio_chunk(timeout)`: Blocks until chunk available or timeout
- Use `audio=None` as end-of-stream sentinel

### Device Selection (GPU vs CPU)
- **GPU mode** (`--device gpu`): Uses CUDA with `float16` for Whisper, `CUDAExecutionProvider` for kokoro
- **CPU mode** (`--device cpu`): Uses `int8` quantization for Whisper, `CPUExecutionProvider` for kokoro
- TTS device is set via `os.environ["ONNX_PROVIDER"]` before initializing `Kokoro` ([voice/tts.py](voice/tts.py#L91-L98))

### Text Preprocessing for TTS
All LLM output is cleaned via `clean_markdown()` ([voice/text_utils.py](voice/text_utils.py)) before synthesis:
- Removes markdown syntax (**, ##, `, etc.)
- Strips code blocks → "[code block]"
- Converts `[text](url)` → `text`
- Removes list markers (*, -, 1.)

**Why**: TTS engines pronounce markdown literally, ruining prosody. System prompt in [brain/llm.py](brain/llm.py#L45-L52) also instructs LLM to avoid markdown.

## Build & Run Workflows

### Setup (One-time)
```bash
# Install dependencies (uv recommended)
uv sync

# Download TTS models
./scripts/setup_models.sh

# Start Ollama container (or native)
podman run -d --device nvidia.com/gpu=all \
  -v ollama:/root/.ollama -p 11434:11434 \
  --name ollama docker.io/ollama/ollama

# Pull LLM model
podman exec -it ollama ollama pull llama3.2:latest
```

### Running
```bash
# Standard GPU run
uv run python main.py

# CPU mode (slower, no CUDA)
uv run python main.py --device cpu

# Custom model/voice
uv run python main.py --model mistral:latest --voice af_bella

# List audio devices
uv run python main.py --list-devices
```

### Common Debug Commands
```bash
# Check Ollama status
curl http://localhost:11434/api/tags

# Verify CUDA availability (Python REPL)
import torch; print(torch.cuda.is_available())

# Test Whisper model loading
uv run python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cuda')"
```

## Project-Specific Conventions

### Module Initialization Pattern
All modules (`EarsModule`, `BrainModule`, `VoiceModule`) follow the same pattern:
1. Accept device/configuration in `__init__`
2. Test connectivity/availability during initialization (see `_test_connection()` in [brain/llm.py](brain/llm.py#L83-L97))
3. Raise exceptions immediately if resources unavailable (fail-fast)

### Logging Style
- Use module-level logger: `logger = logging.getLogger(__name__)`
- INFO: User-facing events ("User: '...'", "Assistant: '...'")
- DEBUG: Internal state changes ("Queued sentence 3", "Processor 5 aborted")
- WARNING: Recoverable errors ("Queue full, dropping chunk")
- Suppress verbose libraries in [main.py](main.py#L30-L32)

### File Paths
- TTS models default to `models/` relative to project root
- Use `Path(__file__).parent` for relative paths (see [voice/tts.py](voice/tts.py#L66-L72))

### Constants
Configuration constants live in [orchestrator/constants.py](orchestrator/constants.py) (e.g., `SENTENCE_QUEUE_MAX_SIZE=50`)

## Dependencies & External Services

### Critical External Dependency: Ollama
- Must be running on `http://localhost:11434` (configurable via `--ollama-host`)
- Uses persistent `ollama.Client` connection (not one-shot requests)
- Streaming responses via `client.chat(stream=True)` iterator

### ONNX Runtime
- GPU mode requires `onnxruntime-gpu` with CUDA 12+ and cuDNN
- CPU mode uses `onnxruntime` (fallback)
- Check availability via `_check_cudnn_available()` in [ears/stt.py](ears/stt.py#L43-L63)

### Audio I/O
- `sounddevice` for microphone input and speaker output
- Sample rate: 16kHz for Whisper, 24kHz for kokoro
- Use `--input-device` / `--output-device` to specify device index

## Common Pitfalls

1. **Don't call Whisper transcribe in main thread**: Always happens in listener thread or processor thread
2. **Always check `is_cancelled()` in loops**: Missing checks lead to zombie threads that can't be interrupted
3. **Don't block queues indefinitely**: Use timeouts in `queue.put()` / `queue.get()` to avoid deadlocks
4. **Markdown must be cleaned**: LLM responses contain markdown by default despite system prompt
5. **Processor ID comparison is identity-based**: Use `processor_id == self.current_processor_id`, not object comparison

## Adding New Features

### Adding a new TTS voice
1. Verify voice ID exists in kokoro-onnx (see [kokoro docs](https://github.com/remsky/Kokoro-ONNX))
2. Pass via `--voice` CLI arg or modify default in [main.py](main.py#L114)

### Adding conversation history persistence
Modify `BrainModule.conversation_history` ([brain/llm.py](brain/llm.py#L65)) to save/load from disk. Use JSON format matching Ollama's message schema.
