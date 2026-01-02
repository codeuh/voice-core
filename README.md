# Minimal Voice AI Core

Core functionality for a voice AI project: continuous listening voice assistant with streaming STT , LLM, and TTS.

## Features

- **Continuous Listening**: Always-on VAD-based voice detection
- **Streaming STT**: Real-time speech-to-text with faster-whisper
- **Streaming LLM**: Streaming responses from Ollama
- **Streaming TTS**: Low-latency text-to-speech with kokoro-onnx
- **Barge-in Interruption**: Interrupt the assistant at any time by speaking
- **Echo Prevention**: Automatic microphone muting during playback

## Requirements

- Python 3.10+
- CUDA 12+ (for GPU acceleration, optional)
- Podman/Docker (for Ollama)

## Setup

1. **Install Python dependencies:**
```bash
# Using uv (recommended)
uv sync

# Or using pip (legacy)
pip install -r requirements.txt
```

2. **Download TTS models:**
```bash
cd ..
./scripts/setup_models.sh
```

3. **Start Ollama:**
```bash
# Option A: Run Ollama in a container (podman/docker)
podman run -d --rm --device nvidia.com/gpu=all \
  -v ollama:/root/.ollama -p 11434:11434 \
  --name ollama docker.io/ollama/ollama

# Pull a model into the running container
podman exec -it ollama ollama pull llama3.2:latest
```

Or run Ollama natively (no container):
```bash
# Option B: Install the Ollama CLI/daemon on the host
#   https://ollama.com/download
# Start the Ollama service on your machine

# Pull a model to the local Ollama store
ollama pull llama3.2:latest
```

Ensure Ollama is listening on the default API port (11434) so voice-core can connect to localhost:11434.

## Usage

**Basic usage (GPU):**
```bash
# Using uv
uv run python main.py

# Or activate venv first
source .venv/bin/activate
python main.py
```

**CPU mode:**
```bash
uv run python main.py --device cpu
```

**List audio devices:**
```bash
uv run python main.py --list-devices
```

**Custom settings:**
```bash
uv run python main.py \
  --device gpu \
  --whisper-model base \
  --model llama3.2:latest \
  --voice af_sky \
  --speed 1.0 \
  --temperature 0.7 \
  --log-level INFO
```

## Architecture

```
┌─────────────────────────────────────────────────┐
│              Orchestrator                       │
│  (Continuous Listening + Interruption)          │
├─────────────────────────────────────────────────┤
│                                                 │
│  Listener Thread                                │
│  ├─ VAD Detection                               │
│  └─ Spawn Processor on Voice Detected           │
│                                                 │
│  Processor Thread (per request)                 │
│  ├─ LLM Streaming                               │
│  ├─ Sentence Splitting                          │
│  ├─ TTS Worker Thread                           │
│  │   └─ Synthesize audio chunks                 │
│  └─ Playback Worker Thread                      │
│      └─ Play audio chunks                       │
│                                                 │
└─────────────────────────────────────────────────┘

       ↓             ↓              ↓
┌───────────┐ ┌───────────┐ ┌─────────────┐
│   Ears    │ │   Brain   │ │    Voice    │
│  (STT)    │ │   (LLM)   │ │    (TTS)    │
├───────────┤ ├───────────┤ ├─────────────┤
│ faster-   │ │  Ollama   │ │  kokoro-    │
│ whisper   │ │  API      │ │  onnx       │
└───────────┘ └───────────┘ └─────────────┘
```

## Key Files

```
core/
├── main.py                    # Entry point
├── requirements.txt           # Dependencies
├── ears/
│   ├── __init__.py
│   └── stt.py                # Speech-to-text with VAD
├── brain/
│   ├── __init__.py
│   └── llm.py                # Ollama LLM client
├── voice/
│   ├── __init__.py
│   ├── tts.py                # Text-to-speech synthesis
│   └── text_utils.py         # Text preprocessing
└── orchestrator/
    ├── __init__.py
    ├── orchestrator.py       # Main orchestration logic
    ├── cancellation.py       # Cancellation token system
    ├── audio_queue.py        # Thread-safe audio queue
    ├── streaming_utils.py    # Sentence splitting
    └── constants.py          # Configuration constants
```

This minimal core provides:
- ✅ Continuous listening with VAD
- ✅ Streaming STT (faster-whisper)
- ✅ Streaming LLM (Ollama)
- ✅ Streaming TTS (kokoro-onnx)
- ✅ Barge-in interruption support
- ✅ Echo prevention during playback
- ✅ Concurrent processing and playback
- ✅ Low-latency audio streaming

