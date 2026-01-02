#!/bin/bash
# Setup script for downloading kokoro TTS models
# This script downloads the required ONNX models for the Voice AI assistant

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)/models"
KOKORO_MODEL_URL="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
VOICES_URL="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
KOKORO_MODEL_FILE="$MODELS_DIR/kokoro-v1.0.onnx"
VOICES_FILE="$MODELS_DIR/voices-v1.0.bin"
KOKORO_MODEL_SIZE="326MB"
VOICES_SIZE="28MB"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Voice AI Kokoro TTS Model Setup${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Create models directory if it doesn't exist
if [ ! -d "$MODELS_DIR" ]; then
    echo -e "${YELLOW}Creating models directory: $MODELS_DIR${NC}"
    mkdir -p "$MODELS_DIR"
fi

# Function to download file with progress
download_file() {
    local url=$1
    local output=$2
    local description=$3
    local size=$4

    echo -e "${GREEN}Downloading $description ($size)...${NC}"
    echo -e "URL: $url"
    echo -e "Destination: $output"
    echo ""

    if command -v wget &> /dev/null; then
        wget --show-progress --progress=bar:force -O "$output" "$url"
    elif command -v curl &> /dev/null; then
        curl -L --progress-bar -o "$output" "$url"
    else
        echo -e "${RED}Error: Neither wget nor curl is installed${NC}"
        echo "Please install wget or curl and try again"
        exit 1
    fi

    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Successfully downloaded $description${NC}"
        echo ""
    else
        echo -e "${RED}✗ Failed to download $description${NC}"
        exit 1
    fi
}

# Check if kokoro model already exists
if [ -f "$KOKORO_MODEL_FILE" ]; then
    echo -e "${YELLOW}Kokoro model already exists at: $KOKORO_MODEL_FILE${NC}"
    read -p "Do you want to re-download it? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${GREEN}Skipping kokoro model download${NC}"
    else
        download_file "$KOKORO_MODEL_URL" "$KOKORO_MODEL_FILE" "Kokoro ONNX Model" "$KOKORO_MODEL_SIZE"
    fi
else
    download_file "$KOKORO_MODEL_URL" "$KOKORO_MODEL_FILE" "Kokoro ONNX Model" "$KOKORO_MODEL_SIZE"
fi

# Check if voices file already exists
if [ -f "$VOICES_FILE" ]; then
    echo -e "${YELLOW}Voices file already exists at: $VOICES_FILE${NC}"
    read -p "Do you want to re-download it? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${GREEN}Skipping voices file download${NC}"
    else
        download_file "$VOICES_URL" "$VOICES_FILE" "Voices Binary" "$VOICES_SIZE"
    fi
else
    download_file "$VOICES_URL" "$VOICES_FILE" "Voices Binary" "$VOICES_SIZE"
fi

# Verify downloads
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Verification${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

verify_file() {
    local file=$1
    local description=$2

    if [ -f "$file" ]; then
        size=$(du -h "$file" | cut -f1)
        echo -e "${GREEN}✓ $description: $size${NC}"
        echo -e "  Location: $file"
    else
        echo -e "${RED}✗ $description: NOT FOUND${NC}"
        return 1
    fi
}

verify_file "$KOKORO_MODEL_FILE" "Kokoro Model"
verify_file "$VOICES_FILE" "Voices Binary"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Setup Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "Models installed in: $MODELS_DIR"
echo -e "You can now run the Voice AI with: ${YELLOW}uv run main.py${NC}"
echo ""
echo -e "To test the voice module: ${YELLOW}uv run main.py --test-voice${NC}"
echo ""
