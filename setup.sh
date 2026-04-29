#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Transcription Environment Setup ==="
echo ""

# 1. Create venv with Python 3.10 (ML stack compatible)
if [ ! -d "venv" ]; then
    echo "[1/4] Creating virtual environment with Python 3.10..."
    /home/sickboy/.pyenv/versions/3.10.19/bin/python3.10 -m venv venv
    echo "      Done."
else
    echo "[1/4] Virtual environment already exists, skipping."
fi

# 2. Install PyTorch with CUDA 12.4 (compatible with Driver 595 / CUDA 13.2)
echo ""
echo "[2/4] Installing PyTorch 2.5.1 with CUDA 12.4 support..."
echo "      (This downloads ~2.5 GB, may take a while)"
./venv/bin/pip install --quiet torch==2.5.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124
echo "      Done."

# 3. Install WhisperX and output utilities
echo ""
echo "[3/4] Installing WhisperX and dependencies..."
echo "      (Installs faster-whisper, ctranslate2, pyannote.audio 3.x, transformers, etc.)"
./venv/bin/pip install --quiet "whisperx==3.8.5" "srt==3.5.3"
echo "      Done."

# 4. HuggingFace login
echo ""
echo "[4/4] HuggingFace login (required for pyannote speaker diarization models)"
echo ""
echo "  If you don't have an account yet, follow these steps first:"
echo "  1. Create account:  https://huggingface.co/join"
echo "  2. Accept license:  https://huggingface.co/pyannote/speaker-diarization-3.1"
echo "  3. Accept license:  https://huggingface.co/pyannote/segmentation-3.0"
echo "  4. Create token:    https://huggingface.co/settings/tokens  (Read scope)"
echo ""
./venv/bin/huggingface-cli login

# 5. Verify CUDA availability
echo ""
echo "=== Verification ==="
./venv/bin/python -c "
import torch
cuda_ok = torch.cuda.is_available()
print(f'  CUDA available: {cuda_ok}')
if cuda_ok:
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('  WARNING: CUDA not available — transcription will run on CPU (very slow)')
import whisperx
print(f'  WhisperX: OK')
print()
print('Setup complete. Run transcription with:')
print('  ./venv/bin/python transcribe.py \"Mitschnitt Vorstandssitzung.wav\" --min-speakers 4 --max-speakers 8')
"
