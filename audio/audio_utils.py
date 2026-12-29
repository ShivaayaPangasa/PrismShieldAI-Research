from pathlib import Path
import shutil

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location (the dataset itself is not included in this repository)
DATASET_PATH = PROJECT_ROOT / "datasets" / "FakeAVCeleb_v1.2" / "FakeAVCeleb_v1.2"

# Output folders
PROCESSED_FACES = PROJECT_ROOT / "processed_faces"
PROCESSED_AUDIO = PROJECT_ROOT / "processed_audio"
WEIGHTS = PROJECT_ROOT / "weights"

# Resolve FFmpeg from the system PATH instead of a machine-specific path.
# Install FFmpeg and add its executable directory to PATH before running
# audio extraction on another machine.
FFMPEG_PATH = Path(shutil.which("ffmpeg") or "ffmpeg")
