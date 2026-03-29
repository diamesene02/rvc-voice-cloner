"""
Setup module: clones Applio at startup and downloads pretrained models.
"""

import os
import sys
import subprocess
import logging

logger = logging.getLogger(__name__)

APPLIO_DIR = "/tmp/Applio"
APPLIO_REPO = "https://github.com/IAHispano/Applio.git"

# Pretrained model URLs from HuggingFace
HF_BASE_URL = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources"

REQUIRED_MODELS = {
    # Pretrained v2 (HiFi-GAN) for 40k sample rate
    "rvc/models/pretraineds/hifi-gan/f0G40k.pth": "pretrained_v2/f0G40k.pth",
    "rvc/models/pretraineds/hifi-gan/f0D40k.pth": "pretrained_v2/f0D40k.pth",
    # RMVPE pitch extractor
    "rvc/models/predictors/rmvpe.pt": "predictors/rmvpe.pt",
    # ContentVec embedder
    "rvc/models/embedders/contentvec/pytorch_model.bin": "embedders/contentvec/pytorch_model.bin",
    "rvc/models/embedders/contentvec/config.json": "embedders/contentvec/config.json",
}


def clone_applio():
    """Clone Applio repository if not already present."""
    if os.path.exists(os.path.join(APPLIO_DIR, "core.py")):
        logger.info("Applio already cloned.")
        return True

    logger.info("Cloning Applio repository...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", APPLIO_REPO, APPLIO_DIR],
            check=True,
            capture_output=True,
            text=True,
        )
        logger.info("Applio cloned successfully.")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to clone Applio: {e.stderr}")
        return False


def download_pretrained(local_path, remote_path):
    """Download a single pretrained model file if not present."""
    full_path = os.path.join(APPLIO_DIR, local_path)
    if os.path.exists(full_path):
        return True

    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    url = f"{HF_BASE_URL}/{remote_path}"

    logger.info(f"Downloading {remote_path}...")
    try:
        import requests

        response = requests.get(url, stream=True, timeout=(10, 120))
        response.raise_for_status()
        with open(full_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"Downloaded {remote_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to download {remote_path}: {e}")
        return False


def create_mute_files():
    """Create mute audio files needed for training filelist generation."""
    import numpy as np
    from scipy.io import wavfile

    sample_rate = 40000
    mute_dir = os.path.join(APPLIO_DIR, "logs", "mute")

    for subdir in ["sliced_audios", "sliced_audios_16k", "f0", "f0_voiced", "extracted"]:
        os.makedirs(os.path.join(mute_dir, subdir), exist_ok=True)

    # Create mute wav files
    duration_samples = int(sample_rate * 0.4)
    mute_audio = np.zeros(duration_samples, dtype=np.float32)

    wavfile.write(
        os.path.join(mute_dir, "sliced_audios", f"mute{sample_rate}.wav"),
        sample_rate,
        mute_audio,
    )
    wavfile.write(
        os.path.join(mute_dir, "sliced_audios_16k", f"mute{16000}.wav"),
        16000,
        np.zeros(int(16000 * 0.4), dtype=np.float32),
    )

    # Create mute feature files
    mute_f0 = np.zeros(int(16000 * 0.4 / 160), dtype=np.float32)
    np.save(os.path.join(mute_dir, "f0", "mute.wav.npy"), mute_f0)
    np.save(os.path.join(mute_dir, "f0_voiced", "mute.wav.npy"), mute_f0)

    # Create mute embedding (768-dim contentvec)
    mute_embed = np.zeros((int(16000 * 0.4 / 320), 768), dtype=np.float32)
    np.save(os.path.join(mute_dir, "extracted", "mute.npy"), mute_embed)

    logger.info("Mute files created.")


def setup_applio():
    """Full setup: clone + download models + create mute files."""
    if not clone_applio():
        raise RuntimeError("Failed to clone Applio")

    # Add Applio to Python path
    if APPLIO_DIR not in sys.path:
        sys.path.insert(0, APPLIO_DIR)

    # Download required models
    all_ok = True
    for local_path, remote_path in REQUIRED_MODELS.items():
        if not download_pretrained(local_path, remote_path):
            all_ok = False

    if not all_ok:
        logger.warning("Some models failed to download. Training may not work.")

    # Create mute files for training
    create_mute_files()

    logger.info("Applio setup complete.")
    return True


def ensure_applio_path():
    """Ensure Applio is on the Python path."""
    if APPLIO_DIR not in sys.path:
        sys.path.insert(0, APPLIO_DIR)
