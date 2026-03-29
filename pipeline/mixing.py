"""
Audio mixing module: combines converted vocals with instrumental track.
"""

import os
import logging
import numpy as np
import librosa
import soundfile as sf

logger = logging.getLogger(__name__)

OUTPUT_DIR = "/tmp/rvc_output"


def mix_audio(
    vocals_path: str,
    instruments_path: str,
    vocal_volume: float = 1.0,
    instrumental_volume: float = 1.0,
    output_sr: int = 44100,
):
    """
    Mix converted vocals with instrumental track.
    Output: WAV 44.1kHz 16-bit.
    Returns path to mixed audio file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info(f"Loading vocals: {vocals_path}")
    vocals, _ = librosa.load(vocals_path, sr=output_sr, mono=False)

    logger.info(f"Loading instruments: {instruments_path}")
    instruments, _ = librosa.load(instruments_path, sr=output_sr, mono=False)

    # Ensure both are 2D (channels, samples)
    if vocals.ndim == 1:
        vocals = np.stack([vocals, vocals])
    if instruments.ndim == 1:
        instruments = np.stack([instruments, instruments])

    # Match lengths (pad shorter with silence)
    max_len = max(vocals.shape[-1], instruments.shape[-1])
    if vocals.shape[-1] < max_len:
        pad_width = [(0, 0)] * (vocals.ndim - 1) + [(0, max_len - vocals.shape[-1])]
        vocals = np.pad(vocals, pad_width)
    if instruments.shape[-1] < max_len:
        pad_width = [(0, 0)] * (instruments.ndim - 1) + [(0, max_len - instruments.shape[-1])]
        instruments = np.pad(instruments, pad_width)

    # Mix with volume controls
    mixed = vocals * vocal_volume + instruments * instrumental_volume

    # Normalize to prevent clipping
    peak = np.abs(mixed).max()
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)

    # Generate output filename
    vocals_base = os.path.splitext(os.path.basename(vocals_path))[0]
    output_path = os.path.join(OUTPUT_DIR, f"{vocals_base}_mix_final.wav")

    # Save as WAV 44.1kHz 16-bit (transposed: soundfile expects (samples, channels))
    sf.write(output_path, mixed.T, output_sr, subtype="PCM_16")

    logger.info(f"Mix complete: {output_path}")
    return output_path
