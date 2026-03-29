"""
Voice conversion module: uses Applio's VoiceConverter for RVC inference.
"""

import os
import sys
import logging

logger = logging.getLogger(__name__)

try:
    import spaces
except ImportError:
    class spaces:
        @staticmethod
        def GPU(duration=60, **kwargs):
            def decorator(fn):
                return fn
            return decorator

from pipeline.setup import APPLIO_DIR, ensure_applio_path

OUTPUT_DIR = "/tmp/rvc_output"


@spaces.GPU(duration=120)
def convert_voice(
    audio_path: str,
    model_path: str,
    index_path: str = None,
    pitch: int = 0,
    f0_method: str = "rmvpe",
    index_rate: float = 0.75,
    protect: float = 0.33,
    volume_envelope: float = 1.0,
    output_format: str = "WAV",
):
    """
    Convert voice using trained RVC model.
    Returns path to converted audio file.
    """
    ensure_applio_path()
    old_cwd = os.getcwd()
    os.chdir(APPLIO_DIR)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    output_path = os.path.join(OUTPUT_DIR, f"{base_name}_converted.wav")

    # Import Applio's VoiceConverter (must be after chdir to APPLIO_DIR)
    from rvc.infer.infer import VoiceConverter
    converter = VoiceConverter()

    logger.info(f"Converting voice: {audio_path} -> {output_path}")
    logger.info(f"Model: {model_path}, Pitch: {pitch}, F0: {f0_method}")

    try:
        converter.convert_audio(
            pitch=pitch,
            index_rate=index_rate,
            volume_envelope=volume_envelope,
            protect=protect,
            f0_method=f0_method,
            audio_input_path=audio_path,
            audio_output_path=output_path,
            model_path=model_path,
            index_path=index_path or "",
            split_audio=False,
            f0_autotune=False,
            f0_autotune_strength=1.0,
            proposed_pitch=False,
            proposed_pitch_threshold=0.5,
            clean_audio=True,
            clean_strength=0.5,
            export_format=output_format,
            embedder_model="contentvec",
            embedder_model_custom=None,
            sid=0,
            formant_shifting=False,
            formant_qfrency=1.0,
            formant_timbre=1.0,
            post_process=False,
            reverb=False,
            pitch_shift=False,
            limiter=False,
            gain=False,
            distortion=False,
            chorus=False,
            bitcrush=False,
            clipping=False,
            compressor=False,
            delay=False,
            sliders=None,
        )
    finally:
        os.chdir(old_cwd)

    # Find output file (format may change extension)
    if output_format.upper() == "WAV":
        expected_output = output_path
    else:
        expected_output = output_path.replace(".wav", f".{output_format.lower()}")

    if os.path.exists(expected_output):
        logger.info(f"Conversion complete: {expected_output}")
        return expected_output
    elif os.path.exists(output_path):
        logger.info(f"Conversion complete: {output_path}")
        return output_path
    else:
        raise RuntimeError("Voice conversion completed but output file not found.")
