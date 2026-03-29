"""
Training pipeline: wraps Applio's preprocess, extract, and train steps.
All GPU-intensive operations run IN-PROCESS under @spaces.GPU decorators.
Uses runpy.run_path to execute Applio scripts in the current process,
ensuring ZeroGPU's GPU allocation is visible to the training code.
"""

import os
import sys
import runpy
import subprocess
import logging
import shutil
import time
import glob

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


from pipeline.setup import APPLIO_DIR

LOGS_DIR = os.path.join(APPLIO_DIR, "logs")


def _setup_applio_env():
    """Ensure Applio is on sys.path."""
    if APPLIO_DIR not in sys.path:
        sys.path.insert(0, APPLIO_DIR)
    train_dir = os.path.join(APPLIO_DIR, "rvc", "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)


def preprocess(model_name: str, audio_path: str, sample_rate: int = 40000):
    """
    Preprocess audio: slice, normalize, create 16kHz versions.
    Runs on CPU (subprocess is fine here, no GPU needed).
    """
    _setup_applio_env()

    exp_dir = os.path.join(LOGS_DIR, model_name)
    os.makedirs(exp_dir, exist_ok=True)

    dataset_dir = os.path.join(exp_dir, "dataset")
    os.makedirs(dataset_dir, exist_ok=True)
    shutil.copy2(audio_path, os.path.join(dataset_dir, os.path.basename(audio_path)))

    preprocess_script = os.path.join(APPLIO_DIR, "rvc", "train", "preprocess", "preprocess.py")

    command = [
        sys.executable, preprocess_script,
        exp_dir, dataset_dir, str(sample_rate),
        "2", "Cut", "False", "True", "0.5", "3.5", "0.3", "none",
    ]

    logger.info(f"Running preprocessing for {model_name}...")
    result = subprocess.run(command, capture_output=True, text=True, cwd=APPLIO_DIR)

    if result.returncode != 0:
        logger.error(f"Preprocess stderr: {result.stderr}")
        raise RuntimeError(f"Preprocessing failed: {result.stderr[-500:]}")

    sliced_dir = os.path.join(exp_dir, "sliced_audios")
    if not os.path.exists(sliced_dir) or len(os.listdir(sliced_dir)) == 0:
        raise RuntimeError("Preprocessing produced no audio slices. Check your input audio.")

    n_slices = len(os.listdir(sliced_dir))
    logger.info(f"Preprocessing complete: {n_slices} slices created.")
    return n_slices


@spaces.GPU(duration=120)
def extract_features(model_name: str, sample_rate: int = 40000, f0_method: str = "rmvpe"):
    """
    Extract F0 pitch and HuBERT embeddings.
    Runs IN-PROCESS to access ZeroGPU's GPU allocation.
    """
    import torch
    import numpy as np

    _setup_applio_env()
    old_cwd = os.getcwd()
    os.chdir(APPLIO_DIR)

    try:
        exp_dir = os.path.join(LOGS_DIR, model_name)
        wav_path = os.path.join(exp_dir, "sliced_audios_16k")

        os.makedirs(os.path.join(exp_dir, "f0"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "f0_voiced"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "extracted"), exist_ok=True)

        files = []
        for wav_file in sorted(glob.glob(os.path.join(wav_path, "*.wav"))):
            file_name = os.path.basename(wav_file)
            files.append([
                wav_file,
                os.path.join(exp_dir, "f0", file_name + ".npy"),
                os.path.join(exp_dir, "f0_voiced", file_name + ".npy"),
                os.path.join(exp_dir, "extracted", file_name.replace("wav", "npy")),
            ])

        if not files:
            raise RuntimeError("No preprocessed audio files found for feature extraction.")

        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # F0 extraction
        logger.info(f"Extracting F0 with {f0_method} on {device}...")
        from rvc.train.extract.extract import FeatureInput
        fe = FeatureInput(f0_method=f0_method, device=device)
        for file_info in files:
            fe.process_file(file_info)

        # HuBERT embedding extraction
        logger.info(f"Extracting embeddings on {device}...")
        from rvc.lib.utils import load_audio_16k, load_embedding
        emb_model = load_embedding("contentvec", None).to(device).float()

        for file_info in files:
            wav_file_path, _, _, out_file_path = file_info
            if os.path.exists(out_file_path):
                continue
            feats = torch.from_numpy(load_audio_16k(wav_file_path)).to(device).float()
            feats = feats.view(1, -1)
            with torch.no_grad():
                emb_result = emb_model(feats)["last_hidden_state"]
            feats_out = emb_result.squeeze(0).float().cpu().numpy()
            if not np.isnan(feats_out).any():
                np.save(out_file_path, feats_out, allow_pickle=False)

        # Save embedder model info
        import json
        model_info_path = os.path.join(exp_dir, "model_info.json")
        model_info = {}
        if os.path.exists(model_info_path):
            with open(model_info_path, "r") as f:
                model_info = json.load(f)
        model_info["embedder_model"] = "contentvec"
        with open(model_info_path, "w") as f:
            json.dump(model_info, f, indent=4)

        # Generate config and filelist
        from rvc.train.extract.preparing_files import generate_config, generate_filelist
        generate_config(sample_rate, exp_dir)
        generate_filelist(exp_dir, sample_rate, include_mutes=2)

        # Verify output
        if len(os.listdir(os.path.join(exp_dir, "extracted"))) == 0:
            raise RuntimeError("Feature extraction produced no embeddings.")
        if len(os.listdir(os.path.join(exp_dir, "f0"))) == 0:
            raise RuntimeError("F0 extraction produced no pitch files.")

        logger.info("Feature extraction complete.")
        return True
    finally:
        os.chdir(old_cwd)


@spaces.GPU(duration=300)
def train_model(
    model_name: str,
    sample_rate: int = 40000,
    total_epochs: int = 20,
    batch_size: int = 8,
):
    """
    Train RVC v2 model. Runs IN-PROCESS with mp.Process patched to avoid
    spawning child processes (which can't access ZeroGPU's GPU).
    Max 300s (5 min) on ZeroGPU.
    """
    import torch.multiprocessing as mp
    import json

    _setup_applio_env()

    # Ensure assets/config.json exists (Applio reads precision from it)
    assets_dir = os.path.join(APPLIO_DIR, "assets")
    os.makedirs(assets_dir, exist_ok=True)
    config_json = os.path.join(assets_dir, "config.json")
    if not os.path.exists(config_json):
        with open(config_json, "w") as f:
            json.dump({"precision": "fp32"}, f)

    # Select pretrained models
    sr_prefix = str(sample_rate)[:2]
    pg = os.path.join(APPLIO_DIR, "rvc", "models", "pretraineds", "hifi-gan", f"f0G{sr_prefix}k.pth")
    pd = os.path.join(APPLIO_DIR, "rvc", "models", "pretraineds", "hifi-gan", f"f0D{sr_prefix}k.pth")

    if not os.path.exists(pg) or not os.path.exists(pd):
        logger.warning("Pretrained models not found, training from scratch.")
        pg, pd = "", ""

    # Patch mp.Process to run inline (single GPU only)
    OrigProcess = mp.Process

    class InlineProcess:
        """Runs target function inline instead of spawning a new process."""
        def __init__(self, target=None, args=(), kwargs=None, **kw):
            self.target = target
            self.args = args
            self.kwargs = kwargs or {}
            self.pid = os.getpid()

        def start(self):
            if self.target:
                self.target(*self.args, **self.kwargs)

        def join(self):
            pass

    train_script = os.path.join(APPLIO_DIR, "rvc", "train", "train.py")

    argv_args = [
        model_name,
        str(total_epochs), str(total_epochs),
        pg, pd,
        "0", str(batch_size), str(sample_rate),
        "True", "True", "False", "False", "50", "False", "HiFi-GAN", "False",
    ]

    logger.info(f"Training {model_name} for {total_epochs} epochs (in-process)...")
    start_time = time.time()

    old_argv = sys.argv
    old_cwd = os.getcwd()

    mp.Process = InlineProcess
    try:
        os.chdir(APPLIO_DIR)
        sys.argv = [train_script] + argv_args
        runpy.run_path(train_script, run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise RuntimeError(f"Training exited with code {e.code}")
    finally:
        mp.Process = OrigProcess
        sys.argv = old_argv
        os.chdir(old_cwd)

    elapsed = time.time() - start_time
    logger.info(f"Training completed in {elapsed:.1f}s")
    return True


def build_index(model_name: str):
    """Build FAISS index for the trained model. Runs on CPU (subprocess OK)."""
    _setup_applio_env()

    exp_dir = os.path.join(LOGS_DIR, model_name)
    index_script = os.path.join(APPLIO_DIR, "rvc", "train", "process", "extract_index.py")

    command = [sys.executable, index_script, exp_dir, "Auto"]

    logger.info(f"Building index for {model_name}...")
    result = subprocess.run(command, capture_output=True, text=True, cwd=APPLIO_DIR)

    if result.returncode != 0:
        logger.warning(f"Index building failed: {result.stderr[-300:]}")
        return None

    index_path = os.path.join(exp_dir, f"{model_name}.index")
    if os.path.exists(index_path):
        logger.info(f"Index built: {index_path}")
        return index_path
    return None


def find_trained_model(model_name: str):
    """Find the trained .pth model file."""
    exp_dir = os.path.join(LOGS_DIR, model_name)

    if os.path.exists(exp_dir):
        exact = os.path.join(exp_dir, f"{model_name}.pth")
        if os.path.exists(exact):
            return exact

        for f in sorted(os.listdir(exp_dir), reverse=True):
            if f.endswith(".pth") and f.startswith(model_name):
                return os.path.join(exp_dir, f)

    if os.path.exists(LOGS_DIR):
        for f in sorted(os.listdir(LOGS_DIR), reverse=True):
            if f.endswith(".pth") and f.startswith(model_name):
                return os.path.join(LOGS_DIR, f)

    return None


def full_training_pipeline(
    audio_path: str,
    model_name: str,
    epochs: int = 20,
    sample_rate: int = 40000,
    batch_size: int = 8,
    progress_callback=None,
):
    """
    Run the complete training pipeline.
    Returns (pth_path, index_path) on success.
    """
    from pipeline.storage import upload_model, LOCAL_MODELS_DIR

    if progress_callback:
        progress_callback(0.05, "Preprocessing audio...")

    n_slices = preprocess(model_name, audio_path, sample_rate)

    if progress_callback:
        progress_callback(0.15, f"Preprocessing done ({n_slices} segments). Extracting features...")

    extract_features(model_name, sample_rate)

    if progress_callback:
        progress_callback(0.35, "Features extracted. Training model...")

    train_model(model_name, sample_rate, epochs, batch_size)

    if progress_callback:
        progress_callback(0.85, "Training done. Building index...")

    index_path = build_index(model_name)

    pth_path = find_trained_model(model_name)
    if not pth_path:
        raise RuntimeError("Training completed but model file not found.")

    local_model_dir = os.path.join(LOCAL_MODELS_DIR, model_name)
    os.makedirs(local_model_dir, exist_ok=True)

    local_pth = os.path.join(local_model_dir, f"{model_name}.pth")
    shutil.copy2(pth_path, local_pth)

    local_index = None
    if index_path:
        local_index = os.path.join(local_model_dir, f"{model_name}.index")
        shutil.copy2(index_path, local_index)

    if progress_callback:
        progress_callback(0.90, "Uploading model...")

    try:
        upload_model(model_name, local_pth, local_index)
    except Exception as e:
        logger.warning(f"Failed to upload to HF (non-critical): {e}")

    if progress_callback:
        progress_callback(1.0, "Training complete!")

    return local_pth, local_index
