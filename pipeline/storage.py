"""
Model storage module: persist trained RVC models to HuggingFace Dataset repo.
"""

import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# Will be set from environment or app config
MODELS_REPO_ID = None
LOCAL_MODELS_DIR = "/tmp/rvc_models"


def init_storage(repo_id: str):
    """Initialize storage with the HF dataset repo ID."""
    global MODELS_REPO_ID
    MODELS_REPO_ID = repo_id
    os.makedirs(LOCAL_MODELS_DIR, exist_ok=True)
    logger.info(f"Storage initialized with repo: {repo_id}")


def upload_model(model_name: str, pth_path: str, index_path: str = None):
    """Upload trained model files to HF dataset repo."""
    if not MODELS_REPO_ID:
        logger.warning("No HF repo configured. Model saved locally only.")
        return False

    try:
        from huggingface_hub import HfApi

        api = HfApi()

        # Upload .pth file
        api.upload_file(
            path_or_fileobj=pth_path,
            path_in_repo=f"models/{model_name}/{model_name}.pth",
            repo_id=MODELS_REPO_ID,
            repo_type="dataset",
        )
        logger.info(f"Uploaded {model_name}.pth to HF")

        # Upload .index file if exists
        if index_path and os.path.exists(index_path):
            api.upload_file(
                path_or_fileobj=index_path,
                path_in_repo=f"models/{model_name}/{model_name}.index",
                repo_id=MODELS_REPO_ID,
                repo_type="dataset",
            )
            logger.info(f"Uploaded {model_name}.index to HF")

        # Upload metadata
        metadata = {
            "name": model_name,
            "created": datetime.now().isoformat(),
            "sample_rate": 40000,
        }
        import json
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(metadata, f)
            meta_path = f.name

        try:
            api.upload_file(
                path_or_fileobj=meta_path,
                path_in_repo=f"models/{model_name}/metadata.json",
                repo_id=MODELS_REPO_ID,
                repo_type="dataset",
            )
        finally:
            os.unlink(meta_path)

        return True
    except Exception as e:
        logger.error(f"Failed to upload model: {e}")
        return False


def download_model(model_name: str):
    """Download model from HF dataset repo. Returns (pth_path, index_path)."""
    if not MODELS_REPO_ID:
        # Try local
        return _get_local_model(model_name)

    try:
        from huggingface_hub import hf_hub_download

        local_dir = os.path.join(LOCAL_MODELS_DIR, model_name)
        os.makedirs(local_dir, exist_ok=True)

        pth_path = hf_hub_download(
            repo_id=MODELS_REPO_ID,
            repo_type="dataset",
            filename=f"models/{model_name}/{model_name}.pth",
            local_dir=local_dir,
        )

        index_path = None
        try:
            index_path = hf_hub_download(
                repo_id=MODELS_REPO_ID,
                repo_type="dataset",
                filename=f"models/{model_name}/{model_name}.index",
                local_dir=local_dir,
            )
        except Exception:
            pass  # Index file is optional

        return pth_path, index_path
    except Exception as e:
        logger.error(f"Failed to download model from HF: {e}")
        return _get_local_model(model_name)


def _get_local_model(model_name: str):
    """Get model from local storage."""
    local_dir = os.path.join(LOCAL_MODELS_DIR, model_name)
    pth_path = os.path.join(local_dir, f"{model_name}.pth")
    index_path = os.path.join(local_dir, f"{model_name}.index")

    if os.path.exists(pth_path):
        return pth_path, index_path if os.path.exists(index_path) else None
    return None, None


def list_models():
    """List all available models (from HF repo + local)."""
    models = set()

    # Check HF repo
    if MODELS_REPO_ID:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            files = api.list_repo_files(MODELS_REPO_ID, repo_type="dataset")
            for f in files:
                if f.startswith("models/") and f.endswith(".pth"):
                    parts = f.split("/")
                    if len(parts) >= 3:
                        models.add(parts[1])
        except Exception as e:
            logger.error(f"Failed to list models from HF: {e}")

    # Check local models
    if os.path.exists(LOCAL_MODELS_DIR):
        for name in os.listdir(LOCAL_MODELS_DIR):
            model_dir = os.path.join(LOCAL_MODELS_DIR, name)
            if os.path.isdir(model_dir):
                pth = os.path.join(model_dir, f"{name}.pth")
                if os.path.exists(pth):
                    models.add(name)

    return sorted(models)


def delete_model(model_name: str):
    """Delete a model from HF repo and local storage."""
    # Delete from HF
    if MODELS_REPO_ID:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            # Delete the entire model folder
            files = api.list_repo_files(MODELS_REPO_ID, repo_type="dataset")
            for f in files:
                if f.startswith(f"models/{model_name}/"):
                    api.delete_file(f, MODELS_REPO_ID, repo_type="dataset")
            logger.info(f"Deleted {model_name} from HF repo")
        except Exception as e:
            logger.error(f"Failed to delete from HF: {e}")

    # Delete local
    import shutil

    local_dir = os.path.join(LOCAL_MODELS_DIR, model_name)
    if os.path.exists(local_dir):
        shutil.rmtree(local_dir)
        logger.info(f"Deleted {model_name} from local storage")

    return True
