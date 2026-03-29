"""
Clone Vocal RVC - Outil web de clonage vocal basé sur RVC v2
Interface Gradio en français, déployé sur HuggingFace Spaces avec ZeroGPU.
"""

import os
import sys
import logging
import tempfile
import shutil

import gradio as gr

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Startup: clone Applio + download models ──────────────────────────────────

logger.info("Initialisation de l'application...")

from pipeline.setup import setup_applio, APPLIO_DIR
from pipeline.storage import init_storage, list_models, download_model, delete_model

# Setup Applio (clone + download pretrained models)
try:
    setup_applio()
except Exception as e:
    logger.error(f"Erreur lors du setup: {e}")

# Initialize model storage
HF_MODELS_REPO = os.environ.get("HF_MODELS_REPO", "")
if HF_MODELS_REPO:
    init_storage(HF_MODELS_REPO)
    logger.info(f"Stockage HuggingFace configuré: {HF_MODELS_REPO}")
else:
    logger.warning(
        "Variable HF_MODELS_REPO non définie. Les modèles seront stockés localement uniquement. "
        "Pour la persistance, ajoutez HF_MODELS_REPO=votre-user/rvc-voice-models dans les secrets du Space."
    )


# ── Training Tab ─────────────────────────────────────────────────────────────

def train_voice_model(audio_file, model_name, epochs, progress=gr.Progress()):
    """Handler for voice model training."""
    if audio_file is None:
        return "Erreur : Veuillez uploader un fichier audio.", None

    if not model_name or not model_name.strip():
        return "Erreur : Veuillez entrer un nom pour le modèle.", None

    model_name = model_name.strip().replace(" ", "_")

    from pipeline.training import full_training_pipeline

    def progress_callback(value, desc):
        progress(value, desc=desc)

    try:
        progress(0.0, desc="Démarrage de l'entraînement...")

        pth_path, index_path = full_training_pipeline(
            audio_path=audio_file,
            model_name=model_name,
            epochs=int(epochs),
            sample_rate=40000,
            batch_size=8,
            progress_callback=progress_callback,
        )

        result_msg = f"Modèle '{model_name}' entraîné avec succès !\n"
        result_msg += f"Fichier : {os.path.basename(pth_path)}\n"
        if index_path:
            result_msg += f"Index : {os.path.basename(index_path)}"

        return result_msg, pth_path

    except Exception as e:
        logger.error(f"Erreur training: {e}", exc_info=True)
        return f"Erreur lors de l'entraînement : {str(e)}", None


# ── Conversion Tab ───────────────────────────────────────────────────────────

def get_model_choices():
    """Get list of trained model names for dropdown."""
    models = list_models()
    if not models:
        return ["(aucun modèle entraîné)"]
    return models


def convert_song(
    model_choice,
    song_file,
    pitch,
    index_rate,
    vocal_volume,
    instrumental_volume,
    progress=gr.Progress(),
):
    """Full pipeline: separate + convert + mix."""
    if song_file is None:
        return "Erreur : Veuillez uploader un fichier audio.", None, None, None

    if model_choice == "(aucun modèle entraîné)" or not model_choice:
        return "Erreur : Veuillez d'abord entraîner un modèle vocal.", None, None, None

    from pipeline.separation import separate_audio
    from pipeline.inference import convert_voice
    from pipeline.mixing import mix_audio

    try:
        # Step 1: Download model
        progress(0.05, desc="Chargement du modèle...")
        pth_path, index_path = download_model(model_choice)
        if not pth_path:
            return f"Erreur : Modèle '{model_choice}' introuvable.", None, None, None

        # Step 2: Separate vocals from instruments
        progress(0.10, desc="Séparation des pistes (Demucs)...")
        vocals_path, instruments_path = separate_audio(song_file)

        progress(0.50, desc="Conversion vocale (RVC)...")

        # Step 3: Convert vocals with RVC
        converted_path = convert_voice(
            audio_path=vocals_path,
            model_path=pth_path,
            index_path=index_path,
            pitch=int(pitch),
            f0_method="rmvpe",
            index_rate=float(index_rate),
        )

        progress(0.80, desc="Mixage final...")

        # Step 4: Mix converted vocals with instruments
        final_path = mix_audio(
            vocals_path=converted_path,
            instruments_path=instruments_path,
            vocal_volume=float(vocal_volume),
            instrumental_volume=float(instrumental_volume),
        )

        progress(1.0, desc="Terminé !")

        return (
            "Conversion terminée avec succès !",
            vocals_path,      # Preview vocals séparées
            converted_path,   # Preview vocals converties
            final_path,       # Résultat final
        )

    except Exception as e:
        logger.error(f"Erreur conversion: {e}", exc_info=True)
        return f"Erreur lors de la conversion : {str(e)}", None, None, None


# ── Models Tab ───────────────────────────────────────────────────────────────

def refresh_models():
    """Refresh the model list."""
    models = list_models()
    if not models:
        return [["(aucun modèle)", ""]]
    return [[m, "Disponible"] for m in models]


def delete_selected_model(model_name_to_delete):
    """Delete a model."""
    if not model_name_to_delete or model_name_to_delete == "(aucun modèle entraîné)":
        return "Veuillez sélectionner un modèle à supprimer.", refresh_models()
    try:
        delete_model(model_name_to_delete)
        return f"Modèle '{model_name_to_delete}' supprimé.", refresh_models()
    except Exception as e:
        return f"Erreur : {e}", refresh_models()


def upload_external_model(pth_file, model_name):
    """Upload an external .pth model."""
    if pth_file is None:
        return "Veuillez sélectionner un fichier .pth", refresh_models()

    if not model_name or not model_name.strip():
        return "Veuillez entrer un nom pour le modèle.", refresh_models()

    model_name = model_name.strip().replace(" ", "_")

    from pipeline.storage import LOCAL_MODELS_DIR, upload_model

    local_dir = os.path.join(LOCAL_MODELS_DIR, model_name)
    os.makedirs(local_dir, exist_ok=True)

    local_pth = os.path.join(local_dir, f"{model_name}.pth")
    shutil.copy2(pth_file, local_pth)

    try:
        upload_model(model_name, local_pth)
    except Exception:
        pass  # Non-critical

    return f"Modèle '{model_name}' importé avec succès.", refresh_models()


# ── Build Gradio UI ──────────────────────────────────────────────────────────

DESCRIPTION = """
# Clone Vocal RVC

Outil de clonage vocal basé sur **RVC v2** (Retrieval-based Voice Conversion).

**Comment utiliser :**
1. **Onglet "Entraîner"** : Uploadez un enregistrement de votre voix (3-5 min) pour créer votre modèle vocal
2. **Onglet "Convertir"** : Uploadez un morceau de musique, l'outil remplace la voix par la vôtre
3. **Onglet "Modèles"** : Gérez vos modèles vocaux entraînés

> **Note** : Cet outil utilise ZeroGPU. Le quota GPU gratuit est limité (~5 min/jour).
> L'entraînement consomme ~3-4 min de GPU, la conversion ~1-2 min.
"""

with gr.Blocks(
    title="Clone Vocal RVC",
    theme=gr.themes.Soft(),
) as app:

    gr.Markdown(DESCRIPTION)

    with gr.Tabs():
        # ── Tab 1: Training ──
        with gr.TabItem("Entraîner ma voix"):
            gr.Markdown("### Créer un modèle vocal à partir de votre voix")

            with gr.Row():
                with gr.Column(scale=2):
                    train_audio = gr.Audio(
                        label="Enregistrement vocal (WAV ou MP3, 3-5 minutes)",
                        type="filepath",
                        sources=["upload"],
                    )
                    train_model_name = gr.Textbox(
                        label="Nom du modèle",
                        placeholder="ex: ma_voix",
                        max_lines=1,
                    )
                    train_epochs = gr.Slider(
                        minimum=5,
                        maximum=50,
                        value=20,
                        step=5,
                        label="Nombre d'époques (plus = meilleure qualité, plus long)",
                    )
                    train_btn = gr.Button(
                        "Lancer l'entraînement",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    train_status = gr.Textbox(
                        label="Statut",
                        interactive=False,
                        lines=5,
                    )
                    train_download = gr.File(
                        label="Télécharger le modèle",
                        interactive=False,
                    )

            gr.Markdown(
                "**Conseils :**\n"
                "- Utilisez un enregistrement propre (pas de bruit de fond, pas de musique)\n"
                "- Parlez ou chantez naturellement pendant 3-5 minutes\n"
                "- Format WAV ou MP3 accepté\n"
                "- 15-25 époques suffisent pour un bon résultat"
            )

            train_btn.click(
                fn=train_voice_model,
                inputs=[train_audio, train_model_name, train_epochs],
                outputs=[train_status, train_download],
            )

        # ── Tab 2: Conversion ──
        with gr.TabItem("Convertir un morceau"):
            gr.Markdown("### Remplacer la voix d'un morceau par la vôtre")

            with gr.Row():
                with gr.Column(scale=2):
                    convert_model = gr.Dropdown(
                        choices=get_model_choices(),
                        label="Modèle vocal",
                        interactive=True,
                    )
                    refresh_btn = gr.Button("Rafraîchir la liste", size="sm")
                    convert_audio = gr.Audio(
                        label="Morceau à convertir (WAV ou MP3)",
                        type="filepath",
                        sources=["upload"],
                    )

                    with gr.Accordion("Paramètres avancés", open=False):
                        convert_pitch = gr.Slider(
                            minimum=-12,
                            maximum=12,
                            value=0,
                            step=1,
                            label="Transposition (demi-tons) — ajustez si votre voix est plus grave/aiguë",
                        )
                        convert_index_rate = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.75,
                            step=0.05,
                            label="Taux d'index (plus haut = plus fidèle au timbre original)",
                        )
                        convert_vocal_vol = gr.Slider(
                            minimum=0.0,
                            maximum=2.0,
                            value=1.0,
                            step=0.1,
                            label="Volume de la voix",
                        )
                        convert_inst_vol = gr.Slider(
                            minimum=0.0,
                            maximum=2.0,
                            value=1.0,
                            step=0.1,
                            label="Volume des instruments",
                        )

                    convert_btn = gr.Button(
                        "Convertir et mixer",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    convert_status = gr.Textbox(
                        label="Statut",
                        interactive=False,
                        lines=3,
                    )
                    gr.Markdown("**Aperçu des pistes :**")
                    preview_vocals = gr.Audio(
                        label="Voix originale (séparée)",
                        interactive=False,
                    )
                    preview_converted = gr.Audio(
                        label="Voix convertie",
                        interactive=False,
                    )
                    gr.Markdown("**Résultat final :**")
                    final_output = gr.Audio(
                        label="Morceau final (voix + instruments)",
                        interactive=False,
                    )

            refresh_btn.click(
                fn=lambda: gr.update(choices=get_model_choices()),
                outputs=[convert_model],
            )

            convert_btn.click(
                fn=convert_song,
                inputs=[
                    convert_model,
                    convert_audio,
                    convert_pitch,
                    convert_index_rate,
                    convert_vocal_vol,
                    convert_inst_vol,
                ],
                outputs=[convert_status, preview_vocals, preview_converted, final_output],
            )

        # ── Tab 3: Models ──
        with gr.TabItem("Mes modèles"):
            gr.Markdown("### Gérer vos modèles vocaux")

            models_table = gr.Dataframe(
                headers=["Nom", "Statut"],
                value=refresh_models(),
                interactive=False,
                label="Modèles entraînés",
            )

            with gr.Row():
                models_refresh_btn = gr.Button("Rafraîchir", size="sm")
                models_delete_name = gr.Dropdown(
                    choices=get_model_choices(),
                    label="Modèle à supprimer",
                    interactive=True,
                )
                models_delete_btn = gr.Button("Supprimer", variant="stop", size="sm")

            models_delete_status = gr.Textbox(label="Statut", interactive=False)

            gr.Markdown("---")
            gr.Markdown("### Importer un modèle externe")

            with gr.Row():
                upload_pth = gr.File(
                    label="Fichier .pth du modèle",
                    file_types=[".pth"],
                )
                upload_name = gr.Textbox(
                    label="Nom du modèle",
                    placeholder="ex: voix_importee",
                )
                upload_btn = gr.Button("Importer", size="sm")

            upload_status = gr.Textbox(label="Statut", interactive=False)

            models_refresh_btn.click(
                fn=refresh_models,
                outputs=[models_table],
            )
            models_refresh_btn.click(
                fn=lambda: gr.update(choices=get_model_choices()),
                outputs=[models_delete_name],
            )

            models_delete_btn.click(
                fn=delete_selected_model,
                inputs=[models_delete_name],
                outputs=[models_delete_status, models_table],
            )

            upload_btn.click(
                fn=upload_external_model,
                inputs=[upload_pth, upload_name],
                outputs=[upload_status, models_table],
            )


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0")
