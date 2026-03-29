---
title: Clone Vocal RVC
emoji: "\U0001F3A4"
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 4.44.1
python_version: "3.10"
app_file: app.py
pinned: false
license: mit
tags:
  - rvc
  - voice-cloning
  - demucs
  - audio
  - music
---

# Clone Vocal RVC

Outil web de **clonage vocal** basé sur **RVC v2** (Retrieval-based Voice Conversion), accessible depuis votre navigateur.

## Fonctionnalités

1. **Entraînement vocal** : Uploadez un enregistrement de votre voix (3-5 min) pour créer un modèle vocal personnalisé
2. **Séparation audio** : Séparation automatique voix/instruments via Demucs (Meta AI)
3. **Conversion vocale** : Remplacement de la voix originale par votre voix clonée
4. **Mixage final** : Remixage automatique de votre voix convertie + les instruments originaux
5. **Export** : Téléchargement du résultat en WAV 44.1kHz 16-bit

## Comment utiliser

### Étape 1 : Entraîner votre modèle vocal
1. Allez dans l'onglet **"Entraîner ma voix"**
2. Uploadez un enregistrement de votre voix (WAV ou MP3, 3-5 minutes)
   - Parlez ou chantez naturellement
   - Évitez le bruit de fond
3. Donnez un nom à votre modèle (ex: `ma_voix`)
4. Choisissez le nombre d'époques (20 par défaut, suffisant pour un bon résultat)
5. Cliquez sur **"Lancer l'entraînement"**
6. Attendez la fin de l'entraînement (~3-5 minutes)

### Étape 2 : Convertir un morceau
1. Allez dans l'onglet **"Convertir un morceau"**
2. Sélectionnez votre modèle vocal dans la liste
3. Uploadez le morceau de musique à convertir (WAV ou MP3)
4. Ajustez les paramètres si besoin :
   - **Transposition** : +/- demi-tons si votre voix est plus grave/aiguë
   - **Taux d'index** : fidélité au timbre (0.75 par défaut)
   - **Volumes** : équilibre voix/instruments
5. Cliquez sur **"Convertir et mixer"**
6. Écoutez l'aperçu et téléchargez le résultat

### Étape 3 : Gérer vos modèles
- L'onglet **"Mes modèles"** permet de voir, supprimer, ou importer des modèles externes

## Déploiement

### Prérequis
- Un compte [HuggingFace](https://huggingface.co)
- Un compte [GitHub](https://github.com)

### Étapes de déploiement

#### 1. Créer un dataset repo sur HuggingFace (pour stocker les modèles)
1. Allez sur https://huggingface.co/new-dataset
2. Nom : `rvc-voice-models`
3. Visibilité : **Privé**
4. Cliquez **Create**

#### 2. Créer un token HuggingFace
1. Allez sur https://huggingface.co/settings/tokens
2. Cliquez **Create new token**
3. Nom : `rvc-voice-cloner`
4. Permissions : **Write**
5. Copiez le token

#### 3. Créer le repo GitHub
```bash
cd rvc-voice-cloner
git init
git add .
git commit -m "Initial commit: Clone Vocal RVC"
git remote add origin https://github.com/diamesene02/rvc-voice-cloner.git
git push -u origin main
```

#### 4. Créer le HuggingFace Space
1. Allez sur https://huggingface.co/new-space
2. Nom : `clone-vocal-rvc`
3. SDK : **Gradio**
4. Hardware : **ZeroGPU** (gratuit pour les espaces publics)
5. Cliquez **Create Space**

#### 5. Configurer les secrets du Space
Dans les **Settings** du Space :
- Ajoutez `HF_TOKEN` : votre token HuggingFace (étape 2)
- Ajoutez `HF_MODELS_REPO` : `votre-username/rvc-voice-models`

#### 6. Déployer le code
```bash
# Ajouter le remote HuggingFace
git remote add hf https://huggingface.co/spaces/votre-username/clone-vocal-rvc

# Pousser le code
git push hf main
```

#### 7. Accéder à l'outil
Votre outil est accessible à :
```
https://huggingface.co/spaces/votre-username/clone-vocal-rvc
```

## Architecture technique

- **RVC v2** : Retrieval-based Voice Conversion avec HiFi-GAN
- **Demucs** (Meta AI) : Séparation des sources audio (voix/instruments)
- **Gradio** : Interface web
- **ZeroGPU** : GPU H200 gratuit sur HuggingFace Spaces
- **Applio** : Backend RVC (cloné automatiquement au démarrage)

## Limitations

- **Quota GPU** : ~5 minutes de GPU gratuit par jour (ZeroGPU)
  - L'entraînement consomme ~3-4 min
  - La conversion consomme ~1-2 min
  - Pour plus de GPU : upgrade vers HuggingFace PRO ($9/mois, 25 min/jour)
- Les modèles sont stockés sur HuggingFace Hub (persistance entre redémarrages)
- Premier lancement plus lent (téléchargement des modèles pré-entraînés)

## Licence

MIT - Basé sur [Applio](https://github.com/IAHispano/Applio) (MIT) et [Demucs](https://github.com/facebookresearch/demucs) (MIT)
