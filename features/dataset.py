"""
features/dataset.py
====================
Módulo responsável por carregar o dataset RAVDESS,
extrair features e preparar os dados para treinamento.

DATASETS SUPORTADOS:
    - RAVDESS: Ryerson Audio-Visual Database of Emotional Speech and Song
      Download: https://zenodo.org/record/1188976
      Coloque os arquivos em: data/raw/RAVDESS/

    - CREMA-D (opcional): Crowd-sourced Emotional Multimodal Actors Dataset
      Coloque em: data/raw/CREMA-D/

ONDE MODIFICAR:
    - Para adicionar um novo dataset: crie um método _load_<nome>() e
      chame-o em build_dataset()
    - Para mudar as emoções classificadas: ajuste TARGET_EMOTIONS
      no config/settings.py
"""

import numpy as np
import pandas as pd
import logging
import pickle
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from config.settings import (
    DATA_DIR, MODELS_DIR, TARGET_EMOTIONS,
    EMOTIONS, TRAINING_CONFIG, FEATURES_CONFIG
)
from features.extractor import AudioFeatureExtractor

logger = logging.getLogger(__name__)


class DatasetBuilder:
    """
    Constrói e prepara o dataset para treinamento do modelo.
    """

    def __init__(self):
        self.extractor = AudioFeatureExtractor()
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.raw_dir = DATA_DIR / "raw"
        self.processed_dir = DATA_DIR / "processed"
        self.processed_dir.mkdir(exist_ok=True)

    # ── Carregamento do RAVDESS ───────────────────────────────────────────

    def _parse_ravdess_filename(self, filepath: Path) -> str | None:
        """
        Decodifica o rótulo emocional do nome do arquivo RAVDESS.

        Formato: 03-01-01-01-01-01-01.wav
        Posição:  modality-channel-emotion-intensity-statement-repetition-actor
        Emoções:  01=neutral, 02=calm, 03=happy, 04=sad,
                  05=angry, 06=fearful, 07=disgust, 08=surprised
        """
        parts = filepath.stem.split("-")
        if len(parts) < 3:
            return None

        emotion_code = parts[2]
        emotion_name = EMOTIONS.get(emotion_code)

        if emotion_name not in TARGET_EMOTIONS:
            return None  # Ignora emoções fora do escopo

        return emotion_name

    def _load_ravdess(self, augment: bool = False) -> tuple[list, list]:
        """
        Carrega o dataset RAVDESS da pasta data/raw/RAVDESS.
        """
        ravdess_dir = self.raw_dir / "RAVDESS"
        if not ravdess_dir.exists():
            logger.error(
                f"Pasta RAVDESS não encontrada em {ravdess_dir}.\n"
                "Baixe em: https://zenodo.org/record/1188976\n"
                "Extraia em: data/raw/RAVDESS/"
            )
            return [], []

        audio_files = list(ravdess_dir.rglob("*.wav"))
        logger.info(f"RAVDESS: {len(audio_files)} arquivos encontrados.")

        features_list, labels_list = [], []

        for filepath in tqdm(audio_files, desc="Extraindo features RAVDESS"):
            label = self._parse_ravdess_filename(filepath)
            if label is None:
                continue

            # Extração de features
            features = self.extractor.extract(str(filepath), augment=False)
            if features is None:
                continue

            features_list.append(features)
            labels_list.append(label)

            # Data augmentation (opcional)
            if augment:
                aug_features = self.extractor.extract(str(filepath), augment=True)
                if aug_features is not None:
                    features_list.append(aug_features)
                    labels_list.append(label)

        return features_list, labels_list

    def _load_cremad(self, augment: bool = False) -> tuple[list, list]:
        cremad_dir = self.raw_dir / "CREMA-D"
        if not cremad_dir.exists():
            logger.info("Pasta CREMA-D nao encontrada, pulando.")
            return [], []

        emotion_map = {
            "ANG": "angry",
            "DIS": "disgust",
            "FEA": "fearful",
            "HAP": "happy",
            "NEU": "neutral",
            "SAD": "sad",
        }

        # Procura na subpasta AudioWAV (estrutura do repositório clonado)
        audiowav_dir = cremad_dir / "AudioWAV"
        if audiowav_dir.exists():
            audio_files = list(audiowav_dir.glob("*.wav"))
            logger.info(f"CREMA-D (AudioWAV/): {len(audio_files)} arquivos encontrados.")
        else:
            # Fallback: WAVs soltos direto na pasta raiz (download manual)
            audio_files = list(cremad_dir.glob("*.wav"))
            logger.info(f"CREMA-D (raiz): {len(audio_files)} arquivos encontrados.")

        if not audio_files:
            logger.warning("CREMA-D: nenhum arquivo WAV encontrado. Verifique git lfs pull.")
            return [], []

        features_list, labels_list = [], []

        for filepath in tqdm(audio_files, desc="Extraindo features CREMA-D"):
            parts = filepath.stem.split("_")
            if len(parts) < 3:
                continue

            emotion_code = parts[2].upper()
            emotion_name = emotion_map.get(emotion_code)

            if emotion_name not in TARGET_EMOTIONS:
                continue

            features = self.extractor.extract(str(filepath), augment=False)
            if features is None:
                continue

            features_list.append(features)
            labels_list.append(emotion_name)

            if augment:
                aug = self.extractor.extract(str(filepath), augment=True)
                if aug is not None:
                    features_list.append(aug)
                    labels_list.append(emotion_name)

        logger.info(f"CREMA-D carregado: {len(features_list)} amostras.")
        return features_list, labels_list

    # ── Preparação do Dataset ─────────────────────────────────────────────

    def build_dataset(self, augment: bool = True,
                  use_cache: bool = True) -> dict:
        cache_path = self.processed_dir / "features_cache.pkl"

        if use_cache and cache_path.exists():
            logger.info("Carregando features do cache...")
            with open(cache_path, "rb") as f:
                raw_data = pickle.load(f)
            features_list = raw_data["features"]
            labels_list   = raw_data["labels"]
        else:
            logger.info("Extraindo features dos audios (pode demorar)...")

            # ── RAVDESS ──────────────────────────────────────────
            features_list, labels_list = self._load_ravdess(augment=augment)

            # ── CREMA-D (incluído no cache junto com RAVDESS) ────
            crema_features, crema_labels = self._load_cremad(augment=augment)
            if crema_features:
                features_list.extend(crema_features)
                labels_list.extend(crema_labels)

            if not features_list:
                raise RuntimeError(
                    "Nenhuma feature extraida. Verifique os datasets."
                )

            # Salva os dois datasets juntos no cache
            with open(cache_path, "wb") as f:
                pickle.dump({"features": features_list,
                            "labels":   labels_list}, f)
            logger.info(f"Cache salvo em {cache_path}")

        logger.info(f"Total de amostras: {len(features_list)}")
        self._log_class_distribution(labels_list)

        # Converte para formato da rede: (samples, n_features, time_frames, 1)
        X = np.array([f[..., np.newaxis] for f in features_list])

        # Codifica labels em números
        y = self.label_encoder.fit_transform(labels_list)

        # Divide em treino, validação e teste
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TRAINING_CONFIG["test_size"],
            random_state=42,
            stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=TRAINING_CONFIG["validation_size"],
            random_state=42,
            stratify=y_train
        )

        logger.info(
            f"Dataset dividido: {len(X_train)} treino | "
            f"{len(X_val)} validacao | {len(X_test)} teste"
        )

        encoder_path = MODELS_DIR / "label_encoder.pkl"
        with open(encoder_path, "wb") as f:
            pickle.dump(self.label_encoder, f)
        logger.info(f"LabelEncoder salvo em {encoder_path}")

        return {
            "X_train": X_train, "X_val": X_val, "X_test": X_test,
            "y_train": y_train, "y_val": y_val, "y_test": y_test,
            "input_shape": X_train.shape[1:],
            "n_classes":   len(self.label_encoder.classes_),
            "class_names": self.label_encoder.classes_.tolist(),
        }
    
    def _log_class_distribution(self, labels: list):
        """Exibe a distribuição de classes no dataset."""
        from collections import Counter
        dist = Counter(labels)
        logger.info("Distribuição de emoções no dataset:")
        for emotion, count in sorted(dist.items()):
            logger.info(f"  {emotion:12s}: {count:4d} amostras")
