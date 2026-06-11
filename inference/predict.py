"""
inference/predict.py
=====================
Motor de inferência: carrega o modelo treinado e classifica emoções
a partir de arquivos de áudio ou gravações ao vivo.

USO VIA CÓDIGO:
    predictor = EmotionPredictor()
    result = predictor.predict_file("caminho/para/audio.wav")
    print(result)

USO EM TEMPO REAL (microfone):
    predictor = EmotionPredictor()
    result = predictor.predict_microphone(duration=5)
    print(result)
"""

import numpy as np
import pickle
import logging
import time
from pathlib import Path
from typing import Optional
import tensorflow as tf
import sounddevice as sd

from config.settings import (
    MODEL_PATH, SCALER_PATH, ENCODER_PATH, FEATURES_SHAPE_PATH,
    SAMPLE_RATE, MAX_DURATION, EMOTION_PT, TARGET_EMOTIONS
)
from features.extractor import AudioFeatureExtractor

logger = logging.getLogger(__name__)


class EmotionPredictor:
    """
    Realiza predições de emoção a partir de áudio usando o modelo treinado.
    """

    _instance = None  # Singleton para evitar recarregar o modelo

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.model: Optional[tf.keras.Model] = None
        self.label_encoder = None
        self.extractor = AudioFeatureExtractor()
        self._load_artifacts()

    def _load_artifacts(self):
        """Carrega modelo, encoder e scaler do disco."""
        try:
            # Carrega o modelo Keras
            if not Path(MODEL_PATH).exists():
                logger.warning(
                    f"Modelo não encontrado em {MODEL_PATH}. "
                    "Execute scripts/train.py primeiro."
                )
                return

            self.model = tf.keras.models.load_model(str(MODEL_PATH))
            logger.info(f"Modelo carregado de {MODEL_PATH}")

            # Carrega o LabelEncoder
            if Path(ENCODER_PATH).exists():
                with open(ENCODER_PATH, "rb") as f:
                    self.label_encoder = pickle.load(f)
                logger.info(f"LabelEncoder carregado. Classes: "
                            f"{self.label_encoder.classes_.tolist()}")

        except Exception as e:
            logger.error(f"Erro ao carregar artefatos do modelo: {e}")

    def is_ready(self) -> bool:
        """Verifica se o predictor está pronto para inferência."""
        return self.model is not None and self.label_encoder is not None

    # ── Predição a partir de arquivo ──────────────────────────────────────

    def predict_file(self, file_path: str) -> dict:
        """
        Classifica a emoção de um arquivo de áudio.

        Args:
            file_path: Caminho para o arquivo de áudio.

        Returns:
            Dicionário com a emoção detectada e probabilidades.
        """
        if not self.is_ready():
            return {"error": "Modelo não carregado. Treine o modelo primeiro."}

        start_time = time.time()

        # Extrai features
        features = self.extractor.extract(file_path)
        if features is None:
            return {"error": f"Não foi possível processar o arquivo: {file_path}"}

        result = self._run_inference(features)
        result["processing_time_ms"] = round((time.time() - start_time) * 1000, 2)
        result["source"] = "file"
        result["file_path"] = str(file_path)
        return result

    # ── Predição em tempo real (microfone) ────────────────────────────────

    def predict_microphone(self, duration: float = 5.0) -> dict:
        """
        Grava áudio do microfone e classifica a emoção.

        Args:
            duration: Duração da gravação em segundos (padrão: 5s).

        Returns:
            Dicionário com a emoção detectada e probabilidades.
        """
        if not self.is_ready():
            return {"error": "Modelo não carregado. Treine o modelo primeiro."}

        logger.info(f"Gravando {duration}s de áudio...")
        try:
            audio = sd.rec(
                int(duration * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32"
            )
            sd.wait()  # Aguarda gravação terminar
            audio = audio.flatten()

            features = self.extractor.extract_from_array(audio)
            if features is None:
                return {"error": "Falha na extração de features do microfone."}

            result = self._run_inference(features)
            result["source"] = "microphone"
            result["duration_seconds"] = duration
            return result

        except Exception as e:
            logger.error(f"Erro na gravação: {e}")
            return {"error": f"Erro na gravação: {str(e)}"}

    # ── Engine de Inferência ──────────────────────────────────────────────

    def _run_inference(self, features: np.ndarray) -> dict:
        """
        Executa o modelo e formata o resultado.

        Args:
            features: Array de features 2D (n_features, time_frames).

        Returns:
            Dicionário com emoção, confiança e distribuição completa.
        """
        # Adiciona dimensões de batch e canal: (1, n_features, time, 1)
        x = features[np.newaxis, ..., np.newaxis].astype(np.float32)

        # Predição
        probabilities = self.model.predict(x, verbose=0)[0]

        # Ordena por probabilidade decrescente
        class_names = self.label_encoder.classes_
        sorted_indices = np.argsort(probabilities)[::-1]

        top_emotion_idx = sorted_indices[0]
        top_emotion = class_names[top_emotion_idx]
        confidence = float(probabilities[top_emotion_idx])

        # Distribuição completa de probabilidades
        emotion_distribution = {
            class_names[i]: {
                "probability": float(probabilities[i]),
                "percentage": round(float(probabilities[i]) * 100, 1),
                "name_pt": EMOTION_PT.get(class_names[i], class_names[i])
            }
            for i in sorted_indices
        }

        return {
            "emotion": top_emotion,
            "emotion_pt": EMOTION_PT.get(top_emotion, top_emotion),
            "confidence": confidence,
            "confidence_pct": round(confidence * 100, 1),
            "distribution": emotion_distribution,
            "is_reliable": confidence >= 0.5,  # Limiar de confiança
        }

    def predict_batch(self, file_paths: list) -> list:
        """
        Classifica múltiplos arquivos de áudio de uma vez.

        Args:
            file_paths: Lista de caminhos para arquivos de áudio.

        Returns:
            Lista de resultados de predição.
        """
        results = []
        for path in file_paths:
            result = self.predict_file(path)
            results.append(result)
        return results
