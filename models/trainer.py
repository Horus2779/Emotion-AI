"""
models/trainer.py
==================
Gerencia o ciclo completo de treinamento da IA:
    - Configura callbacks (EarlyStopping, ReduceLR, Checkpoints)
    - Executa o treinamento
    - Avalia métricas no conjunto de teste
    - Gera relatórios e gráficos de desempenho
    - Salva o modelo treinado

ONDE MODIFICAR:
    - Parâmetros de treinamento: config/settings.py → TRAINING_CONFIG
    - Callbacks adicionais: método _build_callbacks()
    - Para usar GPU: TensorFlow detecta automaticamente; verifique
      com `tf.config.list_physical_devices('GPU')`
"""

import os
import json
import logging
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Sem display gráfico (modo servidor)

import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)

from config.settings import MODELS_DIR, LOGS_DIR, TRAINING_CONFIG
from models.model import build_model, compile_model

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Orquestra o treinamento, avaliação e salvamento do modelo.
    """

    def __init__(self):
        self.cfg = TRAINING_CONFIG
        self.model = None
        self.history = None

    # ── Callbacks ─────────────────────────────────────────────────────────

    def _build_callbacks(self) -> list:
        """
        Configura os callbacks do Keras para controle inteligente do treino.
        """
        callbacks = []

        # 1. Early Stopping: para o treino se não melhorar
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=self.cfg["early_stopping_patience"],
            restore_best_weights=True,  # Restaura o melhor checkpoint
            verbose=1,
            mode="max"
        ))

        # 2. Redução do Learning Rate quando o treino estagnar
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=self.cfg["reduce_lr_factor"],
            patience=self.cfg["reduce_lr_patience"],
            min_lr=self.cfg["min_lr"],
            verbose=1
        ))

        # 3. Checkpoint: salva o melhor modelo durante o treino
        checkpoint_path = str(MODELS_DIR / "checkpoints" / "best_model.h5")
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        callbacks.append(tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
            mode="max"
        ))

        # 4. TensorBoard: visualização do treino em tempo real
        log_dir = str(LOGS_DIR / "tensorboard")
        os.makedirs(log_dir, exist_ok=True)
        callbacks.append(tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq="epoch"
        ))

        # 5. CSV Logger: salva histórico de métricas por época
        callbacks.append(tf.keras.callbacks.CSVLogger(
            str(LOGS_DIR / "training_history.csv"),
            append=True
        ))

        return callbacks

    # ── Treinamento ───────────────────────────────────────────────────────

    def train(self, dataset: dict) -> tf.keras.Model:
        """
        Executa o treinamento completo do modelo.

        Args:
            dataset: Dicionário retornado por DatasetBuilder.build_dataset().

        Returns:
            Modelo treinado.
        """
        logger.info("=" * 60)
        logger.info("INICIANDO TREINAMENTO")
        logger.info(f"Input shape: {dataset['input_shape']}")
        logger.info(f"Classes: {dataset['class_names']}")
        logger.info(f"Épocas: {self.cfg['epochs']}")
        logger.info(f"Batch size: {self.cfg['batch_size']}")
        logger.info(f"Learning rate: {self.cfg['learning_rate']}")
        logger.info("=" * 60)
        logger.info("INICIANDO TREINAMENTO")

        # Verifica GPU
        gpus = tf.config.list_physical_devices("GPU")
        logger.info(f"GPUs disponíveis: {len(gpus)}")
        if gpus:
            logger.info(f"Usando GPU: {gpus[0].name}")

        # Constrói e compila o modelo
        self.model = build_model(
            input_shape=dataset["input_shape"],
            n_classes=dataset["n_classes"]
        )
        self.model = compile_model(self.model, self.cfg["learning_rate"])

        # Calcula pesos de classe para lidar com desequilíbrio
        class_weights = self._compute_class_weights(dataset["y_train"])

        # Treinamento
        self.history = self.model.fit(
            dataset["X_train"], dataset["y_train"],
            validation_data=(dataset["X_val"], dataset["y_val"]),
            epochs=self.cfg["epochs"],
            batch_size=self.cfg["batch_size"],
            callbacks=self._build_callbacks(),
            class_weight=class_weights,
            verbose=1
        )

        logger.info("Treinamento concluído!")
        return self.model

    def _compute_class_weights(self, y_train: np.ndarray) -> dict:
        """
        Calcula pesos inversamente proporcionais à frequência de cada classe.
        Ajuda a lidar com datasets desbalanceados (ex: mais amostras de 'angry').
        """
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train
        )
        weight_dict = dict(zip(classes, weights))
        logger.info(f"Pesos de classe: {weight_dict}")
        return weight_dict

    # ── Avaliação ─────────────────────────────────────────────────────────

    def evaluate(self, dataset: dict) -> dict:
        """
        Avalia o modelo no conjunto de teste e gera relatório completo.

        Returns:
            Dicionário com todas as métricas de desempenho.
        """
        if self.model is None:
            raise RuntimeError("Modelo não treinado. Execute train() primeiro.")

        logger.info("\n" + "=" * 60)
        logger.info("AVALIANDO MODELO NO CONJUNTO DE TESTE")
        logger.info("=" * 60)

        y_pred_proba = self.model.predict(dataset["X_test"])
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = dataset["y_test"]
        class_names = dataset["class_names"]

        # Métricas gerais
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average="macro")
        f1_weighted = f1_score(y_true, y_pred, average="weighted")

        logger.info(f"\n✅ Acurácia no teste: {accuracy:.4f} ({accuracy*100:.1f}%)")
        logger.info(f"✅ F1-Score (macro):  {f1_macro:.4f}")
        logger.info(f"✅ F1-Score (weighted): {f1_weighted:.4f}")

        # Relatório por classe
        report = classification_report(
            y_true, y_pred,
            target_names=class_names,
            output_dict=True
        )
        logger.info("\nRelatório por emoção:\n" +
                    classification_report(y_true, y_pred,
                                          target_names=class_names))

        # Gera e salva visualizações
        self._plot_training_history()
        self._plot_confusion_matrix(y_true, y_pred, class_names)

        metrics = {
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "f1_weighted": float(f1_weighted),
            "per_class": report,
        }

        # Salva métricas em JSON
        metrics_path = LOGS_DIR / "evaluation_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Métricas salvas em {metrics_path}")

        return metrics

    # ── Visualizações ─────────────────────────────────────────────────────

    def _plot_training_history(self):
        """Gera gráfico de acurácia e perda durante o treinamento."""
        if self.history is None:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Histórico de Treinamento", fontsize=14)

        # Acurácia
        axes[0].plot(self.history.history["accuracy"], label="Treino")
        axes[0].plot(self.history.history["val_accuracy"], label="Validação")
        axes[0].set_title("Acurácia por Época")
        axes[0].set_xlabel("Época")
        axes[0].set_ylabel("Acurácia")
        axes[0].legend()
        axes[0].grid(True)

        # Perda (Loss)
        axes[1].plot(self.history.history["loss"], label="Treino")
        axes[1].plot(self.history.history["val_loss"], label="Validação")
        axes[1].set_title("Perda (Loss) por Época")
        axes[1].set_xlabel("Época")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        path = LOGS_DIR / "training_history.png"
        plt.savefig(path, dpi=150)
        plt.close()
        logger.info(f"Gráfico de treino salvo em {path}")

    def _plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Gera matriz de confusão normalizada."""
        import seaborn as sns

        cm = confusion_matrix(y_true, y_pred, normalize="true")
        fig, ax = plt.subplots(figsize=(8, 7))
        sns.heatmap(
            cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names, ax=ax
        )
        ax.set_title("Matriz de Confusão (normalizada)")
        ax.set_ylabel("Emoção Real")
        ax.set_xlabel("Emoção Prevista")
        plt.tight_layout()

        path = LOGS_DIR / "confusion_matrix.png"
        plt.savefig(path, dpi=150)
        plt.close()
        logger.info(f"Matriz de confusão salva em {path}")

    # ── Persistência do Modelo ────────────────────────────────────────────

    def save_model(self, model_path=None):
        """Salva o modelo treinado em disco."""
        if self.model is None:
            raise RuntimeError("Nenhum modelo para salvar.")
        path = model_path or (MODELS_DIR / "emotion_model.h5")
        self.model.save(str(path))
        logger.info(f"Modelo salvo em {path}")

    def load_model(self, model_path=None) -> tf.keras.Model:
        """Carrega um modelo treinado do disco."""
        path = model_path or (MODELS_DIR / "emotion_model.keras")
        self.model = tf.keras.models.load_model(str(path))
        logger.info(f"Modelo carregado de {path}")
        return self.model
