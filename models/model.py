"""
models/model.py
===============
Arquitetura da rede neural para reconhecimento de emoções.

ARQUITETURA PRINCIPAL: CNN-LSTM Híbrida
    1. Camadas CNN: extraem padrões locais nas features (como bordas
       e texturas em imagens, aqui aplicadas ao espectrograma).
    2. Camadas LSTM: capturam a dependência temporal da fala ao longo
       do tempo (como a melodia e o ritmo mudam).
    3. Camadas Dense: classificam a emoção com base nos padrões aprendidos.

ONDE MODIFICAR:
    - Para mudar a arquitetura: altere MODEL_CONFIG em config/settings.py
      sem precisar editar este arquivo.
    - Para adicionar camadas manualmente: modifique _build_cnn_lstm().
    - Se o modelo está overfitting: aumente dropout_rate.
    - Se o modelo está underfitting: adicione mais camadas/unidades.
    - Se o treinamento é lento: reduza conv_filters ou lstm_units.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import logging
from typing import Tuple

from config.settings import MODEL_CONFIG

logger = logging.getLogger(__name__)


def build_model(input_shape: Tuple, n_classes: int) -> tf.keras.Model:
    """
    Constrói e compila o modelo de reconhecimento de emoções.

    Args:
        input_shape: Dimensões da entrada (n_features, time_frames, 1).
        n_classes: Número de emoções a classificar.

    Returns:
        Modelo Keras compilado, pronto para treinamento.
    """
    model_type = MODEL_CONFIG.get("type", "cnn_lstm")
    logger.info(f"Construindo modelo tipo: {model_type}")

    if model_type == "cnn_lstm":
        model = _build_cnn_lstm(input_shape, n_classes)
    elif model_type == "cnn":
        model = _build_cnn(input_shape, n_classes)
    elif model_type == "lstm":
        model = _build_lstm(input_shape, n_classes)
    else:
        model = _build_dense(input_shape, n_classes)

    model.summary(print_fn=logger.info)
    return model


def _build_cnn_lstm(input_shape: Tuple, n_classes: int) -> tf.keras.Model:
    """
    Arquitetura CNN-LSTM híbrida — melhor para emoções em fala.

    CNN: processa as features como um mapa 2D (features × tempo),
    detectando padrões locais. LSTM: processa a sequência temporal
    das features comprimidas pela CNN.
    """
    cfg = MODEL_CONFIG
    conv_filters = cfg.get("conv_filters", [64, 128, 256])
    lstm_units = cfg.get("lstm_units", 128)
    dense_units = cfg.get("dense_units", [256, 128])
    dropout_rate = cfg.get("dropout_rate", 0.3)
    use_bn = cfg.get("batch_normalization", True)
    l2 = cfg.get("l2_regularization", 1e-4)

    inputs = layers.Input(shape=input_shape, name="audio_features")
    x = inputs

    # ── Bloco CNN: extração de padrões espaciais ──────────────
    for i, filters in enumerate(conv_filters):
        x = layers.Conv2D(
            filters=filters,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            kernel_regularizer=regularizers.l2(l2),
            name=f"conv2d_{i+1}"
        )(x)
        if use_bn:
            x = layers.BatchNormalization(name=f"bn_conv_{i+1}")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_{i+1}")(x)
        x = layers.Dropout(dropout_rate * 0.5, name=f"drop_conv_{i+1}")(x)

    # ── Reshape para sequência temporal (para a LSTM) ─────────
    # (batch, features_reduzidas, tempo_reduzido, canais) → (batch, tempo, features)
    freq_dim = x.shape[1]
    time_dim = x.shape[2]
    channels_dim = x.shape[3]

    x = layers.Reshape(
        target_shape=(time_dim, freq_dim * channels_dim),
        name="reshape_for_lstm"
    )(x)

    # ── Bloco LSTM: captura dependências temporais ────────────
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True,
                    kernel_regularizer=regularizers.l2(l2)),
        name="bilstm_1"
    )(x)
    if use_bn:
        x = layers.BatchNormalization(name="bn_lstm_1")(x)
    x = layers.Dropout(dropout_rate, name="drop_lstm_1")(x)

    x = layers.Bidirectional(
        layers.LSTM(lstm_units // 2,
                    kernel_regularizer=regularizers.l2(l2)),
        name="bilstm_2"
    )(x)
    if use_bn:
        x = layers.BatchNormalization(name="bn_lstm_2")(x)
    x = layers.Dropout(dropout_rate, name="drop_lstm_2")(x)

    # ── Bloco Dense: classificação ────────────────────────────
    for i, units in enumerate(dense_units):
        x = layers.Dense(
            units, activation="relu",
            kernel_regularizer=regularizers.l2(l2),
            name=f"dense_{i+1}"
        )(x)
        if use_bn:
            x = layers.BatchNormalization(name=f"bn_dense_{i+1}")(x)
        x = layers.Dropout(dropout_rate, name=f"drop_dense_{i+1}")(x)

    # ── Saída ─────────────────────────────────────────────────
    outputs = layers.Dense(
        n_classes, activation="softmax", name="emotion_output"
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs,
                         name="EmotionRecognizer_CNN_LSTM")
    return model


def _build_cnn(input_shape: Tuple, n_classes: int) -> tf.keras.Model:
    """
    Arquitetura CNN pura — mais rápida para treinar, menos precisa em sequências.
    Use se CNN-LSTM for lenta demais para seu hardware.
    """
    cfg = MODEL_CONFIG
    conv_filters = cfg.get("conv_filters", [64, 128, 256])
    dense_units = cfg.get("dense_units", [256, 128])
    dropout_rate = cfg.get("dropout_rate", 0.3)
    l2 = cfg.get("l2_regularization", 1e-4)

    inputs = layers.Input(shape=input_shape, name="audio_features")
    x = inputs

    for i, filters in enumerate(conv_filters):
        x = layers.Conv2D(
            filters, kernel_size=(3, 3), padding="same",
            activation="relu", kernel_regularizer=regularizers.l2(l2)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(dropout_rate * 0.5)(x)

    x = layers.GlobalAveragePooling2D()(x)

    for units in dense_units:
        x = layers.Dense(units, activation="relu",
                         kernel_regularizer=regularizers.l2(l2))(x)
        x = layers.Dropout(dropout_rate)(x)

    x_out = layers.Dense(n_classes, name="emotion_output")(x)
    outputs = layers.Activation("softmax", dtype="float32", name="softmax_out")(x_out)
    return models.Model(inputs=inputs, outputs=outputs, name="EmotionRecognizer_CNN")


def _build_lstm(input_shape: Tuple, n_classes: int) -> tf.keras.Model:
    """
    Arquitetura LSTM pura — boa para capturar padrões temporais longos.
    """
    cfg = MODEL_CONFIG
    lstm_units = cfg.get("lstm_units", 128)
    dense_units = cfg.get("dense_units", [256, 128])
    dropout_rate = cfg.get("dropout_rate", 0.3)

    # Flatten dimensão de features para LSTM
    flat_shape = (input_shape[1], input_shape[0] * input_shape[2])

    inputs = layers.Input(shape=input_shape)
    x = layers.Reshape(target_shape=flat_shape)(inputs)
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True))(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Bidirectional(layers.LSTM(lstm_units // 2))(x)
    x = layers.Dropout(dropout_rate)(x)

    for units in dense_units:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="EmotionRecognizer_LSTM")


def _build_dense(input_shape: Tuple, n_classes: int) -> tf.keras.Model:
    """
    Arquitetura Dense simples — use apenas para baseline rápido.
    Geralmente menos precisa que CNN ou LSTM.
    """
    cfg = MODEL_CONFIG
    dense_units = cfg.get("dense_units", [256, 128])
    dropout_rate = cfg.get("dropout_rate", 0.3)

    inputs = layers.Input(shape=input_shape)
    x = layers.Flatten()(inputs)

    for units in dense_units:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="EmotionRecognizer_Dense")


def compile_model(model: tf.keras.Model,
                  learning_rate: float) -> tf.keras.Model:
    """
    Compila o modelo com otimizador, função de perda e métricas.

    Args:
        model: Modelo Keras não compilado.
        learning_rate: Taxa de aprendizado inicial.

    Returns:
        Modelo compilado.
    """
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate,
        clipnorm=1.0  # Gradient clipping para estabilidade
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_acc"),
        ]
    )
    return model
