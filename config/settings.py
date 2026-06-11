"""
config/settings.py
==================
Configurações centrais do projeto.
Modifique aqui para ajustar parâmetros globais sem precisar
alterar os arquivos de lógica.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Carrega variáveis do arquivo .env
load_dotenv()

# ── Diretórios Base ──────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "saved"
LOGS_DIR = BASE_DIR / "logs"
UPLOAD_DIR = DATA_DIR / "uploads"

# Garante que os diretórios existem
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, UPLOAD_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Emoções Suportadas ───────────────────────────────────────
# Modifique esta lista para adicionar/remover emoções.
# Os rótulos devem corresponder ao que o dataset usa.
EMOTIONS = {
    # Código RAVDESS → nome exibido
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# ── Emoções que o modelo vai classificar ────────────────────
# Você pode reduzir a lista para um subconjunto das emoções.
# Exemplo: ["happy", "sad", "angry", "fearful", "disgust"]
TARGET_EMOTIONS = ["happy", "sad", "angry", "fearful", "disgust", "neutral"]

# Nomes em português para exibição
EMOTION_PT = {
    "happy":    "Alegria",
    "sad":      "Tristeza",
    "angry":    "Raiva",
    "fearful":  "Medo",
    "disgust":  "Aversão",
    "neutral":  "Neutro",
    "calm":     "Calma",
    "surprised":"Surpresa",
}

# ── Processamento de Áudio ───────────────────────────────────
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 22050))   # Hz
MAX_DURATION = float(os.getenv("MAX_AUDIO_DURATION", 10.0))  # segundos
N_MFCC = 20          # Número de coeficientes MFCC
N_MELS = 64        # Número de bandas Mel
HOP_LENGTH = 512     # Passo entre frames
N_FFT = 2048         # Tamanho da janela FFT
FMAX = 8000          # Frequência máxima (Hz)

# ── Feature Engineering ──────────────────────────────────────
# Controla quais features são extraídas e usadas no modelo.
# Mude para False para desativar uma feature específica.
FEATURES_CONFIG = {
    "mfcc":         True,   # Mel-Frequency Cepstral Coefficients
    "mfcc_delta":   True,   # Derivada dos MFCCs (variação temporal)
    "mfcc_delta2":  True,   # Segunda derivada dos MFCCs
    "mel_spectrogram": True, # Espectrograma Mel
    "chroma":       True,   # Energia por semiton (perfil harmônico)
    "spectral_contrast": True, # Contraste espectral
    "zcr":          True,   # Taxa de cruzamento por zero
    "rms":          True,   # Energia RMS
    "spectral_rolloff": True, # Rolloff espectral
    "tonnetz":      False,  # Tonnetz (pesado, ative se quiser mais features)
}

# ── Arquitetura da Rede Neural ───────────────────────────────
# Modifique aqui para experimentar arquiteturas diferentes.
MODEL_CONFIG = {
    "type": "cnn_lstm",          # "dense", "cnn", "lstm", "cnn_lstm"
    "conv_filters": [32, 64, 64],
    "lstm_units": 64,
    "dense_units": [128, 64],
    "dropout_rate": 0.40,
    "l2_regularization": 2e-4,
    "batch_normalization": True,
}

# ── Hiperparâmetros de Treinamento ───────────────────────────
# ONDE AJUSTAR se a IA não estiver aprendendo bem:
TRAINING_CONFIG = {
    "epochs": int(os.getenv("EPOCHS", 300)),
    "batch_size": int(os.getenv("BATCH_SIZE", 16)),
    "learning_rate": float(os.getenv("LEARNING_RATE", 0.005)),
    "test_size": float(os.getenv("TEST_SIZE", 0.2)),
    "validation_size": float(os.getenv("VALIDATION_SIZE", 0.1)),
    "early_stopping_patience": 30,   # Para se não melhorar após N épocas
    "reduce_lr_patience": 10,         # Reduz LR se não melhorar após N épocas
    "reduce_lr_factor": 0.5,         # Fator de redução do learning rate
    "min_lr": 1e-7,                  # Learning rate mínimo
}

# ── Data Augmentation ────────────────────────────────────────
# Técnicas para aumentar artificialmente o dataset de treino.
AUGMENTATION_CONFIG = {
    "enabled": True,
    "noise_factor": 0.008,   # Ruído gaussiano adicionado ao áudio
    "time_stretch": [0.85, 1.15],  # Range de velocidade
    "pitch_shift": [-3, 3],  # Semitons (positivo = mais agudo)
    "shift_max": 0.2,        # Deslocamento temporal máximo (fração)
}

# ── Caminhos dos Artefatos do Modelo ────────────────────────
MODEL_PATH = MODELS_DIR / "emotion_model.h5"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
FEATURES_SHAPE_PATH = MODELS_DIR / "features_shape.pkl"

# ── Banco de Dados ───────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/emotion_ai.db")

# ── API ──────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 5000))
API_SECRET_KEY = os.getenv("API_SECRET_KEY", "dev-secret-key")
API_DEBUG = os.getenv("API_DEBUG", "True").lower() == "true"

# Extensões de arquivo aceitas na API
ALLOWED_EXTENSIONS = {"wav", "mp3", "ogg", "flac", "m4a"}
MAX_FILE_SIZE_MB = 50
