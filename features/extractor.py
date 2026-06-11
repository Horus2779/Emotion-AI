"""
features/extractor.py
=====================
Extração de características acústicas dos sinais de áudio.

Este é o coração do pré-processamento: converte arquivos .wav
em vetores numéricos que a rede neural consegue processar.

Baseado na metodologia do curso "Deep Learning for Audio with Python"
de Valerio Velardo, com adição de features extras para maior precisão.

ONDE MODIFICAR:
    - Para adicionar novas features: adicione um bloco no método extract()
    - Para remover features que pioram a acurácia: ajuste FEATURES_CONFIG
      no config/settings.py (sem mexer neste arquivo)
    - Para mudar a resolução temporal: ajuste N_FFT, HOP_LENGTH, N_MELS
      no config/settings.py
"""

import numpy as np
import librosa
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from config.settings import (
    SAMPLE_RATE, MAX_DURATION, N_MFCC, N_MELS,
    HOP_LENGTH, N_FFT, FMAX, FEATURES_CONFIG,
    AUGMENTATION_CONFIG
)

logger = logging.getLogger(__name__)


class AudioFeatureExtractor:
    """
    Extrai características acústicas de arquivos de áudio usando Librosa.

    Características extraídas:
        - MFCCs (Mel-Frequency Cepstral Coefficients): capturam a forma
          do espectro de curto prazo, similares à percepção humana.
        - Deltas dos MFCCs: capturam a dinâmica temporal das MFCCs.
        - Espectrograma Mel: representação visual da energia por frequência.
        - Chroma: distribuição de energia pelos 12 semitons musicais.
        - Contraste Espectral: diferença entre picos e vales espectrais.
        - ZCR: frequência com que o sinal cruza o eixo zero.
        - RMS Energy: energia do sinal ao longo do tempo.
        - Spectral Rolloff: frequência abaixo da qual está 85% da energia.
    """

    def __init__(self):
        self.sr = SAMPLE_RATE
        self.max_duration = MAX_DURATION
        self.max_samples = int(self.sr * self.max_duration)
        self.n_mfcc = N_MFCC
        self.n_mels = N_MELS
        self.hop_length = HOP_LENGTH
        self.n_fft = N_FFT
        self.fmax = FMAX
        self.features_config = FEATURES_CONFIG

    # ── Carregamento e Pré-processamento ──────────────────────────────────

    def load_audio(self, file_path: str) -> Optional[np.ndarray]:
        """
        Carrega um arquivo de áudio com múltiplos fallbacks.
        Método 1: librosa + soundfile (rápido, para WAV padrão)
        Método 2: scipy.io.wavfile (fallback puro Python, funciona com CREMA-D)
        """
        # ── Método 1: librosa (RAVDESS e maioria dos WAVs) ────────
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                audio, sr = librosa.load(
                    file_path, sr=self.sr, mono=True,
                    duration=self.max_duration
                )
            return self._pad_or_truncate(audio)
        except Exception:
            pass

        # ── Método 2: scipy (CREMA-D e WAVs com encoding diferente) ──
        try:
            from scipy.io import wavfile
            sr_orig, data = wavfile.read(str(file_path))

            # Converte para float32 normalizado
            if data.dtype == np.int16:
                audio = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                audio = data.astype(np.float32) / 2147483648.0
            elif data.dtype == np.uint8:
                audio = (data.astype(np.float32) - 128.0) / 128.0
            else:
                audio = data.astype(np.float32)

            # Stereo → mono
            if len(audio.shape) > 1:
                audio = audio.mean(axis=1)

            # Resample se necessário (CREMA-D usa 16kHz, projeto usa 22050Hz)
            if sr_orig != self.sr:
                target_len = int(len(audio) * self.sr / sr_orig)
                audio = np.interp(
                    np.linspace(0, len(audio) - 1, target_len),
                    np.arange(len(audio)),
                    audio
                ).astype(np.float32)

            # Limita duração máxima
            max_samples = int(self.sr * self.max_duration)
            if len(audio) > max_samples:
                audio = audio[:max_samples]

            return self._pad_or_truncate(audio)

        except Exception as e:
            logger.error(f"Erro ao carregar áudio {file_path}: {e}")
            return None

    def _pad_or_truncate(self, audio: np.ndarray) -> np.ndarray:
        """Garante que todos os áudios tenham o mesmo comprimento."""
        if len(audio) > self.max_samples:
            return audio[:self.max_samples]
        elif len(audio) < self.max_samples:
            padding = self.max_samples - len(audio)
            return np.pad(audio, (0, padding), mode="constant")
        return audio

    # ── Extração de Features Individuais ─────────────────────────────────

    def _extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """
        MFCCs: representam o envelope espectral do sinal,
        capturando as características do trato vocal.
        """
        mfcc = librosa.feature.mfcc(
            y=audio, sr=self.sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fmax=self.fmax
        )
        return mfcc  # shape: (n_mfcc, time_frames)

    def _extract_mfcc_delta(self, mfcc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Deltas e Delta-deltas dos MFCCs.
        Capturam como os MFCCs mudam ao longo do tempo (dinâmica vocal).
        """
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        return delta, delta2

    def _extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Espectrograma Mel: representação de frequência-tempo na escala Mel,
        que aproxima a percepção auditiva humana.
        """
        mel = librosa.feature.melspectrogram(
            y=audio, sr=self.sr,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fmax=self.fmax
        )
        return librosa.power_to_db(mel, ref=np.max)  # Converte para dB

    def _extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """
        Chroma: energia distribuída pelos 12 semitons.
        Captura padrões harmônicos e de altura (pitch).
        """
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return chroma  # shape: (12, time_frames)

    def _extract_spectral_contrast(self, audio: np.ndarray) -> np.ndarray:
        """
        Contraste espectral: diferença entre picos e vales do espectro.
        Raiva tende a ter alto contraste; tristeza, baixo contraste.
        """
        contrast = librosa.feature.spectral_contrast(
            y=audio, sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return contrast  # shape: (7, time_frames)

    def _extract_zcr(self, audio: np.ndarray) -> np.ndarray:
        """
        Zero Crossing Rate: taxa de cruzamentos do sinal pelo eixo zero.
        Alta ZCR → sons fricativos (medo, excitação).
        Baixa ZCR → sons vocálicos e nasais.
        """
        zcr = librosa.feature.zero_crossing_rate(
            audio, hop_length=self.hop_length
        )
        return zcr  # shape: (1, time_frames)

    def _extract_rms(self, audio: np.ndarray) -> np.ndarray:
        """
        RMS Energy: energia do sinal por janela de tempo.
        Alta energia → raiva, alegria intensa.
        Baixa energia → tristeza, calma.
        """
        rms = librosa.feature.rms(
            y=audio, hop_length=self.hop_length
        )
        return rms  # shape: (1, time_frames)

    def _extract_spectral_rolloff(self, audio: np.ndarray) -> np.ndarray:
        """
        Rolloff espectral: frequência abaixo da qual está 85% da energia.
        Diferencia entre sons brilhantes (agudos) e opacos (graves).
        """
        rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sr,
            hop_length=self.hop_length
        )
        return rolloff  # shape: (1, time_frames)

    def _extract_tonnetz(self, audio: np.ndarray) -> np.ndarray:
        """
        Tonnetz: representação no espaço tonal.
        Captura relações harmônicas avançadas.
        """
        harmonic = librosa.effects.harmonic(audio)
        tonnetz = librosa.feature.tonnetz(y=harmonic, sr=self.sr)
        return tonnetz  # shape: (6, time_frames)

    # ── Método Principal de Extração ──────────────────────────────────────

    def extract(self, file_path: str,
                augment: bool = False) -> Optional[np.ndarray]:
        """
        Extrai todas as features configuradas de um arquivo de áudio.

        Args:
            file_path: Caminho para o arquivo de áudio.
            augment: Se True, aplica data augmentation ao áudio.

        Returns:
            Array 2D numpy com as features empilhadas, shape (n_features, time).
            Retorna None se o arquivo não puder ser processado.
        """
        audio = self.load_audio(file_path)
        if audio is None:
            return None

        if augment and AUGMENTATION_CONFIG["enabled"]:
            audio = self._apply_augmentation(audio)

        return self._compute_features(audio)

    def extract_from_array(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """
        Extrai features diretamente de um array numpy (gravação ao vivo).

        Args:
            audio: Array numpy com o sinal de áudio no sample rate configurado.

        Returns:
            Array 2D com as features.
        """
        audio = self._pad_or_truncate(audio)
        return self._compute_features(audio)

    def _compute_features(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """Computa e empilha todas as features ativas."""
        feature_list = []
        cfg = self.features_config

        try:
            # MFCCs
            if cfg.get("mfcc", True):
                mfcc = self._extract_mfcc(audio)
                feature_list.append(mfcc)

                # Deltas dos MFCCs
                if cfg.get("mfcc_delta", True):
                    delta, delta2 = self._extract_mfcc_delta(mfcc)
                    if cfg.get("mfcc_delta", True):
                        feature_list.append(delta)
                    if cfg.get("mfcc_delta2", True):
                        feature_list.append(delta2)

            # Espectrograma Mel
            if cfg.get("mel_spectrogram", True):
                mel = self._extract_mel_spectrogram(audio)
                feature_list.append(mel)

            # Chroma
            if cfg.get("chroma", True):
                chroma = self._extract_chroma(audio)
                feature_list.append(chroma)

            # Contraste Espectral
            if cfg.get("spectral_contrast", True):
                contrast = self._extract_spectral_contrast(audio)
                feature_list.append(contrast)

            # ZCR
            if cfg.get("zcr", True):
                zcr = self._extract_zcr(audio)
                feature_list.append(zcr)

            # RMS
            if cfg.get("rms", True):
                rms = self._extract_rms(audio)
                feature_list.append(rms)

            # Spectral Rolloff
            if cfg.get("spectral_rolloff", True):
                rolloff = self._extract_spectral_rolloff(audio)
                feature_list.append(rolloff)

            # Tonnetz
            if cfg.get("tonnetz", False):
                tonnetz = self._extract_tonnetz(audio)
                feature_list.append(tonnetz)

            if not feature_list:
                logger.error("Nenhuma feature habilitada em FEATURES_CONFIG.")
                return None

            # Garante que todos os arrays têm o mesmo número de frames
            min_frames = min(f.shape[-1] for f in feature_list)
            feature_list = [f[..., :min_frames] for f in feature_list]

            # Empilha todas as features em um único array 2D
            features = np.vstack(feature_list)  # shape: (n_features, time_frames)
            return features

        except Exception as e:
            logger.error(f"Erro ao computar features: {e}")
            return None

    # ── Data Augmentation ─────────────────────────────────────────────────

    def _apply_augmentation(self, audio: np.ndarray) -> np.ndarray:
        """
        Aplica técnicas de data augmentation para enriquecer o dataset.
        Cada técnica é aplicada com probabilidade de 50%.
        """
        aug_cfg = AUGMENTATION_CONFIG

        # 1. Ruído gaussiano (simula ambiente ruidoso)
        if np.random.random() < 0.5:
            noise = np.random.normal(0, aug_cfg["noise_factor"], audio.shape)
            audio = audio + noise

        # 2. Time stretching (acelera ou desacelera a fala)
        if np.random.random() < 0.5:
            rate = np.random.uniform(*aug_cfg["time_stretch"])
            audio = librosa.effects.time_stretch(audio, rate=rate)
            audio = self._pad_or_truncate(audio)

        # 3. Pitch shifting (voz mais aguda ou mais grave)
        if np.random.random() < 0.5:
            n_steps = np.random.randint(*aug_cfg["pitch_shift"])
            audio = librosa.effects.pitch_shift(audio, sr=self.sr,
                                                n_steps=float(n_steps))

        # 4. Deslocamento temporal (shift)
        if np.random.random() < 0.5:
            shift_max = int(len(audio) * aug_cfg["shift_max"])
            shift = np.random.randint(-shift_max, shift_max)
            audio = np.roll(audio, shift)

        return audio.astype(np.float32)

    # ── Geração de Espectrograma para Visualização ────────────────────────

    def get_spectrogram_image(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Gera dados do espectrograma Mel para visualização na API.

        Returns:
            Dicionário com os dados do espectrograma para plotagem.
        """
        audio = self.load_audio(file_path)
        if audio is None:
            return None

        mel = self._extract_mel_spectrogram(audio)
        times = librosa.times_like(mel, sr=self.sr, hop_length=self.hop_length)
        freqs = librosa.mel_frequencies(n_mels=self.n_mels, fmax=self.fmax)

        return {
            "spectrogram": mel.tolist(),
            "times": times.tolist(),
            "frequencies": freqs.tolist(),
            "duration": len(audio) / self.sr,
        }
