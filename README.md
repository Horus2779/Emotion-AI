# 🎙️ Emotion AI — Reconhecimento de Emoções via Voz

**Projeto Integrador — Engenharia de Computação**  
Lucivaldo dos Santos Mielo Junior · Turma 12G261 · 2026.1  
Baseado no curso *"Deep Learning for Audio with Python"* — Valerio Velardo

---

## 📋 Índice

1. [Visão Geral](#visão-geral)
2. [Pré-Requisitos de Software](#pré-requisitos-de-software)
3. [Estrutura do Projeto](#estrutura-do-projeto)
4. [Instalação Passo a Passo](#instalação-passo-a-passo)
5. [Fluxo de Uso](#fluxo-de-uso)
6. [Onde Modificar a IA](#onde-modificar-a-ia)
7. [API REST — Integração com Laravel](#api-rest--integração-com-laravel)
8. [Referências](#referências)

---

## Visão Geral

Sistema de IA que reconhece emoções humanas a partir da voz, usando:
- **Librosa** para extração de características acústicas (MFCCs, espectrograma Mel)
- **TensorFlow/Keras** com arquitetura CNN-LSTM para classificação
- **RAVDESS** como dataset de treinamento
- **Flask** como API REST para integração com Laravel/PHP
- **SQLite/PostgreSQL** para persistência dos resultados

Emoções classificadas: `Alegria`, `Tristeza`, `Raiva`, `Medo`, `Aversão`, `Neutro`

---

## Pré-Requisitos de Software

### 1. 🐍 Python 3.10 ou 3.11
**Por que:** TensorFlow 2.15 requer Python 3.10 ou 3.11. Python 3.12+ ainda não é suportado.  
**Download:** https://www.python.org/downloads/  
**Verificar:** `python --version`

### 2. 💻 VSCode (Recomendado)
**Por que:** Melhor suporte a Python com a extensão oficial da Microsoft, terminal integrado,
depurador visual, e a extensão Pylance oferece autocompletar inteligente para TensorFlow e Librosa.
O PyCharm Community também funciona, mas o VSCode é mais leve e gratuito para todos os recursos.  
**Download:** https://code.visualstudio.com/  
**Extensões necessárias no VSCode:**
- Python (Microsoft)
- Pylance
- Python Debugger

### 3. 🎵 FFmpeg
**Por que:** Librosa usa FFmpeg internamente para decodificar formatos de áudio como MP3, M4A e OGG.
Sem ele, só é possível ler arquivos WAV.  
**Windows:** https://ffmpeg.org/download.html → extraia e adicione ao PATH  
**Verificar:** `ffmpeg -version`

### 4. 🗄️ PostgreSQL (Opcional — Para Produção com Laravel)
**Por que:** Para integração robusta com Laravel em produção, o PostgreSQL é mais adequado que SQLite.
Durante o desenvolvimento, o SQLite (embutido no Python) já funciona sem instalação.  
**Download:** https://www.postgresql.org/download/windows/  
**Configuração:** Crie um banco chamado `emotion_ai_db` e atualize o `.env`

> **Para o desenvolvimento inicial, você NÃO precisa do PostgreSQL.**  
> O SQLite é configurado automaticamente e não requer instalação.

### 5. 🔊 PortAudio (Para gravação pelo microfone)
**Por que:** A biblioteca `sounddevice` (Python) precisa do PortAudio para acessar o microfone.  
**Windows:** Incluído automaticamente via `pip install sounddevice`  
**Se houver erro:** Baixe o driver em https://www.portaudio.com/

### 6. 🗜️ Git (Controle de Versão)
**Por que:** Para versionar o código e baixar dependências adicionais se necessário.  
**Download:** https://git-scm.com/download/win

### 7. 📦 pip (Gerenciador de pacotes Python)
**Por que:** Instala todas as bibliotecas automaticamente via `requirements.txt`.  
**Já incluído** com Python 3.10+. Atualize com: `python -m pip install --upgrade pip`

### ⚡ Sobre GPU (Opcional mas Recomendado para Treino)
Se você tiver uma GPU NVIDIA, o TensorFlow a usa automaticamente para acelerar o treinamento
(pode reduzir de horas para minutos). Instale adicionalmente:
- **CUDA Toolkit 11.8:** https://developer.nvidia.com/cuda-11-8-0-download-archive
- **cuDNN 8.6:** https://developer.nvidia.com/cudnn
- Verifique: `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`

---

## Estrutura do Projeto

```
emotion_ai/
│
├── 📄 README.md                    ← Este arquivo
├── 📄 requirements.txt             ← Dependências Python
├── 📄 .env.example                 ← Configurações de ambiente (copie para .env)
│
├── 📁 config/
│   └── settings.py                 ← ⚙️ CONFIGURAÇÕES CENTRAIS — comece aqui
│                                      (emoções, sample rate, hiperparâmetros)
│
├── 📁 data/
│   ├── raw/
│   │   └── RAVDESS/               ← 📥 Coloque o dataset aqui após baixar
│   ├── processed/                 ← Cache de features extraídas (gerado automaticamente)
│   └── uploads/                   ← Arquivos enviados pela API (temporário)
│
├── 📁 features/
│   ├── extractor.py               ← 🎵 Extração de features com Librosa
│   │                                 (MFCCs, Mel, Chroma, ZCR, RMS...)
│   └── dataset.py                 ← 📊 Carrega o RAVDESS e prepara o dataset
│
├── 📁 models/
│   ├── model.py                   ← 🧠 ARQUITETURA DA REDE NEURAL (CNN-LSTM)
│   ├── trainer.py                 ← 🏋️ Treinamento, callbacks, avaliação
│   ├── saved/                     ← 💾 Modelo treinado salvo aqui
│   │   ├── emotion_model.keras
│   │   ├── label_encoder.pkl
│   │   └── checkpoints/
│   └── __init__.py
│
├── 📁 inference/
│   └── predict.py                 ← 🔮 Inferência: arquivo ou microfone ao vivo
│
├── 📁 api/
│   └── app.py                     ← 🌐 API REST Flask (endpoints para Laravel/PHP)
│
├── 📁 database/
│   ├── db.py                      ← 🗄️ Conexão SQLAlchemy (SQLite/PostgreSQL)
│   └── models.py                  ← 📋 Tabelas: analyses, sessions, training_runs
│
├── 📁 scripts/
│   ├── download_data.py           ← ⬇️ Baixa o dataset RAVDESS
│   ├── train.py                   ← ▶️ EXECUTE ESTE para treinar a IA
│   └── predict_demo.py            ← 🎯 Testa o modelo rapidamente
│
├── 📁 logs/
│   ├── training_history.png       ← Gráfico de acurácia/loss por época
│   ├── confusion_matrix.png       ← Matriz de confusão
│   ├── evaluation_metrics.json    ← Métricas detalhadas por emoção
│   └── tensorboard/               ← Dados para visualização no TensorBoard
│
├── 📁 tests/                      ← Testes unitários
└── 📁 notebooks/                  ← Jupyter notebooks para experimentos
```

---

## Instalação Passo a Passo

### 1. Clone ou abra o projeto no VSCode

### 2. Crie o ambiente virtual Python
```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate        # Linux/Mac
```

### 3. Instale as dependências
```bash
pip install -r requirements.txt
```

### 4. Configure o ambiente
```bash
copy .env.example .env          # Windows
cp .env.example .env            # Linux/Mac
# Edite o .env se precisar alterar configurações
```

### 5. Baixe o dataset RAVDESS
```bash
python scripts/download_data.py
# OU baixe manualmente em: https://zenodo.org/record/1188976
# Extraia em: data/raw/RAVDESS/
```

### 6. Treine o modelo
```bash
python scripts/train.py
# Aguarde o treinamento (30min–2h dependendo do hardware)
```

### 7. Inicie a API
```bash
python api/app.py
# API disponível em: http://localhost:5000
```

---

## Fluxo de Uso

```
RAVDESS (áudios WAV)
       ↓
features/extractor.py  →  MFCCs + Mel + Chroma + ZCR + RMS
       ↓
features/dataset.py    →  Divide: 70% treino | 10% val | 20% teste
       ↓
models/model.py        →  CNN-LSTM Bidirecional
       ↓
models/trainer.py      →  100 épocas + EarlyStopping + ReduceLR
       ↓
models/saved/          →  emotion_model.keras
       ↓
inference/predict.py   →  Predição (arquivo ou microfone)
       ↓
api/app.py             →  REST API → Laravel/PHP
       ↓
database/              →  SQLite/PostgreSQL
```

---

## Onde Modificar a IA

### 🎯 A IA não está reconhecendo bem? Comece por aqui:

| Problema | Arquivo | O que mudar |
|---|---|---|
| Baixa acurácia geral | `config/settings.py` | Aumente `EPOCHS` (ex: 150) |
| Overfitting (treino > val) | `config/settings.py` | Aumente `dropout_rate` (ex: 0.4) |
| Underfitting (ambos baixos) | `config/settings.py` | Aumente camadas em `conv_filters` |
| Quer mais emoções | `config/settings.py` | Adicione em `TARGET_EMOTIONS` |
| Features não capturam bem | `config/settings.py` | Ative `tonnetz: True` em `FEATURES_CONFIG` |
| Treino muito lento | `config/settings.py` | Mude `type` para `"cnn"` em `MODEL_CONFIG` |
| Dataset pequeno | `config/settings.py` | Ative `AUGMENTATION_CONFIG.enabled = True` |
| Adicionar features novas | `features/extractor.py` | Crie método `_extract_NOME()` |
| Mudar arquitetura | `models/model.py` | Edite `_build_cnn_lstm()` |

### Monitorar o treinamento em tempo real:
```bash
tensorboard --logdir logs/tensorboard
# Acesse: http://localhost:6006
```

---

## API REST — Integração com Laravel

### Exemplos de chamadas PHP/Laravel

```php
// Analisar arquivo de áudio
$response = Http::attach('audio_file', file_get_contents($path), 'audio.wav')
    ->post('http://localhost:5000/api/v1/analyze/file');

$emotion = $response->json('data.detected_emotion_pt'); // "Alegria"
$confidence = $response->json('data.confidence_pct');   // 87.3

// Listar análises com filtro
$analyses = Http::get('http://localhost:5000/api/v1/analyses', [
    'emotion' => 'angry',
    'limit' => 20,
    'from_date' => '2026-01-01T00:00:00',
]);

// Criar sessão de análise
$session = Http::post('http://localhost:5000/api/v1/sessions', [
    'label' => 'Consulta - Paciente 001',
    'metadata' => ['therapist' => 'Dr. Silva'],
]);

// Estatísticas para dashboard
$stats = Http::get('http://localhost:5000/api/v1/stats');
```

### Endpoints completos

| Método | Endpoint | Descrição |
|--------|----------|-----------|
| `GET` | `/api/v1/health` | Status da API |
| `POST` | `/api/v1/analyze/file` | Analisa arquivo de áudio |
| `POST` | `/api/v1/analyze/microphone` | Grava e analisa via microfone |
| `GET` | `/api/v1/analyses` | Lista análises (filtros: emotion, session_uuid, from_date) |
| `GET` | `/api/v1/analyses/<uuid>` | Detalha uma análise |
| `DELETE` | `/api/v1/analyses/<uuid>` | Remove análise |
| `POST` | `/api/v1/sessions` | Cria sessão |
| `GET` | `/api/v1/sessions` | Lista sessões |
| `GET` | `/api/v1/sessions/<uuid>` | Detalha sessão com análises |
| `GET` | `/api/v1/stats` | Estatísticas gerais |
| `GET` | `/api/v1/model/info` | Info do modelo carregado |

### Formato de Resposta
```json
{
  "success": true,
  "data": {
    "detected_emotion": "happy",
    "detected_emotion_pt": "Alegria",
    "confidence": 0.873,
    "confidence_pct": 87.3,
    "is_reliable": true,
    "distribution": {
      "happy":   {"probability": 0.873, "percentage": 87.3, "name_pt": "Alegria"},
      "neutral": {"probability": 0.071, "percentage": 7.1,  "name_pt": "Neutro"},
      "sad":     {"probability": 0.032, "percentage": 3.2,  "name_pt": "Tristeza"},
      "angry":   {"probability": 0.024, "percentage": 2.4,  "name_pt": "Raiva"}
    }
  }
}
```

---

## Referências

- Velardo, V. (2020). *Deep Learning for Audio with Python*. Sound of AI.
  https://www.youtube.com/c/ValerioVelardoTheSoundofAI
- Picard, R. W. (1997). *Affective Computing*. MIT Press.
- Livingstone, S. R. & Russo, F. A. (2018). The Ryerson Audio-Visual Database
  of Emotional Speech and Song (RAVDESS). *PLOS ONE*, 13(5).
- TensorFlow: https://www.tensorflow.org/
- Librosa: https://librosa.org/
