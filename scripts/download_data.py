"""
scripts/download_data.py
=========================
Script para baixar o dataset RAVDESS automaticamente.

O RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
é um dataset acadêmico público com atores expressando 8 emoções.

Execute:
    python scripts/download_data.py

O dataset (~2.4GB) será baixado e extraído em data/raw/RAVDESS/
"""

import sys
import os
import zipfile
import logging
import requests
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── URLs do Dataset RAVDESS ───────────────────────────────────────────────────
# O RAVDESS é distribuído por ator em arquivos ZIP separados.
# Fonte: https://zenodo.org/record/1188976
RAVDESS_ACTOR_URLS = [
    f"https://zenodo.org/record/1188976/files/Audio_Speech_Actors_{i:02d}-{i+3:02d}.zip"
    for i in range(1, 25, 4)
]

# URL do arquivo completo (requer Zenodo account para download direto)
RAVDESS_FULL_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"


def download_file(url: str, dest_path: Path):
    """Baixa um arquivo com barra de progresso."""
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 8192

    with open(dest_path, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True,
        desc=dest_path.name
    ) as bar:
        for chunk in response.iter_content(block_size):
            f.write(chunk)
            bar.update(len(chunk))


def extract_zip(zip_path: Path, dest_dir: Path):
    """Extrai um arquivo ZIP mantendo a estrutura de pastas."""
    logger.info(f"Extraindo {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    zip_path.unlink()  # Remove o ZIP após extração
    logger.info(f"Extração concluída: {dest_dir}")


def download_ravdess():
    """
    Baixa o dataset RAVDESS do Zenodo.

    Se o download automático falhar (Zenodo pode exigir conta),
    as instruções manuais são exibidas.
    """
    raw_dir = Path("data/raw")
    ravdess_dir = raw_dir / "RAVDESS"
    ravdess_dir.mkdir(parents=True, exist_ok=True)

    # Verifica se já existe
    existing = list(ravdess_dir.rglob("*.wav"))
    if existing:
        logger.info(f"RAVDESS já existe com {len(existing)} arquivos WAV. Pulando download.")
        return

    logger.info("Baixando dataset RAVDESS...")
    logger.info("Tamanho aproximado: 2.4GB")
    logger.info("Isso pode demorar dependendo da sua conexão.\n")

    try:
        zip_path = raw_dir / "RAVDESS.zip"
        download_file(RAVDESS_FULL_URL, zip_path)
        extract_zip(zip_path, ravdess_dir)
        logger.info(f"✅ RAVDESS baixado com sucesso em {ravdess_dir}")

    except Exception as e:
        logger.error(f"Falha no download automático: {e}")
        print("\n" + "="*60)
        print("📥 DOWNLOAD MANUAL NECESSÁRIO")
        print("="*60)
        print("\n1. Acesse: https://zenodo.org/record/1188976")
        print("2. Clique em 'Audio_Speech_Actors_01-24.zip'")
        print("3. Crie uma conta gratuita no Zenodo se solicitado")
        print("4. Extraia o arquivo em: data/raw/RAVDESS/")
        print("\nA estrutura esperada é:")
        print("  data/raw/RAVDESS/")
        print("  ├── Actor_01/")
        print("  │   ├── 03-01-01-01-01-01-01.wav")
        print("  │   └── ...")
        print("  ├── Actor_02/")
        print("  └── ...")
        print("\nAlternativamente, use o CREMA-D:")
        print("  https://github.com/CheyneyComputerScience/CREMA-D")
        print("="*60)


def verify_dataset():
    """Verifica a integridade do dataset baixado."""
    ravdess_dir = Path("data/raw/RAVDESS")
    wav_files = list(ravdess_dir.rglob("*.wav"))

    if not wav_files:
        logger.error("❌ Nenhum arquivo WAV encontrado.")
        return False

    logger.info(f"✅ {len(wav_files)} arquivos WAV encontrados.")

    # Verifica atores esperados
    actors = set(f.parent.name for f in wav_files)
    logger.info(f"   Atores encontrados: {sorted(actors)}")

    # Verifica emoções
    emotions_found = set()
    from config.settings import EMOTIONS
    for f in wav_files:
        parts = f.stem.split("-")
        if len(parts) >= 3:
            code = parts[2]
            if code in EMOTIONS:
                emotions_found.add(EMOTIONS[code])

    logger.info(f"   Emoções encontradas: {sorted(emotions_found)}")
    return True


if __name__ == "__main__":
    download_ravdess()
    verify_dataset()
