"""
scripts/predict_demo.py
========================
Script de demonstração rápida: testa o modelo com um arquivo de áudio.

Execute:
    python scripts/predict_demo.py caminho/para/audio.wav
    python scripts/predict_demo.py  (usa microfone por 5 segundos)
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.WARNING)

from inference.predict import EmotionPredictor
from config.settings import EMOTION_PT


def print_result(result: dict):
    """Exibe o resultado de forma legível no terminal."""
    if "error" in result:
        print(f"\n❌ Erro: {result['error']}")
        return

    print("\n" + "═" * 50)
    print("🎙️  RESULTADO DA ANÁLISE EMOCIONAL")
    print("═" * 50)
    print(f"  Emoção detectada : {result['emotion_pt']} ({result['emotion']})")
    print(f"  Confiança        : {result['confidence_pct']}%")
    print(f"  Confiável        : {'✅ Sim' if result['is_reliable'] else '⚠️  Baixa confiança'}")

    if "processing_time_ms" in result:
        print(f"  Tempo            : {result['processing_time_ms']} ms")

    print("\n  Distribuição completa:")
    for emotion, info in sorted(
        result["distribution"].items(),
        key=lambda x: x[1]["probability"], reverse=True
    ):
        bar = "█" * int(info["percentage"] / 5)
        print(f"  {info['name_pt']:12s} {bar:20s} {info['percentage']:5.1f}%")

    print("═" * 50)


def main():
    predictor = EmotionPredictor()

    if not predictor.is_ready():
        print("\n❌ Modelo não encontrado.")
        print("   Execute primeiro: python scripts/train.py")
        sys.exit(1)

    if len(sys.argv) > 1:
        # Modo arquivo
        file_path = sys.argv[1]
        if not Path(file_path).exists():
            print(f"❌ Arquivo não encontrado: {file_path}")
            sys.exit(1)
        print(f"\nAnalisando arquivo: {file_path}")
        result = predictor.predict_file(file_path)
    else:
        # Modo microfone
        print("\n🎤 Gravando 5 segundos de áudio...")
        print("   Fale algo agora!")
        result = predictor.predict_microphone(duration=5.0)

    print_result(result)

    # Salva resultado em JSON
    output_path = Path("logs/last_prediction.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n  Resultado salvo em: {output_path}")


if __name__ == "__main__":
    main()
