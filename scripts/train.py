"""
scripts/train.py
=================
Script principal de treinamento da IA.

Execute com:
    python scripts/train.py
    python scripts/train.py --no-augment   (sem data augmentation)
    python scripts/train.py --no-cache     (reextrai features do zero)

Saída:
    models/saved/emotion_model.keras  — Modelo treinado
    models/saved/label_encoder.pkl    — Codificador de rótulos
    logs/training_history.png         — Gráfico de treino
    logs/confusion_matrix.png         — Matriz de confusão
    logs/evaluation_metrics.json      — Métricas detalhadas
"""

import sys
import os

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
import uuid
import logging
import argparse
from datetime import datetime
from pathlib import Path

# Adiciona o diretório raiz ao path para imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import TRAINING_CONFIG, MODEL_CONFIG, FEATURES_CONFIG
from features.dataset import DatasetBuilder
from models.trainer import ModelTrainer
from database.db import create_tables, get_db
from database.models import TrainingRun

# Configura logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main(augment: bool = True, use_cache: bool = True):
    """Executa o pipeline completo de treinamento."""
    run_uuid = str(uuid.uuid4())
    start_time = datetime.utcnow()

    logger.info("=" * 70)
    logger.info("🎯 EMOTION AI - TREINAMENTO INICIADO")
    logger.info(f"Run ID: {run_uuid}")
    logger.info(f"Configuração: augmentation={augment}, cache={use_cache}")
    logger.info("=" * 70)

    # Registra o início do treino no banco
    create_tables()
    training_run = TrainingRun(
        run_uuid=run_uuid,
        status="running",
        training_config=TRAINING_CONFIG,
        model_config=MODEL_CONFIG,
        features_config={k: v for k, v in FEATURES_CONFIG.items()},
        augmentation_enabled=augment,
        started_at=start_time,
    )

    with get_db() as db:
        db.add(training_run)
        db.flush()
        run_id = training_run.id

    try:
        # ── 1. Construção do Dataset ──────────────────────────────────
        logger.info("\n📂 ETAPA 1/3: Preparando dataset...")
        builder = DatasetBuilder()
        dataset = builder.build_dataset(augment=augment, use_cache=use_cache)

        # ── 2. Treinamento ────────────────────────────────────────────
        logger.info("\n🧠 ETAPA 2/3: Treinando modelo...")
        trainer = ModelTrainer()
        trainer.train(dataset)

        # ── 3. Avaliação ──────────────────────────────────────────────
        logger.info("\n📊 ETAPA 3/3: Avaliando modelo...")
        metrics = trainer.evaluate(dataset)

        # Salva modelo
        trainer.save_model()

        # Atualiza registro no banco
        finish_time = datetime.utcnow()
        duration_min = (finish_time - start_time).total_seconds() / 60

        with get_db() as db:
            run = db.query(TrainingRun).filter_by(id=run_id).first()
            if run:
                run.status = "completed"
                run.final_accuracy = metrics["accuracy"]
                run.f1_score = metrics["f1_macro"]
                run.epochs_completed = len(trainer.history.history["loss"])
                run.training_samples = len(dataset["X_train"])
                run.finished_at = finish_time
                run.duration_minutes = duration_min

        logger.info("\n" + "=" * 70)
        logger.info("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
        logger.info(f"   Acurácia no teste : {metrics['accuracy']*100:.1f}%")
        logger.info(f"   F1-Score (macro)  : {metrics['f1_macro']:.4f}")
        logger.info(f"   Duração total     : {duration_min:.1f} minutos")
        logger.info("=" * 70)
        logger.info("\nPróximos passos:")
        logger.info("  1. Inicie a API: python api/app.py")
        logger.info("  2. Acesse: http://localhost:5000/api/v1/health")
        logger.info("  3. TensorBoard: tensorboard --logdir logs/tensorboard")

    except Exception as e:
        logger.error(f"❌ Falha no treinamento: {e}", exc_info=True)
        with get_db() as db:
            run = db.query(TrainingRun).filter_by(id=run_id).first()
            if run:
                run.status = "failed"
                run.error_message = str(e)
                run.finished_at = datetime.utcnow()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina o modelo de emoções.")
    parser.add_argument("--no-augment", action="store_true",
                        help="Desativa data augmentation")
    parser.add_argument("--no-cache", action="store_true",
                        help="Reextrai todas as features do zero")
    args = parser.parse_args()

    main(augment=not args.no_augment, use_cache=not args.no_cache)
