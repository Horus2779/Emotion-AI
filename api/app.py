"""
api/app.py
==========
API REST Flask para o sistema de reconhecimento de emoções.

Endpoints disponíveis para consumo via Laravel/PHP:

    POST /api/v1/analyze/file        — Analisa arquivo de áudio
    POST /api/v1/analyze/microphone  — Grava e analisa áudio ao vivo
    GET  /api/v1/analyses            — Lista análises (com filtros)
    GET  /api/v1/analyses/<uuid>     — Detalha uma análise
    DELETE /api/v1/analyses/<uuid>   — Remove uma análise

    POST /api/v1/sessions            — Cria uma nova sessão
    GET  /api/v1/sessions            — Lista sessões
    GET  /api/v1/sessions/<uuid>     — Detalha uma sessão
    GET  /api/v1/sessions/<uuid>/analyses — Análises de uma sessão

    GET  /api/v1/stats               — Estatísticas gerais
    GET  /api/v1/model/info          — Informações do modelo carregado
    GET  /api/v1/health              — Health check
"""

import uuid
import logging
import os
from datetime import datetime
from pathlib import Path
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify
from flask_cors import CORS

from config.settings import (
    API_HOST, API_PORT, API_SECRET_KEY, API_DEBUG,
    ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB, UPLOAD_DIR,
    EMOTION_PT, TARGET_EMOTIONS
)
from database.db import create_tables, get_db, check_connection
from database.models import Analysis, Session as DBSession, ModelVersion
from inference.predict import EmotionPredictor

# ── Inicialização ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = API_SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_MB * 1024 * 1024

# Habilita CORS para permitir requisições do Laravel
CORS(app, resources={
    r"/api/*": {
        "origins": "*",        # Em produção: coloque a URL do seu Laravel
        "methods": ["GET", "POST", "DELETE", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization", "X-Requested-With"]
    }
})

# Cria tabelas e carrega o predictor
create_tables()
predictor = EmotionPredictor()


# ── Helpers ───────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def success_response(data: dict, status_code: int = 200):
    return jsonify({"success": True, "data": data}), status_code


def error_response(message: str, status_code: int = 400):
    return jsonify({"success": False, "error": message}), status_code


def save_analysis_to_db(prediction: dict, source_type: str,
                         file_name: str = None, file_size: int = None,
                         session_id: int = None) -> Analysis:
    """Persiste o resultado de uma análise no banco de dados."""
    analysis = Analysis(
        analysis_uuid=str(uuid.uuid4()),
        session_id=session_id,
        source_type=source_type,
        file_name=file_name,
        file_size_bytes=file_size,
        audio_duration_seconds=prediction.get("duration_seconds"),
        detected_emotion=prediction["emotion"],
        detected_emotion_pt=prediction.get("emotion_pt"),
        confidence=prediction["confidence"],
        is_reliable=prediction.get("is_reliable", True),
        emotion_distribution=prediction["distribution"],
        processing_time_ms=prediction.get("processing_time_ms"),
        sample_rate=22050,
    )
    return analysis


# ── Health Check ──────────────────────────────────────────────────────────────

@app.route("/api/v1/health", methods=["GET"])
def health_check():
    """Verifica se a API está funcionando."""
    return success_response({
        "status": "ok",
        "model_loaded": predictor.is_ready(),
        "database": check_connection(),
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
    })


# ── Análise de Áudio ──────────────────────────────────────────────────────────

@app.route("/api/v1/analyze/file", methods=["POST"])
def analyze_file():
    """
    Analisa um arquivo de áudio enviado via multipart/form-data.

    Parâmetros (form-data):
        audio_file: Arquivo de áudio (WAV, MP3, OGG, FLAC)
        session_uuid: UUID de sessão (opcional)

    Retorno:
        JSON com emoção detectada, confiança e distribuição completa.

    Exemplo Laravel:
        $response = Http::attach('audio_file', $audioContent, 'audio.wav')
                        ->post('http://localhost:5000/api/v1/analyze/file');
    """
    if not predictor.is_ready():
        return error_response("Modelo não carregado. Execute o treinamento primeiro.", 503)

    if "audio_file" not in request.files:
        return error_response("Nenhum arquivo enviado. Use o campo 'audio_file'.")

    file = request.files["audio_file"]
    if file.filename == "":
        return error_response("Arquivo sem nome.")
    if not allowed_file(file.filename):
        return error_response(
            f"Formato não suportado. Use: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Salva arquivo temporariamente
    filename = secure_filename(f"{uuid.uuid4()}_{file.filename}")
    file_path = UPLOAD_DIR / filename
    file.save(str(file_path))
    file_size = file_path.stat().st_size

    try:
        # Executa predição
        prediction = predictor.predict_file(str(file_path))

        if "error" in prediction:
            return error_response(prediction["error"])

        # Obtém sessão se fornecida
        session_id = None
        session_uuid = request.form.get("session_uuid")
        if session_uuid:
            with get_db() as db:
                sess = db.query(DBSession).filter_by(
                    session_uuid=session_uuid).first()
                if sess:
                    session_id = sess.id

        # Salva no banco de dados
        with get_db() as db:
            analysis = save_analysis_to_db(
                prediction, "file", file.filename, file_size, session_id
            )
            db.add(analysis)
            db.flush()
            result = analysis.to_dict()
            result["prediction"] = prediction

        return success_response(result, 201)

    finally:
        # Remove arquivo temporário
        if file_path.exists():
            file_path.unlink()


@app.route("/api/v1/analyze/microphone", methods=["POST"])
def analyze_microphone():
    """
    Grava áudio do microfone e analisa a emoção.

    Parâmetros (JSON):
        duration: Duração da gravação em segundos (padrão: 5)
        session_uuid: UUID de sessão (opcional)
    """
    if not predictor.is_ready():
        return error_response("Modelo não carregado.", 503)

    data = request.get_json() or {}
    duration = min(float(data.get("duration", 5.0)), 30.0)

    prediction = predictor.predict_microphone(duration=duration)

    if "error" in prediction:
        return error_response(prediction["error"])

    with get_db() as db:
        analysis = save_analysis_to_db(prediction, "microphone")
        db.add(analysis)
        db.flush()
        result = analysis.to_dict()
        result["prediction"] = prediction

    return success_response(result, 201)


# ── Listagem e Consulta de Análises ───────────────────────────────────────────

@app.route("/api/v1/analyses", methods=["GET"])
def list_analyses():
    """
    Lista análises com suporte a filtros e paginação.

    Query params:
        emotion: Filtra por emoção (ex: ?emotion=happy)
        session_uuid: Filtra por sessão
        limit: Máximo de resultados (padrão: 50, max: 200)
        offset: Paginação
        from_date: Data inicial (ISO 8601)
        to_date: Data final (ISO 8601)
    """
    with get_db() as db:
        query = db.query(Analysis)

        # Filtros
        if emotion := request.args.get("emotion"):
            query = query.filter(Analysis.detected_emotion == emotion)

        if session_uuid := request.args.get("session_uuid"):
            sess = db.query(DBSession).filter_by(
                session_uuid=session_uuid).first()
            if sess:
                query = query.filter(Analysis.session_id == sess.id)

        if from_date := request.args.get("from_date"):
            query = query.filter(
                Analysis.created_at >= datetime.fromisoformat(from_date)
            )

        if to_date := request.args.get("to_date"):
            query = query.filter(
                Analysis.created_at <= datetime.fromisoformat(to_date)
            )

        total = query.count()
        limit = min(int(request.args.get("limit", 50)), 200)
        offset = int(request.args.get("offset", 0))

        analyses = query.order_by(Analysis.created_at.desc()) \
                        .offset(offset).limit(limit).all()

        return success_response({
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [a.to_dict() for a in analyses]
        })


@app.route("/api/v1/analyses/<string:analysis_uuid>", methods=["GET"])
def get_analysis(analysis_uuid: str):
    """Retorna os detalhes de uma análise específica."""
    with get_db() as db:
        analysis = db.query(Analysis).filter_by(
            analysis_uuid=analysis_uuid).first()
        if not analysis:
            return error_response("Análise não encontrada.", 404)
        return success_response(analysis.to_dict())


@app.route("/api/v1/analyses/<string:analysis_uuid>", methods=["DELETE"])
def delete_analysis(analysis_uuid: str):
    """Remove uma análise do banco de dados."""
    with get_db() as db:
        analysis = db.query(Analysis).filter_by(
            analysis_uuid=analysis_uuid).first()
        if not analysis:
            return error_response("Análise não encontrada.", 404)
        db.delete(analysis)
    return success_response({"message": "Análise removida com sucesso."})


# ── Sessões ───────────────────────────────────────────────────────────────────

@app.route("/api/v1/sessions", methods=["POST"])
def create_session():
    """
    Cria uma nova sessão de análise.

    Body JSON:
        label: Nome/descrição da sessão
        metadata: Dados extras (objeto JSON livre)
    """
    data = request.get_json() or {}
    with get_db() as db:
        session = DBSession(
            session_uuid=str(uuid.uuid4()),
            label=data.get("label", "Sessão sem título"),
            metadata_=data.get("metadata"),
        )
        db.add(session)
        db.flush()
        return success_response(session.to_dict(), 201)


@app.route("/api/v1/sessions", methods=["GET"])
def list_sessions():
    """Lista todas as sessões."""
    with get_db() as db:
        sessions = db.query(DBSession).order_by(
            DBSession.created_at.desc()).all()
        return success_response({"items": [s.to_dict() for s in sessions]})


@app.route("/api/v1/sessions/<string:session_uuid>", methods=["GET"])
def get_session(session_uuid: str):
    """Retorna detalhes de uma sessão."""
    with get_db() as db:
        sess = db.query(DBSession).filter_by(session_uuid=session_uuid).first()
        if not sess:
            return error_response("Sessão não encontrada.", 404)
        data = sess.to_dict()
        data["analyses"] = [a.to_dict() for a in sess.analyses]
        return success_response(data)


# ── Estatísticas ──────────────────────────────────────────────────────────────

@app.route("/api/v1/stats", methods=["GET"])
def get_stats():
    """
    Retorna estatísticas gerais do sistema.
    Útil para dashboards Laravel.
    """
    with get_db() as db:
        total_analyses = db.query(Analysis).count()
        total_sessions = db.query(DBSession).count()

        # Contagem por emoção
        from sqlalchemy import func
        emotion_counts = db.query(
            Analysis.detected_emotion,
            func.count(Analysis.id).label("count")
        ).group_by(Analysis.detected_emotion).all()

        # Média de confiança
        avg_confidence = db.query(
            func.avg(Analysis.confidence)
        ).scalar() or 0.0

        return success_response({
            "total_analyses": total_analyses,
            "total_sessions": total_sessions,
            "average_confidence": round(float(avg_confidence), 3),
            "emotions_breakdown": {
                row.detected_emotion: row.count
                for row in emotion_counts
            },
            "supported_emotions": TARGET_EMOTIONS,
            "emotions_pt": EMOTION_PT,
        })


# ── Info do Modelo ────────────────────────────────────────────────────────────

@app.route("/api/v1/model/info", methods=["GET"])
def model_info():
    """Retorna informações sobre o modelo carregado."""
    if not predictor.is_ready():
        return error_response("Modelo não carregado.", 503)

    total_params = predictor.model.count_params()
    classes = predictor.label_encoder.classes_.tolist()

    return success_response({
        "is_loaded": True,
        "total_parameters": total_params,
        "supported_emotions": classes,
        "emotions_pt": {e: EMOTION_PT.get(e, e) for e in classes},
        "input_shape": str(predictor.model.input_shape),
    })


# ── Inicialização ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from pathlib import Path
    Path("logs").mkdir(exist_ok=True)
    logger.info(f"Iniciando API em http://{API_HOST}:{API_PORT}")
    app.run(host=API_HOST, port=API_PORT, debug=API_DEBUG)
