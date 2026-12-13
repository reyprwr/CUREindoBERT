import json
import logging
import os
import tempfile
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from threading import Lock
from typing import Any

os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "huggingface"))
os.environ.pop("GITHUB_LFS_TOKEN", None)

from indobert_rcnn import IndoBERTRCNNPipeline

logger = logging.getLogger("vercel_indobert")
CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "checkpoints"
    / "indobert_rcnn_stunting_e50_warmstart.pt"
)
MAX_BODY_BYTES = 1024 * 1024
MAX_NOTES = 32
MAX_NOTE_LENGTH = 4000
MIN_CHECKPOINT_BYTES = 100_000_000
MODEL_LOCK = Lock()
MODEL: IndoBERTRCNNPipeline | None = None


class CheckpointUnavailableError(RuntimeError):
    pass


def get_model() -> IndoBERTRCNNPipeline:
    global MODEL
    with MODEL_LOCK:
        if MODEL is not None:
            return MODEL

        checkpoint = Path(os.environ.get("INDOBERT_CHECKPOINT_PATH", CHECKPOINT_PATH))
        if not checkpoint.is_file() or checkpoint.stat().st_size < MIN_CHECKPOINT_BYTES:
            raise CheckpointUnavailableError(
                "The trained checkpoint is missing or Git LFS did not provide its contents."
            )

        model = IndoBERTRCNNPipeline(checkpoint_path=str(checkpoint))
        if not model.is_trained:
            raise CheckpointUnavailableError("The checkpoint is not marked as trained.")
        MODEL = model
        return model


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send_json(405, {"error": "Use POST to request predictions."})

    def do_POST(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return
        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "Request body must be between 1 byte and 1 MiB."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must contain valid JSON."})
            return

        notes = payload.get("notes") if isinstance(payload, dict) else None
        if not isinstance(notes, list) or not 1 <= len(notes) <= MAX_NOTES:
            self._send_json(400, {"error": f"Provide between 1 and {MAX_NOTES} notes."})
            return
        if any(not isinstance(note, str) or len(note) > MAX_NOTE_LENGTH for note in notes):
            self._send_json(
                400,
                {"error": f"Each note must be text no longer than {MAX_NOTE_LENGTH} characters."},
            )
            return

        try:
            model = get_model()
        except CheckpointUnavailableError as error:
            logger.error("IndoBERT checkpoint unavailable: %s", error)
            self._send_json(503, {"error": str(error)})
            return

        with MODEL_LOCK:
            predictions = model.predict(notes, batch_size=MAX_NOTES)
        self._send_json(200, {"predictions": predictions})

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("Inference request: %s", format % args)
