import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from api import predict
from indobert_rcnn import AutoConfig, AutoModel, IndoBERTRCNNModel


class FakeModel:
    def predict(self, notes, batch_size):
        return [
            {"label_description": f"label-{index}", "confidence": 0.75}
            for index, _ in enumerate(notes)
        ]


class VercelInferenceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), predict.handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/api/predict"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post(self, payload):
        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            response = urlopen(request)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read())

    def test_returns_predictions_for_valid_notes(self):
        with patch.object(predict, "get_model", return_value=FakeModel()) as get_model:
            status, body = self.post({"notes": ["contoh catatan", "catatan kedua"]})

        self.assertEqual(status, 200)
        self.assertEqual(len(body["predictions"]), 2)
        self.assertEqual(body["predictions"][0]["label_description"], "label-0")
        get_model.assert_called_once_with()

    def test_rejects_more_than_one_batch_before_loading_model(self):
        with patch.object(predict, "get_model") as get_model:
            status, body = self.post({"notes": ["catatan"] * 33})

        self.assertEqual(status, 400)
        self.assertIn("32", body["error"])
        get_model.assert_not_called()

    def test_reports_missing_checkpoint_without_returning_fake_predictions(self):
        with patch.object(
            predict,
            "get_model",
            side_effect=predict.CheckpointUnavailableError("checkpoint unavailable"),
        ):
            status, body = self.post({"notes": ["contoh catatan"]})

        self.assertEqual(status, 503)
        self.assertEqual(body["error"], "checkpoint unavailable")

    def test_checkpoint_model_initialization_skips_pretrained_weights(self):
        config = object()
        bert = SimpleNamespace(config=SimpleNamespace(hidden_size=768))
        with (
            patch.object(AutoConfig, "from_pretrained", return_value=config) as load_config,
            patch.object(AutoModel, "from_config", return_value=bert) as initialize_model,
            patch.object(AutoModel, "from_pretrained") as load_weights,
        ):
            model = IndoBERTRCNNModel(load_pretrained_weights=False)

        self.assertIs(model.bert, bert)
        load_config.assert_called_once_with("indobenchmark/indobert-base-p1")
        initialize_model.assert_called_once_with(config)
        load_weights.assert_not_called()

    def test_new_model_initialization_keeps_pretrained_weights_by_default(self):
        bert = SimpleNamespace(config=SimpleNamespace(hidden_size=768))
        with patch.object(AutoModel, "from_pretrained", return_value=bert) as load_weights:
            model = IndoBERTRCNNModel()

        self.assertIs(model.bert, bert)
        load_weights.assert_called_once_with("indobenchmark/indobert-base-p1")


if __name__ == "__main__":
    unittest.main()
