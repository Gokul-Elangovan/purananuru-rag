"""
====================================================================================================
PURANANURU RAG - PRODUCTION & APP.PY CONTRACT TESTS
====================================================================================================

PURPOSE:
    Verifies root web server endpoints (app.py), NDJSON streaming contracts, error handling,
    DB-unavailable 503 degradation, catalog endpoints, and reranker document preservation.
====================================================================================================
"""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import get_db
from app.rag.reranker import RerankerService


def _load_root_app():
    spec = importlib.util.spec_from_file_location("purananuru_root_app", str(PROJECT_ROOT / "app.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAppProductionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root_mod = _load_root_app()
        cls.client = TestClient(cls.root_mod.api)

    def test_health_ok(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["database"], "connected")
        self.assertEqual(data["verses"], 400)
        self.assertIn(data["embeddings"], (0, 400))
        self.assertGreater(data["glossary_entries"], 9000)

    def test_health_returns_503_when_db_down(self):
        broken_db = MagicMock()
        broken_db.scalar.side_effect = RuntimeError("db offline")

        def override_db():
            yield broken_db

        self.root_mod.api.dependency_overrides[get_db] = override_db
        try:
            res = self.client.get("/health")
            self.assertEqual(res.status_code, 503)
        finally:
            self.root_mod.api.dependency_overrides.clear()

    def test_dictionary_verses_and_thinais(self):
        res_thinais = self.client.get("/api/thinais")
        self.assertEqual(res_thinais.status_code, 200)
        self.assertGreaterEqual(len(res_thinais.json()["thinais"]), 5)

        res_dict = self.client.get("/api/dictionary", params={"q": "kelir", "limit": 5})
        self.assertEqual(res_dict.status_code, 200)
        self.assertGreaterEqual(res_dict.json()["count"], 1)

        res_v = self.client.get("/api/verses/186")
        self.assertEqual(res_v.status_code, 200)
        self.assertEqual(res_v.json()["verse_number"], 186)

        res_422 = self.client.get("/api/verses/0")
        self.assertEqual(res_422.status_code, 422)

    def test_chat_whitespace_and_oos_ndjson(self):
        res_ws = self.client.post("/api/chat", json={"message": "   "})
        self.assertEqual(res_ws.status_code, 200)
        events_ws = [json.loads(line) for line in res_ws.text.splitlines() if line.strip()]
        self.assertEqual(events_ws[-1]["type"], "done")

        res_oos = self.client.post("/api/chat", json={"message": "how to configure kubernetes ingress yaml"})
        self.assertEqual(res_oos.status_code, 200)
        events_oos = [json.loads(line) for line in res_oos.text.splitlines() if line.strip()]
        types_oos = [e["type"] for e in events_oos]
        self.assertIn("meta", types_oos)
        self.assertIn("notice", types_oos)
        self.assertEqual(events_oos[1]["kind"], "no_results")
        self.assertEqual(events_oos[-1]["type"], "done")

    def test_chat_retrieval_only_stream(self):
        with patch.object(self.root_mod, "llm_service", None):
            res = self.client.post("/api/chat", json={"message": "verse 192", "top_k": 3})
        self.assertEqual(res.status_code, 200)
        events = [json.loads(line) for line in res.text.splitlines() if line.strip()]
        by_type = {e["type"]: e for e in events}
        self.assertIn("meta", by_type)
        self.assertIn("results", by_type)
        self.assertEqual(by_type["results"]["results"][0]["verse_number"], 192)
        self.assertNotIn("embedding", by_type["results"]["results"][0])
        self.assertEqual(by_type["notice"]["kind"], "retrieval_only")
        self.assertEqual(events[-1]["type"], "done")

    def test_rerank_document_preserves_explanations(self):
        doc = RerankerService._build_rerank_document({
            "title": "Purananuru 192",
            "poet": "கணியன் பூங்குன்றனார்",
            "thinai": "பொதுவியல்",
            "text_original": "யாதும் ஊரே " * 40,
            "explanation_english": "Every town is ours and every person is our kin.",
            "explanation_tamil": "எல்லா ஊரும் நம் ஊரே எல்லோரும் உறவினர்.",
        })
        self.assertIn("Every town is ours", doc)
        self.assertIn("எல்லா ஊரும் நம் ஊரே", doc)


if __name__ == "__main__":
    unittest.main()

