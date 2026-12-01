"""
====================================================================================================
PURANANURU RAG - INTEGRATION TEST: FASTAPI QUERY ENDPOINT
====================================================================================================

PURPOSE:
    Tests POST /api/query API endpoint responses, status codes, payload validation, and schema structures.

EXECUTION ROLE:
    [Automated Test Module] - API integration test suite.
====================================================================================================
"""

import sys
import unittest
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from app.main import app



class TestQueryAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_tamil_query_success(self):
        response = self.client.post("/api/query", json={"query": "யாதும் ஊரே"})
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["query"]["original"], "யாதும் ஊரே")
        self.assertEqual(data["query"]["script"], "tamil")
        self.assertFalse(data["query"]["is_thanglish"])
        self.assertEqual(data["retrieval"]["method"], "hybrid")
        self.assertGreater(data["retrieval"]["candidate_count"], 0)
        self.assertIsInstance(data["results"], list)

    def test_english_query_success(self):
        query_text = "What does Purananuru say about universal brotherhood?"
        response = self.client.post("/api/query", json={"query": query_text})
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["query"]["script"], "latin")
        self.assertFalse(data["query"]["is_thanglish"])
        self.assertGreater(len(data["results"]), 0)

    def test_thanglish_query_success(self):
        response = self.client.post("/api/query", json={"query": "yaadhum oorey"})
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["query"]["script"], "latin")
        self.assertTrue(data["query"]["is_thanglish"])
        self.assertGreater(len(data["results"]), 0)

    def test_empty_query_validation_error(self):
        response = self.client.post("/api/query", json={"query": ""})
        self.assertEqual(response.status_code, 422)

    def test_whitespace_query_validation_error(self):
        response = self.client.post("/api/query", json={"query": "   "})
        self.assertEqual(response.status_code, 422)

    def test_overlong_query_validation_error(self):
        response = self.client.post("/api/query", json={"query": "a" * 1001})
        self.assertEqual(response.status_code, 422)

    def test_out_of_scope_query_returns_empty(self):
        response = self.client.post(
            "/api/query",
            json={"query": "how to bake a chocolate cake in microwave"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["retrieval"]["candidate_count"], 0)
        self.assertEqual(data["results"], [])

        oos_domain_resp = self.client.post(
            "/api/query",
            json={"query": "explain kubernetes pod autoscaling in YAML"},
        )
        self.assertEqual(oos_domain_resp.status_code, 200)
        oos_data = oos_domain_resp.json()
        self.assertTrue(oos_data["query"]["is_out_of_scope"])
        self.assertEqual(oos_data["retrieval"]["candidate_count"], 0)
        self.assertEqual(oos_data["results"], [])

    def test_thinai_filter_and_catalog_endpoints(self):
        q_resp = self.client.post(
            "/api/query",
            json={"query": "heroism", "thinai": "தும்பை", "top_k": 5},
        )
        self.assertEqual(q_resp.status_code, 200)
        q_data = q_resp.json()
        self.assertEqual(q_data["query"]["extracted_thinai"], "தும்பை")
        self.assertFalse(q_data["query"]["is_thanglish"])
        self.assertGreater(q_data["retrieval"]["candidate_count"], 0)

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json()["status"], "ok")

        dict_resp = self.client.get("/api/dictionary", params={"q": "கேளிர்"})
        self.assertEqual(dict_resp.status_code, 200)
        self.assertGreaterEqual(dict_resp.json()["count"], 1)

        verse_resp = self.client.get("/api/verses/192")
        self.assertEqual(verse_resp.status_code, 200)
        self.assertEqual(verse_resp.json()["verse_number"], 192)
        self.assertGreater(len(verse_resp.json()["glossary"]), 0)

        bad_verse_resp = self.client.get("/api/verses/999")
        self.assertEqual(bad_verse_resp.status_code, 422)

        thinais_resp = self.client.get("/api/thinais")
        self.assertEqual(thinais_resp.status_code, 200)
        self.assertGreater(len(thinais_resp.json()["thinais"]), 0)


if __name__ == "__main__":
    unittest.main()
