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


if __name__ == "__main__":
    unittest.main()
