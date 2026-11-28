"""
===============================================================================
PulseCheck AI - Full System Integration & Regression Test Suite
===============================================================================
Tests:
1. Web Routes Status (GET /, /assessment, /results, /technology, /benchmark, /analytics, /about)
2. API Endpoints (GET /api/cohort-stats, /api/patients)
3. Inference API Accuracy & Calibration (POST /api/predict)
   - Healthy Persona -> Low Risk (< 20%)
   - Critical Cardiac Persona -> High Risk (> 80%)
4. Validation & Error Handling on Malformed Inputs
===============================================================================
"""

import unittest
from app import app


class PulseCheckAppTestCase(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_routes_status_200(self):
        """Verify all multi-page HTML views return HTTP 200 OK."""
        routes = ["/", "/assessment", "/results", "/technology", "/benchmark", "/analytics", "/about"]
        for route in routes:
            with self.subTest(route=route):
                response = self.app.get(route)
                self.assertEqual(response.status_code, 200, f"Route {route} failed with status {response.status_code}!")
                self.assertIn(b"PulseCheck", response.data)

    def test_screening_redirect(self):
        """Verify legacy /screening redirects to /assessment."""
        response = self.app.get("/screening")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.location.endswith("/assessment"))

    def test_cohort_stats_api(self):
        """Verify /api/cohort-stats returns valid population statistics."""
        response = self.app.get("/api/cohort-stats")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["total_records"], 302)
        self.assertEqual(data["disease_total"], 138)
        self.assertEqual(data["healthy_total"], 164)

    def test_patients_api(self):
        """Verify /api/patients returns sample records."""
        response = self.app.get("/api/patients")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["ok"])
        self.assertGreater(len(data["records"]), 0)

    def test_predict_healthy_persona(self):
        """Verify that a healthy young patient is diagnosed as Low Risk."""
        payload = {
            "age": 26, "sex": 0, "trestbps": 116, "chol": 172, "fbs": 0, "thalach": 176,
            "cp": 0, "restecg": 0, "exang": 0, "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2
        }
        response = self.app.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["prediction"], 0)
        self.assertEqual(data["risk_level"], "Low")
        self.assertLess(data["probability"], 20.0)
        self.assertGreater(len(data["protective_factors"]), 0)

    def test_predict_critical_cardiac_persona(self):
        """Verify that a severe cardiac patient is diagnosed as High Risk."""
        payload = {
            "age": 67, "sex": 1, "trestbps": 160, "chol": 286, "fbs": 1, "thalach": 108,
            "cp": 3, "restecg": 1, "exang": 1, "oldpeak": 2.8, "slope": 0, "ca": 3, "thal": 3
        }
        response = self.app.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["prediction"], 1)
        self.assertEqual(data["risk_level"], "High")
        self.assertGreater(data["probability"], 80.0)
        self.assertGreater(len(data["risk_factors"]), 0)

    def test_predict_validation_errors(self):
        """Verify input validation catches missing or out-of-range fields."""
        payload = {
            "sex": 1, "trestbps": 140, "chol": 9999, "fbs": 0, "thalach": 150,
            "cp": 0, "restecg": 0, "exang": 0, "oldpeak": 0, "slope": 1, "ca": 0, "thal": 2
        }
        response = self.app.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["ok"])
        self.assertIn("age", data["errors"])
        self.assertIn("chol", data["errors"])

    def test_404_error_handling(self):
        """Verify 404 handler returns HTML for web navigation and JSON for API."""
        web_res = self.app.get("/non-existent-clinical-page")
        self.assertEqual(web_res.status_code, 404)
        self.assertIn(b"Clinical Node Not Located", web_res.data)

        api_res = self.app.get("/api/non-existent-endpoint")
        self.assertEqual(api_res.status_code, 404)
        api_data = api_res.get_json()
        self.assertFalse(api_data["ok"])
        self.assertEqual(api_data["error"], "Endpoint not found")

    def test_invalid_payload_type(self):
        """Verify rejection of malformed payloads (e.g. JSON array)."""
        response = self.app.post("/api/predict", json=["invalid", "array"])
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["ok"])


if __name__ == "__main__":
    unittest.main()
