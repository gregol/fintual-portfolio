import unittest
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app import app, MAX_REQUEST
from portfolio.domain import DomainError, estimates, optimize, read_returns

SAMPLE = (Path(__file__).resolve().parents[1] / "public" / "sample.csv").read_bytes()
client = TestClient(app)


def post(csv=SAMPLE, risk="0.18", cap="0.40"):
    return client.post("/optimize-portfolio", files={"file": ("returns.csv", csv, "text/csv")},
                       data={"risk_level": risk, "max_weight": cap})


class DomainTests(unittest.TestCase):
    def test_bloomberg_tickers_and_empty_first_row(self):
        tickers, x = read_returns(
            b"\xef\xbb\xbf,SPY US Equity,FTEC US Equity\r\n2023-05-15,,\r\n2023-05-16,.01,-.002\r\n2023-05-17,0.003,.011\r\n"
        )
        self.assertEqual(tickers, ["SPY US Equity", "FTEC US Equity"])
        self.assertEqual(x.shape, (2, 2))

    def test_missing_data_aligns_whole_observations(self):
        _, x = read_returns(b"date,A,B\n2026-01-01,.01,.02\n2026-01-02,.3,\n2026-01-03,.02,.03\n")
        np.testing.assert_array_equal(x, [[.01, .02], [.02, .03]])

    def test_duplicate_date_even_when_missing(self):
        with self.assertRaisesRegex(DomainError, "Repeated date"):
            read_returns(b"date,A,B\n2026-01-01,.01,\n2026-01-01,.02,.03\n")

    def test_zero_risk_constant_series(self):
        np.testing.assert_allclose(optimize(np.zeros((4, 3)), 0, .5), [1/3]*3)

    def test_weight_cap_binds_all_assets(self):
        _, x = read_returns(SAMPLE)
        np.testing.assert_allclose(optimize(x, 1, .25), [.25]*4)

    def test_unconstrained_risk_agrees_with_capped_sorted_mean(self):
        _, x = read_returns(SAMPLE)
        mean, _ = estimates(x)
        order = np.argsort(-mean, kind="stable")
        w = optimize(x, 1, .4)
        np.testing.assert_allclose(w[order], [.4,.4,.2,0.0])

    def test_binding_risk_and_objective_against_grid(self):
        # Independent grid comparison for three assets; risk must actually bind.
        _, x = read_returns(SAMPLE)
        x = x[:, :3]
        mean, cov = estimates(x)
        w = optimize(x, .08, .90)
        self.assertAlmostEqual(float(np.sqrt(w @ cov @ w)), .08, places=6)
        self.assertAlmostEqual(w.sum(), 1.0, places=8)
        self.assertLessEqual(max(w), .90000001)
        grid = np.array([(a/300, b/300, (300-a-b)/300) for a in range(301) for b in range(301-a)])
        ok = (np.max(grid, axis=1) <= .9) & (np.einsum("bi,ij,bj->b", grid, cov, grid) <= .08**2)
        self.assertGreater(ok.sum(), 5)
        self.assertGreaterEqual(mean @ w + 1e-8, np.max(grid[ok] @ mean))

    def test_independent_solutions_for_many_generated_panels(self):
        rng = np.random.default_rng(217)
        for _ in range(20):
            x = rng.normal(.001, .008, size=(36, 10))
            _, cov = estimates(x)
            equal_risk = float(np.sqrt(np.full(10,.1) @ cov @ np.full(10,.1)))
            w = optimize(x, equal_risk, .24)
            self.assertAlmostEqual(w.sum(), 1.0, places=8)
            self.assertGreaterEqual(float(np.min(w)), -1e-8)
            self.assertLessEqual(float(np.max(w)), .24+1e-8)
            self.assertLessEqual(float(np.sqrt(w @ cov @ w)), equal_risk+1e-8)


class ApiTests(unittest.TestCase):
    def test_health(self):
        self.assertEqual(client.get("/healthz").json(), {"status":"ok"})

    def test_demo_links_and_downloads(self):
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/sample.csv").content, SAMPLE)
        response = client.get("/source.zip")
        self.assertEqual(response.status_code, 200)
        with ZipFile(BytesIO(response.content)) as z:
            self.assertIn("README.md", z.namelist())
            self.assertIn("portfolio/domain.py", z.namelist())
            self.assertNotIn(".env", z.namelist())
            self.assertNotIn("public/source.zip", z.namelist())

    def test_open_api_has_named_multipart_inputs(self):
        spec = client.get("/openapi.json").json()
        schema = spec["paths"]["/optimize-portfolio"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        self.assertEqual(set(schema["required"]), {"file", "risk_level", "max_weight"})

    def test_success_exact_schema(self):
        response = post()
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(set(payload), {"optimal_portfolio"})
        weights = payload["optimal_portfolio"]
        self.assertEqual(set(weights), {"ALPHA","BETA","GAMMA","DELTA"})
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=8)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_unattainable_weight_limit(self):
        response = post(cap=".19")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "weight_cap_infeasible")

    def test_unattainable_risk(self):
        response = post(risk="0")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "risk_cap_infeasible")
        self.assertGreater(response.json()["minimum_risk"], 0)

    def test_nonfinite_inputs(self):
        for value in ("NaN", "inf", "-inf"):
            self.assertEqual(post(risk=value).json()["code"], "invalid_parameters")

    def test_nonfinite_csv(self):
        self.assertEqual(post(csv=b"date,A,B\n2026-01-01,NaN,.02\n2026-01-02,.01,.02\n").json()["code"], "invalid_return")

    def test_duplicate_header(self):
        self.assertEqual(post(csv=b"date,A,A\n2026-01-01,.02,.02\n").json()["code"], "duplicate_ticker")

    def test_wrong_media(self):
        self.assertEqual(client.post("/optimize-portfolio", json={}).status_code, 415)

    def test_malformed_multipart(self):
        self.assertEqual(client.post("/optimize-portfolio", headers={"Content-Type": "multipart/form-data"},
                                     content=b"not-a-form").status_code, 400)

    def test_missing_field(self):
        r = client.post("/optimize-portfolio", files={"file": ("x.csv", SAMPLE)}, data={"max_weight":".4"})
        self.assertEqual(r.status_code, 422)

    def test_request_limit(self):
        self.assertEqual(post(csv=b"a"*(MAX_REQUEST+1)).status_code, 413)

    def test_request_limit_stream_without_content_length(self):
        def body():
            yield b"x"*(MAX_REQUEST//2)
            yield b"x"*(MAX_REQUEST//2+1)
        self.assertEqual(client.post("/optimize-portfolio", headers={"Content-Type":"multipart/form-data; boundary=x"},
                                     content=body()).status_code, 413)


if __name__ == "__main__":
    unittest.main()
