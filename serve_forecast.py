"""Minimal forecast service for the Java ForecastEngine integration seam (SDD Section 9). Standard library only.

    python serve_forecast.py --panel results/clean_panel.csv --models-dir models --port 8000
    GET http://localhost:8000/forecast?market=Angul   ->  {"market":..., "forecast_date":..., "predicted_price":...}
    GET http://localhost:8000/markets

It forecasts ONE day ahead (the horizon the models were trained and tested for). The model bundles are produced by
run_experiments.py. This is a prototype service: no authentication, no HTTPS (see SDD Section 8 for production advice).
"""
import argparse, json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
import pandas as pd
import joblib
from features import to_wide, make_xy


class Forecaster:
    def __init__(self, panel_path, models_dir):
        panel = pd.read_csv(panel_path, parse_dates=["date"])
        self.price_w, self.rain_w, self.temp_w = (to_wide(panel, c) for c in ("price", "rainfall_mm", "temp_c"))
        self.bundles = {}
        for f in sorted(__import__("pathlib").Path(models_dir).glob("stack_*.joblib")):
            b = joblib.load(f)
            self.bundles[b["market"]] = b

    def predict(self, market):
        if market not in self.bundles:
            raise KeyError(market)
        b = self.bundles[market]
        X, _, td = make_xy(market, b["groups"], self.price_w, self.rain_w, self.temp_w, b["neighbours"])
        row = X[b["columns"]].iloc[[-1]]                     # latest day with complete features
        pred = float(b["model"].predict(row)[0])
        if b["target_mode"] == "delta":
            pred += float(row["price_lag0"].iloc[0])
        return {"market": market, "forecast_date": str(td.iloc[-1].date()), "predicted_price": round(pred, 2),
                "model": f"Stacked GRNN+RF [{b['feature_set']}]", "trained_through": b["trained_through"]}


def make_handler(fc):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/markets":
                return self._send(200, {"markets": sorted(fc.bundles)})
            if u.path == "/forecast":
                m = parse_qs(u.query).get("market", [None])[0]
                if not m:
                    return self._send(400, {"error": "missing ?market="})
                try:
                    return self._send(200, fc.predict(m))
                except KeyError:
                    return self._send(404, {"error": f"no model for market '{m}'"})
            self._send(404, {"error": "unknown path"})

        def log_message(self, *a):
            pass
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True); ap.add_argument("--models-dir", required=True)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    fc = Forecaster(a.panel, a.models_dir)
    print(f"Serving {len(fc.bundles)} market models on http://localhost:{a.port}")
    HTTPServer(("127.0.0.1", a.port), make_handler(fc)).serve_forever()
