"""Predict API: auth, validation, sync predict, rate limit, keys lifecycle."""
from __future__ import annotations

from .conftest import make_daily_candles


def _hdr(key):
    return {"X-API-Key": key}


def test_predict_requires_key(client):
    r = client.post("/v1/predict", json={"data": make_daily_candles(), "pred_len": 8})
    assert r.status_code == 401


def test_predict_invalid_key(client):
    r = client.post("/v1/predict", headers=_hdr("kron-doesnotexist"), json={"data": make_daily_candles(), "pred_len": 8})
    assert r.status_code == 401


def test_predict_validation_errors(client, api_key, fake_model):
    # pred_len out of schema bounds
    r = client.post("/v1/predict", headers=_hdr(api_key), json={"data": make_daily_candles(), "pred_len": 0})
    assert r.status_code == 422
    # unknown model
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"model": "gpt-4", "data": make_daily_candles(), "pred_len": 8})
    assert r.status_code == 422
    # unparseable timestamp
    bad = make_daily_candles(40)
    bad[0]["timestamp"] = "not-a-date"
    r = client.post("/v1/predict", headers=_hdr(api_key), json={"data": bad, "pred_len": 8})
    assert r.status_code == 422
    # future_timestamps length mismatch
    candles = make_daily_candles(40)
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"data": candles, "pred_len": 8, "future_timestamps": ["2026-12-01"]})
    assert r.status_code == 422
    assert "pred_len" in r.json()["detail"]


def test_models_endpoint(client, api_key, fake_model):
    r = client.get("/v1/models", headers=_hdr(api_key))
    assert r.status_code == 200
    keys = [m["key"] for m in r.json()["models"]]
    assert keys == ["kronos-base", "kronos-as-base"]
    assert r.json()["default_model"] == "kronos-as-base"


def test_sync_predict_happy_path(client, api_key, fake_model):
    candles = make_daily_candles(60)
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "300308", "data": candles, "pred_len": 10,
                          "temperature": 1.0, "top_p": 0.9, "sample_count": 1})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["symbol"] == "300308"
    # bare 30xxxx = 创业板股票 -> routed to the A-share fine-tuned model
    assert body["model"] == "kronos-as-base"
    assert body["asset_type"] == "stock"
    assert len(body["predictions"]) == 10
    assert body["input"]["points"] == 60
    assert body["input"]["frequency"] == "daily"
    assert body["timings"]["total_ms"] >= body["timings"]["inference_ms"]
    first = body["predictions"][0]
    assert {"timestamp", "open", "high", "low", "close", "volume", "amount"} <= set(first)


# ---------------------------------------------------------------- param presets
def _req_of(resp):
    return resp.json()["request"]


def test_param_presets_index_and_stock(client, api_key, fake_model):
    """零参数调用: 服务端按标的类型回填回测最优预设, 调用方无需关心采样参数."""
    # 指数 -> kronos-as-base + 指数预设 (400 / 1.0 / 0.99 / 1)
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "sh000300", "data": make_daily_candles(420)})
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "kronos-as-base"
    assert r.json()["asset_type"] == "index"
    assert _req_of(r) == {"pred_len": 10, "lookback": 400, "temperature": 1.0,
                          "top_k": 0, "top_p": 0.99, "sample_count": 1}
    assert len(r.json()["predictions"]) == 10  # pred_len 也由预设补齐

    # 股票 -> kronos-as-base + 股票预设 (90 / 1.3 / 0.9 / 3)
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "300308", "data": make_daily_candles(120)})
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "kronos-as-base"
    assert _req_of(r) == {"pred_len": 10, "lookback": 90, "temperature": 1.3,
                          "top_k": 0, "top_p": 0.9, "sample_count": 3}

    # 显式 asset_type 同样决定预设选择
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"asset_type": "index", "data": make_daily_candles(420)})
    assert r.status_code == 200, r.text
    assert _req_of(r)["top_p"] == 0.99


def test_explicit_params_override_presets(client, api_key, fake_model):
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "300308", "data": make_daily_candles(60),
                          "pred_len": 5, "lookback": 50, "temperature": 0.6,
                          "top_p": 0.8, "sample_count": 2})
    assert r.status_code == 200, r.text
    assert _req_of(r) == {"pred_len": 5, "lookback": 50, "temperature": 0.6,
                          "top_k": 0, "top_p": 0.8, "sample_count": 2}


def test_unknown_symbol_falls_back_to_generic_defaults(client, api_key, fake_model):
    """无法识别的标的: 通用缺省(与旧版行为一致), 不套用任何域预设."""
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "BTCUSDT", "data": make_daily_candles(420)})
    assert r.status_code == 200, r.text
    assert _req_of(r) == {"pred_len": 10, "lookback": 400, "temperature": 1.0,
                          "top_k": 0, "top_p": 0.9, "sample_count": 1}


def test_presets_hot_tunable_and_disableable(client, api_key, fake_model, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # 热调预设值
    assert client.put("/api/admin/config", headers=headers,
                      json={"preset_stock_temperature": 0.7}).status_code == 200
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "300308", "data": make_daily_candles(120)})
    assert _req_of(r)["temperature"] == 0.7
    # 总开关关闭 -> 回到通用缺省
    assert client.put("/api/admin/config", headers=headers,
                      json={"enable_param_presets": False}).status_code == 200
    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "300308", "data": make_daily_candles(420)})
    assert _req_of(r) == {"pred_len": 10, "lookback": 400, "temperature": 1.0,
                          "top_k": 0, "top_p": 0.9, "sample_count": 1}
    # 非法预设值被校验拒绝
    r = client.put("/api/admin/config", headers=headers, json={"preset_index_temperature": 99})
    assert r.status_code == 422


def test_rate_limit_per_minute(client, admin_token, fake_model):
    r = client.post("/api/admin/keys", headers={"Authorization": f"Bearer {admin_token}"},
                    json={"name": "limited", "rate_limit_per_min": 2, "daily_quota": 0})
    key = r.json()["plaintext"]
    codes = []
    for _ in range(4):
        codes.append(
            client.post("/v1/predict", headers=_hdr(key),
                        json={"data": make_daily_candles(40), "pred_len": 4}).status_code
        )
    assert codes[:2] == [200, 200]
    assert 429 in codes[2:]


def test_disabled_key_rejected(client, admin_token, api_key, fake_model):
    headers = {"Authorization": f"Bearer {admin_token}"}
    key_id = client.get("/api/admin/keys", headers=headers).json()["keys"][0]["id"]
    r = client.patch(f"/api/admin/keys/{key_id}", headers=headers, json={"enabled": False})
    assert r.status_code == 200
    assert client.post("/v1/predict", headers=_hdr(api_key),
                       json={"data": make_daily_candles(40), "pred_len": 4}).status_code == 403


def test_revoked_key_rejected(client, admin_token, api_key):
    headers = {"Authorization": f"Bearer {admin_token}"}
    key_id = client.get("/api/admin/keys", headers=headers).json()["keys"][0]["id"]
    assert client.delete(f"/api/admin/keys/{key_id}", headers=headers).status_code == 200
    assert client.post("/v1/predict", headers=_hdr(api_key),
                       json={"data": make_daily_candles(40), "pred_len": 4}).status_code == 403


def test_sync_predict_close_std_only_with_multi_path(client, api_key, fake_model):
    """close_std 契约：sample_count>1 时 predictions 附逐路径 close 标准差，sc=1 无该字段。"""
    candles = make_daily_candles(60)

    r = client.post("/v1/predict", headers=_hdr(api_key),
                    json={"symbol": "sh000300", "asset_type": "index", "data": candles,
                          "pred_len": 5, "temperature": 1.0, "top_p": 0.99, "sample_count": 3})
    assert r.status_code == 200, r.text
    preds = r.json()["predictions"]
    assert len(preds) == 5
    for p in preds:
        assert "close_std" in p
        assert p["close_std"] > 0  # FakePredictor 伪离散度随 horizon 递增
    assert preds[-1]["close_std"] > preds[0]["close_std"]

    r1 = client.post("/v1/predict", headers=_hdr(api_key),
                     json={"symbol": "sh000300", "asset_type": "index", "data": candles,
                           "pred_len": 5, "temperature": 1.0, "top_p": 0.99, "sample_count": 1})
    assert r1.status_code == 200, r1.text
    for p in r1.json()["predictions"]:
        assert "close_std" not in p
