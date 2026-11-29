"""/api/docs must render without any external CDN (jsdelivr unreachable on CN
networks => blank page). Swagger UI assets are vendored under
kronos_service/static/vendor and served from /static/vendor."""

VENDOR = "kronos_service/static/vendor/swagger-ui-bundle.js"


def test_docs_page_uses_local_assets(client):
    r = client.get("/api/docs")
    assert r.status_code == 200
    html = r.text
    assert "cdn.jsdelivr.net" not in html, "docs 页面仍引用被墙的 jsdelivr CDN"
    assert "/static/vendor/swagger-ui-bundle.js" in html
    assert "/static/vendor/swagger-ui.css" in html
    # the vendored files must actually be served by the app
    assert client.get("/static/vendor/swagger-ui-bundle.js").status_code == 200
    assert client.get("/static/vendor/swagger-ui.css").status_code == 200
    # and the schema the page loads is intact
    assert client.get("/api/openapi.json").status_code == 200


def test_vendor_assets_committed():
    """Guard: the local-docs branch in main.py only activates when assets
    exist - make sure they stay in the repo."""
    from pathlib import Path

    vendor = Path(__file__).resolve().parents[2] / VENDOR
    assert vendor.is_file() and vendor.stat().st_size > 100_000, (
        f"缺少本地 Swagger 资源 {vendor}; 见 kronos_service/static/vendor/ README"
    )
