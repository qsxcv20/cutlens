"""过程界面 API：页面、事件、素材库（v1 决策裁决接口已下架）。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from cutlens.events import EventStore
from cutlens.web.server import create_app
from cutlens.workspace import Workspace


def test_api_and_pages(tmp_path):
    ws = Workspace(tmp_path / "ws").ensure()
    conn = ws.connect()
    try:
        EventStore(conn).emit("probe", "测试事件")
    finally:
        conn.close()

    client = TestClient(create_app(ws))
    page = client.get("/")
    assert page.status_code == 200
    assert "裁决台" not in page.text
    assert client.get("/static/app.js").status_code == 200

    events = client.get("/api/events").json()
    assert events and events[0]["step"] == "probe"

    assert client.get("/api/videos").json() == []
    assert client.get("/api/assets").json() == []

    # v1 决策/裁决接口已随 cut 下架
    assert client.get("/api/decisions").status_code == 404
