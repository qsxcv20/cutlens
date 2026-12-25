"""过程界面后端：事件流(SSE) + 素材库/帧资源。"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from cutlens.events import EventStore
from cutlens.index import FrameIndex
from cutlens.workspace import Workspace

SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
STATIC_DIR = Path(__file__).parent / "static"


def create_app(ws: Workspace) -> FastAPI:
    ws.ensure()
    app = FastAPI(title="cutlens")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/videos")
    def api_videos() -> list[dict[str, Any]]:
        return FrameIndex(ws).list_videos()

    @app.get("/api/events")
    def api_events(since_id: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        conn = ws.connect()
        try:
            return [
                e.to_dict()
                for e in EventStore(conn).fetch(since_id=since_id, limit=limit)
            ]
        finally:
            conn.close()

    @app.get("/api/assets")
    def api_assets(kind: str | None = None) -> list[dict[str, Any]]:
        from cutlens.assets import list_assets

        return [a.to_dict() for a in list_assets(ws, kind)]

    @app.get("/api/review")
    def api_review(
        recipe: str = "high-energy", out: str | None = None
    ) -> dict[str, Any]:
        """成片验收页数据：cuts/flow-check/账单/挪刀建议（只读，全部已有数据源）。"""
        from cutlens.recipes import get_recipe
        from cutlens.review import build_review

        try:
            get_recipe(recipe)
        except KeyError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        try:
            return build_review(ws, out=out, recipe_name=recipe)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @app.get("/api/review/video")
    def api_review_video(out: str | None = None) -> FileResponse:
        """播放验收页对应的成片（只允许事件记录里的 render.done 产物）。"""
        from cutlens.review import find_render

        conn = ws.connect()
        try:
            events = EventStore(conn).fetch_tail(4000)
        finally:
            conn.close()
        found = find_render(ws, events, out)
        if found is None:
            raise HTTPException(status_code=404, detail="成片不存在")
        rendered, _done = found
        return FileResponse(rendered, media_type="video/mp4")

    @app.get("/assets/{asset_id}/preview")
    def api_asset_preview(asset_id: str) -> FileResponse:
        from cutlens.assets import get_asset

        if not SAFE_NAME.match(asset_id):
            raise HTTPException(status_code=400, detail="非法路径")
        asset = get_asset(ws, asset_id)
        if (
            asset is None
            or asset.preview_path is None
            or not asset.preview_path.is_file()
        ):
            raise HTTPException(status_code=404, detail="预览不存在")
        return FileResponse(asset.preview_path)

    @app.get("/assets/{asset_id}/file")
    def api_asset_file(asset_id: str) -> FileResponse:
        from cutlens.assets import get_asset

        if not SAFE_NAME.match(asset_id):
            raise HTTPException(status_code=400, detail="非法路径")
        asset = get_asset(ws, asset_id)
        if asset is None or not asset.path.is_file():
            raise HTTPException(status_code=404, detail="素材不存在")
        return FileResponse(asset.path)

    @app.get("/frames/{video_id}/{name}")
    def api_frame(video_id: str, name: str) -> FileResponse:
        if not SAFE_NAME.match(video_id) or not SAFE_NAME.match(name):
            raise HTTPException(status_code=400, detail="非法路径")
        path = ws.frames_dir / video_id / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="帧不存在")
        return FileResponse(path)

    @app.get("/api/stream")
    async def api_stream(request: Request) -> StreamingResponse:
        async def gen() -> Any:
            last = 0
            while True:
                if await request.is_disconnected():
                    break
                conn = ws.connect()
                try:
                    events = EventStore(conn).fetch(since_id=last, limit=100)
                finally:
                    conn.close()
                for e in events:
                    last = max(last, e.id)
                    payload = json.dumps(e.to_dict(), ensure_ascii=False)
                    yield f"event: log\ndata: {payload}\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
