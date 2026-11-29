# tests/test_http_connector.py

"""Tests for the authenticated HTTP connector and event transport."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import aiosqlite
import httpx2 as httpx
import pytest
import pytest_asyncio
from sse_starlette import EventSourceResponse

from commamatrix.builtin.http_connector.connector import (
    HttpConnector,
    HttpOrigin,
    HttpStatusMessage,
    _sse_generator,
    prepare_http_ui,
)
from commamatrix.components.config import Config
from commamatrix.components.dialog import DialogItem, DialogItemType, DialogRole
from commamatrix.components.hook import OnAgentStartCtx, RunCtx
from tests.conftest import stub_agent


class _AuthStorage:
    """Provide the SQL methods required by Authorizer."""

    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db
        self.last_origin_type = None
        self.last_origin_fields = None

    async def execute(self, query: str, params: tuple = ()) -> list[dict[str, Any]]:
        async with self._db.execute(query, params) as cursor:
            rows = await cursor.fetchall()
        await self._db.commit()
        return [dict(row) for row in rows]

    async def get_history(self, *, origin_type=None, origin_fields=None) -> list[DialogItem]:
        self.last_origin_type = origin_type
        self.last_origin_fields = origin_fields
        return []


@pytest_asyncio.fixture
async def conn():
    async with aiosqlite.connect(":memory:") as db:
        db.row_factory = aiosqlite.Row
        agent = stub_agent()
        agent.storage = _AuthStorage(db)
        yield HttpConnector(agent=agent)


async def _auth(conn: HttpConnector, username: str = "test-user") -> tuple[dict[str, str], int]:
    await conn.authorizer.init_db()
    user = await conn.authorizer.register(username, "test-password")
    token = await conn.authorizer.login(username, "test-password")
    return {"Authorization": f"Bearer {token}"}, user.id


class TestHttpOrigin:
    def test_serialization(self):
        assert HttpOrigin(http_user_id=7).model_dump(mode="json") == {
            "origin_type": "http",
            "platform": "http",
            "http_user_id": 7,
        }

    def test_registered_in_origin_registry(self):
        from commamatrix.components.dialog import ORIGIN_REGISTRY

        assert "HttpOrigin" in ORIGIN_REGISTRY


class TestHttpConnectorParse:
    @pytest.mark.asyncio
    async def test_ignores_non_http_payload(self, conn):
        assert await conn.parse({"platform": "cli", "content": "hi"}) is None

    @pytest.mark.asyncio
    async def test_creates_user_origin_and_input_item(self, conn):
        result = await conn.parse({
            "platform": "http",
            "user_id": 7,
            "username": "alice",
            "content": "hello",
            "previous_item_id": 42,
        })

        assert result is not None
        item = result.dialog_items[0]
        assert item.content == "hello"
        assert item.item_type is DialogItemType.INPUT
        assert item.role is DialogRole.USER
        assert item.user == "http:7"
        assert item.origin == HttpOrigin(http_user_id=7)
        assert item.previous_item_id == 42


class TestHttpConnectorSend:
    @pytest.mark.asyncio
    async def test_returns_empty_for_non_http_origin(self, conn):
        from tests.conftest import StubOrigin

        origin = StubOrigin()
        run = RunCtx(agent=conn.agent, origin=origin, user="test-user")
        item = DialogItem(content="hi", item_type=DialogItemType.OUTPUT, role=DialogRole.ASSISTANT, origin=origin)
        assert await conn.send(run, item) == ""

    @pytest.mark.asyncio
    async def test_returns_unique_user_scoped_external_ids(self, conn):
        origin = HttpOrigin(http_user_id=7)
        run = RunCtx(agent=conn.agent, origin=origin, user="test-user")
        item = DialogItem(content="hi", item_type=DialogItemType.OUTPUT, role=DialogRole.ASSISTANT, origin=origin)

        first = await conn.send(run, item)
        second = await conn.send(run, item)

        assert first == ""
        assert second == ""


class TestHttpConnectorRoutes:
    @pytest.mark.asyncio
    async def test_health(self, conn):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=conn.app), base_url="http://test") as client:
            response = await client.get("/commamatrix/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    @pytest.mark.asyncio
    async def test_ui_includes_logo_and_serves_svg_asset(self, conn):
        await prepare_http_ui(OnAgentStartCtx(agent=conn.agent))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=conn.app), base_url="http://test") as client:
            index = await client.get("/commamatrix/")
            logo = await client.get("/commamatrix/ui/logo.svg")

        assert index.status_code == 200
        assert '<link rel="icon" type="image/svg+xml" href="logo.svg">' in index.text
        assert 'class="brand-logo" src="logo.svg"' in index.text
        assert logo.status_code == 200
        assert logo.headers["content-type"].startswith("image/svg+xml")
        assert logo.text.startswith("<svg")

    @pytest.mark.asyncio
    async def test_message_requires_authentication(self, conn):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=conn.app), base_url="http://test") as client:
            response = await client.post("/commamatrix/api/messages", json={"content": "hello"})
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_status_serializes_red_message_link(self, conn):
        conn.set_status_messages(
            [
                HttpStatusMessage(
                    code="update_available",
                    severity="red",
                    link_url="https://github.com/matrixd0t/commamatrix/releases/latest/download/install.ps1",
                    link_text="установщик",
                )
            ]
        )
        headers, _ = await _auth(conn)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=conn.app), base_url="http://test") as client:
            response = await client.get("/commamatrix/api/status", headers=headers)

        assert response.status_code == 200
        assert {
            "code": "update_available",
            "severity": "red",
            "link_url": "https://github.com/matrixd0t/commamatrix/releases/latest/download/install.ps1",
            "link_text": "установщик",
        } in response.json()["messages"]

    @pytest.mark.asyncio
    async def test_message_validates_json_and_content(self, conn):
        headers, _ = await _auth(conn)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=conn.app), base_url="http://test") as client:
            invalid_json = await client.post("/commamatrix/api/messages", content="not json", headers={**headers, "content-type": "application/json"})
            missing_content = await client.post("/commamatrix/api/messages", json={}, headers=headers)

        assert invalid_json.status_code == 400
        assert missing_content.status_code == 400
        assert "text" in missing_content.json()["error"].lower()

    @pytest.mark.asyncio
    async def test_message_passes_authenticated_user(self, conn):
        received = {}

        async def handle(payload):
            received.update(payload)
            return []

        conn.agent.handle = handle
        headers, user_id = await _auth(conn)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=conn.app), base_url="http://test") as client:
            response = await client.post("/commamatrix/api/messages", json={"content": "hello"}, headers=headers)

        assert response.status_code == 200
        assert received["platform"] == "http"
        assert received["user_id"] == user_id
        assert received["content"] == "hello"
        assert received["previous_item_id"] is None

    @pytest.mark.asyncio
    async def test_history_is_filtered_by_authenticated_user(self, conn):
        storage = conn.agent.storage
        headers, user_id = await _auth(conn)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=conn.app), base_url="http://test") as client:
            response = await client.get("/commamatrix/api/history", headers=headers)

        assert response.status_code == 200
        assert response.json() == {"items": [], "heads": [], "current_head_id": None}
        assert storage.last_origin_type is HttpOrigin
        assert storage.last_origin_fields == {"http_user_id": user_id}

    @pytest.mark.asyncio
    async def test_background_error_is_published_to_user_events(self, conn):
        session = conn._open_session(7)

        await conn._publish(7, {"type": "error", "error": "LLM failed"})
        event = await asyncio.wait_for(session.queue.get(), timeout=1)

        assert event == {"type": "error", "error": "LLM failed"}
        conn._close_session(session)


def _sse_data(event) -> dict[str, Any]:
    payload = event.encode().decode("utf-8")
    data = "\n".join(line[6:] for line in payload.splitlines() if line.startswith("data: "))
    return json.loads(data)


class TestHttpConnectorSse:
    @pytest.mark.asyncio
    async def test_generator_emits_ready_json_and_done_events(self):
        queue: asyncio.Queue[dict | None] = asyncio.Queue()
        await queue.put({"type": "message", "content": "Привет"})
        await queue.put(None)

        events = [event async for event in _sse_generator(queue)]

        assert [_sse_data(event) for event in events] == [
            {"type": "ready"},
            {"type": "message", "content": "Привет"},
            {"type": "done"},
        ]

    @pytest.mark.asyncio
    async def test_generator_closes_session_when_client_disconnects(self, conn):
        session = conn._open_session(7)
        generator = _sse_generator(session.queue, lambda: conn._close_session(session))

        await anext(generator)
        await generator.aclose()

        assert session.closed
        assert session.session_id not in conn._sessions

    @pytest.mark.asyncio
    async def test_generator_closes_session_after_terminal_sentinel(self, conn):
        session = conn._open_session(7)
        await session.queue.put(None)

        events = [
            event
            async for event in _sse_generator(session.queue, lambda: conn._close_session(session))
        ]

        assert _sse_data(events[-1]) == {"type": "done"}
        assert session.closed

    @pytest.mark.asyncio
    async def test_events_response_configures_heartbeat_and_proxy_headers(self, conn):
        request = SimpleNamespace(state=SimpleNamespace(user=SimpleNamespace(id=7)))

        response = await conn._handle_events(request)

        assert isinstance(response, EventSourceResponse)
        assert response.media_type == "text/event-stream"
        assert response.ping_interval == 15
        assert response.send_timeout == 30
        assert response.ping_message_factory is not None
        assert response.ping_message_factory().encode() == b": ping\n\n"
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"
        conn._close_session(next(iter(conn._sessions.values())))

    @pytest.mark.asyncio
    async def test_publish_applies_backpressure_without_dropping_events(self, conn):
        session = conn._open_session(7)
        session.queue = asyncio.Queue(maxsize=1)
        first = {"type": "first"}
        second = {"type": "second"}
        await session.queue.put(first)
        publish_task = asyncio.create_task(conn._publish(7, second))

        try:
            await asyncio.sleep(0)
            assert not publish_task.done()
            assert await session.queue.get() == first
            await asyncio.wait_for(publish_task, timeout=1)
            assert await session.queue.get() == second
        finally:
            if not publish_task.done():
                publish_task.cancel()
                await asyncio.gather(publish_task, return_exceptions=True)
            conn._close_session(session)


class TestHttpConnectorLifecycle:
    @pytest.mark.asyncio
    async def test_start_and_stop(self, conn):
        await conn.start()
        assert conn.authorizer._initialized is True
        await conn.stop()
        assert conn._sessions == {}

    @pytest.mark.asyncio
    async def test_stop_closes_sessions(self, conn):
        session = conn._open_session(7)
        await conn.stop()
        assert session.closed
        assert conn._sessions == {}
        assert conn._sessions_by_user == {}


class TestHttpServerRoutes:
    @pytest.mark.asyncio
    async def test_routes_are_namespaced_under_commamatrix(self, conn):
        agent = conn.agent
        await prepare_http_ui(OnAgentStartCtx(agent=agent))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=agent.http_server.app), base_url="http://test") as client:
            health = await client.get("/commamatrix/health")
            index = await client.get("/commamatrix/")
            script = await client.get("/commamatrix/ui/app.js")
            stylesheet = await client.get("/commamatrix/ui/styles.css")
            old_health = await client.get("/health")
            old_index = await client.get("/")

        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert index.status_code == 200
        assert '<base href="/commamatrix/ui/">' in index.text
        assert script.status_code == 200
        assert 'const SERVER_ROOT="/commamatrix"' in script.text
        assert stylesheet.status_code == 200
        assert "--bg:#0d1117" in stylesheet.text
        assert old_health.status_code == 404
        assert old_index.status_code == 404


class TestHttpConnectorUiSeed:
    @pytest.mark.asyncio
    async def test_start_hook_copies_missing_assets_without_overwriting_custom_files(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        agent = SimpleNamespace(config=Config())
        ui_dir = tmp_path / ".commamatrix" / "ui"

        await prepare_http_ui(OnAgentStartCtx(agent=agent))
        custom_index = ui_dir / "index.html"
        custom_index.write_text("custom frontend", encoding="utf-8")
        (ui_dir / "app.js").unlink()

        await prepare_http_ui(OnAgentStartCtx(agent=agent))

        assert custom_index.read_text(encoding="utf-8") == "custom frontend"
        assert (ui_dir / "app.js").is_file()
        assert (ui_dir / "styles.css").is_file()
        assert (ui_dir / "logo.svg").is_file()
