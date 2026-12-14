import json
import unittest
from unittest.mock import AsyncMock

from onyx_database import AiChatMessage, onyx, onyx_async
from test_ai import FakeAiHttp, FakeStream


class ChatImageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = dict(database_id="test", api_key="key", api_secret="secret", ai_base_url="https://ai.test")
        message: AiChatMessage = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare."},
                {"type": "image_url", "image_url": {"url": "https://example.org/lobby.jpg", "detail": "high"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
        self.request = {"model": "tier:fast:codex", "messages": [message]}
        self.response = {"choices": [{"message": {"content": "Two rooms."}}]}

    def test_chat(self):
        db = onyx.init(**self.config)
        db._ai_http = FakeAiHttp(responses=[self.response])
        result = db.ai.chat(self.request)
        self.assertEqual(result["choices"][0]["message"]["content"], "Two rooms.")
        self.assertEqual(db._ai_http.calls[0][2], dict(self.request, stream=False))

    async def test_async_chat(self):
        db = onyx_async.init(**self.config)
        db._ai_http.request = AsyncMock(return_value=self.response)
        self.assertEqual(await db.ai.chat(self.request), self.response)
        self.assertEqual(db._ai_http.request.call_args.args[2], dict(self.request, stream=False))

    async def test_streams(self):
        lines = [b'data: {"choices":[{"delta":{"content":"Two rooms."}}]}\n', b'data: [DONE]\n']
        for asynchronous in (True, False):
            http = FakeAiHttp(stream=FakeStream(lines))
            request = dict(self.request, stream=True)
            if asynchronous:
                db = onyx_async.init(**self.config)
                db._ai_http_sync = http
                chunks = [chunk async for chunk in await db.ai.chat(request)]
            else:
                db = onyx.init(**self.config)
                db._ai_http = http
                chunks = list(db.ai.chat(request))
            self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "Two rooms.")
            self.assertEqual(json.loads(http.last_open_stream["body"]), request)
