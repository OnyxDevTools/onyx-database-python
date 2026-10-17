import asyncio
import json
import unittest

from onyx_database.config import WireFormat, clear_config_cache
from onyx_database.entity_wire import pack_entity, unpack_entity, MESSAGE_PACK_MEDIA_TYPE
from onyx_database.errors import OnyxClientError
from onyx_database.http import HttpClient, AsyncHttpClient
from onyx_database.onyx import OnyxDatabase
from onyx_database.onyx_async import OnyxDatabaseAsync


class InsertHttp(HttpClient):
    def __init__(self, binary):
        super().__init__("https://api.example.com", "key", "secret", max_retries=3)
        self.calls = []
        self.binary = binary
        self.conflict = False

    def _do_request(self, method, url, headers, payload):
        self.calls.append((method, url, headers, payload))
        if self.conflict:
            return 409, "Conflict", {"Content-Type": "application/json"}, b'{"error":{"message":"Entity already exists"}}'
        value = unpack_entity(payload) if self.binary else json.loads(payload)
        return (201, "Created", {"Content-Type": MESSAGE_PACK_MEDIA_TYPE}, pack_entity(value)) if self.binary else (
            201, "Created", {"Content-Type": "application/json"}, json.dumps(value).encode())


class InsertTests(unittest.TestCase):
    def tearDown(self):
        clear_config_cache()

    def test_sync_insert_and_conflicts_in_both_formats(self):
        for binary in (False, True):
            clear_config_cache()
            db = OnyxDatabase({"database_id": "db", "api_key": "key", "api_secret": "secret",
                               "wire_format": "msgpack" if binary else "json"})
            http = InsertHttp(binary)
            db._http = http
            row = {"id": "new", "value": 2}
            self.assertEqual(row, db.insert("Observation", row))
            self.assertEqual([row], db.insert("Observation", [row]))
            self.assertEqual("POST", http.calls[0][0])
            self.assertTrue(http.calls[0][1].endswith("/data/db/Observation"))
            db.save("Observation", row)
            self.assertEqual("PUT", http.calls[2][0])
            http.conflict = True
            with self.assertRaises(OnyxClientError) as caught:
                db.insert("Observation", row)
            self.assertEqual(409, caught.exception.status)
            self.assertIn("Entity already exists", str(caught.exception))
            self.assertEqual(4, len(http.calls))

    def test_async_insert_and_conflicts_in_both_formats(self):
        async def run(binary):
            clear_config_cache()
            db = OnyxDatabaseAsync({"database_id": "db", "api_key": "key", "api_secret": "secret",
                                    "wire_format": "msgpack" if binary else "json"})
            http = InsertHttp(binary)
            db._http = AsyncHttpClient(http)
            row = {"id": "new", "value": 2}
            self.assertEqual(row, await db.insert("Observation", row))
            self.assertEqual("POST", http.calls[0][0])
            http.conflict = True
            with self.assertRaises(OnyxClientError) as caught:
                await db.insert("Observation", row)
            self.assertEqual(409, caught.exception.status)
            self.assertIn("Entity already exists", str(caught.exception))
            self.assertEqual(2, len(http.calls))
        for binary in (False, True):
            asyncio.run(run(binary))
