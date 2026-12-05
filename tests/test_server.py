import json, threading, unittest, urllib.request
from specdec.server import make_server

class TestServer(unittest.TestCase):
    def test_stream_with_stub_models(self):
        srv = make_server(port=0); threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = (f"http://127.0.0.1:{srv.server_address[1]}/api/run?prompt=hi&draft=stub-draft&target=stub-target"
               "&k=3&temperature=0.7&max_tokens=30&baseline=1")
        evs = [json.loads(l[6:]) for l in urllib.request.urlopen(url).read().decode().splitlines() if l.startswith("data: ")]
        srv.shutdown()
        done = {e["mode"]: e for e in evs if e["ev"] == "done"}
        self.assertEqual(set(done), {"speculative", "baseline"})
        self.assertTrue(all(d["tokens"] == 30 for d in done.values()))
        self.assertIsNotNone(done["speculative"]["acceptance"])

    def test_rejects_unlisted_model(self):
        srv = make_server(port=0); threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = (f"http://127.0.0.1:{srv.server_address[1]}/api/run?prompt=x&draft=evil/model&target=stub-target"
               "&k=2&temperature=1&max_tokens=8")
        body = urllib.request.urlopen(url).read().decode(); srv.shutdown()
        self.assertIn("not allowlisted", body)
