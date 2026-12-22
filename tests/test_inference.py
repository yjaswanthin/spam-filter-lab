import json
import shutil
import subprocess
import sys
import threading
import unittest
from http.client import HTTPConnection

from spamfilter.model import MAX_WORDS, ROOT, WEB, Model, words
from spamfilter.serve import MAX_BYTES, make_server

MEETING = "Can you review the project schedule before our team meeting on Thursday? Thanks."
OFFER = "Congratulations! You have won a free cash prize. Click here to claim your exclusive offer now."
BORDERLINE = "Please review this special offer before Friday."


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model.load()

    def test_normalization(self):
        self.assertEqual(words("Hi, I have 24 HOURS!"), ["hi", "have", "hours"])
        self.assertEqual(len(words("many " * 5000)), MAX_WORDS)
        self.assertEqual(self.model.score(MEETING), self.model.score(MEETING.upper()))

    def test_empty_and_bad_thresholds(self):
        for text in ("", " ", "100%?!"):
            with self.assertRaises(ValueError):
                self.model.predict(text)
        for t in (0, 1, -1, True, "0.1", float("nan")):
            with self.assertRaises(ValueError):
                self.model.predict(MEETING, t)

    def test_sample_messages(self):
        self.assertEqual(self.model.predict(MEETING)["label"], "ham")
        self.assertEqual(self.model.predict(OFFER)["label"], "spam")

    def test_threshold_is_inclusive_and_does_not_change_score(self):
        score = self.model.score(BORDERLINE)
        self.assertEqual(self.model.predict(BORDERLINE, score)["label"], "spam")
        above = self.model.predict(BORDERLINE, score + .001)
        self.assertEqual(above["label"], "ham")
        self.assertEqual(above["score"], score)

    def test_cli_reads_stdin(self):
        response = subprocess.check_output(
            [sys.executable, "-m", "spamfilter"], cwd=ROOT, text=True, input=MEETING
        )
        self.assertEqual(json.loads(response), self.model.predict(MEETING))

    @unittest.skipUnless(shutil.which("node"), "Node.js needed for browser parity")
    def test_javascript_matches_python(self):
        texts = [MEETING, OFFER, BORDERLINE, "Hello there! HELLO...", "café, plan #39", "the " * 4050]
        script = """
        const score = require('./web/scorer.js')(require('./web/model.json'));
        const texts = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        console.log(JSON.stringify(texts.map(t => score(t))));
        """
        output = subprocess.check_output(
            ["node", "-e", script], cwd=ROOT, text=True, input=json.dumps(texts)
        )
        for text, js in zip(texts, json.loads(output), strict=True):
            py = self.model.predict(text)
            self.assertEqual(js["label"], py["label"])
            self.assertAlmostEqual(js["score"], py["score"], places=12)
            self.assertEqual(js["threshold"], py["threshold"])


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, path, data=None, mime="application/json"):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            method = "GET" if data is None else "POST"
            conn.request(method, path, body=data, headers={"Content-Type": mime})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_prediction(self):
        status, body = self.request("/api/predict", json.dumps({"text": BORDERLINE, "threshold": .51}))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), Model.load().predict(BORDERLINE, .51))

    def test_invalid_request(self):
        for bad in ("{}", "{", "[]", '{"text": true}', '{"text": " "}', '{"text": "hello", "threshold": 2}'):
            self.assertEqual(self.request("/api/predict", bad)[0], 400)
        self.assertEqual(self.request("/api/predict", "x", "text/plain")[0], 415)
        self.assertEqual(self.request("/api/predict", "x" * (MAX_BYTES + 1))[0], 413)

    def test_static_files_and_metrics(self):
        for path in ("/", "/web/scorer.js", "/web/lab.js", "/web/lab.css", "/web/metrics.json", "/web/model.json"):
            self.assertEqual(self.request(path)[0], 200)
        self.assertEqual(self.request("/api/metrics")[1], (WEB / "metrics.json").read_bytes())
        for path in ("/data/dataset.csv", "/../README.md", "/spamfilter/serve.py"):
            self.assertEqual(self.request(path)[0], 404)
