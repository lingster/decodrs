import io, os, sys, unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import throughput


class CompletionStreamTests(unittest.TestCase):
    def request(self, tail):
        response = io.BytesIO(b'data: {"choices":[{"text":"hello"}]}\n\n' + tail)
        response.status = 200
        with patch("http.client.HTTPConnection") as connect:
            connect.return_value.getresponse.return_value = response
            result = throughput.one_request("http://localhost", "m", {"id": 0, "prompt": "hi", "max_tokens": 5})
            connect.return_value.close.assert_called_once()
            return result

    def test_partial_text_before_disconnect(self):
        result = self.request(b'')
        self.assertIn("without [DONE]", result["error"] or "")
        self.assertNotIn("gen", result)

    def test_error_followed_by_done(self):
        result = self.request(b'data: {"error":{"message":"engine stopped"}}\n\ndata: [DONE]\n\n')
        self.assertIn("engine stopped", result["error"] or "")
        self.assertNotIn("gen", result)

    def test_complete_stream_with_and_without_usage(self):
        for usage, expected in [(b'data: {"usage":{"completion_tokens":5}}\n\n', 5), (b'', 1)]:
            result = self.request(usage + b'data: [DONE]\n\n')
            self.assertIsNone(result["error"])
            self.assertEqual(result["gen"], expected)
