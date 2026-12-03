"""Tests for agentbench.py. Run: python3 -m unittest discover -s bench   (localhost only)."""
import http.server, json, os, sys, threading, time, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentbench as ab


class FakeServer:
    """Tiny OpenAI-style streaming server. `behave(index, body)` returns a dict with any of:
    delay (s before first token), tokens (count), tok_delay, status (HTTP error), drop_after
    (close the socket after that many tokens), cached (int, reported as timings.cache_n),
    cached_style ("llama"|"openai"), no_usage, text (reply text)."""

    def __init__(self, behave=None):
        self.behave = behave or (lambda i, b: {})
        self.arrivals = []   # (monotonic time, body)
        self.finished = []   # (monotonic time, key)
        self.lock = threading.Lock()
        self.inflight = self.peak = 0
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                body = b'{"data":[{"id":"fake"}]}'
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    i = len(outer.arrivals)
                    outer.arrivals.append((time.monotonic(), body))
                    outer.inflight += 1
                    outer.peak = max(outer.peak, outer.inflight)
                try:
                    self.respond(i, body, outer.behave(i, body))
                finally:
                    with outer.lock:
                        outer.inflight -= 1
                        outer.finished.append((time.monotonic(), i))

            def respond(self, i, body, b):
                if b.get("status"):
                    msg = b'{"error":"boom"}'
                    self.send_response(b["status"])
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                time.sleep(b.get("delay", 0))
                text = b.get("text")
                n = len(text) if text else b.get("tokens", 3)
                send = lambda o: (self.wfile.write(b"data: " + json.dumps(o).encode() + b"\n\n"), self.wfile.flush())
                send({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
                for k in range(n):
                    if b.get("drop_after") is not None and k >= b["drop_after"]:
                        return  # no [DONE]: connection simply ends
                    time.sleep(b.get("tok_delay", 0))
                    send({"choices": [{"delta": {"content": text[k] if text else "x"}}]})
                if not b.get("no_usage"):
                    plen = sum(len(m.get("content") or "") for m in body["messages"])
                    u = {"choices": [], "usage": {"prompt_tokens": plen, "completion_tokens": n}}
                    if b.get("cached") is not None:
                        if b.get("cached_style") == "openai":
                            u["usage"]["prompt_tokens_details"] = {"cached_tokens": b["cached"]}
                        else:
                            u["timings"] = {"cache_n": b["cached"]}
                    send(u)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def user(text):
    return {"role": "user", "content": text}


def asst(text):
    return {"role": "assistant", "content": text}


def tiny_trace():
    """lead.0, lead.1; a0.0 and a1.0 wait for lead.1 then think 200 ms; lead.2 waits for both."""
    lead = {"id": "lead", "turns": [
        {"append": [user("L0")], "reply": asst("fixedL0"), "think_ms": 0},
        {"append": [user("L1")], "reply": asst("fixedL1"), "think_ms": 0},
        {"append": [user("L2")], "reply": None, "think_ms": 0, "after": ["a0.0", "a1.1"]}]}
    subs = [{"id": s, "turns": [
        {"append": [user(f"{s}t0")], "reply": asst(f"fixed{s}0"), "think_ms": 200, "after": ["lead.1"]},
        {"append": [user(f"{s}t1")], "reply": None, "think_ms": 100}]} for s in ("a0", "a1")]
    return {"format": ab.FORMAT, "agents": [lead] + subs}


def first_text(body):
    return body["messages"][0]["content"]


def last_text(body):
    return body["messages"][-1]["content"]


class TraceTests(unittest.TestCase):
    def test_gen_deterministic(self):
        a = ab.gen_trace(system_tokens=500, subagents=3, turns=3, seed=7, text="word " * 5000)
        b = ab.gen_trace(system_tokens=500, subagents=3, turns=3, seed=7, text="word " * 5000)
        c = ab.gen_trace(system_tokens=500, subagents=3, turns=3, seed=8, text="word " * 5000)
        self.assertEqual(json.dumps(a), json.dumps(b))
        self.assertNotEqual(json.dumps(a), json.dumps(c))

    def test_gen_deterministic_with_real_filler(self):
        a = ab.gen_trace(system_tokens=2000, subagents=2, turns=2, seed=3)
        b = ab.gen_trace(system_tokens=2000, subagents=2, turns=2, seed=3)
        self.assertEqual(json.dumps(a), json.dumps(b))

    def test_gen_shape(self):
        t = ab.gen_trace(system_tokens=3000, subagents=4, turns=3, lead_turns=4, seed=1)
        ab.validate(t)
        self.assertEqual([a["id"] for a in t["agents"]], ["lead", "sub0", "sub1", "sub2", "sub3"])
        lead, subs = t["agents"][0], t["agents"][1:]
        self.assertEqual(len(lead["turns"]), 4)
        self.assertTrue(all(len(s["turns"]) == 3 for s in subs))
        # shared prefix: same system message and tools, different tasks
        sys_msgs = {json.dumps(a["turns"][0]["append"][0]) for a in t["agents"]}
        self.assertEqual(len(sys_msgs), 1)
        self.assertEqual(len({s["turns"][0]["append"][1]["content"] for s in subs}), 4)
        # burst after lead.1; lead.2 waits for every subagent's last turn
        self.assertTrue(all(s["turns"][0]["after"] == ["lead.1"] for s in subs))
        self.assertEqual(lead["turns"][2]["after"], [f"sub{i}.2" for i in range(4)])
        # the lead's spawn reply has one call per subagent, each answered by a tool message
        self.assertEqual(len(lead["turns"][1]["reply"]["tool_calls"]), 4)
        self.assertEqual(len(lead["turns"][2]["append"]), 4)
        # size: about 3000 tokens x 4 chars for system + tools
        n = len(sys_msgs.pop()) + len(json.dumps(t["tools"]))
        self.assertAlmostEqual(n, 3000 * 4, delta=1500)
        # later turns contain earlier messages
        s0 = subs[0]
        m0 = ab.agent_messages(s0, 0, {})
        m2 = ab.agent_messages(s0, 2, {})
        self.assertEqual(m2[:len(m0)], m0)
        self.assertEqual(m2[len(m0)], s0["turns"][0]["reply"])
        self.assertEqual(len(m2), 2 + 2 * 2)  # system, task, (reply, result) x2

    def test_validate_rejects_cycle_and_unknown(self):
        t = tiny_trace()
        t["agents"][0]["turns"][0]["after"] = ["lead.2"]
        with self.assertRaises(ValueError):
            ab.validate(t)
        t = tiny_trace()
        t["agents"][0]["turns"][0]["after"] = ["nobody.0"]
        with self.assertRaises(ValueError):
            ab.validate(t)

    def test_live_replies_replace_fixed(self):
        a = tiny_trace()["agents"][0]
        m = ab.agent_messages(a, 1, {0: asst("LIVE")})
        self.assertEqual([x["content"] for x in m], ["L0", "LIVE", "L1"])

    def test_converter(self):
        sysm = {"role": "system", "content": "S"}
        b1 = {"messages": [sysm, user("q1")], "tools": [{"x": 1}], "max_tokens": 50}
        b2 = {"messages": [sysm, user("q1"), asst("a1"), {"role": "tool", "tool_call_id": "c", "content": "r"}], "tools": [{"x": 1}]}
        b3 = {"messages": [sysm, user("other")], "max_completion_tokens": 20}
        log = [{"t": 10.0, "t_end": 11.0, "body": b1}, {"t": 10.5, "body": b3}, {"t": 12.5, "body": b2}]
        p = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"agentbench_log_{os.getpid()}.jsonl")
        with open(p, "w") as f:
            f.write("\n".join(json.dumps(x) for x in log))
        try:
            t = ab.convert_log(p)
        finally:
            os.unlink(p)
        self.assertEqual(len(t["agents"]), 2)
        a0, a1 = t["agents"]
        self.assertEqual(len(a0["turns"]), 2)
        self.assertEqual(a0["turns"][0]["reply"], asst("a1"))
        self.assertEqual(a0["turns"][1]["append"], [b2["messages"][3]])
        self.assertEqual(a0["turns"][1]["think_ms"], 1500)  # 12.5 - t_end 11.0
        self.assertEqual(a1["turns"][0]["think_ms"], 500)   # starts at its offset
        self.assertEqual(a1["turns"][0]["max_tokens"], 20)
        self.assertEqual(a0["tools"], [{"x": 1}])

    def test_converter_on_repo_fixture(self):
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates", "decodrs-chat", "tests",
                         "fixtures", "opencode_request.json")
        if not os.path.exists(f):
            self.skipTest("fixture not present")
        t = ab.convert_log(f)
        self.assertEqual(len(t["agents"]), 1)
        body = ab.read_json(f)
        self.assertEqual(ab.agent_messages(t["agents"][0], 0, {}), body["messages"])
        self.assertEqual(len(t["agents"][0]["tools"]), len(body["tools"]))


class MetricTests(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(ab.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(ab.percentile([5], 95), 5)
        self.assertAlmostEqual(ab.percentile(list(range(1, 101)), 95), 95.05)
        self.assertIsNone(ab.percentile([], 50))

    def canned(self, usage_extra=None):
        ch = lambda c: "data: " + json.dumps({"choices": [{"delta": {"content": c}}]})
        usage = {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 5}}
        usage.update(usage_extra or {})
        return [": keepalive", ch(""), ch("a"), ch("b"), ch("c"), ch("d"), ch("e"), "data: " + json.dumps(usage), "data: [DONE]"]

    def test_stream_maths(self):
        # send at t=10; pieces arrive at 12 (first), 12.5, 13, 13.5, 14 ; usage says 5 tokens
        times = iter([12.0, 12.5, 13.0, 13.5, 14.0])
        r = ab.consume_stream(self.canned(), 10.0, clock=lambda: next(times))
        self.assertIsNone(r["error"])
        self.assertAlmostEqual(r["ttft_s"], 2.0)
        self.assertAlmostEqual(r["decode_tok_s"], 4 / 2.0)
        self.assertEqual((r["prompt_tokens"], r["completion_tokens"]), (1000, 5))
        self.assertIsNone(r["cached_tokens"])
        self.assertEqual(r["text"], "abcde")

    def test_cached_tokens_both_styles(self):
        t = iter([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        r = ab.consume_stream(self.canned({"timings": {"cache_n": 700}}), 0, clock=lambda: next(t))
        self.assertEqual(r["cached_tokens"], 700)
        t = iter([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        c = self.canned()
        c[-2] = "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 5,
                                                                  "prompt_tokens_details": {"cached_tokens": 640}}})
        self.assertEqual(ab.consume_stream(c, 0, clock=lambda: next(t))["cached_tokens"], 640)

    def test_stream_without_done_is_an_error(self):
        t = iter(range(1, 20))
        r = ab.consume_stream(self.canned()[:-1], 0, clock=lambda: next(t))
        self.assertIn("without [DONE]", r["error"])

    def test_error_event(self):
        r = ab.consume_stream(['data: {"error": {"message": "oom"}}'], 0)
        self.assertIn("oom", r["error"])

    def test_summary(self):
        recs = [dict(turn=f"a.{i}", error=None, ttft_s=t, decode_tok_s=d, prompt_tokens=1000, cached_tokens=c,
                     completion_tokens=10) for i, (t, d, c) in enumerate([(1, 10, 0), (2, 20, 900), (3, 30, 900), (4, 40, 900)])]
        recs.append(dict(turn="a.9", error="boom", ttft_s=None, decode_tok_s=None, prompt_tokens=None,
                         cached_tokens=None, completion_tokens=None))
        s = ab.summarize(recs, 20.0, 3)
        self.assertEqual((s["requests"], s["errors"], s["peak_in_flight"]), (5, 1, 3))
        self.assertEqual(s["ttft_p50_s"], 2.5)
        self.assertEqual(s["gen_tok_s"], 40 / 20.0)
        self.assertEqual(s["prompt_tokens"], 4000)
        self.assertEqual(s["prompt_tokens_cached"], 2700)
        self.assertEqual(s["prompt_tokens_evaluated"], 1300)
        self.assertAlmostEqual(s["prefix_hit_rate"], 0.675)

    def test_summary_without_cache_info(self):
        recs = [dict(turn="a.0", error=None, ttft_s=1, decode_tok_s=None, prompt_tokens=10, cached_tokens=None, completion_tokens=1)]
        s = ab.summarize(recs, 1.0, 1)
        self.assertIsNone(s["prefix_hit_rate"])
        self.assertIsNone(s["prompt_tokens_evaluated"])


class RunnerTests(unittest.TestCase):
    def run_trace(self, srv, trace=None, **kw):
        r = ab.Runner(srv.url, trace or tiny_trace(), **kw)
        return r.run()

    def test_schedule_after_and_think(self):
        srv = FakeServer(lambda i, b: {"delay": 0.05, "tokens": 2})
        try:
            t0 = time.monotonic()
            recs, s = self.run_trace(srv)
        finally:
            srv.close()
        self.assertEqual(s["errors"], 0)
        at = {last_text(b): t for t, b in srv.arrivals}
        done = {last_text(srv.arrivals[i][1]): t for t, i in srv.finished}
        self.assertEqual(len(at), 7)
        # lead.0 -> lead.1 sequential
        self.assertGreaterEqual(at["L1"], done["L0"])
        # subagents wait for lead.1 to finish, then think 200 ms
        for sname in ("a0", "a1"):
            self.assertGreaterEqual(at[f"{sname}t0"], done["L1"] + 0.2 - 0.01)
            self.assertGreaterEqual(at[f"{sname}t1"], done[f"{sname}t0"] + 0.1 - 0.01)
        # the two subagents ran concurrently: their first requests arrive close together
        self.assertLess(abs(at["a0t0"] - at["a1t0"]), 0.15)
        self.assertGreaterEqual(srv.peak, 2)
        self.assertGreaterEqual(s["peak_in_flight"], 2)
        # lead.2 waits for a0.0 and a1.1 (the other agent's second turn is not required, but is
        # sequenced behind its own first turn)
        self.assertGreaterEqual(at["L2"], done["a1t1"])

    def test_time_scale(self):
        tr = tiny_trace()
        for a in tr["agents"]:
            for t in a["turns"]:
                t["think_ms"] = 30000
        srv = FakeServer()
        try:
            t0 = time.monotonic()
            recs, s = self.run_trace(srv, tr, time_scale=0.001)
        finally:
            srv.close()
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(s["errors"], 0)

    def test_concurrency_cap(self):
        srv = FakeServer(lambda i, b: {"delay": 0.1})
        try:
            recs, s = self.run_trace(srv, cap=1)
        finally:
            srv.close()
        self.assertEqual(srv.peak, 1)
        self.assertEqual(s["peak_in_flight"], 1)
        self.assertTrue(any(r["cap_wait_s"] > 0.05 for r in recs))

    def test_fixed_replies_by_default_live_on_request(self):
        def behave(i, b):
            return {"text": "LIVE" if True else ""}
        for live in (False, True):
            srv = FakeServer(behave)
            try:
                self.run_trace(srv, live=live)
            finally:
                srv.close()
            second = [b for _, b in srv.arrivals if last_text(b) == "L1"][0]
            self.assertEqual(second["messages"][1]["content"], "LIVE" if live else "fixedL0")
            self.assertEqual(second["temperature"], 0)
            self.assertTrue(second["stream"])

    def test_cached_tokens_reported(self):
        srv = FakeServer(lambda i, b: {"cached": 5, "cached_style": "openai" if i % 2 else "llama"})
        try:
            recs, s = self.run_trace(srv)
        finally:
            srv.close()
        self.assertEqual(s["cache_reported_requests"], 7)
        self.assertEqual(s["prompt_tokens_cached"], 35)
        self.assertEqual(s["prompt_tokens_evaluated"], s["prompt_tokens"] - 35)

    def test_no_usage_server(self):
        srv = FakeServer(lambda i, b: {"no_usage": True})
        try:
            recs, s = self.run_trace(srv)
        finally:
            srv.close()
        self.assertEqual(s["requests_without_usage"], 7)
        self.assertIsNone(s["prefix_hit_rate"])

    def test_survives_errors_midstream_http_drop_and_timeout(self):
        def behave(i, b):
            t = last_text(b)
            if t == "L1":
                return {"drop_after": 1, "tokens": 5}      # connection dies mid-stream
            if t == "a0t0":
                return {"status": 500}                      # HTTP error
            if t == "a1t0":
                return {"delay": 3}                         # stalls past the 0.5 s timeout
            return {}
        srv = FakeServer(behave)
        try:
            t0 = time.monotonic()
            recs, s = self.run_trace(srv, timeout=0.5)
            took = time.monotonic() - t0
        finally:
            srv.close()
        self.assertLess(took, 10)
        self.assertEqual(s["requests"], 7)        # nothing silently dropped
        self.assertEqual(s["errors"], 3)
        err = {r["turn"]: r["error"] for r in recs if r["error"]}
        self.assertIn("without [DONE]", err["lead.1"])
        self.assertIn("HTTP 500", err["a0.0"])
        self.assertIn("a1.0", err)
        # dependents still ran
        self.assertEqual({r["turn"] for r in recs if not r["error"]}, {"lead.0", "a0.1", "a1.1", "lead.2"})

    def test_connection_refused_is_reported(self):
        srv = FakeServer()
        url = srv.url
        srv.close()
        r = ab.Runner(url, tiny_trace(), timeout=2)
        recs, s = r.run()
        self.assertEqual(s["errors"], 7)

    def test_sender_exception_does_not_hang(self):
        def bad(base, body, timeout):
            raise RuntimeError("bug")
        r = ab.Runner("http://x", tiny_trace(), sender=bad)
        recs, s = r.run()
        self.assertEqual(s["errors"], 7)

    def test_salt_is_applied_to_first_message_only(self):
        srv = FakeServer()
        try:
            self.run_trace(srv, salt="s1")
        finally:
            srv.close()
        for _, b in srv.arrivals:
            self.assertTrue(first_text(b).startswith("[s1] "))
            self.assertEqual(sum(str(x.get("content")).startswith("[s1]") for x in b["messages"]), 1)

    def test_compare_prints(self):
        import io
        srv = FakeServer()
        try:
            recs, s = self.run_trace(srv)
        finally:
            srv.close()
        d = os.environ.get("TMPDIR", "/tmp")
        files = []
        for lab in ("A", "B"):
            f = os.path.join(d, f"agentbench_cmp_{os.getpid()}_{lab}.json")
            ab.write_json(f, {"label": lab, "summary": s, "options": {}, "trace_sha256": "x"})
            files.append(f)
        out = io.StringIO()
        try:
            ab.compare(files, out)
        finally:
            for f in files:
                os.unlink(f)
        self.assertIn("wall time", out.getvalue())
        self.assertIn("(1.00x)", out.getvalue())


if __name__ == "__main__":
    unittest.main()
