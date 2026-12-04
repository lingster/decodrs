//! `--log-level` gates the real binary's stderr.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn http(port: u16, req: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

/// Run `--mock` at `level`, make one chat request, return stderr.
fn run(level: &str) -> String {
    let port = free_port();
    let mut c = Command::new(env!("CARGO_BIN_EXE_decodrs-server"))
        .args(["--mock", "--port", &port.to_string(), "--log-level", level])
        .env("XDG_CONFIG_HOME", "/nonexistent")
        .env("HOME", "/nonexistent")
        .env_remove("DECODRS_CONFIG")
        .env_remove("DECODRS_API_KEY")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let t = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t.elapsed() < Duration::from_secs(20), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":5}"#;
    let r = http(port, &format!("POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    assert!(r.starts_with("HTTP/1.0 200") || r.starts_with("HTTP/1.1 200"), "{r}");
    std::thread::sleep(Duration::from_millis(200));
    c.kill().unwrap();
    let mut err = String::new();
    c.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    err
}

#[test]
fn level_gates_request_lines() {
    let quiet = run("quiet");
    assert!(quiet.contains("listening on"), "{quiet}");
    assert!(!quiet.contains("print_timing") && !quiet.contains("srv  request:"), "{quiet}");

    let normal = run("normal");
    assert!(normal.contains("listening on") && normal.contains("print_timing"), "{normal}");
    assert!(!normal.contains("srv  request:"), "{normal}");

    let debug = run("debug");
    assert!(debug.contains("print_timing") && debug.contains("srv  request: POST /v1/chat/completions -> 200"), "{debug}");
}
