//! The real binary: config file merge, `--print-config`, and errors.

use std::process::{Command, Output};

fn bin(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_decodrs-server"));
    c.args(args).env_remove("DECODRS_CONFIG").env_remove("DECODRS_API_KEY").env("XDG_CONFIG_HOME", "/nonexistent").env("HOME", "/nonexistent");
    for (k, v) in envs {
        c.env(k, v);
    }
    c.output().unwrap()
}

fn cfg(tag: &str, text: &str) -> String {
    let p = std::env::temp_dir().join(format!("decodrs-cli-{tag}-{}.yaml", std::process::id()));
    std::fs::write(&p, text).unwrap();
    p.display().to_string()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

#[test]
fn file_values_are_defaults_and_flags_override() {
    let f = cfg("a", "port: 9123\nalias: from-file\nctx: 2048\nmock: true\nreasoning_effort: low\napi_key: [k1, k2]\n");
    let o = bin(&["--config", &f, "--print-config", "--port", "9999"], &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let y = out(&o);
    assert!(y.contains("port: 9999") && y.contains("alias: from-file") && y.contains("ctx: 2048"), "{y}");
    assert!(y.contains("mock: true") && y.contains("reasoning_effort: low") && y.contains("host: 127.0.0.1"), "{y}");
    assert!(!y.contains("print_config") && !y.contains("config:"), "{y}");
    assert!(!y.contains("k1") && y.contains("# api_key"), "{y}");
}

#[test]
fn environment_beats_the_file() {
    let f = cfg("b", "port: 9123\n");
    let o = bin(&["--print-config"], &[("DECODRS_CONFIG", &f)]);
    assert!(out(&o).contains("port: 9123"));
    let f2 = cfg("b2", "api_key: file-key\n");
    let o = bin(&["--config", &f2, "--print-config"], &[("DECODRS_API_KEY", "env-key")]);
    assert!(out(&o).contains("# api_key"), "{}", out(&o));
}

#[test]
fn unknown_key_and_missing_file_fail() {
    let f = cfg("c", "prot: 1\n");
    let o = bin(&["--config", &f, "--print-config"], &[]);
    assert_eq!(o.status.code(), Some(2));
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("unknown key 'prot'") && e.contains(&f), "{e}");
    let o = bin(&["--config", "/nonexistent/x.yaml", "--print-config"], &[]);
    assert_eq!(o.status.code(), Some(2));
    let f = cfg("d", "port: eighty\n");
    let o = bin(&["--config", &f, "--print-config"], &[]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("--port"));
}
