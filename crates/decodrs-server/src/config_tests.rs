//! Tests for `config` on a small clap command (the logic is option-agnostic).

use std::path::PathBuf;

use clap::{Arg, ArgAction, Command};

use crate::config::{default_paths, effective_yaml, merge_argv_in};

fn cmd() -> Command {
    Command::new("t")
        .arg(Arg::new("config").long("config").env("TEST_DECODRS_CONFIG"))
        .arg(Arg::new("print-config").long("print-config").action(ArgAction::SetTrue))
        .arg(Arg::new("port").long("port").default_value("8080"))
        .arg(Arg::new("reasoning-effort").long("reasoning-effort").default_value("medium"))
        .arg(Arg::new("ctx").long("ctx").alias("ctx-size"))
        .arg(Arg::new("mock").long("mock").action(ArgAction::SetTrue))
        .arg(Arg::new("api-key").long("api-key").value_delimiter(',').action(ArgAction::Append))
        .arg(Arg::new("token").long("token").env("TEST_DECODRS_TOKEN"))
}

fn file(dir: &tempdir::T, text: &str) -> PathBuf {
    let p = dir.0.join("config.yaml");
    std::fs::write(&p, text).unwrap();
    p
}

/// Tiny temp dir (no extra dev-dependency).
mod tempdir {
    pub struct T(pub std::path::PathBuf);
    impl T {
        pub fn new(tag: &str) -> T {
            let p = std::env::temp_dir().join(format!("decodrs-cfg-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            T(p)
        }
    }
    impl Drop for T {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn run(yaml: &str, tag: &str, args: &[&str]) -> Result<clap::ArgMatches, String> {
    let d = tempdir::T::new(tag);
    let f = file(&d, yaml);
    let mut argv: Vec<String> = vec!["t".into(), "--config".into(), f.display().to_string()];
    argv.extend(args.iter().map(|s| s.to_string()));
    let l = merge_argv_in(&cmd(), argv, &[])?;
    cmd().try_get_matches_from(l.argv).map_err(|e| e.to_string())
}

#[test]
fn file_beats_default_and_command_line_beats_file() {
    let m = run("port: 9000\nreasoning_effort: low\n", "prec", &["--port", "7000"]).unwrap();
    assert_eq!(m.get_one::<String>("port").unwrap(), "7000");
    assert_eq!(m.get_one::<String>("reasoning-effort").unwrap(), "low");
}

#[test]
fn file_applies_when_not_on_the_command_line() {
    let m = run("port: 9000\n", "file", &[]).unwrap();
    assert_eq!(m.get_one::<String>("port").unwrap(), "9000");
}

#[test]
fn dashes_underscores_and_aliases() {
    let m = run("reasoning-effort: xhigh\nctx_size: 4096\n", "dash", &[]).unwrap();
    assert_eq!(m.get_one::<String>("reasoning-effort").unwrap(), "xhigh");
    assert_eq!(m.get_one::<String>("ctx").unwrap(), "4096");
}

#[test]
fn flags_and_lists() {
    let m = run("mock: true\napi_key: [a, b]\n", "flag", &[]).unwrap();
    assert!(m.get_flag("mock"));
    assert_eq!(m.get_many::<String>("api-key").unwrap().collect::<Vec<_>>(), ["a", "b"]);
    let m = run("mock: false\n", "flagoff", &[]).unwrap();
    assert!(!m.get_flag("mock"));
    let m = run("api_key: \"x,y\"\n", "comma", &[]).unwrap();
    assert_eq!(m.get_many::<String>("api-key").unwrap().count(), 2);
}

#[test]
fn environment_beats_file() {
    std::env::set_var("TEST_DECODRS_TOKEN", "from-env");
    let m = run("token: from-file\n", "env", &[]).unwrap();
    std::env::remove_var("TEST_DECODRS_TOKEN");
    assert_eq!(m.get_one::<String>("token").unwrap(), "from-env");
}

#[test]
fn unknown_key_names_key_and_file() {
    let e = run("prot: 1\n", "unk", &[]).unwrap_err();
    assert!(e.contains("unknown key 'prot'") && e.contains("config.yaml"), "{e}");
    let e = run("config: x\n", "self", &[]).unwrap_err();
    assert!(e.contains("unknown key 'config'"), "{e}");
}

#[test]
fn wrong_type_is_left_to_clap() {
    let d = tempdir::T::new("type");
    let f = file(&d, "flagx: 1\n");
    assert!(merge_argv_in(&cmd(), vec!["t".into(), "--config".into(), f.display().to_string()], &[]).is_err());
    let e = run("mock: maybe\n", "type2", &[]).unwrap_err();
    assert!(e.contains("true or false"), "{e}");
    let e = run("port: [1]\nmock: [x]\n", "type3", &[]);
    assert!(e.is_err());
}

#[test]
fn missing_explicit_file_is_an_error_but_no_file_is_fine() {
    let argv = vec!["t".into(), "--config".into(), "/nonexistent/x.yaml".into()];
    let e = merge_argv_in(&cmd(), argv, &[]).unwrap_err();
    assert!(e.contains("not found"), "{e}");
    let l = merge_argv_in(&cmd(), vec!["t".into()], &[PathBuf::from("/nonexistent/a.yaml")]).unwrap();
    assert_eq!(l.file, None);
}

#[test]
fn search_path_order() {
    let a = tempdir::T::new("sa");
    let b = tempdir::T::new("sb");
    let fb = file(&b, "port: 1\n");
    let l = merge_argv_in(&cmd(), vec!["t".into()], &[a.0.join("config.yaml"), fb.clone()]).unwrap();
    assert_eq!(l.file, Some(fb));
    let fa = file(&a, "port: 2\n");
    let l = merge_argv_in(&cmd(), vec!["t".into()], &[fa.clone(), b.0.join("config.yaml")]).unwrap();
    assert_eq!(l.file, Some(fa));
    assert_eq!(
        default_paths(Some("/x"), Some("/h")),
        [PathBuf::from("config.yaml"), PathBuf::from("/x/decodrs/config.yaml")]
    );
    assert_eq!(default_paths(None, Some("/h"))[1], PathBuf::from("/h/.config/decodrs/config.yaml"));
}

#[test]
fn print_config_round_trips() {
    let m = run("port: 9000\nmock: true\napi_key: k\n", "print", &[]).unwrap();
    let y = effective_yaml(&cmd(), &m, &["api-key"]);
    assert!(y.contains("port: 9000") && y.contains("mock: true") && y.contains("reasoning_effort: medium"), "{y}");
    assert!(!y.contains("k\n") && y.contains("# api_key: <set, not printed>"), "{y}");
    let d = tempdir::T::new("rt");
    let f = file(&d, &y);
    let l = merge_argv_in(&cmd(), vec!["t".into(), "--config".into(), f.display().to_string()], &[]).unwrap();
    let m2 = cmd().try_get_matches_from(l.argv).unwrap();
    assert_eq!(m2.get_one::<String>("port").unwrap(), "9000");
}
