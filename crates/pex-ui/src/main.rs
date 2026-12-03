//! Pex desktop surfaces: the bottom-edge mini-player and Pex Studio.
//!
//! Entry point only: parse arguments, then hand off to the matching runner.
//! - `player` — ambient overlay mini-player
//! - `studio` — full reader / rules / voices / models window
//! - `daemon`, `capture`, `export` — shared plumbing behind both

mod capture;
mod daemon;
mod export;
mod player;
mod studio;
mod theme;

use std::path::PathBuf;

use pex_core::config::PexConfig;

fn parse_pex_args() -> (PathBuf, Option<String>, Vec<String>, bool, bool) {
    let mut socket = PexConfig::socket_path();
    let mut loading = None;
    let mut passthrough = Vec::new();
    let mut headless = false;
    let mut studio = false;

    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--studio" => studio = true,
            "--socket" => {
                if let Some(val) = iter.next() {
                    socket = PathBuf::from(val);
                }
            }
            "--loading" => {
                loading = iter.next();
            }
            flag @ ("--snap" | "--tree" | "--scene" | "--script" | "--trace" | "--strip"
            | "--video" | "--html" | "--desktop") => {
                headless = true;
                passthrough.push(flag.to_string());
                if let Some(val) = iter.next() {
                    passthrough.push(val);
                }
            }
            other if other.starts_with('-') => passthrough.push(other.to_string()),
            _ => {}
        }
    }
    (socket, loading, passthrough, headless, studio)
}

fn main() {
    let (socket, loading_model, rune_args, headless, studio) = parse_pex_args();

    let mut args = vec!["pex-ui".to_string()];
    args.extend(rune_args);

    if headless && studio {
        studio::run::run_headless(socket, args);
    } else if headless {
        player::run::run_headless(socket, loading_model, args);
    } else if studio {
        studio::run::run(socket, args);
    } else {
        player::run::run_overlay(socket, loading_model, args);
    }
}
