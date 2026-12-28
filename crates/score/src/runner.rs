//! Runs one engine session, optionally under fire, and classifies the result.
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const MODES: [&str; 2] = ["plain", "shielded"];

#[derive(Clone)]
pub struct Cfg {
    pub engine: PathBuf,
    pub gun: PathBuf,
    pub model: String,
    pub tokens: u64,
    pub pace_ms: u64,
}

pub struct Shot {
    pub flips: u64,
    pub seed: u64,
    pub duration: Duration,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum End {
    Done,
    Crashed,
    Hung,
}

pub struct RunOut {
    pub end: End,
    pub text: Vec<u8>,
    pub wall: Duration,
    pub delivered: Option<u64>,
    pub mean_mb: Option<f64>,
}

/// Pids of live (non-zombie) processes in session `sid`.
fn session_pids(sid: i32) -> Vec<i32> {
    let Ok(rd) = std::fs::read_dir("/proc") else { return vec![] };
    rd.flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<i32>().ok())
        .filter(|pid| {
            let Ok(s) = std::fs::read(format!("/proc/{pid}/stat")) else { return false };
            let s = String::from_utf8_lossy(&s);
            let Some(i) = s.rfind(')') else { return false };
            let f: Vec<&str> = s[i + 1..].split_whitespace().collect();
            f.len() > 3 && f[0] != "Z" && f[0] != "X" && f[3].parse() == Ok(sid)
        })
        .collect()
}

/// Guards respawn each other, so freeze first, then kill, until none remain.
fn kill_session(sid: i32) {
    let end = Instant::now() + Duration::from_secs(3);
    loop {
        let p = session_pids(sid);
        if p.is_empty() {
            return;
        }
        for sig in [libc::SIGSTOP, libc::SIGKILL] {
            for &x in &p {
                unsafe { libc::kill(x, sig) };
            }
        }
        if Instant::now() > end {
            eprintln!("warning: session {sid} still has live processes: {p:?}");
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Numeric value of a top-level key in the gun's flat JSON line.
fn json_num(s: &str, key: &str) -> Option<f64> {
    let k = format!("\"{key}\"");
    let r = s[s.find(&k)? + k.len()..].trim_start().strip_prefix(':')?.trim_start();
    let e = r.find(|c: char| !"+-.eE0123456789".contains(c)).unwrap_or(r.len());
    r[..e].parse().ok()
}

fn finish_gun(mut g: Child, limit: Duration) -> (Option<u64>, Option<f64>) {
    let t = Instant::now();
    while matches!(g.try_wait(), Ok(None)) {
        if t.elapsed() > limit {
            let _ = g.kill();
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let Ok(o) = g.wait_with_output() else { return (None, None) };
    let s = String::from_utf8_lossy(&o.stdout);
    let line = s.lines().rev().find(|l| l.trim_start().starts_with('{')).unwrap_or("");
    (json_num(line, "delivered").map(|x| x as u64), json_num(line, "mean_mb"))
}

pub fn run(c: &Cfg, mode: &str, prompt: &str, shot: Option<&Shot>, timeout: Duration, poll: Duration) -> Result<RunOut, String> {
    static ID: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("score-{}-{}", std::process::id(), ID.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let r = run_in(c, mode, prompt, shot, timeout, poll, &dir);
    let _ = std::fs::remove_dir_all(&dir);
    r
}

fn run_in(c: &Cfg, mode: &str, prompt: &str, shot: Option<&Shot>, timeout: Duration, poll: Duration, dir: &Path) -> Result<RunOut, String> {
    let out = dir.join("out.txt");
    let done = dir.join("out.txt.done");
    let mut cmd = Command::new(&c.engine);
    cmd.args(["run", "--model", &c.model, "--prompt", prompt, "--mode", mode])
        .args(["--tokens", &c.tokens.to_string(), "--pace-ms", &c.pace_ms.to_string()])
        .arg("--out")
        .arg(&out)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(if shot.is_none() { Stdio::inherit() } else { Stdio::null() });
    unsafe {
        cmd.pre_exec(|| if libc::setsid() < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) });
    }
    let start = Instant::now();
    let mut child = cmd.spawn().map_err(|e| format!("engine {}: {e}", c.engine.display()))?;
    // Not reaped until the end, so this pid (= session id) cannot be reused.
    let sid = child.id() as i32;
    let gun = match shot {
        None => None,
        Some(s) => {
            let g = Command::new(&c.gun)
                .args(["fire", "--session", &sid.to_string(), "--flips", &s.flips.to_string()])
                .args(["--duration-ms", &s.duration.as_millis().max(1).to_string(), "--seed", &s.seed.to_string()])
                .arg("--log")
                .arg(dir.join("gun.log"))
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();
            match g {
                Ok(g) => Some(g),
                Err(e) => {
                    kill_session(sid);
                    let _ = child.wait();
                    return Err(format!("gun {}: {e}", c.gun.display()));
                }
            }
        }
    };
    let mut empty = 0;
    let end = loop {
        if done.exists() {
            break End::Done;
        }
        if start.elapsed() > timeout {
            break End::Hung;
        }
        // A /proc scan can miss a process forked mid-scan: need 3 empty scans.
        empty = if session_pids(sid).is_empty() { empty + 1 } else { 0 };
        if empty >= 3 {
            break if done.exists() { End::Done } else { End::Crashed };
        }
        std::thread::sleep(poll);
    };
    let wall = start.elapsed();
    let text = std::fs::read(&out).unwrap_or_default();
    kill_session(sid);
    let _ = child.wait();
    let (delivered, mean_mb) = match (gun, shot) {
        (Some(g), Some(s)) => finish_gun(g, s.duration + Duration::from_millis(500)),
        _ => (None, None),
    };
    Ok(RunOut { end, text, wall, delivered, mean_mb })
}

#[cfg(test)]
mod tests {
    #[test]
    fn json() {
        let s = r#"{"planned":10,"delivered":7,"by_region":{"heap":7},"mean_mb":12.5}"#;
        assert_eq!(super::json_num(s, "delivered"), Some(7.0));
        assert_eq!(super::json_num(s, "mean_mb"), Some(12.5));
    }
}
