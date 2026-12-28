//! Kills the engine's own processes mid-run and checks that the shielded text
//! still equals the plain text, byte for byte.
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../model/tiny.bin");
const TOKENS: usize = 120;
const LIMIT: Duration = Duration::from_secs(15);

struct TempDir(PathBuf);
impl TempDir {
    fn new(name: &str) -> Self {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let d = std::env::temp_dir().join(format!("engine-{name}-{}-{t}", std::process::id()));
        std::fs::create_dir(&d).unwrap();
        TempDir(d)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

/// One engine run in its own session; the session id is the launched pid.
struct Run { child: Child, sid: i32, out: PathBuf }

fn with(p: &Path, suffix: &str) -> PathBuf { PathBuf::from(format!("{}{suffix}", p.display())) }

impl Run {
    fn start(dir: &TempDir, mode: &str, pace_ms: u32) -> Self {
        let out = dir.0.join(format!("{mode}.txt"));
        let mut c = Command::new(env!("CARGO_BIN_EXE_engine"));
        c.args(["run", "--model", MODEL, "--prompt", "once there was a ", "--mode", mode])
            .args(["--tokens", &TOKENS.to_string(), "--pace-ms", &pace_ms.to_string(), "--out"])
            .arg(&out).stdin(Stdio::null()).stdout(Stdio::null());
        unsafe {
            c.pre_exec(|| if libc::setsid() < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) });
        }
        let child = c.spawn().unwrap();
        Run { sid: child.id() as i32, child, out }
    }

    fn done(&mut self) -> bool {
        let _ = self.child.try_wait(); // reap guard 0 if it was killed
        with(&self.out, ".done").exists()
    }

    fn len(&self) -> u64 { std::fs::metadata(&self.out).map_or(0, |m| m.len()) }

    fn pid(&self, file: &str) -> Option<i32> {
        let b = std::fs::read(with(&self.out, ".state").join(file)).ok()?;
        i32::try_from(u64::from_le_bytes(b.try_into().ok()?)).ok()
    }

    /// Sends SIGKILL only if `pid` belongs to this run's session.
    fn kill(&self, pid: i32) -> bool {
        unsafe { pid > 1 && libc::getsid(pid) == self.sid && libc::kill(pid, libc::SIGKILL) == 0 }
    }

    fn finish(&mut self) -> Vec<u8> {
        let t = Instant::now();
        while !self.done() {
            assert!(t.elapsed() < LIMIT, "not done after {LIMIT:?}, {} bytes written", self.len());
            std::thread::sleep(Duration::from_millis(2));
        }
        std::fs::read(&self.out).unwrap()
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        // Repeat, since a guard may start a replacement between two passes.
        for _ in 0..50 {
            let mut any = false;
            for e in std::fs::read_dir("/proc").unwrap().flatten() {
                if let Some(pid) = e.file_name().to_str().and_then(|s| s.parse().ok()) { any |= self.kill(pid); }
            }
            let _ = self.child.try_wait();
            if !any { break; }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn plain(dir: &TempDir) -> Vec<u8> {
    let text = Run::start(dir, "plain", 0).finish();
    assert_eq!(text.len(), TOKENS);
    text
}

fn same(got: &[u8], want: &[u8]) {
    assert_eq!(String::from_utf8_lossy(got), String::from_utf8_lossy(want));
}

/// Kills the process named by `file` each time 20 more bytes have been written.
fn survives_killing(file: &str) {
    let dir = TempDir::new(file);
    let want = plain(&dir);
    let mut run = Run::start(&dir, "shielded", 5);
    let (t, mut kills, mut last, mut next) = (Instant::now(), 0, 0, 10);
    while !run.done() && kills < 4 {
        assert!(t.elapsed() < LIMIT, "stuck after {kills} kills of {file}, {} bytes written", run.len());
        if run.len() >= next {
            if let Some(pid) = run.pid(file).filter(|&p| p != last) {
                if run.kill(pid) { kills += 1; last = pid; next = run.len() + 20; }
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(kills >= 3, "only {kills} kills of {file} landed before the run ended");
    same(&run.finish(), &want);
}

#[test]
fn undamaged_shielded_equals_plain() {
    let dir = TempDir::new("clean");
    let want = plain(&dir);
    same(&Run::start(&dir, "shielded", 0).finish(), &want);
}

#[test]
fn survives_worker_kills() { survives_killing("pidw"); }

#[test]
fn survives_guard0_kills() { survives_killing("pid0"); }

#[test]
fn survives_guard1_kills() { survives_killing("pid1"); }
