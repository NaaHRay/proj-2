//! Side by side demo: a plain and a shielded engine under the same simulated memory flips.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{exit, Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn on_signal(_: i32) {
    STOP.store(true, Ordering::Relaxed);
}

#[derive(Clone)]
struct Args { engine: String, gun: String, model: String, prompt: String, tokens: u64, pace: u64, flips: u64, seed: u64, record: Option<String>, headless: bool }

fn usage(msg: &str) -> ! {
    eprintln!("demo: {msg}\nusage: demo --engine PATH --gun PATH --model PATH [--prompt P] [--tokens 300] [--pace-ms 10] [--flips 300] [--seed 7] [--record FILE.html] [--headless]");
    exit(2)
}

fn parse() -> Args {
    let mut a = Args { engine: String::new(), gun: String::new(), model: String::new(), prompt: "Once upon a time".into(), tokens: 300, pace: 10, flips: 300, seed: 7, record: None, headless: false };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        if k == "--headless" { a.headless = true; continue; }
        let v = it.next().unwrap_or_else(|| usage(&format!("{k} needs a value")));
        let num = || v.parse::<u64>().unwrap_or_else(|_| usage(&format!("{k} needs a number")));
        match k.as_str() {
            "--engine" => a.engine = v,
            "--gun" => a.gun = v,
            "--model" => a.model = v,
            "--prompt" => a.prompt = v,
            "--tokens" => a.tokens = num(),
            "--pace-ms" => a.pace = num(),
            "--flips" => a.flips = num(),
            "--seed" => a.seed = num(),
            "--record" => a.record = Some(v),
            _ => usage(&format!("unknown option {k}")),
        }
    }
    if a.engine.is_empty() || a.gun.is_empty() || a.model.is_empty() { usage("--engine, --gun and --model are required"); }
    a
}

/// Live (non-zombie) processes whose session is `sid`.
fn session_pids(sid: i32) -> Vec<i32> {
    let mut out = vec![];
    for e in fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<i32>().ok()) else { continue };
        let Ok(b) = fs::read(format!("/proc/{pid}/stat")) else { continue };
        let s = String::from_utf8_lossy(&b);
        let Some(p) = s.rfind(')') else { continue };
        let f: Vec<&str> = s[p + 1..].split_whitespace().collect();
        if f.len() > 3 && f[0] != "Z" && f[0] != "X" && f[3].parse() == Ok(sid) { out.push(pid); }
    }
    out
}

/// Kill a session, repeating because guards may respawn siblings meanwhile.
fn kill_session(sid: i32) {
    for _ in 0..100 {
        let p = session_pids(sid);
        if p.is_empty() { return; }
        for q in p { unsafe { libc::kill(q, libc::SIGKILL); } }
        std::thread::sleep(Duration::from_millis(3));
    }
}

struct Pane {
    name: &'static str, child: Child, gun: Option<Child>, sid: i32, out: PathBuf, log: PathBuf, ev: Option<PathBuf>,
    text: Vec<char>, snaps: Vec<(u64, usize, String)>, flips: Vec<(u64, usize)>, events: Vec<(u64, String, String)>,
    status: &'static str, ended: u64,
}

fn with(p: &Path, ext: &str) -> PathBuf { PathBuf::from(format!("{}.{ext}", p.display())) }

fn launch(a: &Args, dir: &Path, mode: &str, name: &'static str, tag: &str, pace: u64) -> Pane {
    let out = dir.join(format!("{tag}.txt"));
    let ev = (mode == "shielded").then(|| with(&out, "events"));
    let mut c = Command::new(&a.engine);
    c.args(["run", "--model", &a.model, "--prompt", &a.prompt, "--tokens", &a.tokens.to_string(), "--mode", mode, "--pace-ms", &pace.to_string(), "--out"]).arg(&out);
    if let Some(e) = &ev { c.arg("--events").arg(e); }
    let err = fs::File::create(with(&out, "err")).map(Stdio::from).unwrap_or_else(|_| Stdio::null());
    c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(err);
    unsafe { c.pre_exec(|| if libc::setsid() < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }); }
    let child = c.spawn().unwrap_or_else(|e| { eprintln!("demo: cannot start engine {}: {e}", a.engine); exit(1) });
    let sid = child.id() as i32;
    Pane { name, child, gun: None, sid, log: with(&out, "gun"), out, ev, text: vec![], snaps: vec![], flips: vec![], events: vec![], status: "running", ended: 0 }
}

fn fire(a: &Args, p: &mut Pane) -> std::io::Result<()> {
    let out = fs::File::create(with(&p.out, "gunout"))?;
    p.gun = Some(Command::new(&a.gun)
        .args(["fire", "--sid", &p.sid.to_string(), "--flips", &a.flips.to_string(), "--duration-ms", &(a.tokens * a.pace).max(1).to_string(), "--seed", &a.seed.to_string(), "--log"])
        .arg(&p.log).stdin(Stdio::null()).stdout(out.try_clone()?).stderr(out).spawn()?);
    Ok(())
}

impl Pane {
    fn poll(&mut self, t: u64) {
        // Liveness and .done are sampled before the text so a final snapshot is complete.
        let _ = self.child.try_wait();
        let alive = !session_pids(self.sid).is_empty();
        let done = with(&self.out, "done").exists();
        let new: Vec<char> = String::from_utf8_lossy(&fs::read(&self.out).unwrap_or_default()).chars().collect();
        if new != self.text {
            let keep = new.iter().zip(&self.text).take_while(|(a, b)| a == b).count();
            self.snaps.push((t, keep, new[keep..].iter().collect()));
            self.text = new;
        }
        let n = fs::read(&self.log).map(|b| b.split(|c| *c == b'\n').filter(|l| l.windows(4).any(|w| w == b"t_us")).count()).unwrap_or(0);
        if n != self.flips.last().map_or(0, |f| f.1) { self.flips.push((t, n)); }
        if let Some(e) = &self.ev {
            let b = fs::read(e).unwrap_or_default();
            let end = b.iter().rposition(|c| *c == b'\n').map_or(0, |i| i + 1);
            for l in String::from_utf8_lossy(&b[..end]).lines().skip(self.events.len()) {
                let mut w = l.splitn(3, ' ');
                w.next();
                self.events.push((t, w.next().unwrap_or("").into(), w.next().unwrap_or("").into()));
            }
        }
        if self.status == "running" {
            if done { self.status = "finished"; self.ended = t; }
            else if !alive { self.status = "crashed"; self.ended = t; }
        }
    }
    fn stop(&mut self) {
        if let Some(g) = &mut self.gun { let _ = g.kill(); let _ = g.wait(); }
        kill_session(self.sid);
        let _ = self.child.wait();
    }
    fn correct(&self, r: &[char]) -> usize { self.text.iter().zip(r).filter(|(a, b)| a == b).count() }
    fn landed(&self) -> usize { self.flips.last().map_or(0, |f| f.1) }
    fn outcome(&self, r: &[char]) -> String {
        let st = match self.status { "finished" if self.text == r => "finished with the correct text", "finished" => "finished with wrong text", s => s };
        format!("{}: {st}, {} of {} characters correct, {} flips landed", self.name, self.correct(r), r.len(), self.landed())
    }
    fn counters(&self) -> String {
        let mut m = BTreeMap::new();
        for e in &self.events { *m.entry(e.1.as_str()).or_insert(0) += 1; }
        if m.is_empty() { return "no repairs yet".into(); }
        m.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ")
    }
    /// Text and footer as rows of (visible width, ANSI string).
    fn rows(&self, r: &[char], w: usize, h: usize) -> Vec<String> {
        let mut rows = vec![];
        let (mut line, mut n) = (String::new(), 0);
        for (i, c) in self.text.iter().enumerate() {
            let bad = r.get(i) != Some(c);
            let nl = *c == '\n';
            if !nl || bad {
                let g = if nl { '~' } else if c.is_control() || (*c as u32 >= 0x300 && *c != '\u{fffd}' && !(0x2010..0x2030).contains(&(*c as u32))) { '?' } else { *c };
                if bad { let _ = write!(line, "\x1b[31m{g}\x1b[0m"); } else { line.push(g); }
                n += 1;
            }
            if nl || n == w { line.push_str(&" ".repeat(w - n)); rows.push(std::mem::take(&mut line)); n = 0; }
        }
        line.push_str(&" ".repeat(w - n));
        rows.push(line);
        if rows.len() > h { rows.drain(..rows.len() - h); }
        rows.resize(h, " ".repeat(w));
        let fit = |s: String| { let s: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).take(w).collect(); format!("{s:<w$}") };
        rows.insert(0, format!("\x1b[1m{}\x1b[0m", fit(self.name.into())));
        rows.push("-".repeat(w));
        rows.push(fit(format!("{}, {} flips landed", self.status, self.landed())));
        rows.push(fit(format!("{} of {} characters correct", self.correct(r), r.len())));
        let mut tail = vec![];
        if self.ev.is_some() {
            tail.push(self.counters());
            tail.extend(self.events[self.events.len().saturating_sub(4)..].iter().map(|e| format!("{:>6} ms {} {}", e.0, e.1, e.2)));
        }
        tail.resize(5, String::new());
        rows.extend(tail.into_iter().map(fit));
        rows
    }
}

fn term() -> (usize, usize) {
    let mut z: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &mut z) } == 0 && z.ws_col > 0;
    if ok { ((z.ws_col as usize).max(40), (z.ws_row as usize).max(16)) } else { (100, 32) }
}

fn draw(ps: &[Pane; 2], r: &[char]) {
    let (c, h) = term();
    let w = (c - 3) / 2;
    let h = h - 12;
    let (a, b) = (ps[0].rows(r, w, h), ps[1].rows(r, w, h));
    let mut s = String::from("\x1b[H");
    for (x, y) in a.iter().zip(&b) { let _ = write!(s, "{x} | {y}\x1b[K\r\n"); }
    s.push_str("\x1b[J");
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(s.as_bytes());
    let _ = o.flush();
}

/// JSON string that is also safe inside a script element.
fn js(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '<' | '>' | '&' | '\u{2028}' | '\u{2029}' | '\0'..='\x1f' | '\x7f' => { let _ = write!(o, "\\u{:04x}", c as u32); }
            _ => o.push(c),
        }
    }
    o.push('"');
    o
}

fn html(ps: &[Pane; 2], r: &str, end: u64, verdict: &str) -> String {
    let list = |v: Vec<String>| format!("[{}]", v.join(","));
    let panes = ps.iter().map(|p| format!(
        "{{\"name\":{},\"status\":{},\"ended\":{},\"text\":{},\"flips\":{},\"events\":{}}}", js(p.name), js(p.status), p.ended,
        list(p.snaps.iter().map(|s| format!("[{},{},{}]", s.0, s.1, js(&s.2))).collect()),
        list(p.flips.iter().map(|f| format!("[{},{}]", f.0, f.1)).collect()),
        list(p.events.iter().map(|e| format!("[{},{},{}]", e.0, js(&e.1), js(&e.2))).collect()))).collect();
    let data = format!("{{\"reference\":{},\"end\":{end},\"verdict\":{},\"panes\":{}}}", js(r), js(verdict), list(panes));
    include_str!("replay.html").replacen("__DATA__", &data, 1)
}

fn main() {
    let a = parse();
    let handler = on_signal as extern "C" fn(i32) as libc::sighandler_t;
    unsafe { libc::signal(libc::SIGINT, handler); libc::signal(libc::SIGTERM, handler); }
    let dir = std::env::temp_dir().join(format!("demo-{}", std::process::id()));
    if let Err(e) = fs::create_dir(&dir) { eprintln!("demo: {}: {e}", dir.display()); exit(1) }
    let code = run(&a, &dir);
    let _ = fs::remove_dir_all(&dir);
    exit(code)
}

fn run(a: &Args, dir: &Path) -> i32 {
    let tick = Duration::from_millis(15);
    if !a.headless { println!("Getting the correct text with no flips..."); }
    let mut p = launch(a, dir, "plain", "reference", "reference", 0);
    let t0 = Instant::now();
    while p.status == "running" && t0.elapsed().as_secs() < 120 && !STOP.load(Ordering::Relaxed) {
        std::thread::sleep(tick);
        p.poll(0);
    }
    p.stop();
    if p.status != "finished" || p.text.is_empty() {
        let e = fs::read(with(&p.out, "err")).unwrap_or_default();
        eprintln!("demo: the run without flips did not finish ({})\n{}", p.status, String::from_utf8_lossy(&e));
        return 1;
    }
    let r = p.text;
    let mut ps = [launch(a, dir, "plain", "Normal engine", "plain", a.pace), launch(a, dir, "shielded", "Self-healing engine", "shielded", a.pace)];
    let t0 = Instant::now();
    for i in 0..2 {
        if let Err(e) = fire(a, &mut ps[i]) {
            eprintln!("demo: cannot start gun {}: {e}", a.gun);
            ps.iter_mut().for_each(Pane::stop);
            return 1;
        }
    }
    let limit = 3 * a.tokens * a.pace + 1000;
    if !a.headless { print!("\x1b[?25l\x1b[2J"); }
    let mut end;
    loop {
        end = t0.elapsed().as_millis() as u64;
        for p in &mut ps {
            p.poll(end);
            if p.status == "running" && end > limit { p.status = "hung"; p.ended = end; }
        }
        if !a.headless { draw(&ps, &r); }
        if ps.iter().all(|p| p.status != "running") || STOP.load(Ordering::Relaxed) { break; }
        std::thread::sleep(tick);
    }
    // A gun that failed must not look like a run that survived the flips.
    let mut gun_err = String::new();
    for p in &mut ps {
        if let Some(Ok(Some(s))) = p.gun.as_mut().map(|g| g.try_wait()) {
            if !s.success() { let _ = write!(gun_err, " Warning: the gun on the {} failed ({s}).", p.name.to_lowercase()); }
        }
        p.stop();
    }
    if !a.headless { print!("\x1b[?25h"); }
    if STOP.load(Ordering::Relaxed) { println!("Interrupted."); return 130; }
    let verdict = format!("{}. {}.{gun_err}", ps[0].outcome(&r), ps[1].outcome(&r));
    println!("{verdict}");
    if let Some(f) = &a.record {
        if let Err(e) = fs::write(f, html(&ps, &r.iter().collect::<String>(), end, &verdict)) { eprintln!("demo: {f}: {e}"); return 1; }
    }
    0
}
