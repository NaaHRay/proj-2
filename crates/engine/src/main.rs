//! engine run --model M --prompt P --tokens N --mode plain|shielded --out FILE
//!            [--pace-ms K] [--events FILE]
//!
//! The text goes to FILE, and FILE.done appears when it is complete. In
//! shielded mode wait for FILE.done, not for the first process: any process
//! may be killed and replaced along the way.
mod guard; mod hash; mod job; mod model; mod sys; mod worker;
use std::io::Write;

const USAGE: &str = "usage: engine run --model M --prompt P --tokens N --mode plain|shielded --out FILE [--pace-ms K] [--events FILE]";
/// Everything a shielded run keeps in its state folder.
const STATE: [&str; 16] = ["job", "journal", "hb0", "hb1", "hbw", "pid0", "pid1", "pidw", "t0", "progress", "nudge", "limit", "model", "out", "done", "events"];

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let role = a.get(1).map_or("", |s| s.as_str());
    if let "worker" | "guard0" | "guard1" = role {
        std::panic::set_hook(Box::new(|_| {})); // crashes are expected here and logged as events
        sys::restart_on_crash(&["engine", role, "crashed"]);
        sys::quit_if_over();
        if a.len() > 2 { sys::event(if role == "worker" { "worker-restart" } else { "guard-restart" }, &format!("{role} crashed and replaced itself")); }
        match role { "worker" => worker::main(), "guard0" => guard::main(0), _ => guard::main(1) }
    }
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let shielded = opt("--mode").as_deref() == Some("shielded");
    let tries: u32 = opt("--try").and_then(|s| s.parse().ok()).unwrap_or(0);
    if shielded && tries < 50 {
        // Start-up has no guards yet, so a crash here simply starts over.
        let end = a.iter().position(|x| x == "--try").unwrap_or(a.len());
        let next = (tries + 1).to_string();
        let mut args: Vec<&str> = a[..end].iter().map(|s| s.as_str()).collect();
        args.extend(["--try", &next]);
        sys::restart_on_crash(&args);
        std::panic::set_hook(Box::new(|_| {}));
    }
    // A failed start may be a real mistake or a hit; only a mistake repeats.
    let fail = |msg: &str| -> ! {
        if shielded && tries < 10 { sys::again() }
        eprintln!("{msg}");
        std::process::exit(2)
    };
    let need = |k: &str| opt(k).unwrap_or_else(|| fail(&format!("missing {k}\n{USAGE}")));
    let number = |k: &str, s: String| s.parse::<u64>().unwrap_or_else(|_| fail(&format!("{k} needs a whole number")));
    if role != "run" || !(shielded || need("--mode") == "plain") { fail(USAGE) }
    let (model, prompt, out) = (need("--model"), need("--prompt"), need("--out"));
    let tokens = number("--tokens", need("--tokens")) as usize;
    let pace = opt("--pace-ms").map_or(0, |s| number("--pace-ms", s));

    let file = std::fs::read(&model).unwrap_or_else(|e| fail(&format!("{model}: {e}")));
    let Some(d) = model::Dims::parse(&file) else { fail(&format!("{model}: not a valid model file")) };
    if prompt.is_empty() || prompt.len() + tokens > d.ctx || prompt.bytes().any(|b| !file[32..32 + d.vocab].contains(&b)) {
        fail(&format!("the prompt must use the model's characters, and prompt + tokens must fit in {}", d.ctx));
    }
    let _ = std::fs::remove_file(format!("{out}.done"));
    if let Err(e) = std::fs::write(&out, b"") { fail(&format!("{out}: {e}")) }
    if !shielded { return plain(&model, &prompt, tokens, pace, &out); }

    // Set up the state folder, then turn into guard 0. Files are reached
    // through links in that folder, so no path stays in memory.
    let setup = || -> std::io::Result<()> {
        let dir = std::path::absolute(format!("{out}.state"))?;
        std::fs::create_dir_all(&dir)?;
        for f in STATE { let _ = std::fs::remove_file(dir.join(f)); }
        let link = |p: &str, n: &str| std::os::unix::fs::symlink(std::path::absolute(p)?, dir.join(n));
        link(&model, "model")?;
        link(&out, "out")?;
        link(&format!("{out}.done"), "done")?;
        if let Some(e) = opt("--events") { std::fs::write(&e, b"")?; link(&e, "events")?; }
        std::env::set_current_dir(&dir)?;
        let code = sys::code_hash_on_disk();
        for f in ["t0", "progress", "hb0", "hb1", "hbw"] { sys::put(f, sys::now_ms()); }
        sys::put("limit", 10_000 + 50 * pace);
        job::Job { tokens, pace_ms: pace, code, model: hash::bytes(&file), prompt: prompt.clone().into_bytes() }.save()?;
        if code != sys::code_hash_live() { return Err(std::io::Error::other("the program in memory differs from its file")); }
        Ok(())
    };
    if let Err(e) = setup() { fail(&format!("could not start: {e}")) }
    if tries > 0 { sys::event("setup-retry", &format!("start-up was hit {tries} time(s)")); }
    sys::put("pid1", sys::spawn("guard1") as u64);
    sys::become_fresh("guard0")
}

/// The unprotected engine: same model and arithmetic, no checks.
fn plain(model: &str, prompt: &str, tokens: usize, pace: u64, out: &str) {
    let m = model::Model::load(model, None).unwrap();
    let (mut kv, mut s) = (model::Kv::new(&m), model::Scratch::new(&m));
    let mut f = std::fs::OpenOptions::new().append(true).open(out).unwrap();
    let mut pos = 0;
    for b in prompt.bytes() { let _ = m.forward::<false>(&mut kv, &mut s, m.encode(b).unwrap(), pos, true); pos += 1; }
    for i in 0..tokens {
        let t = s.best();
        f.write_all(&[m.decode(t)]).unwrap();
        if pace > 0 { sys::sleep_us(pace * 1000); }
        if i + 1 < tokens { let _ = m.forward::<false>(&mut kv, &mut s, t, pos, true); pos += 1; }
    }
    std::fs::write(format!("{out}.done"), b"").unwrap();
}
