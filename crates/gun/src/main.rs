//! gun: flips random bits in the memory of our own test processes, to
//! simulate radiation upsets.

mod fire;
mod procmem;
mod rng;

use procmem::{Filter, Selector, Who, PAGE};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;

const USAGE: &str = "usage:
  gun fire (--pid P | --session SID) --flips N --duration-ms D --seed S [--log PATH]
           [--regions all|writable|code] [--name-filter SUBSTR] [--burst K]
  gun replay --log PATH --pid P
  gun maps (--pid P | --session SID)";

struct Args(HashMap<String, String>);

impl Args {
    fn parse(argv: &[String], allowed: &[&str]) -> Result<Args, String> {
        let mut m = HashMap::new();
        for pair in argv.chunks(2) {
            let key = pair[0].strip_prefix("--").filter(|k| allowed.contains(k));
            let key = key.ok_or(format!("unknown option {}", pair[0]))?;
            let val = pair.get(1).ok_or(format!("--{key} needs a value"))?;
            m.insert(key.to_string(), val.clone());
        }
        Ok(Args(m))
    }

    fn num<T: std::str::FromStr>(&self, key: &str) -> Result<T, String> {
        let v = self.0.get(key).ok_or(format!("--{key} is required"))?;
        v.parse().map_err(|_| format!("bad --{key}: {v}"))
    }

    fn selector(&self) -> Result<Selector, String> {
        let who = match (self.0.contains_key("pid"), self.0.contains_key("session")) {
            (true, false) => Who::Pid(self.num("pid")?),
            (false, true) => Who::Session(self.num("session")?),
            _ => return Err("give exactly one of --pid and --session".into()),
        };
        // Pid 1 is init; session 0 is kernel threads and foreign processes.
        if matches!(who, Who::Pid(..=1) | Who::Session(..=0)) {
            return Err("refusing that pid/session".into());
        }
        let filter = match self.0.get("regions").map(String::as_str) {
            None | Some("all") => Filter::All,
            Some("writable") => Filter::Writable,
            Some("code") => Filter::Code,
            Some(r) => return Err(format!("bad --regions: {r}")),
        };
        Ok(Selector::new(who, self.0.get("name-filter").cloned(), filter))
    }
}

fn maps(mut sel: Selector) {
    println!("{:>8} {:<7} {:<5} {:>10}  {:<18} map", "pid", "region", "perms", "present_kb", "start");
    for t in sel.scan() {
        for (i, m) in t.maps.iter().enumerate() {
            let pages: u64 = t.runs.iter().filter(|r| r.map == i).map(|r| r.pages).sum();
            println!("{:>8} {:<7} {:<5} {:>10}  {:<#18x} {}", t.pid, m.region, m.perms, pages * PAGE / 1024, m.start, m.name);
        }
        println!("{:>8} total {} KB  {}", t.pid, t.pages * PAGE / 1024, t.cmd);
    }
}

fn run(argv: &[String]) -> Result<(), String> {
    let (cmd, rest) = argv.split_first().ok_or("missing command")?;
    match cmd.as_str() {
        "fire" => {
            let a = Args::parse(rest, &["pid", "session", "flips", "duration-ms", "seed", "log", "regions", "name-filter", "burst"])?;
            let burst = if a.0.contains_key("burst") { a.num::<usize>("burst")?.max(1) } else { 1 };
            let log = match a.0.get("log") {
                Some(p) => Some(BufWriter::new(File::create(p).map_err(|e| format!("{p}: {e}"))?)),
                None => None,
            };
            fire::fire(a.selector()?, a.num("flips")?, a.num("duration-ms")?, a.num("seed")?, burst, log).map_err(|e| e.to_string())
        }
        "replay" => {
            let a = Args::parse(rest, &["pid", "log"])?;
            let path: String = a.num("log")?;
            let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
            fire::replay(a.selector()?, &text)
        }
        "maps" => {
            maps(Args::parse(rest, &["pid", "session"])?.selector()?);
            Ok(())
        }
        _ => Err(format!("unknown command {cmd}")),
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&argv) {
        eprintln!("gun: {e}\n{USAGE}");
        std::process::exit(2);
    }
}
