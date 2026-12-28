mod report;
mod runner;
mod stats;
use report::{Rec, Ref};
use runner::{run, Cfg, End, Shot, MODES};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const PROMPTS: [&str; 5] = ["once there was a ", "the little dog ", "one day a girl named ", "in the morning the sun ", "he looked at the big "];
const USAGE: &str = "score campaign --engine PATH --gun PATH --model PATH [--prompts FILE] --tokens N --pace-ms K --plain-levels 0,1,3 --shield-levels 0,100 --runs R --jobs J --seed S --out DIR\nscore speed --engine PATH --model PATH --tokens N --repeats R";

struct Args(HashMap<String, String>);
impl Args {
    fn s(&self, k: &str, d: Option<&str>) -> Result<String, String> {
        self.0.get(k).cloned().or(d.map(String::from)).ok_or(format!("missing --{k}\n{USAGE}"))
    }
    fn n(&self, k: &str, d: &str) -> Result<u64, String> {
        self.s(k, Some(d))?.parse().map_err(|_| format!("bad number for --{k}"))
    }
    fn levels(&self, k: &str, d: &str) -> Result<Vec<u64>, String> {
        let mut v = self.s(k, Some(d))?.split(',').map(|x| x.trim().parse().map_err(|_| format!("bad --{k}"))).collect::<Result<Vec<u64>, _>>()?;
        v.sort();
        v.dedup();
        Ok(v)
    }
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn clean(c: &Cfg, mode: &str, prompt: &str, poll: u64) -> Result<(Vec<u8>, Duration), String> {
    let o = run(c, mode, prompt, None, Duration::from_secs(300), Duration::from_millis(poll))?;
    if o.end != End::Done {
        return Err(format!("zero-flip {mode} run {:?} for prompt {prompt:?}", o.end));
    }
    Ok((o.text, o.wall))
}

fn campaign(a: &Args) -> Result<(), String> {
    let c = Cfg { engine: a.s("engine", None)?.into(), gun: a.s("gun", None)?.into(), model: a.s("model", None)?, tokens: a.n("tokens", "200")?, pace_ms: a.n("pace-ms", "5")? };
    let prompts: Vec<String> = match a.0.get("prompts") {
        Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect(),
        None => PROMPTS.iter().map(|s| s.to_string()).collect(),
    };
    if prompts.is_empty() {
        return Err("no prompts".into());
    }
    let levels = [a.levels("plain-levels", "0,1,3,10,30,100")?, a.levels("shield-levels", "0,100,300,1000,3000")?];
    let (runs, jobs, seed) = (a.n("runs", "20")?, a.n("jobs", "4")?.max(1), a.n("seed", "1")?);
    let out = PathBuf::from(a.s("out", None)?);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;

    let mut refs = vec![];
    for p in &prompts {
        let (t1, w1) = clean(&c, "plain", p, 5)?;
        let (t2, w2) = clean(&c, "plain", p, 5)?;
        if t1 != t2 {
            return Err(format!("plain output is not deterministic for {p:?}"));
        }
        let (t3, w3) = clean(&c, "shielded", p, 5)?;
        if t1 != t3 {
            return Err(format!("shielded zero-flip output differs from plain for {p:?}"));
        }
        println!("reference {p:?}: {} bytes, plain {:.3}s, shielded {:.3}s", t1.len(), w1.max(w2).as_secs_f64(), w3.as_secs_f64());
        refs.push(Ref { text: t1, wall: [(w1 + w2) / 2, w3] });
    }

    let mut jobsv = vec![];
    for r in 0..runs {
        for m in 0..2 {
            jobsv.extend(levels[m].iter().map(|&f| (m, f, r)));
        }
    }
    let (next, total, t0) = (AtomicUsize::new(0), jobsv.len(), Instant::now());
    let recs: Mutex<Vec<Rec>> = Mutex::new(vec![]);
    let err: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= total || err.lock().unwrap().is_some() {
                    return;
                }
                let (m, flips, r) = jobsv[i];
                let pi = r as usize % prompts.len();
                let d = refs[pi].wall[m];
                let shot = Shot { flips, seed: mix(seed ^ mix(((m as u64) << 60) ^ (flips << 24) ^ r)) >> 1, duration: d };
                match run(&c, MODES[m], &prompts[pi], Some(&shot), d * 3 + Duration::from_millis(500), Duration::from_millis(5)) {
                    Err(e) => *err.lock().unwrap() = Some(e),
                    Ok(o) => {
                        let outcome = match o.end {
                            End::Done if o.text == refs[pi].text => "exact",
                            End::Done => "wrong",
                            End::Crashed => "crashed",
                            End::Hung => "hung",
                        };
                        let short = outcome == "exact" && flips > 0 && (o.delivered.unwrap_or(0) as f64) < 0.9 * flips as f64;
                        let del = o.delivered.map_or("?".into(), |x| x.to_string());
                        let mut g = recs.lock().unwrap();
                        g.push(Rec { mode: m, flips, run: r, prompt: pi, seed: shot.seed, outcome, delivered: o.delivered, short, mean_mb: o.mean_mb, wall: o.wall.as_secs_f64() });
                        println!("[{}/{total} {:.0}s] {} flips={flips} run={r} {outcome} delivered={del}{}", g.len(), t0.elapsed().as_secs_f64(), MODES[m], if short { " SHORT" } else { "" });
                    }
                }
            });
        }
    });
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    let mut recs = recs.into_inner().unwrap();
    recs.sort_by_key(|r| (r.mode, r.flips, r.run));
    report::write(&out, &recs, &levels, &refs).map_err(|e| e.to_string())?;
    println!("wrote {}", out.display());
    Ok(())
}

fn speed(a: &Args) -> Result<(), String> {
    let c = Cfg { engine: a.s("engine", None)?.into(), gun: PathBuf::new(), model: a.s("model", None)?, tokens: a.n("tokens", "200")?, pace_ms: 0 };
    let mut t = [vec![], vec![]];
    for _ in 0..a.n("repeats", "5")?.max(1) {
        for m in 0..2 {
            t[m].push(clean(&c, MODES[m], PROMPTS[0], 1)?.1.as_secs_f64());
        }
    }
    let (p, s) = (stats::median(&mut t[0]), stats::median(&mut t[1]));
    println!("plain median {:.1} ms\nshielded median {:.1} ms\nslowdown {:.1}%", p * 1e3, s * 1e3, (s / p - 1.0) * 100.0);
    Ok(())
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut m = HashMap::new();
    for w in v.get(1..).unwrap_or(&[]).chunks(2) {
        match (w[0].strip_prefix("--"), w.get(1)) {
            (Some(k), Some(x)) => m.insert(k.to_string(), x.clone()),
            _ => {
                eprintln!("bad argument {}\n{USAGE}", w[0]);
                std::process::exit(2)
            }
        };
    }
    let r = match v.first().map(|s| s.as_str()) {
        Some("campaign") => campaign(&Args(m)),
        Some("speed") => speed(&Args(m)),
        _ => Err(USAGE.into()),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
