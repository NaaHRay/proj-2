//! The firing loop, its JSON log, and replay of a log.

use crate::procmem::{Selector, Target, PAGE};
use crate::rng::Rng;
use std::collections::BTreeMap;
use std::io::Write;
use std::time::{Duration, Instant};

const RESCAN: Duration = Duration::from_millis(5);
const GIVE_UP: Duration = Duration::from_millis(300);
const TRIES: u32 = 20;

/// Cached scan of all targets, refreshed when old or after a failure.
struct Aim {
    sel: Selector,
    targets: Vec<Target>,
    /// (first page number, target, run): the page numbering used for picking.
    index: Vec<(u64, usize, usize)>,
    pages: u64,
    scanned: Instant,
    last_seen: Instant,
    sum_pages: u64,
    samples: u64,
}

impl Aim {
    fn new(sel: Selector) -> Self {
        let now = Instant::now();
        let mut a = Aim { sel, targets: vec![], index: vec![], pages: 0, scanned: now, last_seen: now, sum_pages: 0, samples: 0 };
        a.rescan();
        a
    }

    fn rescan(&mut self) {
        self.targets = self.sel.scan();
        self.index.clear();
        self.pages = 0;
        for (ti, t) in self.targets.iter().enumerate() {
            for (ri, r) in t.runs.iter().enumerate() {
                self.index.push((self.pages, ti, ri));
                self.pages += r.pages;
            }
        }
        self.sum_pages += self.pages;
        self.samples += self.targets.len() as u64;
        self.scanned = Instant::now();
        if self.pages > 0 {
            self.last_seen = self.scanned;
        }
    }

    fn refresh(&mut self) {
        if self.scanned.elapsed() >= RESCAN {
            self.rescan();
        }
    }

    /// Waits for `at`, keeping the scan fresh, and then for a target to exist.
    /// False once there has been no target for GIVE_UP.
    fn wait(&mut self, at: Instant) -> bool {
        loop {
            self.refresh();
            if self.pages == 0 && self.last_seen.elapsed() >= GIVE_UP {
                return false;
            }
            let left = at.saturating_duration_since(Instant::now());
            if left.is_zero() && self.pages > 0 {
                return true;
            }
            let nap = if left.is_zero() { RESCAN } else { left.min(RESCAN) };
            std::thread::sleep(nap);
        }
    }

    /// Uniform over all present bits: (target, map, address, bit).
    fn pick(&self, rng: &mut Rng) -> (usize, usize, u64, u8) {
        let bit = rng.below(self.pages * PAGE * 8);
        let page = bit / (PAGE * 8);
        let (first, ti, ri) = self.index[self.index.partition_point(|e| e.0 <= page) - 1];
        let run = &self.targets[ti].runs[ri];
        let addr = run.addr + (page - first) * PAGE + bit / 8 % PAGE;
        (ti, run.map, addr, (bit % 8) as u8)
    }

    fn mean_mb(&self) -> f64 {
        (self.sum_pages * PAGE) as f64 / 1e6 / self.samples.max(1) as f64
    }
}

fn summary(planned: usize, by: &BTreeMap<&str, u64>, mean_mb: f64) {
    let regions: Vec<String> = by.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    let delivered: u64 = by.values().sum();
    println!(
        "{{\"planned\":{planned},\"delivered\":{delivered},\"by_region\":{{{}}},\"mean_mb\":{mean_mb:.3}}}",
        regions.join(",")
    );
}

/// Sorted flip times in microseconds; each group of `burst` shares one time.
fn plan(rng: &mut Rng, flips: usize, duration_ms: u64, burst: usize) -> Vec<u64> {
    let mut times: Vec<u64> = (0..flips.div_ceil(burst)).map(|_| rng.below(duration_ms * 1000 + 1)).collect();
    times.sort_unstable();
    (0..flips).map(|i| times[i / burst]).collect()
}

pub fn fire(sel: Selector, flips: usize, duration_ms: u64, seed: u64, burst: usize, mut log: Option<impl Write>) -> std::io::Result<()> {
    let mut rng = Rng::new(seed);
    let times = plan(&mut rng, flips, duration_ms, burst);
    let mut aim = Aim::new(sel);
    let mut by = BTreeMap::new();
    let start = Instant::now();
    'flips: for (i, &t) in times.iter().enumerate() {
        for _ in 0..TRIES {
            if !aim.wait(start + Duration::from_micros(t)) {
                break 'flips;
            }
            let (ti, mi, addr, bit) = aim.pick(&mut rng);
            let (target, map) = (&aim.targets[ti], &aim.targets[ti].maps[mi]);
            let Some((old, new)) = target.flip(addr, bit) else {
                aim.rescan(); // the process died or unmapped the page
                continue;
            };
            *by.entry(map.region).or_insert(0) += 1;
            if let Some(w) = &mut log {
                writeln!(
                    w,
                    "{{\"i\":{i},\"t_us\":{},\"pid\":{},\"cmd\":\"{}\",\"region\":\"{}\",\"map\":\"{}\",\"map_off\":{},\"addr\":\"{addr:#x}\",\"bit\":{bit},\"old\":{old},\"new\":{new}}}",
                    start.elapsed().as_micros(), target.pid, escape(&target.cmd), map.region,
                    escape(&map.name), addr - map.start + map.base
                )?;
            }
            break;
        }
    }
    if let Some(w) = &mut log {
        w.flush()?;
    }
    summary(flips, &by, aim.mean_mb());
    Ok(())
}

/// Re-applies logged flips by region, mapping name and offset (not address).
pub fn replay(sel: Selector, log: &str) -> Result<(), String> {
    let mut shots = Vec::new();
    for (n, line) in log.lines().enumerate() {
        let num = |k| field(line, k).and_then(|v| v.parse::<u64>().ok());
        let shot = (|| Some((num("t_us")?, field(line, "region")?, field(line, "map")?, num("map_off")?, num("bit").filter(|&b| b < 8)? as u8)))();
        shots.push(shot.ok_or(format!("bad log line {}", n + 1))?);
    }
    let mut aim = Aim::new(sel);
    let mut by = BTreeMap::new();
    let start = Instant::now();
    for (t, region, name, off, bit) in &shots {
        if !aim.wait(start + Duration::from_micros(*t)) {
            break;
        }
        let hit = aim.targets.iter().find_map(|target| {
            let m = target.maps.iter().find(|m| {
                m.region == region && m.name == *name && (m.base..m.base + (m.end - m.start)).contains(off)
            })?;
            target.flip(m.start + (off - m.base), *bit).map(|_| m.region)
        });
        match hit {
            Some(r) => *by.entry(r).or_insert(0) += 1,
            None => eprintln!("replay: no match for {region} {name}+{off:#x}"),
        }
    }
    summary(shots.len(), &by, aim.mean_mb());
    Ok(())
}

fn escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if (c as u32) < 32 => out += &format!("\\u{:04x}", c as u32),
            c => out.push(c),
        }
    }
    out
}

/// Reads one field of a log line. Quotes inside values are escaped, so
/// `"key":` can only match a real key.
fn field(line: &str, key: &str) -> Option<String> {
    let tag = format!("\"{key}\":");
    let rest = &line[line.find(&tag)? + tag.len()..];
    let Some(body) = rest.strip_prefix('"') else {
        return Some(rest[..rest.find([',', '}'])?].to_string());
    };
    let (mut out, mut it) = (String::new(), body.chars());
    loop {
        match it.next()? {
            '"' => return Some(out),
            '\\' => match it.next()? {
                'u' => out.push(char::from_u32(u32::from_str_radix(&it.by_ref().take(4).collect::<String>(), 16).ok()?)?),
                c => out.push(c),
            },
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip() {
        let odd = "a \"pid\":9 \\ \n b";
        let line = format!("{{\"cmd\":\"{}\",\"pid\":42}}", escape(odd));
        assert_eq!(field(&line, "cmd").unwrap(), odd);
        assert_eq!(field(&line, "pid").unwrap(), "42");
    }

    #[test]
    fn plan_is_sorted_bounded_and_bursty() {
        let t = plan(&mut Rng::new(3), 10, 50, 4);
        assert_eq!(t.len(), 10);
        assert!(t.is_sorted() && t[9] <= 50_000);
        assert!(t[0] == t[3] && t[4] == t[7] && t[8] == t[9]);
        assert!(plan(&mut Rng::new(3), 5, 0, 1).iter().all(|&x| x == 0));
    }
}
