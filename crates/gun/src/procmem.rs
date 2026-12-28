//! Finding processes, listing their present pages, and flipping bits in them.

use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::FileExt;

pub const PAGE: u64 = 4096;
/// pagemap bit 63 = present in RAM, bit 62 = swapped out.
const PRESENT: u64 = 0b11 << 62;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Filter {
    All,
    Writable,
    Code,
}

/// One line of /proc/X/maps.
#[derive(Clone, Debug)]
pub struct Map {
    pub start: u64,
    pub end: u64,
    pub perms: String,
    pub region: &'static str,
    /// File path, "[heap]", "[stack]", or "anon#K" (K-th anonymous mapping).
    pub name: String,
    /// Added to (addr - start) to give map_off. It is the file offset for
    /// files, so each segment of a file has its own offsets, and 0 otherwise.
    pub base: u64,
}

impl Map {
    fn wanted(&self, f: Filter) -> bool {
        match f {
            Filter::All => true,
            Filter::Writable => self.perms.contains('w'),
            Filter::Code => self.perms.contains('x'),
        }
    }
}

/// Parses /proc/X/maps, dropping mappings that must not or cannot be hit.
pub fn parse_maps(text: &str) -> Vec<Map> {
    let mut out = Vec::new();
    let mut anon = 0;
    for line in text.lines() {
        // Fields: range perms offset dev inode path (path may hold spaces).
        let mut it = line.splitn(6, ' ');
        let (Some(range), Some(perms), Some(off)) = (it.next(), it.next(), it.next()) else { continue };
        let path = it.nth(2).unwrap_or("").trim();
        let Some((a, b)) = range.split_once('-') else { continue };
        let hex = |s| u64::from_str_radix(s, 16).unwrap_or(0);
        let is_file = path.starts_with('/');
        let mut name = path.to_string();
        if !is_file && path != "[heap]" && path != "[stack]" {
            if path.starts_with("[v") {
                continue; // [vvar], [vvar_vclock], [vdso], [vsyscall]
            }
            name = format!("anon#{anon}");
            anon += 1;
        }
        if perms.starts_with("---") {
            continue; // guard / reserved space
        }
        // Shared mappings do not COW: a hit would reach the file on disk, and
        // read-only ones refuse the write. Keep only writable RAM-backed ones.
        let ram = ["/dev/shm/", "/memfd:", "/dev/zero", "/SYSV"].iter().any(|p| path.starts_with(p));
        if perms.ends_with('s') && !(perms.contains('w') && (ram || !is_file)) {
            continue;
        }
        let region = if perms.contains('x') {
            "code"
        } else if path == "[heap]" {
            "heap"
        } else if path == "[stack]" {
            "stack"
        } else if !is_file {
            "anon"
        } else if perms.contains('w') {
            "data"
        } else {
            "rodata"
        };
        let base = if is_file { hex(off) } else { 0 };
        out.push(Map { start: hex(a), end: hex(b), perms: perms.into(), region, name, base });
    }
    out
}

/// A run of neighbouring present pages.
pub struct Run {
    pub addr: u64,
    pub pages: u64,
    pub map: usize,
}

/// A live process with its present pages and an open /proc/X/mem.
pub struct Target {
    pub pid: i32,
    pub cmd: String,
    pub maps: Vec<Map>,
    pub runs: Vec<Run>,
    pub pages: u64,
    mem: File,
}

impl Target {
    pub fn open(pid: i32, filter: Filter) -> Option<Target> {
        let mem = OpenOptions::new().read(true).write(true).open(format!("/proc/{pid}/mem")).ok()?;
        let pagemap = File::open(format!("/proc/{pid}/pagemap")).ok()?;
        let mut maps = parse_maps(&fs::read_to_string(format!("/proc/{pid}/maps")).ok()?);
        maps.retain(|m| m.wanted(filter));
        let mut runs: Vec<Run> = Vec::new();
        let mut buf = vec![0u8; 64 * 1024];
        for (mi, m) in maps.iter().enumerate() {
            let mut addr = m.start;
            while addr < m.end {
                let want = (((m.end - addr) / PAGE * 8) as usize).min(buf.len());
                let got = pagemap.read_at(&mut buf[..want], addr / PAGE * 8).unwrap_or(0);
                if got < 8 {
                    break;
                }
                for e in buf[..got].chunks_exact(8) {
                    if u64::from_ne_bytes(e.try_into().unwrap()) & PRESENT != 0 {
                        match runs.last_mut() {
                            Some(r) if r.map == mi && r.addr + r.pages * PAGE == addr => r.pages += 1,
                            _ => runs.push(Run { addr, pages: 1, map: mi }),
                        }
                    }
                    addr += PAGE;
                }
            }
        }
        let pages = runs.iter().map(|r| r.pages).sum();
        (pages > 0).then(|| Target { pid, cmd: cmdline(pid), maps, runs, pages, mem })
    }

    /// Flips one bit; returns the byte (before, after), or None on failure.
    pub fn flip(&self, addr: u64, bit: u8) -> Option<(u8, u8)> {
        let mut b = [0u8];
        if self.mem.read_at(&mut b, addr).ok()? != 1 {
            return None;
        }
        let new = b[0] ^ (1 << bit);
        (self.mem.write_at(&[new], addr).ok()? == 1).then_some((b[0], new))
    }
}

/// Command line with spaces between arguments.
pub fn cmdline(pid: i32) -> String {
    let raw = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    String::from_utf8_lossy(&raw).replace('\0', " ").trim_end().to_string()
}

pub struct Stat {
    pub state: char,
    pub session: i32,
    pub start_time: u64,
}

/// Parses /proc/X/stat; the command name may hold spaces and ')'.
pub fn parse_stat(s: &str) -> Option<Stat> {
    let f: Vec<&str> = s[s.rfind(')')? + 1..].split_whitespace().collect();
    Some(Stat {
        state: f.first()?.chars().next()?,
        session: f.get(3)?.parse().ok()?,
        start_time: f.get(19)?.parse().ok()?,
    })
}

#[derive(Clone, Copy)]
pub enum Who {
    Pid(i32),
    Session(i32),
}

/// Chooses which processes to hit.
pub struct Selector {
    pub who: Who,
    pub name: Option<String>,
    pub filter: Filter,
    /// Start time of the --pid process, so a recycled pid is never hit.
    born: Option<u64>,
}

impl Selector {
    pub fn new(who: Who, name: Option<String>, filter: Filter) -> Self {
        Selector { who, name, filter, born: None }
    }

    fn accepts(&mut self, pid: i32) -> bool {
        if pid == std::process::id() as i32 {
            return false;
        }
        let stat = fs::read(format!("/proc/{pid}/stat")).ok();
        let Some(st) = stat.and_then(|s| parse_stat(&String::from_utf8_lossy(&s))) else { return false };
        if matches!(st.state, 'Z' | 'X') {
            return false;
        }
        let ours = match self.who {
            Who::Pid(_) => *self.born.get_or_insert(st.start_time) == st.start_time,
            Who::Session(sid) => st.session == sid,
        };
        ours && self.name.as_ref().is_none_or(|n| cmdline(pid).contains(n.as_str()))
    }

    pub fn scan(&mut self) -> Vec<Target> {
        let pids: Vec<i32> = match self.who {
            Who::Pid(p) => vec![p],
            Who::Session(_) => fs::read_dir("/proc")
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
                .collect(),
        };
        let mut out = Vec::new();
        for pid in pids {
            if self.accepts(pid) {
                out.extend(Target::open(pid, self.filter));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_with_odd_name() {
        let s = "12 (a) b (c)) S 1 12 77 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 4242 0 0";
        let st = parse_stat(s).unwrap();
        assert_eq!((st.state, st.session, st.start_time), ('S', 77, 4242));
    }

    #[test]
    fn maps_are_classified() {
        let t = "1000-2000 r-xp 00001000 08:01 5    /bin/a b\n\
                 2000-3000 rw-p 00002000 08:01 5    /bin/a b\n\
                 3000-4000 r--p 00000000 08:01 5    /bin/a b\n\
                 4000-5000 rw-p 00000000 00:00 0    [heap]\n\
                 5000-6000 rw-p 00000000 00:00 0 \n\
                 6000-7000 rw-s 00000000 08:01 6    /data/db\n\
                 7000-8000 ---p 00000000 00:00 0 \n\
                 8000-9000 rw-p 00000000 00:00 0    [stack]\n\
                 9000-a000 r-xp 00000000 00:00 0    [vdso]\n";
        let m = parse_maps(t);
        let r: Vec<_> = m.iter().map(|m| m.region).collect();
        assert_eq!(r, ["code", "data", "rodata", "heap", "anon", "stack"]);
        assert_eq!((m[0].name.as_str(), m[0].base), ("/bin/a b", 0x1000));
    }
}
