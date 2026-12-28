//! What must survive any crash, kept on disk with fingerprints: the job
//! description and the journal of accepted characters.
use crate::hash;
use std::os::unix::fs::FileExt;

pub struct Job { pub tokens: usize, pub pace_ms: u64, pub code: u64, pub model: u64, pub prompt: Vec<u8> }

impl Job {
    pub fn save(&self) -> std::io::Result<()> {
        let mut b = vec![];
        for v in [self.tokens as u64, self.pace_ms, self.code, self.model] { b.extend(v.to_le_bytes()); }
        b.extend(&self.prompt);
        let h = hash::bytes(&b);
        b.extend(h.to_le_bytes());
        std::fs::write("job", b)
    }
    pub fn load() -> Option<Job> {
        let b = std::fs::read("job").ok()?;
        if b.len() < 40 { return None; }
        let (body, h) = b.split_at(b.len() - 8);
        if hash::bytes(body) != u64::from_le_bytes(h.try_into().ok()?) { return None; }
        let u = |i: usize| u64::from_le_bytes(body[i * 8..i * 8 + 8].try_into().unwrap());
        Some(Job { tokens: u(0) as usize, pace_ms: u(1), code: u(2), model: u(3), prompt: body[32..].to_vec() })
    }
    /// The chain value before the first generated character.
    pub fn seed(&self) -> u64 { chain(self.code, &self.prompt) }
}
/// Each character's fingerprint covers all text before it.
pub fn chain(h: u64, text: &[u8]) -> u64 { text.iter().fold(h, |h, &c| hash::step(h, c as u64 + 1)) }

/// The valid start of the journal, as text, plus its chain value.
pub fn read_journal(seed: u64) -> (Vec<u8>, u64) {
    let b = std::fs::read("journal").unwrap_or_default();
    let (mut text, mut h) = (vec![], seed);
    for r in b.chunks_exact(16) {
        let n = chain(h, &r[..1]);
        if n.to_le_bytes() != r[8..] { break; }
        h = n;
        text.push(r[0]);
    }
    (text, h)
}
/// Add characters after `at` earlier ones. Refuses unless the journal on disk
/// really ends there with chain value `h`, so a damaged counter cannot misplace text.
pub fn append_journal(seed: u64, at: usize, h: u64, new: &[u8]) -> bool {
    let (old, tail) = read_journal(seed);
    if old.len() != at || tail != h { return false; }
    let (mut h, mut b) = (h, vec![]);
    for &c in new {
        h = chain(h, &[c]);
        b.extend([c, 0, 0, 0, 0, 0, 0, 0]);
        b.extend(h.to_le_bytes());
    }
    std::fs::OpenOptions::new().write(true).create(true).truncate(false).open("journal")
        .and_then(|f| f.write_all_at(&b, at as u64 * 16)).is_ok()
}
