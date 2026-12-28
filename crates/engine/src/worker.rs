//! The disposable part: holds the model and writes the text.
//!
//! Work goes in short batches. Compute a few characters, then check ALL
//! long-lived memory. A flip stays until repaired, so memory that is clean
//! after a batch was clean during it. Only then does the batch reach the journal.
use crate::{job, job::Job, model::*, sys};

struct Worker { m: Model, kv: Kv, s: Scratch, job: Job, text: Vec<u8>, chain: u64, seed: u64, control: u64, control2: u64 }

/// Unrepairable in place: start over with fresh memory; the journal has the text.
fn restart(why: &str) -> ! {
    sys::event("worker-restart", why);
    sys::become_fresh("worker")
}

impl Worker {
    fn control_ok(&self) -> bool {
        let h = self.m.control_hash();
        h == self.control && h == self.control2 && sys::code_hash_live() == self.job.code
            && job::chain(self.job.code, &self.text) == self.chain // prompt included
    }
    fn tok(&self, i: usize) -> usize { self.m.encode(self.text[i]).unwrap_or(0) }

    /// Repair everything; returns false if anything had been damaged.
    fn scrub(&mut self, kv_len: usize) -> bool {
        if sys::code_hash_live() != self.job.code { restart("damaged program code"); }
        if !self.control_ok() { restart("damaged control data"); }
        let mut clean = true;
        match self.m.scrub("model") {
            Ok(0) => {}
            Ok(n) => { clean = false; sys::event("repair-weights", &format!("{n} block(s) reloaded")); }
            Err(_) => restart("weights could not be repaired"),
        }
        let (mut from, mut tries) = (0, 0);
        while let Some(p) = self.kv.first_bad(&self.m, from, kv_len) {
            clean = false;
            // Earlier positions are clean, so one step rebuilds this one exactly.
            let t = self.tok(p);
            if self.m.forward::<true>(&mut self.kv, &mut self.s, t, p, false).is_ok() {
                sys::event("repair-kv", &format!("position {p} rebuilt"));
                from = p + 1;
            }
            tries += 1;
            if tries > 2 * self.m.ctx { restart("conversation memory keeps failing"); }
        }
        clean
    }
}

pub fn main() -> ! {
    sys::put("pidw", unsafe { libc::getpid() } as u64);
    sys::put("hbw", sys::now_ms());
    let job = Job::load().unwrap_or_else(|| std::process::exit(3));
    let m = Model::load("model", Some(job.model)).unwrap_or_else(|_| std::process::exit(4));
    let seed = job.seed();
    let (done, chain) = job::read_journal(seed);
    let mut text = Vec::with_capacity(m.ctx + 1);
    text.extend(&job.prompt);
    text.extend(&done);
    let (kv, s, control) = (Kv::new(&m), Scratch::new(&m), 0);
    let mut w = Worker { m, kv, s, job, text, chain, seed, control, control2: 0 };
    w.control = w.m.control_hash();
    w.control2 = w.control;

    // Rebuild the conversation memory for all but the last character.
    for p in 0..w.text.len() - 1 {
        let t = w.tok(p);
        if w.m.forward::<true>(&mut w.kv, &mut w.s, t, p, false).is_err() { restart("fault while rebuilding"); }
        if p % 16 == 0 { sys::put("hbw", sys::now_ms()); }
    }
    let end = w.job.prompt.len() + w.job.tokens;
    let most = if w.job.pace_ms > 0 { 4 } else { 32 };
    let mut batch = most;
    let mut failures = 0;
    while w.text.len() < end {
        sys::put("hbw", sys::now_ms());
        sys::quit_if_over();
        let start = w.text.len();
        w.scrub(start - 1);
        let old_chain = w.chain;
        let mut fault = false;
        for _ in 0..batch.min(end - start) {
            let p = w.text.len() - 1;
            let t = w.tok(p);
            if w.m.forward::<true>(&mut w.kv, &mut w.s, t, p, true).is_err() { fault = true; break; }
            let c = w.m.decode(w.s.best());
            w.chain = job::chain(w.chain, &[c]);
            w.text.push(c);
        }
        let made = w.text.len() - start;
        if fault || !w.scrub(w.text.len() - 1) {
            sys::event("redo", if fault { "a multiplication check failed" } else { "memory was hit during the batch" });
            w.text.truncate(start);
            w.chain = old_chain;
            batch = 1; // smaller batches are likelier to slip between hits
            failures += 1;
            if failures > 200 { restart("too many redos"); }
            continue;
        }
        if !job::append_journal(w.seed, start - w.job.prompt.len(), old_chain, &w.text[start..]) { restart("journal disagrees"); }
        failures = 0;
        batch = (batch * 2).min(most);
        for _ in 0..w.job.pace_ms * made as u64 { sys::sleep_us(1000); sys::put("hbw", sys::now_ms()); }
    }
    // Stay until guard 0 has checked this process and released the last batch.
    loop {
        sys::quit_if_over();
        sys::put("hbw", sys::now_ms());
        sys::sleep_us(2000);
    }
}
