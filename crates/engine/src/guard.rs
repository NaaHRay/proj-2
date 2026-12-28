//! Two tiny guards. Guard 0 runs the worker and releases accepted text; guard 1
//! only watches guard 0. Each restarts the other. Neither keeps anything
//! important in memory: every round re-reads the job from disk, and both
//! replace themselves with a fresh copy several times a second.
use crate::{hash, job, job::Job, sys};
use std::os::unix::fs::FileExt;

const STALE_MS: u64 = 150;
const FRESH_MS: u64 = 250;

fn stale(name: &str) -> bool {
    let (now, t) = (sys::now_ms(), sys::get(name));
    now.saturating_sub(t) > STALE_MS || t > now + 1000
}

/// Is another process's live code identical to the program file?
/// `None` when it cannot be read, for example because the process has died.
fn code_ok_in(pid: u64, want: u64) -> Option<bool> {
    let f = std::fs::File::open(format!("/proc/{pid}/mem")).ok()?;
    let mut head = [0u8; 4096];
    f.read_exact_at(&mut head, sys::image_base() as u64).ok()?; // same program, same fixed address
    let mut h = 7;
    for (addr, _, n) in sys::segments(&head) {
        if n > 64 << 20 { return Some(false); } // the header itself was hit
        let mut b = vec![0u8; n];
        f.read_exact_at(&mut b, addr as u64).ok()?;
        h = hash::step(h, hash::bytes(&b));
    }
    Some(h == want)
}

fn stop_worker() {
    let pid = sys::get("pidw");
    sys::kill_ours(pid);
    if pid > 1 { unsafe { libc::waitpid(pid as i32, std::ptr::null_mut(), 0); } } // returns at once if not our child
}
fn start_worker() {
    stop_worker();
    for f in ["hbw", "nudge"] { sys::put(f, sys::now_ms()); }
    sys::put("pidw", sys::spawn("worker") as u64);
}

/// Copy newly accepted characters to the output file. True when all are out.
fn release(job: &Job) -> bool {
    let (mut text, _) = job::read_journal(job.seed());
    text.truncate(job.tokens);
    let shown = std::fs::read("out").unwrap_or_default();
    if text.len() > shown.len() {
        // A flip in code stays there. So if the worker's code is clean now, it
        // was clean when it wrote this text. If not, throw the text away.
        if code_ok_in(sys::get("pidw"), job.code) != Some(true) {
            sys::event("code-damage", "guard0 rejected the newest text and restarted the worker");
            stop_worker();
            if let Ok(f) = std::fs::OpenOptions::new().write(true).open("journal") { let _ = f.set_len(shown.len() as u64 * 16); }
            start_worker();
            return false;
        }
        sys::put("progress", sys::now_ms());
    }
    if text != shown {
        if let Ok(f) = std::fs::OpenOptions::new().write(true).create(true).truncate(false).open("out") {
            // From the first difference on, so damage to the output heals too.
            let same = text.iter().zip(&shown).take_while(|(a, b)| a == b).count();
            let _ = f.write_all_at(&text[same..], same as u64).and_then(|_| f.set_len(text.len() as u64));
        }
    }
    text.len() == job.tokens && std::fs::read("out").ok().as_deref() == Some(&text[..])
}

pub fn main(id: usize) -> ! {
    let (me, my_hb, my_pid, peer, peer_hb, peer_pid) = if id == 0 { ("guard0", "hb0", "pid0", "guard1", "hb1", "pid1") } else { ("guard1", "hb1", "pid1", "guard0", "hb0", "pid0") };
    let born = sys::now_ms();
    sys::put(my_pid, unsafe { libc::getpid() } as u64);
    loop {
        // Announce ourselves before judging the peer, so that after a pause
        // of the whole computer the two can never kill each other.
        sys::put(my_hb, sys::now_ms());
        sys::quit_if_over();
        let Some(job) = Job::load() else { sys::become_fresh(me) };
        if sys::code_hash_live() != job.code {
            sys::event("code-damage", &format!("{me} replaced itself"));
            sys::become_fresh(me);
        }
        let dead = unsafe { libc::waitpid(-1, std::ptr::null_mut(), libc::WNOHANG) };
        if stale(peer_hb) || dead > 0 && dead as u64 == sys::get(peer_pid) {
            sys::event("guard-restart", &format!("{me} restarted {peer}"));
            sys::kill_ours(sys::get(peer_pid));
            sys::put(peer_hb, sys::now_ms());
            sys::put(peer_pid, sys::spawn(peer) as u64);
        }
        if id == 0 {
            if release(&job) {
                let _ = std::fs::File::create("done");
                sys::kill_ours(sys::get("pidw"));
                sys::kill_ours(sys::get(peer_pid));
                std::process::exit(0);
            }
            let w = sys::get("pidw");
            let moved = sys::get("progress").max(sys::get("nudge"));
            let gone = !sys::alive(w) || dead > 0 && dead as u64 == w;
            let stuck = stale("hbw") || sys::now_ms().saturating_sub(moved) > 500 + 50 * job.pace_ms;
            if gone || stuck {
                if w != 0 { sys::event("worker-restart", if gone { "the worker died" } else { "the worker stopped responding" }); }
                start_worker();
            }
        }
        if sys::now_ms().saturating_sub(born) > FRESH_MS { sys::become_fresh(me); }
        sys::sleep_us(2000);
    }
}
