//! Small Linux helpers. The current folder is the job's state folder, so no
//! file path has to be kept in (attackable) memory.
use crate::hash;
use std::io::Write;
use std::sync::atomic::{AtomicPtr, Ordering};

pub fn now_ms() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as u64 * 1000 + t.tv_nsec as u64 / 1_000_000
}
pub fn sleep_us(us: u64) { std::thread::sleep(std::time::Duration::from_micros(us)); }
pub fn exists(p: &str) -> bool { std::path::Path::new(p).exists() }

/// Heartbeats and process ids are 8-byte files; a torn or missing one reads as 0.
pub fn put(name: &str, v: u64) {
    use std::os::unix::fs::FileExt;
    if let Ok(f) = std::fs::OpenOptions::new().write(true).create(true).truncate(false).open(name) { let _ = f.write_at(&v.to_le_bytes(), 0); }
}
pub fn get(name: &str) -> u64 {
    std::fs::read(name).ok().and_then(|b| b.try_into().ok()).map_or(0, u64::from_le_bytes)
}
pub fn event(kind: &str, detail: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open("events") {
        let _ = f.write_all(format!("{} {kind} {detail}\n", now_ms().saturating_sub(get("t0"))).as_bytes());
    }
}
/// Replace this process with a fresh copy of itself from disk: all memory is
/// new, while the process id and children stay.
pub fn become_fresh(role: &str) -> ! {
    let r = std::ffi::CString::new(role).unwrap();
    unsafe {
        libc::execl(c"/proc/self/exe".as_ptr(), c"engine".as_ptr(), r.as_ptr(), std::ptr::null::<libc::c_char>());
        libc::_exit(70)
    }
}
static AGAIN: AtomicPtr<*const libc::c_char> = AtomicPtr::new(std::ptr::null_mut());

/// Run this program again from disk with the arguments given to `restart_on_crash`.
pub fn again() -> ! {
    unsafe {
        libc::execv(c"/proc/self/exe".as_ptr(), AGAIN.load(Ordering::SeqCst));
        libc::_exit(71)
    }
}
extern "C" fn crashed(_: i32) { again() }

/// If this process crashes, it replaces itself with a fresh copy at once.
pub fn restart_on_crash(args: &[&str]) {
    let mut p: Vec<*const libc::c_char> = args.iter().map(|a| std::ffi::CString::new(*a).unwrap().into_raw() as *const _).collect();
    p.push(std::ptr::null());
    AGAIN.store(p.leak().as_mut_ptr(), Ordering::SeqCst);
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = crashed as extern "C" fn(i32) as usize;
        sa.sa_flags = libc::SA_NODEFER | libc::SA_ONSTACK;
        for s in [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE, libc::SIGABRT, libc::SIGTRAP, libc::SIGSYS] {
            libc::sigaction(s, &sa, std::ptr::null_mut());
        }
        // A crash inside the C library can leave signals blocked across the restart.
        let mut none: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut none);
        libc::sigprocmask(libc::SIG_SETMASK, &none, std::ptr::null_mut());
    }
}
/// Leave when the job is finished, its folder was deleted, or nothing has been
/// accepted for a long time. Without this, orphans could loop forever.
pub fn quit_if_over() {
    if exists("done") || !exists("job") { std::process::exit(0); }
    if now_ms().saturating_sub(get("progress")) > get("limit") {
        event("gave-up", "no progress for too long");
        std::process::exit(1);
    }
}
pub fn spawn(role: &str) -> i32 {
    let r = std::ffi::CString::new(role).unwrap();
    unsafe {
        let pid = libc::fork();
        if pid == 0 {
            libc::execl(c"/proc/self/exe".as_ptr(), c"engine".as_ptr(), r.as_ptr(), std::ptr::null::<libc::c_char>());
            libc::_exit(70);
        }
        pid
    }
}
/// Kill only a process of this same job (same session).
pub fn kill_ours(pid: u64) {
    let pid = pid as i32;
    unsafe { if pid > 1 && pid != libc::getpid() && libc::getsid(pid) == libc::getsid(0) { libc::kill(pid, libc::SIGKILL); } }
}
pub fn alive(pid: u64) -> bool {
    let pid = pid as i32;
    unsafe { pid > 1 && libc::getsid(pid) == libc::getsid(0) && libc::kill(pid, 0) == 0 }
}

/// Read-only parts (code and constants) of our own program file:
/// (memory address, file offset, size).
pub fn segments(elf: &[u8]) -> Vec<(usize, usize, usize)> {
    let q = |p: usize| u64::from_le_bytes(elf[p..p + 8].try_into().unwrap()) as usize;
    let h = |p: usize| u16::from_le_bytes(elf[p..p + 2].try_into().unwrap()) as usize;
    (0..h(56)).map(|i| q(32) + i * 56)
        .filter(|&p| elf[p] == 1 && elf[p + 4] & 2 == 0) // loadable, not writable
        .map(|p| (q(p + 16), q(p + 8), q(p + 32))).collect()
}
/// The expected fingerprint of the code, from the clean file on disk.
pub fn code_hash_on_disk() -> u64 {
    let elf = std::fs::read("/proc/self/exe").unwrap();
    segments(&elf).iter().fold(7, |h, &(_, off, n)| hash::step(h, hash::bytes(&elf[off..off + n])))
}
extern "C" { static __ehdr_start: u8; }
pub fn image_base() -> usize { &raw const __ehdr_start as usize }
/// The fingerprint of the code actually being executed right now.
pub fn code_hash_live() -> u64 {
    unsafe {
        let base = &__ehdr_start as *const u8;
        let head = std::slice::from_raw_parts(base, 4096);
        segments(head).iter().fold(7, |h, &(addr, _, n)| hash::step(h, hash::bytes(std::slice::from_raw_parts(addr as *const u8, n))))
    }
}
