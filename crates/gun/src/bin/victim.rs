//! Test target: keeps checking a known array and reports damaged words.

use std::time::{Duration, Instant};

const WORDS: usize = 1_000_000;

fn expected(i: usize) -> u32 {
    (i as u32).wrapping_mul(0x9E37_79B1) ^ 0xA5A5_5A5A
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ms = match args.iter().position(|a| a == "--ms") {
        Some(i) => args.get(i + 1).and_then(|v| v.parse().ok()).expect("--ms needs a number"),
        None => 1000,
    };
    let mut words: Vec<u32> = (0..WORDS).map(expected).collect();
    let start = Instant::now();
    println!("READY");
    while start.elapsed() < Duration::from_millis(ms) {
        for (i, w) in words.iter_mut().enumerate() {
            // Volatile: the compiler must not assume the array is unchanged.
            let got = unsafe { std::ptr::read_volatile(w) };
            if got != expected(i) {
                println!("DAMAGE {i} {} {got}", expected(i));
                *w = expected(i); // repair, so each hit is reported once
            }
        }
    }
}
