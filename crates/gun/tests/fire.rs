use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Stdio};

fn num(line: &str, key: &str) -> u64 {
    let rest = line.split(&format!("\"{key}\":")).nth(1).unwrap();
    rest[..rest.find([',', '}']).unwrap()].parse().unwrap()
}

#[test]
fn fifty_flips_reach_the_victim() {
    let mut victim = Command::new(env!("CARGO_BIN_EXE_victim")).args(["--ms", "1500"]).stdout(Stdio::piped()).spawn().unwrap();
    let mut out = BufReader::new(victim.stdout.take().unwrap());
    let mut text = String::new();
    out.read_line(&mut text).unwrap(); // READY: the array is filled

    let log = std::env::temp_dir().join(format!("gun-test-{}.jsonl", victim.id()));
    // Writable memory only: nearly all of it is the array, so the victim lives.
    let gun = Command::new(env!("CARGO_BIN_EXE_gun"))
        .args(["fire", "--flips", "50", "--duration-ms", "200", "--seed", "1", "--regions", "writable"])
        .args(["--pid", &victim.id().to_string(), "--log", log.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(gun.status.success());
    let stdout = String::from_utf8(gun.stdout).unwrap();
    assert_eq!(num(stdout.lines().last().unwrap(), "delivered"), 50);

    let lines = std::fs::read_to_string(&log).unwrap();
    std::fs::remove_file(&log).unwrap();
    assert_eq!(lines.lines().count(), 50);
    for l in lines.lines() {
        assert_eq!(num(l, "old") ^ num(l, "new"), 1 << num(l, "bit"));
    }
    out.read_to_string(&mut text).unwrap();
    victim.wait().unwrap();
    assert!(text.contains("DAMAGE"), "victim saw nothing");
}
