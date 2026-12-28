# Handoff notes (28 December 2026)

Plan: the Claude Doc "The full picture: an AI that survives space"
<https://claude.ai/artifact/WoJS5Tfudv5iwGsUYEqFao>

All work is on branch `claude/optimistic-thompson-ek7c9u`. Built in one short
session with parallel agents, so treat it as a rough first draft that still
needs reading and review.

## What exists

| Folder | What it is |
|---|---|
| `crates/engine` | Small transformer engine; checksummed memory, two guard processes, on-disk journal |
| `crates/gun` | Flips random bits in a running program (`fire`, `replay`, `maps`) |
| `crates/score` | Runs campaigns, writes CSV, JSON, report and chart |
| `crates/demo` | Side-by-side terminal view and HTML replay (broken, see below) |
| `model` | 840,704-parameter character model; its text is only half readable |

## Run it

Needs x86-64 Linux, Rust and `libc6-dev` (static linking).

```sh
cargo build --release && cargo test --release
B=target/release
$B/engine run --model model/tiny.bin --prompt "once there was a " --tokens 300 \
  --mode shielded --out /tmp/out --events /tmp/out.events   # wait for /tmp/out.done
$B/score speed --engine $B/engine --model model/tiny.bin --tokens 300 --repeats 9
$B/score campaign --engine $B/engine --gun $B/gun --model model/tiny.bin --tokens 200 \
  --pace-ms 2 --plain-levels 0,3,10 --shield-levels 0,100,1000 --runs 20 --jobs 3 \
  --seed 1 --out results
python3 model/train.py --seconds 300   # needs jax and numpy; overwrites tiny.bin
```

## Test status

GitHub run on commit `6fb76d5` failed on one test,
`fifty_flips_reach_the_victim`: the gun delivered 0 of 50 flips. The engine's
tests and the gun's unit tests passed. The score tests did not run there.

Likely cause (not confirmed): Ubuntu's `kernel.yama.ptrace_scope=1` stops one
process writing another's memory. The session machine ran as root, so it worked
there. A normal Ubuntu laptop or WSL would probably hit the same thing.

## Measured results (simulated flips, small samples)

First engine version. **Its source is not in git**, so these cannot be
reproduced exactly. 20 runs per level.

| Flips | Unprotected exactly right | Protected exactly right |
|---|---|---|
| 0 | 20/20 | 20/20 |
| 3 | 14/20 | not run |
| 10 | 6/20 | not run |
| 100 | not run | 16/20 |
| 1000 | not run | 11/20 |

Protected failures were all crashes, never wrong text. Slowdown with no damage:
about 21% (63 ms to 76 ms).

Committed (rewritten) engine, quick check, 10 runs per level: 10/10 at 0 flips,
5/10 at 1,000, 0/10 at 4,000, no wrong text. Speed not re-measured.

Do not quote the report's "183 times" or per-megabyte figures: memory is counted
per process, not summed, and the protected engine has three processes.

## Next steps

1. Make the gun work without root: `sudo`, `ptrace_scope=0`, or have the test
   programs opt in with `prctl(PR_SET_PTRACER)`.
2. Demo: `crates/demo/src/main.rs:98` passes `--sid`; the gun wants `--session`.
   Also show the gun's error message.
3. Memory total: `mean_mb` in `crates/gun/src/fire.rs` must sum all processes.
4. Possible wrong-text holes from a code review (unconfirmed):
   - conversation memory hit while `worker.rs` rebuilds or repairs it can give
     later positions a valid checksum over wrong values;
   - the temporary numbers in `model.rs` `forward` are not checked.
5. Also from the review: if both guards are killed at once, nothing revives them.
6. Re-run the campaign and speed test on the committed code, then find why it
   crashes under heavy damage.

## Where the code differs from the design tab

- Conversation memory is 32-bit, not 16-bit.
- Control data is protected by checksums, not three copies.
- No snapshots every 64 words; a restart rebuilds from the start.
- The gun's `--burst` hits separate addresses, not neighbouring bits.
