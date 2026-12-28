//! CSV, JSON, Markdown and SVG output.
use crate::runner::MODES;
use crate::stats::{n50, num, wilson, N50};
use std::fmt::Write;
use std::path::Path;
use std::time::Duration;

pub struct Ref {
    pub text: Vec<u8>,
    pub wall: [Duration; 2],
}
pub struct Rec {
    pub mode: usize,
    pub flips: u64,
    pub run: u64,
    pub prompt: usize,
    pub seed: u64,
    pub outcome: &'static str,
    pub delivered: Option<u64>,
    pub short: bool,
    pub mean_mb: Option<f64>,
    pub wall: f64,
}
struct Row {
    flips: u64,
    n: usize,
    c: [usize; 4],
    short: usize,
    delivered: f64,
    lo: f64,
    hi: f64,
}
impl Row {
    fn share(&self) -> f64 {
        self.c[0] as f64 / self.n.max(1) as f64
    }
}
struct Mode {
    rows: Vec<Row>,
    n50: N50,
    d: N50,
    r: N50,
    mb: f64,
    secs: f64,
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0), |(s, n), x| (s + x, n + 1));
    if n == 0 { f64::NAN } else { s / n as f64 }
}
fn jn(x: f64) -> String {
    if x.is_finite() { format!("{x}") } else { "null".into() }
}

pub fn write(dir: &Path, recs: &[Rec], levels: &[Vec<u64>; 2], refs: &[Ref]) -> std::io::Result<()> {
    let mut csv = String::from("mode,flips_planned,flips_delivered,run,prompt,seed,outcome,short,mean_mb,wall_s\n");
    for r in recs {
        let _ = writeln!(csv, "{},{},{},{},{},{},{},{},{},{:.4}", MODES[r.mode], r.flips, r.delivered.map_or(String::new(), |x| x.to_string()), r.run, r.prompt, r.seed, r.outcome, r.short as u8, r.mean_mb.map_or(String::new(), |x| x.to_string()), r.wall);
    }
    std::fs::write(dir.join("runs.csv"), csv)?;

    let modes: Vec<Mode> = (0..2).map(|m| {
        let rows: Vec<Row> = levels[m].iter().map(|&f| {
            let v: Vec<&Rec> = recs.iter().filter(|r| r.mode == m && r.flips == f).collect();
            let c = ["exact", "wrong", "crashed", "hung"].map(|o| v.iter().filter(|r| r.outcome == o).count());
            let (lo, hi) = wilson(c[0], v.len());
            Row { flips: f, n: v.len(), c, short: v.iter().filter(|r| r.short).count(), delivered: mean(v.iter().filter_map(|r| r.delivered).map(|x| x as f64)), lo, hi }
        }).collect();
        let mem = |all: bool| mean(recs.iter().filter(|r| r.mode == m && (all || r.outcome == "exact")).filter_map(|r| r.mean_mb).filter(|x| *x > 0.0));
        let mb = if mem(false).is_nan() { mem(true) } else { mem(false) };
        let secs = mean(refs.iter().map(|r| r.wall[m].as_secs_f64()));
        let pts: Vec<_> = rows.iter().filter(|r| r.n > 0).map(|r| (r.flips as f64, r.share())).collect();
        let n = n50(&pts);
        let d = n.scaled(1.0 / mb);
        Mode { rows, n50: n, d, r: d.scaled(1.0 / secs), mb, secs }
    }).collect();
    let (p, s) = (&modes[0], &modes[1]);
    let ratios = [("N50", s.n50.ratio(p.n50)), ("D", s.d.ratio(p.d)), ("R", s.r.ratio(p.r))];

    let mut md = String::from("# Bit-flip survival\n\nA run survives only if it finishes with output byte-identical to the zero-flip reference.\n\n");
    let mut js = String::from("{\n  \"modes\": {\n");
    for (i, m) in modes.iter().enumerate() {
        let _ = writeln!(md, "## {}\n\n| flips | runs | exact | wrong | crashed | hung | short | mean delivered | share | 95% interval |\n|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|", MODES[i]);
        let mut lv = vec![];
        for r in &m.rows {
            let _ = writeln!(md, "| {} | {} | {} | {} | {} | {} | {} | {} | {:.1}% | {:.1}-{:.1}% |", r.flips, r.n, r.c[0], r.c[1], r.c[2], r.c[3], r.short, if r.delivered.is_nan() { "?".into() } else { num(r.delivered) }, r.share() * 100.0, r.lo * 100.0, r.hi * 100.0);
            lv.push(format!("{{\"flips\":{},\"runs\":{},\"exact\":{},\"wrong\":{},\"crashed\":{},\"hung\":{},\"short\":{},\"mean_delivered\":{},\"share\":{},\"lo\":{},\"hi\":{}}}", r.flips, r.n, r.c[0], r.c[1], r.c[2], r.c[3], r.short, jn(r.delivered), jn(r.share()), r.lo, r.hi));
        }
        md.push('\n');
        let _ = writeln!(js, "    \"{}\": {{\"n50\":\"{}\",\"d_flips_per_mb\":\"{}\",\"r_flips_per_mb_s\":\"{}\",\"mean_mb\":{},\"zero_flip_s\":{},\"levels\":[{}]}}{}", MODES[i], m.n50.show(1.0), m.d.show(1.0), m.r.show(1.0), jn(m.mb), jn(m.secs), lv.join(","), if i == 0 { "," } else { "" });
    }
    let _ = writeln!(md, "## Summary\n\n| | plain | shielded | shielded / plain |\n|---|--:|--:|--:|");
    for (name, a, b, r) in [("N50 (flips)", p.n50, s.n50, ratios[0].1), ("D = N50 / MB", p.d, s.d, ratios[1].1), ("R = D / second", p.r, s.r, ratios[2].1), ("Memory (MB)", N50::At(p.mb), N50::At(s.mb), N50::At(s.mb / p.mb)), ("Zero-flip time (s)", N50::At(p.secs), N50::At(s.secs), N50::At(s.secs / p.secs))] {
        let _ = writeln!(md, "| {name} | {} | {} | {} |", a.show(1.0), b.show(1.0), r.show(1.0));
    }
    md.push_str("\nN50 is interpolated on log flips between the planned levels bracketing 50% survival; level 0 is a control and is not used. `>` and `<` mark bounds, not estimates. `short` counts exact runs that received under 90% of the planned flips (or whose gun reported no count), so a non-zero value means that level's survival may be overstated.\n\n![curve](curve.svg)\n");
    let _ = writeln!(js, "  }},\n  \"ratio_shielded_over_plain\": {{\"n50\":\"{}\",\"d\":\"{}\",\"r\":\"{}\"}}\n}}", ratios[0].1.show(1.0), ratios[1].1.show(1.0), ratios[2].1.show(1.0));
    std::fs::write(dir.join("report.md"), md)?;
    std::fs::write(dir.join("summary.json"), js)?;
    std::fs::write(dir.join("curve.svg"), svg(&modes))
}

fn svg(modes: &[Mode]) -> String {
    let (l, r, t, b) = (70.0, 690.0, 60.0, 400.0);
    let nz = || modes.iter().flat_map(|m| m.rows.iter()).map(|r| r.flips as f64).filter(|x| *x > 0.0);
    let a = nz().fold(f64::MAX, f64::min).min(1e18).log10().floor();
    let z = nz().fold(1.0, f64::max).log10().ceil().max(a + 1.0);
    // Zero has no place on a log axis: it gets its own slot at the left.
    let x = |f: f64| if f <= 0.0 { l + 20.0 } else { l + 70.0 + (f.log10() - a) / (z - a) * (r - l - 80.0) };
    let y = |s: f64| b - s * (b - t);
    let mut o = String::from("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 460\" font-family=\"system-ui,sans-serif\" font-size=\"13\" fill=\"#444\">\n<rect width=\"800\" height=\"460\" fill=\"#fcfcfb\"/>\n<text x=\"70\" y=\"30\" font-size=\"17\" font-weight=\"600\" fill=\"#111\">Runs with exactly correct output, by number of bit flips</text>\n");
    for i in 0..=4 {
        let s = i as f64 / 4.0;
        let _ = writeln!(o, "<line x1=\"{l}\" x2=\"{r}\" y1=\"{0}\" y2=\"{0}\" stroke=\"{2}\"/><text x=\"60\" y=\"{1}\" text-anchor=\"end\">{3}%</text>", y(s), y(s) + 4.0, if i == 2 { "#aaa" } else { "#e4e4e0" }, i * 25);
    }
    let _ = writeln!(o, "<text x=\"{}\" y=\"420\" text-anchor=\"middle\">0</text>", x(0.0));
    for e in a as i32..=z as i32 {
        let v = 10f64.powi(e);
        let _ = writeln!(o, "<line x1=\"{0:.1}\" x2=\"{0:.1}\" y1=\"{b}\" y2=\"{1}\" stroke=\"#888\"/><text x=\"{0:.1}\" y=\"420\" text-anchor=\"middle\">{v}</text>", x(v), b + 5.0);
    }
    let _ = writeln!(o, "<text x=\"380\" y=\"446\" text-anchor=\"middle\">bit flips per run (log scale), bars show 95% intervals</text>");
    let ends: Vec<f64> = modes.iter().map(|m| m.rows.last().map_or(0.0, |r| y(r.share()))).collect();
    for (i, m) in modes.iter().enumerate() {
        let col = ["#c2410c", "#1d4ed8"][i];
        let dx = [-3.0, 3.0][i];
        let pts: Vec<String> = m.rows.iter().filter(|r| r.flips > 0).map(|r| format!("{:.1},{:.1}", x(r.flips as f64) + dx, y(r.share()))).collect();
        let _ = writeln!(o, "<polyline points=\"{}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"2\"/>", pts.join(" "));
        for r in &m.rows {
            let (cx, lo, hi) = (x(r.flips as f64) + dx, y(r.lo), y(r.hi));
            let _ = writeln!(o, "<path d=\"M{cx:.1} {lo:.1}V{hi:.1}M{0:.1} {lo:.1}h8M{0:.1} {hi:.1}h8\" stroke=\"{col}\" stroke-width=\"1.3\" fill=\"none\"/><circle cx=\"{cx:.1}\" cy=\"{1:.1}\" r=\"4\" fill=\"{col}\"/>", cx - 4.0, y(r.share()));
        }
        if let Some(r) = m.rows.last() {
            let xs = |k: usize| modes[k].rows.last().map_or(0.0, |r| x(r.flips as f64));
            let clash = (xs(0) - xs(1)).abs() < 90.0 && (ends[0] - ends[1]).abs() < 18.0;
            let ly = y(r.share()) - 8.0 + if clash && i == 0 { 20.0 } else { 0.0 };
            let _ = writeln!(o, "<text x=\"{:.1}\" y=\"{ly:.1}\" font-size=\"14\" font-weight=\"600\" fill=\"{col}\">{}</text>", x(r.flips as f64) + 11.0, MODES[i]);
        }
    }
    o + "</svg>\n"
}
