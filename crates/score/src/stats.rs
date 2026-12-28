//! Wilson intervals and N50 estimation.

/// 95% Wilson score interval for k successes in n trials, as fractions.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let z = 1.959964f64;
    let (n, p) = (n as f64, k as f64 / n as f64);
    let d = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / d;
    let h = z / d * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    ((c - h).max(0.0), (c + h).min(1.0))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum N50 {
    At(f64),
    Above(f64),
    Below(f64),
    Unknown,
}

impl N50 {
    pub fn show(self, scale: f64) -> String {
        match self {
            N50::At(x) => num(x * scale),
            N50::Above(x) => format!(">{}", num(x * scale)),
            N50::Below(x) => format!("<{}", num(x * scale)),
            N50::Unknown => "n/a".into(),
        }
    }
    /// self / other, keeping the direction of any bound.
    pub fn ratio(self, o: N50) -> N50 {
        use N50::*;
        match (self, o) {
            (At(a), At(b)) => At(a / b),
            (Above(a), At(b)) | (At(a), Below(b)) | (Above(a), Below(b)) => Above(a / b),
            (Below(a), At(b)) | (At(a), Above(b)) | (Below(a), Above(b)) => Below(a / b),
            _ => Unknown,
        }
    }
    pub fn scaled(self, s: f64) -> N50 {
        if !s.is_finite() {
            return N50::Unknown;
        }
        match self {
            N50::At(x) => N50::At(x * s),
            N50::Above(x) => N50::Above(x * s),
            N50::Below(x) => N50::Below(x * s),
            N50::Unknown => N50::Unknown,
        }
    }
}

pub fn num(x: f64) -> String {
    if x == 0.0 {
        "0".into()
    } else if x.abs() >= 100.0 {
        format!("{x:.0}")
    } else if x.abs() >= 1.0 {
        format!("{x:.2}")
    } else {
        format!("{x:.4}")
    }
}

/// `pts` = (flips, survival share) sorted by flips. Level 0 is a control and is
/// ignored. Uses the first downward crossing of 50%.
pub fn n50(pts: &[(f64, f64)]) -> N50 {
    let p: Vec<_> = pts.iter().copied().filter(|p| p.0 > 0.0).collect();
    if p.is_empty() {
        return N50::Unknown;
    }
    if p[0].1 < 0.5 {
        return N50::Below(p[0].0);
    }
    for w in p.windows(2) {
        let ((x0, s0), (x1, s1)) = (w[0], w[1]);
        if s0 >= 0.5 && s1 < 0.5 {
            let t = (s0 - 0.5) / (s0 - s1);
            return N50::At((x0.ln() + t * (x1.ln() - x0.ln())).exp());
        }
    }
    N50::Above(p[p.len() - 1].0)
}

pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    match v.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wilson_known() {
        let r = |x: f64| (x * 1000.0).round() / 10.0;
        let (a, b) = wilson(31, 100);
        assert_eq!((r(a), r(b)), (22.8, 40.6));
        let (a, b) = wilson(171, 200);
        assert_eq!((r(a), r(b)), (80.0, 89.7));
    }
    #[test]
    fn n50_cases() {
        match n50(&[(0.0, 1.0), (10.0, 1.0), (1000.0, 0.0)]) {
            N50::At(x) => assert!((x - 100.0).abs() < 1e-6),
            o => panic!("{o:?}"),
        }
        assert_eq!(n50(&[(0.0, 1.0), (1.0, 0.9), (10.0, 0.6)]), N50::Above(10.0));
        assert_eq!(n50(&[(0.0, 1.0), (3.0, 0.2)]), N50::Below(3.0));
        assert_eq!(N50::Above(3000.0).ratio(N50::At(10.0)), N50::Above(300.0));
        assert_eq!(N50::Above(30.0).ratio(N50::Above(10.0)), N50::Unknown);
    }
}
