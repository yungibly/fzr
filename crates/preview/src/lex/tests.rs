use super::*;
#[test]
#[ignore]
fn final_states() {
    let theme = Theme::default();
    let mut by: std::collections::BTreeMap<&str, (usize, usize, usize, f64, Vec<String>)> = Default::default();
    for f in std::fs::read_to_string(std::env::var("FZR_FILES").unwrap()).unwrap().lines() {
        let Ok(b) = std::fs::read(f) else { continue };
        if b.len() > 4 << 20 || crate::plain::is_binary(&b) { continue }
        let Some(lang) = detect(std::path::Path::new(f), &b) else { continue };
        let mut st = lang.start();
        let mut p = Paint::new(&theme);
        let t = std::time::Instant::now();
        let mut opened = 0;
        for (n, l) in b.strip_suffix(b"\n").unwrap_or(&b).split(|&b| b == b'\n').enumerate() {
            p.spans.clear();
            lang.line(l, &mut st, &mut p);
            if st.outer.kind == 0 { opened = n + 2; }
        }
        let e = by.entry(lang.name).or_default();
        e.0 += 1; e.2 += b.len(); e.3 += t.elapsed().as_secs_f64();
        if st.outer.kind != 0 { e.1 += 1; e.4.push(format!("{f}:{opened} {:?}", st.outer)); }
    }
    for (l, e) in by {
        println!("{l}: {} of {} open, {:.0} MB/s over {} KB", e.1, e.0, e.2 as f64 / e.3 / 1e6, e.2 >> 10);
        for f in e.4.iter().take(6) { println!("    {f}"); }
    }
}
