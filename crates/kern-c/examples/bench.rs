fn main() {
    if let Ok(s) = std::env::var("FZR_SHORT") { fzr_kern_c::SHORT.store(s.parse().unwrap(), std::sync::atomic::Ordering::Relaxed); }
    let corpus = std::env::args().nth(1).expect("usage: bench CORPUS");
    fzr_core::kernel_harness::bench::<fzr_kern_c::Kernel>("kern-c", &corpus);
}
