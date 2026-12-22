fn main() {
    let corpus = std::env::args().nth(1).expect("usage: bench CORPUS");
    fzr_core::kernel_harness::bench::<fzr_kern_c::Kernel>("kern-c", &corpus);
}
