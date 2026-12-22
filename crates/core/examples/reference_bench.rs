fn main() {
    let corpus = std::env::args().nth(1).expect("usage: reference_bench CORPUS");
    fzr_core::kernel_harness::bench::<fzr_core::kernel_harness::Reference>("reference", &corpus);
}
