//! Times the kernel over a file of lines: `bench CORPUS [ISA]`, where ISA is
//! one of `Isa`'s names, such as `Avx2`.
use fzr_core::kernel::*;
use fzr_core::{Chunk, kernel_harness::bench};
use fzr_kern_b::{Isa, Kernel, Scratch};
use std::sync::OnceLock;

static ISA: OnceLock<Isa> = OnceLock::new();

struct Chosen(Kernel);
impl FuzzyKernel for Chosen {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        Chosen(Kernel::with_isa(p, *ISA.get().unwrap()))
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        self.0.run(c, cand, s, out)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let corpus = args.get(1).expect("usage: bench CORPUS [ISA]");
    let isa = match args.get(2) {
        Some(name) => Isa::ALL.into_iter().find(|i| format!("{i:?}").eq_ignore_ascii_case(name)),
        None => Some(Isa::detect()),
    };
    let isa = isa.expect("unknown instruction set");
    assert!(isa.available(), "this machine has no {isa:?}");
    ISA.set(isa).unwrap();
    bench::<Chosen>(&format!("kern-b {isa:?}"), corpus);
}
