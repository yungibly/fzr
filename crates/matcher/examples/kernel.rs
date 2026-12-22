//! Times the kernel alone over a file of lines: `kernel FILE [ISA]`, where ISA
//! is one of `Isa`'s names, such as `Avx2`.
use fzr_core::kernel::*;
use fzr_core::{Chunk, kernel_harness::bench};
use kernel::{Isa, Kernel, Scratch};
use std::sync::OnceLock;

#[path = "../src/kernel/mod.rs"]
#[allow(dead_code)]
mod kernel;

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
    let corpus = args.get(1).expect("usage: kernel FILE [ISA]");
    let mut isas = Isa::ALL.into_iter().filter(|i| i.available());
    let isa = match args.get(2) {
        Some(name) => isas.find(|i| format!("{i:?}").eq_ignore_ascii_case(name)),
        None => isas.next(),
    };
    let isa = *ISA.get_or_init(|| isa.expect("no such instruction set on this machine"));
    bench::<Chosen>(&format!("{isa:?}"), corpus);
}
