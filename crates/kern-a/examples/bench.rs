//! Times the kernel over a file of lines: `bench CORPUS [ISA]`, where ISA is
//! one of `Isa`'s names, such as `Avx2`.
use fzr_core::kernel::*;
use fzr_core::{Chunk, kernel_harness::bench};
use fzr_kern_a::{Isa, Kernel, Scratch};
use std::sync::OnceLock;

static ISA: OnceLock<Isa> = OnceLock::new();

struct Chosen(Kernel);
impl FuzzyKernel for Chosen {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        Chosen(ISA.get().map_or_else(|| Kernel::new(p), |&isa| Kernel::with_isa(p, isa)))
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        self.0.run(c, cand, s, out)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let corpus = args.get(1).expect("usage: bench CORPUS [ISA]");
    if let Some(name) = args.get(2) {
        let isa = Isa::ALL.into_iter().find(|i| format!("{i:?}").eq_ignore_ascii_case(name));
        ISA.get_or_init(|| isa.expect("unknown instruction set"));
    }
    let p = FuzzyPattern {
        bytes: b"a".into(),
        case_sensitive: false,
        tables: Tables::new(Scheme::Default),
    };
    bench::<Chosen>(&format!("kern-a {:?}", Chosen::new(&p).0.isa()), corpus);
}
