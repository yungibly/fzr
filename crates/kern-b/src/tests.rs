use super::*;
use fzr_core::kernel_harness::verify;

/// The kernel with one of `Isa::ALL`.
struct On<const ISA: usize>(Kernel);
impl<const ISA: usize> FuzzyKernel for On<ISA> {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        On(Kernel::with_isa(p, Isa::ALL[ISA]))
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        self.0.run(c, cand, s, out)
    }
}

/// Set FZR_SEED and FZR_ROUNDS to look further.
#[test]
fn agrees_with_the_reference() {
    let var = |name, default| std::env::var(name).map_or(default, |s| s.parse().unwrap());
    let (seed, rounds) = (var("FZR_SEED", 1), var("FZR_ROUNDS", 500));
    fn check<const ISA: usize>(seed: usize, rounds: usize) {
        if Isa::ALL[ISA].available() {
            println!("{:?}", Isa::ALL[ISA]);
            verify::<On<ISA>>(seed as u64, rounds);
        }
    }
    check::<0>(seed, rounds);
    check::<1>(seed, rounds);
    check::<2>(seed, rounds);
    check::<3>(seed, rounds);
    check::<4>(seed, rounds);
}
