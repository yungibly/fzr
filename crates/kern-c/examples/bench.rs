//! Times the kernel on a file of lines: `bench <corpus> [avx512|avx2|neon|scalar]`.
//! Without a second argument it is as fast as this CPU allows.
use fzr_core::kernel_harness::bench;
use fzr_kern_c::{Forced, Isa, Kernel};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let corpus = args.first().expect("a corpus");
    let Some(name) = args.get(1) else { return bench::<Kernel>("kern-c", corpus) };
    let available = Isa::available();
    let choice = available
        .iter()
        .position(|i| format!("{i:?}").eq_ignore_ascii_case(name))
        .unwrap_or_else(|| panic!("not one of {available:?}"));
    let name = format!("kern-c, {name}");
    match choice {
        0 => bench::<Forced<0>>(&name, corpus),
        1 => bench::<Forced<1>>(&name, corpus),
        _ => bench::<Forced<2>>(&name, corpus),
    }
}
