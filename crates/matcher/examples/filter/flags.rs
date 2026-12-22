//! fzf's command line flags for the matcher's options.
use fzr_matcher::fields::parse_ranges;
use fzr_matcher::{Case, Criterion, Delimiter, Options, Scheme};

/// Reads the flags that concern the matcher and passes the others, with a
/// function that returns their value, to `other`.
pub fn parse(
    args: impl Iterator<Item = String>,
    mut other: impl FnMut(&str, &mut dyn FnMut() -> String),
) -> Options {
    let mut opts = Options::default();
    let mut tiebreak = None;
    let mut args = args;
    while let Some(arg) = args.next() {
        let (name, mut inline) = match arg.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v.to_string())),
            _ => (&arg[..], None),
        };
        let mut value = || inline.take().or_else(|| args.next()).expect("missing value");
        match name {
            "-e" | "--exact" => opts.exact = true,
            "-i" | "--ignore-case" => opts.case = Case::Ignore,
            "+i" | "--no-ignore-case" => opts.case = Case::Respect,
            "+x" | "--no-extended" => opts.extended = false,
            "+s" | "--no-sort" => opts.sort = false,
            "--literal" => opts.literal = true,
            "--tac" => opts.tac = true,
            "--algo" => opts.algo_v1 = value() == "v1",
            "--scheme" => {
                opts.scheme = match &value()[..] {
                    "default" => Scheme::Default,
                    "path" => Scheme::Path,
                    "history" => Scheme::History,
                    s => panic!("unknown scheme {s}"),
                }
            }
            "--tiebreak" => tiebreak = Some(Criterion::parse_list(&value()).unwrap()),
            "-n" | "--nth" => opts.nth = parse_ranges(&value()).unwrap(),
            "-d" | "--delimiter" => opts.delimiter = Delimiter::parse(&value()),
            _ => other(name, &mut value),
        }
    }
    opts.tiebreak = tiebreak.unwrap_or_else(|| Criterion::defaults(opts.scheme));
    opts
}
