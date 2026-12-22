# fzr

A fuzzy finder that works like [fzf](https://github.com/junegunn/fzf), only
faster. It takes fzf's options, key bindings, search syntax and environment
variables, ranks results exactly as fzf 0.76 does, and adds three things that
fzf leaves to other programs:

- a file list that knows `.gitignore` and appears at once in directories it has
  seen before,
- live search in the contents of files, without a new process for every key,
- previews of files with syntax highlighting, loaded ahead of the cursor.

It runs on Linux and macOS, on x86-64 and ARM.

## Install

With [Homebrew](https://brew.sh), on macOS or Linux:

```sh
brew install yungibly/tap/fzr
```

Or with [Rust](https://rustup.rs) 1.89 or newer, which puts `fzr` into
`~/.cargo/bin`:

```sh
cargo install --locked --git https://github.com/yungibly/fzr fzr-app
```

The [releases](https://github.com/yungibly/fzr/releases) have the program by
itself.

For ctrl-t (files), ctrl-r (history), alt-c (directories) and `**<tab>`
completion, add one line to the configuration of your shell:

```sh
eval "$(fzr --bash)"        # ~/.bashrc
source <(fzr --zsh)         # ~/.zshrc
fzr --fish | source         # ~/.config/fish/config.fish
```

They take the place of fzf's if that line comes after fzf's own. The variables
of fzf's shell integration, such as `FZF_CTRL_T_OPTS`, apply here too.

## Use

```sh
fzr                                 # files below here
vim "$(fzr --preview)"              # the same, with a built-in preview
fzr --grep                          # search in the contents of files as you type
git branch | fzr                    # anything else through a pipe
git ls-files | fzr --filter 'main'  # without the interface
```

The [search syntax](https://github.com/junegunn/fzf#search-syntax) is fzf's:
`'exact`, `^start`, `end$`, `!not`, and `a | b`.

- **Files.** Without input, fzr lists what is below the current directory and
  leaves out what `.gitignore` and `.ignore` say. fzf does not read these;
  `--no-ignore` turns that off. The list of a large directory is saved in
  `~/.cache/fzr` (`~/Library/Caches/fzr` on macOS), shown at once the next time,
  and brought up to date while you type. `--no-cache` turns that off.
- **Contents.** `--grep` takes `regex`, `word` and `max=N`, as in
  `--grep=regex,max=3`. ctrl-g switches between searching the files and
  filtering what has been found. Results read `path:line:column:text`.
- **Previews.** `--preview` without a command shows the file that the line
  names, at the right line for `path:line`. With a command, it works as in fzf.

`fzr --help` lists all options.

## In place of fzf

Scripts that call `fzf` can use fzr through a link of that name:

```sh
ln -s "$(command -v fzr)" ~/.local/bin/fzf
```

fzr reads `FZR_DEFAULT_OPTS`, `FZR_DEFAULT_COMMAND` and `FZR_DEFAULT_OPTS_FILE`,
and fzf's variables where these are not set.

Not supported: `--listen`, `--nushell`, `--man`, `--bench`, and Windows. These
options are errors, not silently ignored. [DESIGN.md](DESIGN.md) lists the few
places where fzr differs on purpose.

## Speed

Measured on a Linux server with 4 cores and AVX-512, against fzf 0.76.0. Each
number is a median. With 1,630,801 paths of eight large repositories, from a
key press to the finished list on the screen:

| query, pasted | matches | fzf | fzr |
| --- | --- | --- | --- |
| `a` | 93% | 277 ms | 12 ms |
| `src` | 75% | 435 ms | 13 ms |
| `chrbrowsui` | 5% | 296 ms | 9 ms |
| `webkitlayouttest` | 20% | 839 ms | 12 ms |

A CPU that has AVX2 only takes up to 1.5 times as long. With 20,000 paths,
fzr takes 1 to 2 ms and fzf 4 to 27 ms, which nobody will notice.

| | fzf | fzr |
| --- | --- | --- |
| reading those paths from a pipe | 410 ms | 90 ms |
| listing 1.63 million files | 1.9 s | 0.5 to 0.7 s |
| with a saved list | | 0.2 s |
| the same with nothing in the system's disk cache | 7.4 s | 6.7 s |
| nothing in the disk cache, but a saved list | | 2.2 s |
| preview of the next file | 27 ms with `bat` | 0.8 ms |
| one more letter in a search of the Linux source | 470 to 580 ms with `rg` | 20 to 110 ms |

The two rows without a disk cache are single runs. The first letter of a content
search is not listed, because fzr stops at a million matches.

The same searches on other machines, from a key press to the screen:

| | fzf | fzr |
| --- | --- | --- |
| ARM server, Neoverse N2, 4 cores | 81 to 504 ms | 9 to 25 ms |
| Mac, Apple M1, 3 cores of a shared machine | 121 to 827 ms | 20 to 42 ms |

## Licence

MIT. Much of fzr is a port of fzf by Junegunn Choi; see [NOTICE](NOTICE).
