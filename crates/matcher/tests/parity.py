#!/usr/bin/env python3
"""Compares the matcher with a real fzf on random queries, options and texts.

    cargo build --release --example filter -p fzr-matcher
    parity.py --fzf FZF --filter target/release/examples/filter [--paths LIST]

Exits with 1 if any output differs, and prints the commands to reproduce the
differences. `--positions FZF` also compares what is highlighted, for which it
needs an fzf built with tests/tools/positions.go. `--record DIR` instead writes
the cases that `cargo test` checks, with the answers of both.
"""
import argparse
import concurrent.futures
import os
import random
import subprocess
import sys
import tempfile
import unicodedata

WORDS = """src lib test tests main index core util utils config README.md Makefile kernel drivers net
foo bar baz fooBar FooBarBaz foo_bar foo-bar HTTPServer parseJSON x86_64 v2.10 a b c 1 22 333 node_modules
.git .config linux include asm-generic string.h Cargo.toml mod.rs __init__.py LICENSE docs api v1""".split()
LATIN = """café Café CAFÉ naïve Ångström über Über ÜBER straße STRASSE façade señor Señor İstanbul ısı
Žluťoučký kůň žlutý Łódź łódź ｆｕｌｌ ＦＵＬＬ ᴀʙᴄ \u212Aelvin \u212Bngstrom ǅungla Ǆ ǆ Ⓐⓑ Ⅳ ⅳ ½ x² ª º ﬁle
Ứng ứng Việt VIỆT đường Đường résumé Ⱥⱥ Ↄↄ ſtop Ɓ ɓ Ə ə Ω ω Ω Привет ПРИВЕТ привет Ἀθῆναι""".split()
CJK = """日本語 日本 東京都 京都 ひらがな カタカナ ｶﾀｶﾅ がぎぐ 中文 文件 文件夹 한글 한국어 파일 데이터 漢字
資料 ドキュメント 写真 音楽 𠮷野家 １２３ 。 、 「引用」 ー""".split()
MARKS = """e\u0301 o\u0308 n\u0303 a\u0328\u0301 a\u0301\u0328 \u0301 क्षि நி 👨\u200D👩\u200D👧 👍🏽 🇫🇷 ☃ — “q” … \u200B
\u0363 x\u0363 \uFFFD \u0130 \u1E9E \u01C5 \u037E \u2126 กำ น้ำ ຳ \u200D \u200D👩 日\u200D本 🇫🇷🇩🇪🇯 ❤\uFE0F
\u1112\u1161\u11AB 가\u11A8 \u0600١ foo\\bar dir\\""".split()
SPACES = [" ", "  ", "\t", "\u00A0", "\u3000", "\u2003", "\u0085", "\x0b", "\x0c", "\r", "\u1680", "   \t "]
JUNK = [b"\xff", b"\xe2\x82", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf0\x9f\x98", b"\x80", b"\xc3", b"\xf4\x90\x80\x80"]

# What random cases hardly ever get to: characters that are highlighted
# together with their neighbours, or just not. Each query has a line to match.
CLUSTERS = """กำน้ำ ຄຳ x\u200D👩 日\u200D本 👩\u200D👩👩 👍🏽\u200D👩 ❤\uFE0F\u200D🔥 🇫🇷🇩🇪🇯 \u0600١٢ e\u0301\u0302x
\u1112\u1161\u11AB\u1112 가\u11A8가 नि\u200Dन a\u200Bb\u0301""".split()


def shape(r, word):
    f = r.choice([str, str, str, str.upper, str.title, lambda s: unicodedata.normalize("NFD", s),
                  lambda s: unicodedata.normalize("NFC", s)])
    return f(word)


def corpora(r, paths, scale):
    """Returns the texts to search, by name."""
    def path(words):
        return "/".join("".join(r.choice(words) + r.choice(["", "", "_", "-", "."]) for _ in range(r.randint(1, 2)))
                        for _ in range(r.randint(1, 6)))

    def many(n, f):
        return [f() for _ in range(max(1, int(n * scale)))]

    def mixed(words, sep):
        return lambda: "".join(shape(r, r.choice(words)) + r.choice(sep) for _ in range(r.randint(0, 7))).encode()

    def spaced():
        s = "".join(r.choice(SPACES) if r.random() < .5 else r.choice(WORDS + LATIN + CJK) for _ in range(r.randint(0, 9)))
        return s.encode()

    def junk():
        parts = [r.choice(JUNK) if r.random() < .3 else r.choice(WORDS + LATIN + CJK + MARKS + ["/", " ", ":"]).encode()
                 for _ in range(r.randint(0, 9))]
        return b"".join(parts)

    def dense(alphabet, top):
        return lambda: "".join(r.choice(alphabet) for _ in range(r.randint(0, top))).encode()

    def table():
        sep = r.choice([":", ":", ",", "\t", " ", "  ", " : ", "::"])
        return sep.join(r.choice(WORDS + LATIN[:9] + [""]) for _ in range(r.randint(0, 7))).encode()

    def long():
        words = r.choice([WORDS, WORDS, WORDS + LATIN, ["a", "b", "ab", "x" * 40]])
        s = r.choice(["/", " ", "", "_"]).join(r.choice(words) for _ in range(r.choice([10, 100, 3000, 9000])))
        return s.encode()

    if paths:
        with open(paths, "rb") as f:
            f.seek(r.randrange(max(1, os.path.getsize(paths) - 400_000)))
            f.readline()
            sample = f.read(400_000).split(b"\n")[:-1]
        real = r.sample(sample, min(len(sample), int(3000 * scale)))
    else:
        real = many(2000, lambda: path(WORDS).encode())
    files = {
        "paths": real,
        "latin": many(1000, mixed(LATIN + WORDS[:20], ["/", " ", "-", "", ":"])),
        "cjk": many(1000, mixed(CJK + CJK + WORDS[:20], ["/", " ", "", "、"])),
        "marks": many(800, mixed(MARKS + LATIN + WORDS[:9], ["", "", "/", " "])),
        "junk": many(800, junk),
        "spaces": many(800, spaced),
        "dense": many(1500, dense("abAB1/_- .,\\", 24)),
        "few": many(1500, dense("ab /", 9)),
        "table": many(1200, table),
        "tiny": many(3, spaced),
    }
    if scale > .5:
        files["long"] = many(20, long)
    return {name: [l.replace(b"\n", b"") for l in lines] for name, lines in files.items()}


def query(r, lines):
    """A query made mostly from pieces of the text itself."""
    def term():
        line = r.choice(lines).decode("utf-8", "replace") if r.random() < .93 else r.choice(LATIN + CJK + MARKS + WORDS)
        n = r.choice([1, 1, 2, 2, 3, 4, 6, 9, 20])
        at = r.randrange(max(1, len(line)))
        how = r.random()
        if how < .4:
            t = line[at:at + n]
        elif how < .8:
            t = ""
            while at < len(line) and len(t) < n:
                t += line[at]
                at += 1 + r.randrange(4) * r.randrange(2)
        elif how < .9:
            t = line.strip()[:n]
        else:
            t = line.strip()[-n:]
        t = r.choice([str, str, str, str.lower, str.lower, str.upper, lambda s: unicodedata.normalize("NFD", s),
                      lambda s: unicodedata.normalize("NFC", s), lambda s: unicodedata.normalize("NFKD", s)])(t)
        if r.random() < .15:
            t = "".join(c for c in unicodedata.normalize("NFD", t) if not unicodedata.combining(c))
        t = t.replace(" ", r.choice(["", "\\ ", "\\ ", " "]))
        return r.choice(["", "", "", "", "", "'", "^", "!", "!'", "!^", "'"]) + t + r.choice(["", "", "", "", "$", "'"])

    parts = [term() for _ in range(r.choice([1, 1, 1, 1, 2, 2, 3, 4]))]
    q = parts[0]
    for p in parts[1:]:
        q += r.choice([" ", " ", "  ", " | ", " | ", " ! ", " \\ "]) + p
    return r.choice(["", "", "", "", "", " "]) + q + r.choice(["", "", "", "", "", " ", "\\ ", " |", "$"])


def options(r, name):
    o = []
    if r.random() < .35:
        o.append("--scheme=" + r.choice(["default", "path", "history"]))
    if r.random() < .4:
        keys = r.sample(["length", "chunk", "pathname", "begin", "end"], r.randint(0, 3))
        if not keys or r.random() < .2:
            keys.append("index")
        o.append("--tiebreak=" + ",".join(keys))
    for flag, p in [("--exact", .12), ("--literal", .15), ("--no-extended", .12), ("--tac", .15), ("--no-sort", .08),
                    ("--algo=v1", .12), ("-i", .08), ("+i", .08)]:
        if r.random() < p:
            o.append(flag)
    if r.random() < (.8 if name in ("table", "spaces") else .15):
        if r.random() < .65:
            o.append("--delimiter=" + r.choice([":", ":", ",", "/", " ", "::", "\\t", ": ", "[:,]", r"\s+", r"[\s:]+", "o+",
                                                "x*", r"\W", r"\b", ".", "é", "本", "a**", "(", "", r"[^\w]+", "$"]))
        def rng():
            a, b = r.choice([1, 1, 2, 2, 3, 4, -1, -2, -3]), r.choice([1, 2, 3, 4, -1, -1, -2])
            if a < 0 < b:
                a = -a
            return r.choice([str(a), str(a), f"{a}..{b}", f"{a}..", f"..{b}", ".."])
        def ranges():
            return ",".join(rng() for _ in range(r.choice([1, 1, 1, 2, 3])))
        def template():
            return r.choice([ranges, lambda: "{" + ranges() + "}-{n} {" + ranges() + "}", lambda: "<{" + rng() + "}>{n}{x}"])()
        if r.random() < .85:
            o.append("--nth=" + ranges())
        if r.random() < .2:
            o.append("--with-nth=" + template())
        if r.random() < .2:
            o.append("--accept-nth=" + template())
    return o


def run(command, text, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FZF")} | extra
    p = subprocess.run(command, input=text, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=60)
    return p.returncode, p.stdout, p.stderr


def record(args, r):
    os.makedirs(args.record, exist_ok=True)
    cases = []

    def write(name, lines):
        text = b"".join(l + b"\n" for l in lines)
        with open(os.path.join(args.record, name + ".txt"), "wb") as f:
            f.write(text)
        return text

    def add(name, o, text):
        code, out, _ = run([args.fzf, *o, "--accept-nth={n}"], text)
        # Mostly cases with an answer.
        if code > 1 or code == 1 and r.random() < .9:
            return False
        lit = run([args.positions, *o], text, FZF_POSITIONS="1")[1].decode()
        lit = ";".join(l.replace(" ", ":") for l in lit.splitlines()[:5])
        cases.append("\t".join([name, *o, out.decode().replace("\n", " ").strip(), lit]))
        return True

    text = write("clusters", [c.encode() for c in CLUSTERS])
    for q in sorted({c for s in CLUSTERS for c in s} | {c[-2:] for c in CLUSTERS}):
        for o in [], ["--exact", "--no-extended"]:
            add("clusters", o + ["--filter=" + q], text)
    for name, lines in corpora(r, args.paths, .06).items():
        text = write(name, lines)
        n = 0
        while n < args.cases:
            o = [x for x in options(r, name) if not x.startswith(("--with-nth", "--accept-nth"))] + ["--filter=" + query(r, lines)]
            if any(c in x for x in o for c in "\t\n\r\0") or not all(x.isprintable() or "\u00a0" <= x for x in o):
                continue
            n += add(name, o, text)
    with open(os.path.join(args.record, "cases.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(cases) + "\n")
    print(f"recorded {len(cases)} cases")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fzf", default="fzf")
    p.add_argument("--positions", metavar="FZF", help="an fzf that can print positions")
    p.add_argument("--filter", help="the example binary")
    p.add_argument("--paths", help="a file with real paths to take samples from")
    p.add_argument("--cases", type=int, default=2000)
    p.add_argument("--seed", type=int, default=random.randrange(1 << 30))
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--record", metavar="DIR")
    args = p.parse_args()
    r = random.Random(args.seed)
    if args.record:
        return record(args, r)

    print("seed", args.seed)
    checked = failed = matched = rejected = 0
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        def check(case):
            name, o, file, text, chunk = case
            want = run([args.fzf, *o], text)
            if want[0] > 1:
                return case, None, want
            got = run([args.filter, f"--chunk={chunk}", *o, file], b"")
            if args.positions and got[:2] == want[:2] and not any(x.startswith("--with-nth") for x in o):
                want = run([args.positions, *o], text, FZF_POSITIONS="1")
                got = run([args.filter, "--positions", *o, file], b"")
            return case, got, want

        batch = 0
        while checked < args.cases:
            batch += 1
            cases = []
            for name, lines in corpora(r, args.paths, 1).items():
                text = b"".join(l + b"\n" for l in lines)
                file = os.path.join(tmp, f"{batch}-{name}.txt")
                with open(file, "wb") as f:
                    f.write(text)
                for _ in range(5 if name in ("tiny", "long") else 25):
                    o = options(r, name) + ["--filter=" + query(r, lines)]
                    if any("\0" in x for x in o):
                        continue
                    cases.append((name, o, file, text, r.choice([1, 700, 20_000, 1 << 18])))
            for case, got, want in pool.map(check, cases):
                checked += 1
                rejected += got is None
                if got is None:
                    continue
                matched += want[1] != b""
                if got[:2] != want[:2]:
                    failed += 1
                    if failed <= 20:
                        keep = os.path.join(tempfile.gettempdir(), f"parity-{args.seed}-{failed}.txt")
                        with open(keep, "wb") as f:
                            f.write(case[3])
                        print("DIFFERENT", case[0], case[1], "chunk", case[4], "text", keep, got[2][-300:])
                        a, b = want[1].split(b"\n"), got[1].split(b"\n")
                        at = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                        print(f"  line {at + 1}: fzf {a[at:at + 2]!r:.300} ours {b[at:at + 2]!r:.300}")
    print(f"{checked} cases, {matched} with matches, {rejected} rejected by fzf, {failed} differ")
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())
