//! Documents for everything that is not text.
use crate::doc::{Doc, Kind, Line};
use crate::text::Builder;
use crate::theme::{Class, Theme};
use fzr_core::{Cancel, Span};
use std::fs::{self, FileType};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::Path;

/// Joins styled pieces into one line.
pub(crate) fn styled(pieces: &[(&[u8], Class)], builder: &mut Builder, theme: &Theme) -> Line {
    let mut raw = Vec::new();
    let mut spans = Vec::new();
    for (text, class) in pieces {
        let start = raw.len() as u32;
        raw.extend_from_slice(text);
        spans.push(Span { start, end: raw.len() as u32, style: theme.style(*class) });
    }
    builder.line(&raw, &spans, None)
}

/// A document that is one remark.
pub(crate) fn remark(kind: Kind, text: &str, theme: &Theme) -> Doc {
    let class = if kind == Kind::Error { Class::Error } else { Class::Note };
    let line = styled(&[(text.as_bytes(), class)], &mut Builder::new(4, theme), theme);
    Doc { kind, ..Doc::new(vec![line]) }
}

pub(crate) fn error(path: &Path, e: &io::Error, theme: &Theme) -> Doc {
    let text = match (e.kind(), fs::read_link(path)) {
        (io::ErrorKind::NotFound, Ok(target)) => {
            format!("broken link to {}", target.display())
        }
        (io::ErrorKind::NotFound, _) => "no such file".to_string(),
        (io::ErrorKind::PermissionDenied, _) => "permission denied".to_string(),
        _ => e.to_string(),
    };
    remark(Kind::Error, &text, theme)
}

/// What to call a file that must not be opened.
pub(crate) fn special(meta: &fs::Metadata) -> String {
    let t = meta.file_type();
    let device = || {
        let id = meta.rdev();
        format!("{}:{}", rustix::fs::major(id as _), rustix::fs::minor(id as _))
    };
    if t.is_fifo() {
        "named pipe".into()
    } else if t.is_socket() {
        "socket".into()
    } else if t.is_char_device() {
        format!("character device {}", device())
    } else if t.is_block_device() {
        format!("block device {}", device())
    } else {
        "special file".into()
    }
}

/// A size as people write it: `512 B`, `1.4 KB`, `23 MB`.
pub(crate) fn size(bytes: u64) -> String {
    let mut n = bytes as f64;
    let mut unit = "B";
    for next in ["KB", "MB", "GB", "TB"] {
        // What would round to 1024 belongs to the next unit.
        if n < 1023.5 {
            break;
        }
        n /= 1024.0;
        unit = next;
    }
    if unit == "B" || n >= 9.95 { format!("{n:.0} {unit}") } else { format!("{n:.1} {unit}") }
}

/// More entries than this are counted but not listed.
const LISTED: usize = 10_000;
/// Up to this many, sizes are looked up.
const MEASURED: usize = 1_000;

struct Entry {
    name: Vec<u8>,
    dir: bool,
    link: bool,
    kind: Option<FileType>,
}

/// Lists a directory: directories first, then by name. None if cancelled.
pub(crate) fn directory(path: &Path, theme: &Theme, cancel: &Cancel) -> io::Result<Option<Doc>> {
    let mut entries = Vec::new();
    let mut more = false;
    for entry in fs::read_dir(path)? {
        if entries.len() % 256 == 0 && cancel.is_cancelled() {
            return Ok(None);
        }
        if entries.len() == LISTED {
            more = true;
            break;
        }
        // An entry that vanished while reading is no loss.
        let Ok(entry) = entry else { continue };
        let kind = entry.file_type().ok();
        entries.push(Entry {
            name: entry.file_name().as_bytes().to_vec(),
            dir: kind.is_some_and(|k| k.is_dir()),
            link: kind.is_some_and(|k| k.is_symlink()),
            kind,
        });
    }
    if entries.is_empty() {
        return Ok(Some(remark(Kind::Directory, "empty directory", theme)));
    }
    entries.sort_by_cached_key(|e| (!e.dir, e.name.to_ascii_lowercase(), e.name.clone()));

    let measure = entries.len() <= MEASURED;
    let mut builder = Builder::new(1, theme);
    let mut lines = Vec::with_capacity(entries.len() + 2);
    let dirs = entries.iter().filter(|e| e.dir).count();
    let count = |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
    let summary = if more {
        format!("more than {LISTED} entries")
    } else {
        let files = count(entries.len() - dirs, "file", "files");
        format!("{}, {files}", count(dirs, "directory", "directories"))
    };
    lines.push(styled(&[(summary.as_bytes(), Class::Note)], &mut builder, theme));
    for (i, e) in entries.iter().enumerate() {
        if i % 64 == 0 && cancel.is_cancelled() {
            return Ok(None);
        }
        let full = path.join(std::ffi::OsStr::from_bytes(&e.name));
        let meta = if measure { fs::symlink_metadata(&full).ok() } else { None };
        let mut column = String::new();
        if measure {
            let text = match (&meta, e.dir || e.link) {
                (Some(m), false) if m.is_file() => size(m.size()),
                _ => String::new(),
            };
            column = format!("{text:>8}  ");
        }
        let class = match e.kind {
            Some(k) if k.is_dir() => Class::Directory,
            Some(k) if k.is_symlink() => Class::Symlink,
            Some(k) if !k.is_file() => Class::Special,
            _ if meta.as_ref().is_some_and(|m| m.mode() & 0o111 != 0) => Class::Executable,
            _ => Class::Text,
        };
        let target = if measure && e.link { fs::read_link(&full).ok() } else { None };
        let target = target.as_ref().map_or(&b""[..], |t| t.as_os_str().as_bytes());
        lines.push(styled(
            &[
                (column.as_bytes(), Class::Note),
                // A name may hold line breaks; they come out as `^J`.
                (&e.name, class),
                (if e.dir { b"/" } else { b"" }, class),
                (if target.is_empty() { b"" } else { b" -> " }, Class::Note),
                (target, Class::Note),
            ],
            &mut builder,
            theme,
        ));
    }
    if more {
        lines.push(styled(&[("\u{2026}".as_bytes(), Class::Note)], &mut builder, theme));
    }
    Ok(Some(Doc { kind: Kind::Directory, ..Doc::new(lines) }))
}

/// Whether a file that starts with `head` is not meant to be read as text.
pub(crate) fn is_binary(head: &[u8]) -> bool {
    let head = &head[..head.len().min(8192)];
    if magic(head).is_some() || memchr::memchr(0, head).is_some() {
        return true;
    }
    // Text has line breaks, tabs, form feeds, overstrikes and escapes, but
    // few other controls.
    let odd = |b: &&u8| matches!(**b, 0..=7 | 14..=26 | 28..=31 | 127);
    head.iter().filter(odd).count() * 20 > head.len()
}

/// Names the format of a binary file.
fn magic(head: &[u8]) -> Option<String> {
    const FORMATS: &[(usize, &[u8], &str)] = &[
        (0, b"\xff\xd8\xff", "JPEG image"),
        (0, b"%PDF-", "PDF document"),
        (0, b"PK\x03\x04", "Zip archive"),
        (0, b"PK\x05\x06", "empty Zip archive"),
        (0, b"\x1f\x8b", "gzip data"),
        (0, b"BZh", "bzip2 data"),
        (0, b"\xfd7zXZ\0", "xz data"),
        (0, b"\x28\xb5\x2f\xfd", "Zstandard data"),
        (0, b"\x04\x22\x4d\x18", "LZ4 data"),
        (0, b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
        (0, b"Rar!\x1a\x07", "RAR archive"),
        (257, b"ustar", "tar archive"),
        (0, b"!<arch>\n", "ar archive"),
        (0, b"\xed\xab\xee\xdb", "RPM package"),
        (0, b"SQLite format 3\0", "SQLite database"),
        (0, b"\0asm", "WebAssembly module"),
        (0, b"BC\xc0\xde", "LLVM bitcode"),
        (0, b"\xca\xfe\xba\xbe\0\0\0\x02", "Mach-O universal binary"),
        (0, b"\xca\xfe\xba\xbe", "Java class"),
        (0, b"\xcf\xfa\xed\xfe", "Mach-O binary"),
        (0, b"\xce\xfa\xed\xfe", "Mach-O binary"),
        (0, b"MZ\x90\0", "Windows executable"),
        (0, b"\x7fELF", "ELF"),
        (0, b"wOFF", "WOFF font"),
        (0, b"wOF2", "WOFF2 font"),
        (0, b"\0\x01\0\0\0", "TrueType font"),
        (0, b"OTTO\0", "OpenType font"),
        (0, b"ID3", "MP3 audio"),
        (0, b"fLaC", "FLAC audio"),
        (0, b"OggS", "Ogg media"),
        (0, b"\x1a\x45\xdf\xa3", "Matroska or WebM video"),
        (8, b"WEBP", "WebP image"),
        (8, b"WAVE", "WAV audio"),
        (8, b"AVI ", "AVI video"),
        (4, b"ftypavif", "AVIF image"),
        (4, b"ftyphei", "HEIF image"),
        (4, b"ftyp", "MP4 media"),
        (0, b"II*\0", "TIFF image"),
        (0, b"MM\0*", "TIFF image"),
        (0, b"\0\0\x01\0", "Windows icon"),
        (0, b"8BPS", "Photoshop image"),
        (0, b"glTF", "glTF model"),
        (0, b"\xde\x12\x04\x95", "gettext catalogue"),
        (0, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "Microsoft Office document"),
    ];
    let image = |kind: &str, w: u32, h: u32| Some(format!("{kind} image, {w} x {h}"));
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        let be = |at: usize| head.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        return image("PNG", be(16).unwrap_or(0), be(20).unwrap_or(0));
    }
    if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        let le = |at: usize| head.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]) as u32);
        return image("GIF", le(6), le(8));
    }
    let hit = |f: &&(usize, &[u8], &str)| head.get(f.0..).is_some_and(|h| h.starts_with(f.1));
    let (_, _, name) = FORMATS.iter().find(hit)?;
    if *name == "ELF" {
        return Some(elf(head));
    }
    Some(name.to_string())
}

fn elf(head: &[u8]) -> String {
    let byte = |at: usize| head.get(at).copied().unwrap_or(0);
    let short = |at: usize| {
        let b = [byte(at), byte(at + 1)];
        if byte(5) == 2 { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }
    };
    let bits = if byte(4) == 1 { 32 } else { 64 };
    let kind = match short(16) {
        1 => "object file",
        2 => "executable",
        3 => "shared object or executable",
        4 => "core dump",
        _ => "file",
    };
    let machine = match short(18) {
        3 => ", x86",
        8 => ", MIPS",
        20 | 21 => ", PowerPC",
        22 => ", S/390",
        40 => ", ARM",
        62 => ", x86-64",
        183 => ", AArch64",
        243 => ", RISC-V",
        247 => ", BPF",
        258 => ", LoongArch",
        _ => "",
    };
    format!("ELF {bits}-bit {kind}{machine}")
}

/// Bytes shown of a binary file.
const DUMPED: usize = 1024;

pub(crate) fn binary(head: &[u8], total: u64, theme: &Theme) -> Doc {
    let mut builder = Builder::new(1, theme);
    let name = magic(head).unwrap_or_else(|| "binary file".into());
    let title = format!("{name}, {}", size(total.max(head.len() as u64)));
    let mut lines = vec![styled(&[(title.as_bytes(), Class::Note)], &mut builder, theme), Line::default()];
    let head = &head[..head.len().min(DUMPED)];
    for (row, bytes) in head.chunks(16).enumerate() {
        let offset = format!("{:08x}  ", row * 16);
        let mut hex = String::with_capacity(50);
        for i in 0..16 {
            match bytes.get(i) {
                Some(b) => hex.push_str(&format!("{b:02x} ")),
                None => hex.push_str("   "),
            }
            if i % 8 == 7 {
                hex.push(' ');
            }
        }
        let shown: Vec<u8> =
            bytes.iter().map(|b| if (0x20..0x7f).contains(b) { *b } else { b'.' }).collect();
        lines.push(styled(
            &[(offset.as_bytes(), Class::Note), (hex.as_bytes(), Class::Text), (&shown, Class::String)],
            &mut builder,
            theme,
        ));
    }
    if total > head.len() as u64 {
        lines.push(styled(&[("\u{2026}".as_bytes(), Class::Note)], &mut builder, theme));
    }
    Doc { kind: Kind::Binary, ..Doc::new(lines) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_read_well() {
        let cases = [
            (0, "0 B"), (1023, "1023 B"), (1024, "1.0 KB"), (10_189, "10 KB"), (1536, "1.5 KB"),
            (1_048_575, "1.0 MB"), (5 << 30, "5.0 GB"), (3 << 50, "3072 TB"),
        ];
        for (n, text) in cases {
            assert_eq!(size(n), text);
        }
    }

    #[test]
    fn binary_or_not() {
        assert!(is_binary(b"\x7fELF\x02\x01\x01"));
        assert!(is_binary(b"abc\0def"));
        assert!(is_binary(&[1, 2, 3, 4, b'a', b'b']));
        assert!(!is_binary(b""));
        assert!(!is_binary("na\u{ef}ve \u{4f60}\u{597d}\n".as_bytes()));
        assert!(!is_binary(b"caf\xe9 latin-1\n"));
        assert!(!is_binary(b"\x1b[31mred\x1b[0m\r\n\x0c"));
        assert_eq!(magic(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x02\0\0\0\x01\0").unwrap(), "PNG image, 512 x 256");
    }
}
