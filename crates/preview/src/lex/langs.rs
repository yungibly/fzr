//! The languages: how to recognise each, and how it writes things.
use super::Syntax;
use super::code::*;
use super::markup::Flavour;
use crate::theme::Class;

pub(crate) struct Lang {
    pub name: &'static str,
    /// Extensions, in lower case unless case matters.
    pub exts: &'static str,
    /// Whole file names, or what precedes the first dot of one.
    pub names: &'static str,
    /// Interpreters and other names, as after `#!` or in Markdown.
    pub words: &'static str,
    pub syntax: Syntax,
}

const fn lang(
    name: &'static str,
    exts: &'static str,
    names: &'static str,
    words: &'static str,
    syntax: Syntax,
) -> Lang {
    Lang { name, exts, names, words, syntax }
}

pub(super) fn index(lang: &'static Lang) -> usize {
    LANGS.iter().position(|l| std::ptr::eq(l, lang)).unwrap_or(0)
}

pub(super) fn named(name: &str) -> Option<&'static Lang> {
    LANGS.iter().find(|l| l.name == name)
}

macro_rules! codes {
    ($($name:ident = $code:expr;)*) => {
        $(static $name: Table = Table::new($code);)*
    };
}

const C_COMMENTS: [Rule; 2] = [Rule::line("//"), Rule::block("/*", "*/")];
const C_RULES: &[Rule] = &[C_COMMENTS[0], C_COMMENTS[1], Rule::str("\""), Rule::str("'").closed()];
const C_FLAGS: u32 = CALLS | UPPER | PREPROC | TYPE_T;
const C_PREFIXES: &str = "l u u8";

const BASE: Code = Code { words: "", rules: &[], prefixes: "", ident: "", flags: 0 };

codes! {
C = Code {
    words: "auto break case const continue default do else extern for goto if inline register restrict return \
        sizeof static switch typedef volatile while asm __asm__ __attribute__ __inline__ __volatile__ alignas \
        alignof constexpr static_assert thread_local typeof _Alignas _Alignof _Atomic _Generic _Noreturn \
        _Static_assert _Thread_local \
        | | struct union enum \
        | void char short int long float double signed unsigned bool _Bool _Complex size_t FILE \
        u8 u16 u32 u64 s8 s16 s32 s64 __u8 __u16 __u32 __u64 __le16 __le32 __le64 __be16 __be32 __be64 uint ulong \
        | NULL true false nullptr",
    rules: C_RULES, prefixes: C_PREFIXES, flags: C_FLAGS, ..BASE
};
CPP = Code {
    words: "alignas alignof and and_eq asm auto bitand bitor break case catch co_await co_return co_yield compl \
        const const_cast consteval constexpr constinit continue decltype default delete do dynamic_cast else \
        explicit export extern final for friend goto if import inline module mutable new noexcept not not_eq \
        operator or or_eq override private protected public register reinterpret_cast requires return sizeof \
        static static_assert static_cast switch template this thread_local throw try typedef typeid \
        using virtual volatile while xor xor_eq __attribute__ __declspec \
        | | class struct union enum namespace typename concept \
        | void char char8_t char16_t char32_t wchar_t short int long float double signed unsigned bool size_t \
        string vector \
        | NULL true false nullptr",
    rules: C_RULES, prefixes: C_PREFIXES, flags: C_FLAGS | CAPS | CPP_RAW, ..BASE
};
OBJC = Code {
    words: "auto break case const continue default do else extern for goto if inline register return self super \
        sizeof static switch typedef volatile while in out inout bycopy byref oneway nonatomic strong weak copy \
        assign retain readonly readwrite atomic nullable nonnull instancetype using namespace template \
        | | struct union enum class \
        | void char short int long float double signed unsigned bool BOOL id SEL IMP Class NSInteger NSUInteger CGFloat \
        | NULL nil Nil YES NO true false nullptr",
    rules: C_RULES, prefixes: C_PREFIXES, flags: C_FLAGS | CAPS | AT, ..BASE
};
RUSTLANG = Code {
    words: "as async await break const continue crate dyn else extern for if in let loop match mod move mut pub \
        ref return self static super unsafe use where while yield become box try gen \
        | fn | struct enum trait union type impl macro_rules \
        | bool char str i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f16 f32 f64 f128 Self \
        | true false",
    rules: &[Rule::line("//"), Rule::block("/*", "*/").nests(), Rule::text("\""), Rule::char()],
    prefixes: "b c", flags: RUST | CAPS | UPPER | CALLS, ..BASE
};
GO = Code {
    words: "break case chan const continue default defer else fallthrough for go goto if import interface map \
        package range return select struct switch var \
        | func | type \
        | any bool byte comparable complex64 complex128 error float32 float64 int int8 int16 int32 int64 rune \
        string uint uint8 uint16 uint32 uint64 uintptr \
        | true false nil iota",
    rules: &[C_COMMENTS[0], C_COMMENTS[1], Rule::str("\""), Rule::raw("`", "`"), Rule::char()],
    flags: CALLS, ..BASE
};
PYTHON = Code {
    words: "and as assert async await break case continue del elif else except finally for from global if import \
        in is lambda match nonlocal not or pass raise return try while with yield type \
        | def | class \
        | int float str bytes bytearray bool list dict set frozenset tuple object complex range type \
        | True False None NotImplemented Ellipsis __name__ __file__ self cls",
    rules: &[Rule::line("#"), Rule::text("\"\"\""), Rule::text("'''"), Rule::str("\""), Rule::str("'")],
    prefixes: "r u b f t rb br fr rf tr rt", flags: CALLS | AT | CAPS | UPPER, ..BASE
};
STARLARK = Code {
    words: "and break continue elif else for if in lambda load not or pass return | def | | \
        | True False None",
    rules: &[Rule::line("#"), Rule::text("\"\"\""), Rule::text("'''"), Rule::str("\""), Rule::str("'")],
    prefixes: "r b rb", flags: CALLS | UPPER, ..BASE
};
JAVASCRIPT = Code {
    words: "async await break case catch const continue debugger default delete do else export finally for from \
        if import in instanceof let new of return static super switch this throw try typeof var void while \
        with yield get set \
        | function | class extends \
        | Array Boolean Date Error Function JSON Map Math Number Object Promise Proxy RegExp Set String Symbol \
        WeakMap WeakSet BigInt \
        | true false null undefined NaN Infinity globalThis",
    rules: &[C_COMMENTS[0], C_COMMENTS[1], Rule::text("`").dollars(), Rule::str("\""), Rule::str("'").closed()],
    ident: "$", flags: CALLS | CAPS | UPPER | REGEX | AT, ..BASE
};
TYPESCRIPT = Code {
    words: "abstract as asserts async await break case catch const continue debugger declare default delete do \
        else export finally for from global if implements import in infer instanceof is keyof let new of \
        out override private protected public readonly require return satisfies static super switch this throw \
        try typeof unique using var void while with yield get set accessor \
        | function | class extends interface enum type namespace module \
        | any bigint boolean never number object string symbol unknown Array Date Error Map Object Partial \
        Promise Readonly Record RegExp Set \
        | true false null undefined NaN Infinity globalThis",
    rules: &[C_COMMENTS[0], C_COMMENTS[1], Rule::text("`").dollars(), Rule::str("\""), Rule::str("'").closed()],
    ident: "$", flags: CALLS | CAPS | UPPER | REGEX | AT, ..BASE
};
JAVA = Code {
    words: "abstract assert break case catch const continue default do else exports extends final finally for \
        goto if implements import instanceof module native new non-sealed opens package permits private protected \
        provides public requires return sealed static strictfp super switch synchronized this throw throws \
        transient try uses volatile when while with yield \
        | | class interface enum record \
        | boolean byte char double float int long short void var \
        | true false null",
    rules: &[C_COMMENTS[0], C_COMMENTS[1], Rule::text("\"\"\""), Rule::str("\""), Rule::char()],
    flags: CALLS | CAPS | UPPER | AT, ..BASE
};
KOTLIN = Code {
    words: "abstract actual annotation as break by catch companion const constructor continue crossinline data \
        do else expect external final finally for get if import in infix init inline inner internal is \
        lateinit noinline open operator out override package private protected public reified return sealed set \
        super suspend tailrec this throw try typeof val value var vararg when where while \
        | fun | class interface object enum typealias \
        | Any Boolean Byte Char Double Float Int Long Nothing Short String Unit \
        | true false null",
    rules: &[
        C_COMMENTS[0], Rule::block("/*", "*/").nests(), Rule::raw("\"\"\"", "\"\"\"").dollars(),
        Rule::str("\"").dollars(), Rule::char(),
    ],
    flags: CALLS | CAPS | UPPER | AT, ..BASE
};
SCALA = Code {
    words: "abstract case catch derives do else end export extends extension final finally for forSome given if \
        implicit import infix inline lazy match new opaque open override package private protected return sealed \
        super then this throw transparent try using val var while with yield \
        | def | class trait object enum type \
        | Any AnyRef AnyVal Boolean Byte Char Double Float Int Long Nothing Short String Unit \
        | true false null None Nil",
    rules: &[
        C_COMMENTS[0], Rule::block("/*", "*/").nests(), Rule::raw("\"\"\"", "\"\"\"").dollars(),
        Rule::str("\"").dollars(), Rule::char(),
    ],
    prefixes: "s f raw", flags: CALLS | CAPS | UPPER | AT, ..BASE
};
GROOVY = Code {
    words: "abstract as assert break case catch const continue def default do else extends final finally for goto \
        if implements import in instanceof native new package private protected public return static strictfp \
        super switch synchronized this throw throws transient try volatile while \
        | | class interface enum trait \
        | boolean byte char double float int long short void var \
        | true false null",
    rules: &[
        C_COMMENTS[0], C_COMMENTS[1], Rule::text("\"\"\"").dollars(), Rule::text("'''"),
        Rule::str("\"").dollars(), Rule::str("'"),
    ],
    flags: CALLS | CAPS | UPPER | AT, ..BASE
};
SWIFT = Code {
    words: "actor any as associatedtype async await borrowing break case catch consuming continue convenience \
        default defer deinit didSet do dynamic else fallthrough fileprivate final for get guard if import in \
        indirect infix init inout internal is isolated lazy let mutating nonisolated nonmutating open operator \
        optional override postfix precedencegroup prefix private public repeat required rethrows return self set \
        some static subscript super switch throw throws try unowned var weak where while willSet \
        | func macro | class struct enum protocol extension typealias \
        | Any Array Bool Character Dictionary Double Float Int Int8 Int16 Int32 Int64 Never Optional Self Set \
        String UInt UInt8 UInt16 UInt32 UInt64 Void \
        | true false nil",
    rules: &[C_COMMENTS[0], Rule::block("/*", "*/").nests(), Rule::text("\"\"\""), Rule::str("\"")],
    flags: CALLS | CAPS | AT | HASH_RAW, ..BASE
};
CSHARP = Code {
    words: "abstract add and as async await base break case catch checked const continue default delegate do else \
        event explicit extern file finally fixed for foreach from get global goto group if implicit in init \
        internal into is join let lock managed nameof new not on operator or orderby out override params partial \
        private protected public readonly ref remove required return scoped sealed select set sizeof stackalloc \
        static switch this throw try typeof unchecked unmanaged unsafe using value virtual volatile when where \
        while with yield \
        | | class struct interface enum record namespace \
        | bool byte char decimal double dynamic float int long nint nuint object sbyte short string uint ulong \
        ushort var void \
        | true false null",
    rules: &[
        C_COMMENTS[0], C_COMMENTS[1],
        Rule::raw("$\"\"\"", "\"\"\"").braces(), Rule::raw("\"\"\"", "\"\"\""),
        Rule::raw("$@\"", "\"").doubled().braces(), Rule::raw("@$\"", "\"").doubled().braces(),
        Rule::raw("@\"", "\"").doubled(), Rule::str_from("$\"", "\"").braces(), Rule::str("\""), Rule::char(),
    ],
    flags: CALLS | CAPS | UPPER | PREPROC, ..BASE
};
FSHARP = Code {
    words: "abstract and as assert base begin default delegate do done downcast downto elif else end exception \
        extern finally fixed for function global if in inherit inline interface internal lazy match member \
        mutable namespace new not of open or override private public rec return select static struct then to try \
        upcast use val void when while with yield \
        | fun let | module type \
        | bool byte char decimal float int int64 list obj option seq string uint32 uint64 unit \
        | true false null None Some Ok Error",
    rules: &[
        Rule::line("//"), Rule::block("(*", "*)").nests(), Rule::raw("\"\"\"", "\"\"\""),
        Rule::raw("@\"", "\"").doubled(), Rule::text("\""), Rule::char(),
    ],
    ident: "'", flags: CAPS | PREPROC, ..BASE
};
RUBY = Code {
    words: "BEGIN END alias and begin break case defined? do else elsif end ensure for if in next not or redo \
        rescue retry return self super then undef unless until when while yield attr_accessor attr_reader \
        attr_writer extend include prepend private protected public raise require require_relative \
        | def | class module | \
        | true false nil __FILE__ __LINE__ __dir__",
    rules: &[
        Rule::line("#"), Rule::block("=begin", "=end").column0(), Rule::text("\"").hashes(), Rule::text("'"),
        Rule::str("`").hashes(),
    ],
    ident: "?!", flags: CALLS | CAPS | UPPER | SYMBOLS | REGEX | HEREDOC | PERCENT | DOLLAR | AT_VARS, ..BASE
};
CRYSTAL = Code {
    words: "abstract alias annotation as asm begin break case do else elsif end ensure extend for if in include \
        instance_sizeof next of out private protected raise require rescue return select self sizeof super then \
        typeof uninitialized unless until when while with yield \
        | def fun macro | class module struct enum lib union \
        | Array Bool Char Hash Int32 Int64 Nil String UInt8 UInt32 UInt64 \
        | true false nil",
    rules: &[Rule::line("#"), Rule::text("\"").hashes(), Rule::str("`").hashes(), Rule::char()],
    ident: "?!", flags: CALLS | CAPS | UPPER | SYMBOLS | REGEX | HEREDOC | PERCENT | DOLLAR | AT_VARS, ..BASE
};
PHP = Code {
    words: "abstract and as break callable case catch clone const continue declare default do echo else elseif \
        empty enddeclare endfor endforeach endif endswitch endwhile exit extends final finally for foreach \
        global goto if implements include include_once instanceof insteadof isset list match new or print private \
        protected public readonly require require_once return static switch throw try unset use var while xor \
        yield \
        | function fn | class interface trait enum namespace \
        | array bool float int iterable mixed never object string void self parent \
        | true false null TRUE FALSE NULL __DIR__ __FILE__ __LINE__ __CLASS__",
    rules: &[
        C_COMMENTS[0], C_COMMENTS[1], Rule::line("#"), Rule::text("\"").dollars(), Rule::text("'"),
        Rule::str("`").dollars(),
    ],
    flags: CALLS | CAPS | UPPER | DOLLAR | HEREDOC | HASH_ATTR, ..BASE
};
PERLLANG = Code {
    words: "and cmp continue do else elsif eq for foreach ge given gt if last le local lt my ne next no not or \
        our redo require return state unless until use when while x xor BEGIN END \
        | sub | package | \
        | undef __FILE__ __LINE__ __PACKAGE__ __DATA__ __END__ STDIN STDOUT STDERR \
        | bless chomp chop close defined delete die each eof eval exists grep join keys length map open pop print \
        printf push ref reverse say scalar shift sort splice split sprintf substr unlink unshift values wantarray warn",
    rules: &[
        Rule::line("#"),
        Rule::block("=pod", "=cut").column0(), Rule::block("=head", "=cut").column0(),
        Rule::block("=over", "=cut").column0(), Rule::block("=item", "=cut").column0(),
        Rule::block("=begin", "=cut").column0(), Rule::block("=for", "=cut").column0(),
        Rule::block("=encoding", "=cut").column0(),
        Rule::text("\"").dollars(), Rule::text("'"), Rule::str("`"),
    ],
    flags: CALLS | DOLLAR | AT_VARS | PERCENT_VARS | QUOTES | REGEX | HEREDOC, ..BASE
};
LUALANG = Code {
    words: "and break do else elseif end for goto if in local not or repeat return then until while \
        | function | | | true false nil self \
        | assert error getmetatable ipairs next pairs pcall print require select setmetatable tonumber tostring type xpcall",
    rules: &[Rule::line("--"), Rule::str("\""), Rule::str("'")],
    flags: CALLS | LUA, ..BASE
};
FISH = Code {
    words: "and begin break builtin case command continue else end exec for if in not or return switch while \
        | function | | true false \
        | abbr alias argparse bind cd commandline complete contains count echo emit eval functions math printf \
        read set set_color source status string test type",
    rules: &[Rule::line("#").apart(), Rule::text("\"").dollars(), Rule::text("'")],
    ident: "-", flags: DOLLAR, ..BASE
};
POWERSHELL = Code {
    words: "begin break catch continue data do dynamicparam else elseif end exit finally for foreach from if in \
        param process return switch throw trap try until using while -and -or -not -eq -ne -gt -ge -lt -le -like \
        -match | function filter | class enum",
    rules: &[
        Rule::block("<#", "#>"), Rule::line("#").apart(), Rule::raw("@\"", "\"@").dollars(), Rule::raw("@'", "'@"),
        Rule::raw("\"", "\"").doubled().dollars(), Rule::raw("'", "'").doubled(),
    ],
    ident: "-", flags: NOCASE | DOLLAR | CALLS, ..BASE
};
BATCH = Code {
    words: "call do else endlocal equ errorlevel exist exit for geq goto gtr if in leq lss neq not set setlocal \
        shift | | | \
        | nul on off \
        | cd copy del dir echo md mkdir move pause popd pushd rd ren rmdir start title type xcopy",
    rules: &[
        Rule::line("@rem ").first(), Rule::line("rem ").first(), Rule::line("REM ").first(), Rule::line("::").first(),
        Rule::line(":").first().of(Class::Function), Rule::str("\""), Rule::between("%", "%", Class::Variable),
        Rule::between("!", "!", Class::Variable),
    ],
    flags: NOCASE, ..BASE
};
SQL = Code {
    words: "add after all alter analyze and any as asc auto_increment autoincrement before begin between by \
        cascade case check collate column commit conflict constraint create cross current declare default \
        delete desc distinct do drop each else elsif end escape except execute exists explain fetch filter first \
        for foreign from full grant group having if ilike immutable in index inner insert intersect into is \
        join key language last left like limit local loop materialized merge natural no not nothing notnull of \
        offset on only or order outer over partition perform plpgsql pragma primary procedure raise recursive \
        references rename replace restrict return returning returns revoke right rollback row rows select \
        set some stable start table temporary then to transaction trigger truncate union unique update \
        using vacuum values view volatile when where while window with within without \
        | function | database schema \
        | array bigint bigserial binary bit blob boolean bool bytea char character date datetime decimal double \
        enum float int integer interval json jsonb money nchar numeric nvarchar precision real serial smallint \
        text time timestamp timestamptz tinyint uuid varbinary varchar \
        | true false null",
    rules: &[
        Rule::line("--"), Rule::line("#").gap(), Rule::block("/*", "*/"), Rule::raw("'", "'").doubled(),
        Rule::raw("\"", "\"").doubled(), Rule::raw("`", "`"),
    ],
    prefixes: "e n b x", flags: NOCASE | CALLS, ..BASE
};
R = Code {
    words: "break else for function if in library next repeat require return source while | | | \
        | TRUE FALSE NULL NA NaN Inf NA_integer_ NA_character_ NA_real_ T F",
    rules: &[Rule::line("#"), Rule::text("\""), Rule::text("'"), Rule::str("`")],
    ident: ".", flags: CALLS, ..BASE
};
JULIA = Code {
    words: "abstract baremodule begin break catch const continue do else elseif end export finally for global if \
        import in isa let local mutable outer primitive public quote return try using where while \
        | function macro | struct module type \
        | Any Bool Char Float32 Float64 Int Int8 Int16 Int32 Int64 String Symbol UInt8 UInt32 UInt64 Vector Matrix \
        | true false nothing missing NaN Inf pi",
    rules: &[
        Rule::block("#=", "=#").nests(), Rule::line("#"), Rule::text("\"\"\"").dollars(), Rule::text("\"").dollars(),
        Rule::char().apart(), Rule::str("`"),
    ],
    prefixes: "r b v s raw html md", ident: "!", flags: CALLS | CAPS | AT | SYMBOLS, ..BASE
};
MATLAB = Code {
    words: "arguments break case catch continue do else elseif end endfor endfunction endif endwhile enumeration \
        events for global if methods otherwise parfor persistent properties return spmd switch try until while \
        | function | classdef | \
        | true false pi inf nan Inf NaN eps",
    rules: &[
        Rule::block("%{", "%}").first(), Rule::line("%"), Rule::line("#").gap(), Rule::raw_line("\"").doubled(),
        Rule::raw_line("'").doubled().apart(),
    ],
    flags: CALLS, ..BASE
};
HASKELL = Code {
    words: "as case deriving do else family forall foreign hiding if import in infix infixl infixr instance let \
        mdo module of qualified rec then where | | class data newtype type | | True False Nothing otherwise",
    rules: &[
        Rule::block("{-#", "#-}").of(Class::Preproc), Rule::block("{-", "-}").nests(), Rule::line("-- |"),
        Rule::line("---"), Rule::line("--").gap(), Rule::str("\""), Rule::char(),
    ],
    ident: "'", flags: CAPS | FIRST | PREPROC, ..BASE
};
OCAML = Code {
    words: "and as assert begin constraint do done downto else end exception external for functor if in include \
        inherit initializer lazy match method mutable new nonrec object of open or private rec sig struct then to \
        try val virtual when while with \
        | let fun function | module type class \
        | array bool bytes char float int int32 int64 list option ref string unit \
        | true false None Some Ok Error",
    rules: &[Rule::block("(*", "*)").nests(), Rule::text("\""), Rule::raw("{|", "|}"), Rule::char()],
    ident: "'", flags: CAPS, ..BASE
};
ELIXIR = Code {
    words: "after alias and case catch cond do else end fn for if import in not or quote raise receive require \
        rescue super throw try unless unquote unquote_splicing use when with \
        | def defp defmacro defmacrop defguard defguardp defdelegate defcallback \
        | defmodule defprotocol defimpl defstruct defexception | \
        | true false nil __MODULE__ __ENV__ __DIR__ __CALLER__",
    rules: &[
        Rule::line("#"), Rule::text("\"\"\"").hashes(), Rule::text("'''"), Rule::text("\"").hashes(), Rule::str("'"),
    ],
    ident: "?!", flags: CALLS | CAPS | AT | SYMBOLS | SIGILS, ..BASE
};
ERLANG = Code {
    words: "after and andalso band begin bnot bor bsl bsr bxor case catch cond div end fun if let maybe not of or \
        orelse receive rem try when xor \
        | | | | true false undefined ok error",
    rules: &[
        Rule::line("%"), Rule::text("\"\"\""), Rule::text("\""), Rule::str("'").of(Class::Constant),
        Rule::line("-module").column0().of(Class::Preproc), Rule::line("-export").column0().of(Class::Preproc),
        Rule::line("-include").column0().of(Class::Preproc),
    ],
    flags: CALLS | CAPS | FIRST, ..BASE
};
CLOJURE = Code {
    words: "and case catch comment cond cond-> cond->> condp do dorun doseq dosync dotimes finally fn for if \
        if-let if-not import in-ns let letfn loop new ns or quote recur refer require set! throw try use var when \
        when-first when-let when-not while -> ->> \
        | def defn defn- defmacro defmethod defmulti defonce | defprotocol defrecord defstruct deftype | \
        | true false nil",
    rules: &[Rule::line(";"), Rule::text("\"")],
    ident: "-*+!?<>=/.'&%$#", flags: LISP | SYMBOLS, ..BASE
};
LISPLANG = Code {
    words: "and begin case catch cond delay do dolist dotimes else flet if ignore-errors interactive labels lambda \
        let let* letrec loop macrolet or progn prog1 provide quote require save-excursion set set! setf setq syntax-rules \
        unless unwind-protect when while with-current-buffer | defadvice defalias defconst defcustom define \
        define-key define-minor-mode define-syntax defmacro defmethod defparameter defsubst defun defvar \
        | defclass defgroup defstruct define-record-type defpackage in-package | | t nil",
    rules: &[Rule::block("#|", "|#").nests(), Rule::line(";"), Rule::text("\"")],
    ident: "-*+!?<>=/.&%$#", flags: LISP | SYMBOLS, ..BASE
};
ZIG = Code {
    words: "addrspace align allowzero and anyframe asm async await break callconv catch comptime const continue \
        defer else errdefer export extern for if inline linksection noalias noinline nosuspend opaque or \
        orelse packed pub resume return suspend switch test threadlocal try usingnamespace var volatile while \
        | fn | struct enum union error \
        | anyerror anyopaque anytype bool c_char c_int c_long c_uint comptime_float comptime_int f16 f32 f64 f128 \
        i8 i16 i32 i64 i128 isize noreturn type u1 u8 u16 u32 u64 u128 usize void \
        | true false null undefined unreachable",
    rules: &[Rule::line("//"), Rule::line("\\\\").of(Class::String), Rule::str("\""), Rule::char()],
    flags: CALLS | CAPS | AT, ..BASE
};
NIM = Code {
    words: "addr and as asm bind block break case cast concept const continue defer discard distinct div do elif \
        else end enum except export finally for from if import in include interface is isnot let mixin mod nil not \
        notin object of or out ptr raise ref return shl shr static try tuple using var when while xor yield \
        | func iterator macro method proc template converter | type \
        | array bool byte char cstring float float32 float64 int int8 int16 int32 int64 openArray seq set string \
        uint uint8 uint16 uint32 uint64 void auto untyped typed \
        | true false",
    rules: &[
        Rule::block("#[", "]#").nests(), Rule::line("#"), Rule::raw("\"\"\"", "\"\"\""), Rule::str("\""), Rule::char(),
    ],
    prefixes: "r", flags: CALLS | CAPS, ..BASE
};
D = Code {
    words: "abstract alias align asm assert auto body break case cast catch const continue debug default delegate \
        delete deprecated do else export extern final finally for foreach foreach_reverse function goto if \
        immutable import in inout invariant is lazy macro mixin module new nothrow out override package pragma \
        private protected public pure ref return scope shared static super switch synchronized this throw \
        try typeof unittest version while with __gshared __traits \
        | | class struct interface enum union template \
        | bool byte cdouble char dchar double float int long real short size_t string ubyte uint ulong ushort void wchar \
        | true false null",
    rules: &[
        C_COMMENTS[0], C_COMMENTS[1], Rule::block("/+", "+/").nests(), Rule::text("\""), Rule::raw("`", "`"), Rule::char(),
    ],
    prefixes: "r x", flags: CALLS | CAPS | AT, ..BASE
};
DART = Code {
    words: "abstract as assert async await base break case catch const continue covariant default deferred do \
        dynamic else export extends external factory final finally for get hide if implements import in is late \
        library mixin new on operator part required rethrow return sealed set show static super switch sync this \
        throw try typedef var when while with yield \
        | | class enum extension \
        | bool double int num void Function Future List Map Object Set Stream String \
        | true false null",
    rules: &[
        C_COMMENTS[0], Rule::block("/*", "*/").nests(), Rule::text("\"\"\"").dollars(), Rule::text("'''").dollars(),
        Rule::str("\"").dollars(), Rule::str("'").dollars(),
    ],
    prefixes: "r", flags: CALLS | CAPS | AT, ..BASE
};
NIX = Code {
    words: "assert else if in inherit let or rec then with | | | | true false null \
        | abort builtins derivation fetchFromGitHub fetchTarball fetchurl import map throw toString mkDerivation",
    rules: &[
        Rule::line("#"), Rule::block("/*", "*/"), Rule::raw("''", "''").dollars().nix(), Rule::text("\"").dollars(),
        Rule::between("<", ">", Class::String),
    ],
    ident: "-'", ..BASE
};
HCL = Code {
    words: "for if in else endif endfor | \
        | resource data variable output provider module locals terraform backend provisioner dynamic moved import \
        | string number bool list map set object tuple any \
        | true false null",
    rules: &[
        Rule::line("#"), C_COMMENTS[0], C_COMMENTS[1], Rule::str("\"").dollars(),
    ],
    ident: "-", flags: CALLS | HEREDOC, ..BASE
};
PROTO = Code {
    words: "extend extensions import map oneof option optional package public repeated required reserved returns \
        stream syntax edition to weak | rpc | enum message service \
        | bool bytes double fixed32 fixed64 float int32 int64 sfixed32 sfixed64 sint32 sint64 string uint32 uint64 \
        | true false",
    rules: C_RULES, flags: CAPS | UPPER, ..BASE
};
THRIFT = Code {
    words: "const cpp_include extends include namespace oneway optional required throws typedef | \
        | enum exception service struct union \
        | binary bool byte double i8 i16 i32 i64 list map set string void \
        | true false",
    rules: &[C_COMMENTS[0], C_COMMENTS[1], Rule::line("#"), Rule::str("\""), Rule::str("'")],
    flags: CALLS | CAPS | UPPER, ..BASE
};
GRAPHQL = Code {
    words: "directive extend fragment implements mutation on query repeatable schema subscription | \
        | enum input interface scalar type union | Boolean Float ID Int String | true false null",
    rules: &[Rule::line("#"), Rule::text("\"\"\""), Rule::str("\"")],
    flags: CAPS | UPPER | DOLLAR | AT | CALLS, ..BASE
};
CMAKE = Code {
    words: "break continue else elseif endforeach endfunction endif endmacro endwhile foreach if return while \
        and or not equal strequal matches version_less version_greater defined exists target command in lists items \
        public private interface required components | function macro | | \
        | on off true false",
    rules: &[Rule::block("#[[", "]]"), Rule::line("#"), Rule::text("\"").dollars()],
    ident: "-", flags: NOCASE | CALLS | DOLLAR, ..BASE
};
MESON = Code {
    words: "and break continue elif else endforeach endif foreach if in not or | | | \
        | true false meson host_machine build_machine target_machine",
    rules: &[Rule::line("#"), Rule::raw("'''", "'''"), Rule::str("'"), Rule::str("\"")],
    prefixes: "f", flags: CALLS, ..BASE
};
VIM = Code {
    words: "abort au augroup autocmd break call catch command const continue echo echom echomsg echo else elseif \
        end endfor endfunction endif endtry endwhile exec execute export finally finish for hi highlight if imap \
        import in inoremap let map nmap nnoremap normal onoremap return runtime set setlocal silent source syntax \
        throw tnoremap try unlet unmap vim9script vmap vnoremap while xnoremap \
        | def function function! | | \
        | v:true v:false v:null",
    rules: &[
        Rule::line("\"").first(), Rule::line("#").first(), Rule::str("\"").closed(), Rule::raw_line("'").doubled().closed(),
        Rule::line("\" "),
    ],
    ident: ":#!", flags: CALLS, ..BASE
};
ASSEMBLY = Code {
    words: "",
    rules: &[
        Rule::block("/*", "*/"), Rule::line("//"), Rule::line("#").first(), Rule::line("#").gap(), Rule::line(";").first(),
        Rule::line(";").gap(), Rule::line("@").gap(), Rule::str("\""), Rule::char(),
    ],
    ident: ".$", flags: ASM | PREPROC | UPPER, ..BASE
};
LLVM = Code {
    words: "add align alloca and any ashr atomicrmw attributes bitcast br call cmpxchg comdat common constant \
        declare default define dso_local extractelement extractvalue fadd fast fcmp fdiv fence fmul fneg fpext \
        fptosi fptoui fptrunc freeze frem fsub getelementptr global icmp inbounds indirectbr insertelement \
        insertvalue internal inttoptr invoke landingpad linkonce_odr load lshr mul musttail noalias nocapture \
        nounwind nsw nuw or phi private ptrtoint readnone readonly resume ret sdiv select sext shl \
        shufflevector sitofp srem store sub switch tail target thread_local triple datalayout trunc type udiv \
        uitofp unnamed_addr unreachable urem va_arg weak xor zext eq ne slt sle sgt sge ult ule ugt uge \
        | | \
        | half bfloat float double fp128 void label token metadata ptr i1 i8 i16 i32 i64 i128 x \
        | true false null undef poison zeroinitializer none",
    rules: &[Rule::line(";"), Rule::str("\"")],
    ident: ".", flags: AT_VARS | PERCENT_VARS, ..BASE
};
TABLEGEN = Code {
    words: "assert defset defvar else field foreach if in include let then | \
        | class def defm multiclass \
        | bit bits code dag int list string | true false",
    rules: &[C_COMMENTS[0], Rule::block("/*", "*/").nests(), Rule::raw("[{", "}]"), Rule::str("\"")],
    flags: PREPROC | DOLLAR | CAPS, ..BASE
};
VERILOG = Code {
    words: "always always_comb always_ff always_latch and assert assign assume automatic begin bind case casex \
        casez constraint cover covergroup coverpoint default defparam disable do edge else end endcase endclass \
        endfunction endgenerate endinterface endmodule endpackage endproperty endsequence endtask extends final \
        for foreach forever fork generate if iff import initial inout input inside join join_any join_none \
        localparam modport negedge new not or output parameter posedge priority property pure rand randc repeat \
        return sequence static super this unique virtual void wait while with xor \
        | function task | class interface module package program typedef enum struct union \
        | bit byte genvar int integer logic longint real reg shortint signed string supply0 supply1 time tri \
        unsigned wire \
        | null",
    rules: &[C_COMMENTS[0], C_COMMENTS[1], Rule::str("\"")],
    flags: CALLS | UPPER | TICKS, ident: "$", ..BASE
};
VHDL = Code {
    words: "abs access after alias all and array assert attribute begin block body buffer bus case component \
        configuration constant disconnect downto else elsif end exit file for generate generic group guarded if \
        impure in inertial inout is label library linkage literal loop map mod nand new next nor not of on open \
        or others out port postponed process pure range record register reject rem report return rol ror select \
        severity shared signal sla sll sra srl subtype then to transport unaffected units until use variable \
        wait when while with xnor xor | function procedure | architecture entity package type \
        | bit bit_vector boolean character integer natural positive real signed std_logic std_logic_vector \
        string time unsigned | true false",
    rules: &[Rule::line("--"), Rule::block("/*", "*/"), Rule::raw_line("\"").doubled(), Rule::char()],
    flags: NOCASE, ..BASE
};
FORTRAN = Code {
    words: "allocatable allocate associate backspace block call case class close common contains continue cycle \
        data deallocate default dimension do else elseif elsewhere end enddo endif entry equivalence exit \
        external format goto if implicit import in inout inquire intent interface intrinsic kind len namelist \
        none nullify only open operator optional out parameter pause pointer print private procedure protected \
        public pure read recursive result return save select sequence stop target then to use value where while \
        write | function subroutine | module program submodule type \
        | character complex double integer logical precision real | .true. .false.",
    rules: &[
        Rule::line("!"), Rule::line("C ").column0(), Rule::line("c ").column0(), Rule::line("*").column0(),
        Rule::raw_line("'").doubled(), Rule::raw_line("\"").doubled(),
    ],
    flags: NOCASE | CALLS | PREPROC, ..BASE
};
PASCAL = Code {
    words: "abstract and array as asm begin case class const constructor default destructor dispinterface div do \
        downto else end except exports external file finalization finally for forward goto if implementation in \
        inherited initialization inline interface is label library mod nil not object of on or out overload \
        override packed private property protected public published raise read record reintroduce repeat resourcestring \
        self set shl shr stdcall then threadvar to try until uses var virtual while with write xor \
        | function procedure | program type unit \
        | ansistring boolean byte cardinal char double extended int64 integer longint longword pchar pointer real \
        shortint single smallint string widestring word | true false nil",
    rules: &[
        Rule::line("//"), Rule::block("{$", "}").of(Class::Preproc), Rule::block("{", "}"), Rule::block("(*", "*)"),
        Rule::raw_line("'").doubled(),
    ],
    flags: NOCASE | CALLS, ..BASE
};
ADA = Code {
    words: "abort abs abstract accept access aliased all and array at begin body case constant declare delay \
        delta digits do else elsif end entry exception exit for generic goto if in interface is limited loop mod \
        new not null of or others out overriding parallel pragma private protected raise range record rem renames \
        requeue return reverse select separate some synchronized tagged terminate then until use when while with \
        xor | function procedure | package subtype task type \
        | boolean character duration float integer natural positive string | true false",
    rules: &[Rule::line("--"), Rule::raw_line("\"").doubled(), Rule::char().apart()],
    flags: NOCASE | CAPS, ..BASE
};
VB = Code {
    words: "addhandler addressof alias and andalso as byref byval call case catch const continue declare \
        default dim do each else elseif end endif erase error exit explicit false finally for friend from get \
        global goto handles if implements imports in inherits is let lib like loop me mod module mybase next not \
        nothing of on option optional or orelse overrides paramarray preserve private property protected public \
        raiseevent readonly redim resume return select set shadows shared static step stop strict then throw to \
        try until using wend when where while with withevents writeonly xor \
        | function sub | class enum interface namespace structure type \
        | boolean byte char date decimal double integer long object short single string variant | true false nothing",
    rules: &[Rule::line("'"), Rule::line("REM ").first(), Rule::raw_line("\"").doubled()],
    flags: NOCASE | CALLS | PREPROC, ..BASE
};
SHADER = Code {
    words: "attribute break buffer case centroid const constexpr constant continue default device discard do else \
        flat for fragment highp if in inout invariant kernel layout lowp mediump noperspective out precision readonly \
        return row_major shared smooth static struct switch thread threadgroup typedef uniform using varying vertex volatile \
        while writeonly cbuffer register numthreads \
        | fn | struct class namespace \
        | atomic_uint bool bvec2 bvec3 bvec4 double float float2 float3 float4 float2x2 float3x3 float4x4 half half2 \
        half3 half4 image2D int int2 int3 int4 ivec2 ivec3 ivec4 mat2 mat3 mat4 sampler sampler2D sampler3D samplerCube \
        texture2d uint uint2 uint3 uint4 uvec2 uvec3 uvec4 vec2 vec3 vec4 void f32 i32 u32 vec2f vec3f vec4f array ptr \
        | true false",
    rules: C_RULES, flags: CALLS | UPPER | PREPROC | AT | CAPS, ..BASE
};
SOLIDITY = Code {
    words: "abstract anonymous as assembly break calldata case catch constant constructor continue \
        delete do else emit external fallback for if immutable import indexed internal is memory new override \
        payable pragma private public pure receive return returns revert storage super switch this throw try \
        unchecked using view virtual while | function modifier event error | contract enum interface library struct type \
        | address bool byte bytes bytes4 bytes32 fixed int int256 mapping string ufixed uint uint8 uint256 var \
        | true false ether gwei wei seconds minutes hours days weeks",
    rules: C_RULES, prefixes: "hex unicode", flags: CALLS | CAPS | UPPER, ..BASE
};
TCL = Code {
    words: "after append array break catch cd close concat continue default else elseif error eval exec exit expr \
        fconfigure foreach for format gets global if incr info join lappend lindex list llength lrange lreplace \
        lsearch lsort open package puts pwd read regexp regsub rename return set source split string switch \
        then trace try unset uplevel upvar variable vwait while | proc method | namespace class | | true false",
    rules: &[Rule::line("#").first(), Rule::text("\"").dollars()],
    ident: ":", flags: DOLLAR, ..BASE
};
AWK = Code {
    words: "BEGIN END BEGINFILE ENDFILE break case continue default delete do else exit for getline if in next \
        nextfile print printf return switch while | func function | | \
        | ARGC ARGV ENVIRON FILENAME FNR FS IGNORECASE NF NR OFS ORS RS RSTART RLENGTH SUBSEP",
    rules: &[Rule::line("#"), Rule::str("\"")],
    flags: CALLS | REGEX | DOLLAR, ..BASE
};
JQ = Code {
    words: "and as catch elif else end foreach if import include label limit not or reduce then try | def | | \
        | true false null",
    rules: &[Rule::line("#"), Rule::str("\"")],
    flags: CALLS | DOLLAR | AT, ..BASE
};
KCONFIG = Code {
    words: "bool choice comment config def_bool def_tristate default depends endchoice endif endmenu help hex if \
        imply int mainmenu menu menuconfig modules on optional prompt range select source string tristate visible \
        | | | | y n m",
    rules: &[Rule::line("#"), Rule::str("\""), Rule::str("'").closed()],
    flags: UPPER | DOLLAR, ..BASE
};
JUST = Code {
    words: "alias else export if import mod set unexport | | | | true false",
    rules: &[
        Rule::line("#"), Rule::raw("'''", "'''"), Rule::text("\"\"\""), Rule::str("\""), Rule::raw_line("'"),
        Rule::raw_line("`"), Rule::between("{{", "}}", Class::Variable),
    ],
    ident: "-", flags: FIRST | CALLS, ..BASE
};
DEVICETREE = Code {
    words: "", rules: C_RULES, ident: "-,", flags: PREPROC | UPPER | CALLS, ..BASE
};
LINKER = Code {
    words: "ENTRY EXTERN GROUP INCLUDE INPUT MEMORY OUTPUT OUTPUT_ARCH OUTPUT_FORMAT PHDRS PROVIDE PROVIDE_HIDDEN \
        SEARCH_DIR SECTIONS VERSION KEEP ALIGN LOADADDR ASSERT AT BYTE LONG QUAD SHORT SIZEOF ADDR global local extern",
    rules: C_RULES, ident: ".", flags: PREPROC, ..BASE
};
WAT = Code {
    words: "module import export func param result local global memory data elem table type mut start offset block \
        loop if then else end br br_if br_table call call_indirect return drop select unreachable nop \
        | | | i32 i64 f32 f64 v128 funcref externref",
    rules: &[Rule::line(";;"), Rule::block("(;", ";)").nests(), Rule::str("\"")],
    ident: ".", flags: LISP | DOLLAR, ..BASE
};
COFFEE = Code {
    words: "and break by catch continue delete do else extends finally for from if import export in instanceof is \
        isnt loop new not of or own return super switch then this throw try typeof unless until when while yield \
        | | class | | true false null undefined yes no on off",
    rules: &[
        Rule::block("###", "###"), Rule::line("#"), Rule::text("\"\"\"").hashes(), Rule::text("'''"),
        Rule::text("\"").hashes(), Rule::text("'"),
    ],
    ident: "$", flags: CALLS | CAPS | UPPER | REGEX | AT, ..BASE
};
IGNORE = Code {
    words: "", rules: &[Rule::line("#").first(), Rule::line("!").first().of(Class::Keyword)], ..BASE
};
ELM = Code {
    words: "alias as case else exposing if import in infix let module of port then where | | type | | True False",
    rules: &[Rule::block("{-", "-}").nests(), Rule::line("--"), Rule::text("\"\"\""), Rule::str("\""), Rule::char()],
    ident: "'", flags: CAPS | FIRST, ..BASE
};
HAXE = Code {
    words: "abstract break case cast catch continue default do dynamic else extends extern final for from if \
        implements import in inline macro new operator overload override package private public return static \
        super switch this throw to try untyped using var while | function | class enum interface typedef \
        | Any Array Bool Dynamic Float Int Map String Void | true false null",
    rules: &[C_COMMENTS[0], C_COMMENTS[1], Rule::text("\""), Rule::text("'").dollars()],
    flags: CALLS | CAPS | UPPER | AT | PREPROC, ..BASE
};
}

pub(crate) static LANGS: &[Lang] = &[
    lang("C", "c h def xpm idc", "", "", Syntax::Code(&C)),
    lang(
        "C++",
        "cc cpp cxx c++ C H hh hpp hxx h++ inl ipp tcc tpp inc cppm ixx ino cu cuh",
        "",
        "cpp",
        Syntax::Code(&CPP),
    ),
    lang("Objective-C", "m mm", "", "objc objectivec", Syntax::Code(&OBJC)),
    lang("Rust", "rs rsx", "", "", Syntax::Code(&RUSTLANG)),
    lang("Go", "go", "", "golang", Syntax::Code(&GO)),
    lang("Python", "py pyi pyw pyx pxd pyt wsgi gyp gypi", "SConstruct SConscript wscript", "python pypy py ipython", Syntax::Code(&PYTHON)),
    lang("Starlark", "bzl star bazel gn gni", "BUILD WORKSPACE BUCK Tiltfile", "", Syntax::Code(&STARLARK)),
    lang("JavaScript", "js jsx mjs cjs es6 gs pac", "Jakefile", "node nodejs bun qjs javascript", Syntax::Code(&JAVASCRIPT)),
    lang("TypeScript", "ts tsx mts cts", "", "deno ts-node tsx typescript", Syntax::Code(&TYPESCRIPT)),
    lang("Java", "java jav", "", "", Syntax::Code(&JAVA)),
    lang("Kotlin", "kt kts", "", "", Syntax::Code(&KOTLIN)),
    lang("Scala", "scala sc sbt", "", "", Syntax::Code(&SCALA)),
    lang("Groovy", "groovy gradle gvy", "Jenkinsfile", "", Syntax::Code(&GROOVY)),
    lang("Swift", "swift swiftinterface", "", "", Syntax::Code(&SWIFT)),
    lang("C#", "cs csx cake", "", "csharp", Syntax::Code(&CSHARP)),
    lang("F#", "fs fsi fsx", "", "fsharp", Syntax::Code(&FSHARP)),
    lang(
        "Ruby",
        "rb rbw rake gemspec podspec ru rbi builder jbuilder",
        "Rakefile Gemfile Guardfile Podfile Capfile Vagrantfile Brewfile Fastfile Dangerfile .irbrc .pryrc",
        "jruby macruby",
        Syntax::Code(&RUBY),
    ),
    lang("Crystal", "cr", "", "", Syntax::Code(&CRYSTAL)),
    lang("PHP", "php phtml php3 php4 php5 php7 phps", "", "", Syntax::Markup(Flavour::Html)),
    lang("PHP code", "", "", "", Syntax::Code(&PHP)),
    lang("Perl", "pl pm t pod psgi cgi", "cpanfile", "", Syntax::Code(&PERLLANG)),
    lang("Lua", "lua luau rockspec nse", ".luacheckrc", "luajit luau", Syntax::Code(&LUALANG)),
    lang(
        "Shell",
        "sh bash zsh ksh dash bats ebuild eclass command zsh-theme",
        ".bashrc .bash_profile .bash_login .bash_logout .bash_aliases .bash_functions .profile .zshrc .zshenv \
         .zprofile .zlogin .zlogout .kshrc bashrc zshrc zshenv profile PKGBUILD APKBUILD .envrc configure",
        "ash shell-session console mksh pdksh",
        Syntax::Shell,
    ),
    lang("Fish", "fish", "", "", Syntax::Code(&FISH)),
    lang("PowerShell", "ps1 psm1 psd1", "", "pwsh", Syntax::Code(&POWERSHELL)),
    lang("Batch", "bat cmd", "", "", Syntax::Code(&BATCH)),
    lang("SQL", "sql ddl dml pgsql psql mysql", ".sqliterc .psqlrc", "sqlite postgresql", Syntax::Code(&SQL)),
    lang("R", "r R", ".Rprofile", "rscript", Syntax::Code(&R)),
    lang("Julia", "jl", "", "", Syntax::Code(&JULIA)),
    lang("MATLAB", "matlab octave", ".octaverc", "", Syntax::Code(&MATLAB)),
    lang("Haskell", "hs lhs hsc hs-boot cabal", "", "runghc runhaskell", Syntax::Code(&HASKELL)),
    lang("OCaml", "ml mli mll mly", ".ocamlinit", "", Syntax::Code(&OCAML)),
    lang("Elixir", "ex exs heex", "mix.lock", "iex", Syntax::Code(&ELIXIR)),
    lang("Erlang", "erl hrl escript app.src", "rebar.config", "", Syntax::Code(&ERLANG)),
    lang("Clojure", "clj cljs cljc edn bb", "", "", Syntax::Code(&CLOJURE)),
    lang(
        "Lisp",
        "lisp lsp el scm ss rkt asd fnl sld",
        ".emacs .gnus .guile _emacs",
        "sbcl guile racket emacs elisp scheme emacs-lisp common-lisp",
        Syntax::Code(&LISPLANG),
    ),
    lang("Zig", "zig zon", "", "", Syntax::Code(&ZIG)),
    lang("Nim", "nim nims nimble", "", "", Syntax::Code(&NIM)),
    lang("D", "d di", "", "rdmd dmd", Syntax::Code(&D)),
    lang("Dart", "dart", "", "", Syntax::Code(&DART)),
    lang("Nix", "nix", "", "", Syntax::Code(&NIX)),
    lang("HCL", "tf tfvars hcl nomad", "", "terraform", Syntax::Code(&HCL)),
    lang("Protocol Buffers", "proto textproto pbtxt", "", "protobuf", Syntax::Code(&PROTO)),
    lang("Thrift", "thrift", "", "", Syntax::Code(&THRIFT)),
    lang("GraphQL", "graphql gql graphqls", "", "", Syntax::Code(&GRAPHQL)),
    lang("CMake", "cmake", "CMakeLists.txt", "", Syntax::Code(&CMAKE)),
    lang("Meson", "", "meson.build meson_options.txt meson.options", "", Syntax::Code(&MESON)),
    lang("Vim script", "vim vimrc", ".vimrc .gvimrc .exrc vimrc _vimrc", "vimscript viml", Syntax::Code(&VIM)),
    lang("Assembly", "s S asm nasm", "", "", Syntax::Code(&ASSEMBLY)),
    lang("LLVM IR", "ll", "", "llvm", Syntax::Code(&LLVM)),
    lang("TableGen", "td", "", "", Syntax::Code(&TABLEGEN)),
    lang("Verilog", "v vh sv svh", "", "systemverilog", Syntax::Code(&VERILOG)),
    lang("VHDL", "vhd vhdl", "", "", Syntax::Code(&VHDL)),
    lang("Fortran", "f f77 f90 f95 f03 f08 for ftn fpp F F90", "", "", Syntax::Code(&FORTRAN)),
    lang("Pascal", "pas dpr lpr dpk", "", "delphi", Syntax::Code(&PASCAL)),
    lang("Ada", "adb ads ada", "", "", Syntax::Code(&ADA)),
    lang("Visual Basic", "vb vbs bas frm", "", "vbnet vba", Syntax::Code(&VB)),
    lang(
        "Shader",
        "glsl vert frag geom tesc tese comp hlsl hlsli fx fxh metal wgsl cl cg shader",
        "",
        "opencl",
        Syntax::Code(&SHADER),
    ),
    lang("Solidity", "sol", "", "", Syntax::Code(&SOLIDITY)),
    lang("Tcl", "tcl tk exp", "", "tclsh wish expect", Syntax::Code(&TCL)),
    lang("Awk", "awk gawk", "", "mawk nawk", Syntax::Code(&AWK)),
    lang("jq", "jq", ".jq", "", Syntax::Code(&JQ)),
    lang("Kconfig", "", "Kconfig Config.in", "", Syntax::Code(&KCONFIG)),
    lang("Just", "just", "justfile Justfile .justfile", "", Syntax::Code(&JUST)),
    lang("Device tree", "dts dtsi dtso", "", "", Syntax::Code(&DEVICETREE)),
    lang("Linker script", "ld lds", "", "", Syntax::Code(&LINKER)),
    lang("WebAssembly", "wat wast", "", "", Syntax::Code(&WAT)),
    lang("CoffeeScript", "coffee cson litcoffee", "Cakefile", "", Syntax::Code(&COFFEE)),
    lang("Elm", "elm purs", "", "", Syntax::Code(&ELM)),
    lang("Haxe", "hx", "", "", Syntax::Code(&HAXE)),
    lang("Makefile", "mk mak make", "Makefile makefile GNUmakefile Kbuild BSDmakefile", "make", Syntax::Make),
    lang("Dockerfile", "dockerfile containerfile", "Dockerfile Containerfile", "docker", Syntax::Docker),
    lang(
        "JSON",
        "json jsonc json5 jsonl ndjson geojson webmanifest map ipynb topojson har code-workspace avsc sarif",
        ".babelrc .eslintrc .jshintrc .prettierrc .swcrc .watchmanconfig composer.lock flake.lock deno.lock \
         Pipfile.lock",
        "",
        Syntax::Json,
    ),
    lang("YAML", "yaml yml clang-format clang-tidy sublime-syntax", ".clang-format .clang-tidy .clangd .gemrc CITATION.cff pubspec.lock", "", Syntax::Yaml),
    lang(
        "TOML",
        "toml",
        "Cargo.lock poetry.lock uv.lock Gopkg.lock Pipfile pdm.lock",
        "",
        Syntax::Ini,
    ),
    lang(
        "INI",
        "ini cfg conf config cnf desktop service socket timer target mount path slice properties prefs inf reg \
         url editorconfig gitconfig rc env npmrc theme repo network netdev lang wrap",
        ".gitconfig .gitmodules .editorconfig .npmrc .yarnrc .pylintrc .flake8 .coveragerc .env .wgetrc .curlrc \
         .hgrc .pypirc .inputrc .condarc .gitattributes .mailmap config",
        "dosini",
        Syntax::Ini,
    ),
    lang(
        "Ignore list",
        "gitignore dockerignore",
        ".gitignore .dockerignore .ignore .fdignore .rgignore .npmignore .eslintignore .prettierignore .hgignore \
         .helmignore .gcloudignore CODEOWNERS",
        "",
        Syntax::Code(&IGNORE),
    ),
    lang("CSS", "css", "", "", Syntax::Css(false)),
    lang("SCSS", "scss sass less styl pcss", "", "", Syntax::Css(true)),
    lang(
        "HTML",
        "html htm xhtml vue svelte astro hbs handlebars mustache ejs jsp asp aspx erb njk liquid twig ftl cshtml razor",
        "",
        "",
        Syntax::Markup(Flavour::Html),
    ),
    lang(
        "XML",
        "xml svg xsl xslt xsd dtd rss atom plist xaml csproj fsproj vbproj vcxproj props targets nuspec wsdl kml gpx ui qrc \
         storyboard xib resx iml jelly glade idl.xml",
        "",
        "",
        Syntax::Markup(Flavour::Xml),
    ),
    lang("Markdown", "md markdown mdown mkd mkdn mdx rmd qmd mdc", "", "", Syntax::Markdown),
    lang("reStructuredText", "rst rest", "", "", Syntax::Rst),
    lang("TeX", "tex sty cls ltx dtx bib", "", "latex", Syntax::Tex),
    lang("Diff", "diff patch rej", "COMMIT_EDITMSG", "", Syntax::Diff),
];
