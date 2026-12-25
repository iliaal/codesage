//! Neutralize C and C++ export/visibility macros before tree-sitter sees them.
//!
//! `class MYLIB_API Widget {}` is valid C++ once the preprocessor has run, but
//! tree-sitter parses the raw text: it takes `MYLIB_API` as the class name and
//! recovers `Widget` as an error, so the class and every member declared in
//! it vanish from the index. CodeSage never runs the preprocessor, so the
//! macro token (and a parenthesized argument list such as
//! `MYLIB_DEPRECATED("use x")`) is overwritten instead: with spaces in a class
//! head, and with a same-length `[[a   ]]` attribute at the start of a
//! declaration (see `Form`). Only bytes other than `\n` / `\r` change, so
//! every byte offset, line, and column the tree reports stays valid for the
//! original source, which is what every extractor reads node text from.
//!
//! A token is blanked only when it is macro-shaped and sits where a
//! declaration head can take an attribute, never where a value can appear.

/// Name suffixes of the export-macro convention (`CORE_API`, `Q_DECL_EXPORT`,
/// CMake `generate_export_header`'s `FOO_EXPORT` / `FOO_DEPRECATED_EXPORT`).
const SUFFIXES: [&[u8]; 5] = [
    b"_API",
    b"_EXPORT",
    b"_IMPORT",
    b"_DLLEXPORT",
    b"_DEPRECATED",
];

/// Longest argument list a macro may carry (`FOO_DEPRECATED("...")`); a
/// longer parenthesized run is not treated as macro arguments.
const MAX_ARGS_BYTES: usize = 512;

const CLASS_KEYS: [&[u8]; 4] = [b"class", b"struct", b"union", b"enum"];

const SPECIFIER_KEYS: [&[u8]; 8] = [
    b"static",
    b"inline",
    b"virtual",
    b"explicit",
    b"friend",
    b"constexpr",
    b"extern",
    b"template",
];

/// Longest run of adjacent export macros looked through to find the head;
/// bounds the per-candidate lookahead so a pathological run stays linear.
const MAX_MACRO_RUN: usize = 8;

/// Declaration-head scan window, template arguments included.
const MAX_HEAD_TOKENS: usize = 64;

pub(crate) const C_MACROS: [&[u8]; 4] =
    [b"PHPAPI", b"ZEND_COLD", b"ZEND_FASTCALL", b"ZEND_NORETURN"];

/// Prefix of the attribute macros of `zend_portability.h`, such as
/// `ZEND_ATTRIBUTE_NONNULL` and `ZEND_ATTRIBUTE_NONNULL_ARGS(1, 2)`.
const C_ATTRIBUTE_PREFIX: &[u8] = b"ZEND_ATTRIBUTE_";

/// Ending, in any case, of the macros that choose inlining, such as
/// `zend_always_inline`, `pg_noinline`, and `XXH_FORCE_INLINE`.
const INLINE_SUFFIX: &[u8] = b"inline";

/// Spellings with that ending which the C and C++ grammars read themselves.
const INLINE_KEYS: [&[u8]; 3] = [b"inline", b"__inline", b"__forceinline"];

/// Endings of the PHP macros that bring their own comma into a parameter or
/// argument list, as in `int type EXECUTE_DATA_DC OPLINE_DC)`.
const LIST_SUFFIXES: [&[u8]; 2] = [b"_DC", b"_CC"];

/// Words that open a statement or expression, which a function head never holds.
const C_STATEMENT_KEYS: [&[u8]; 6] = [b"return", b"goto", b"case", b"else", b"do", b"sizeof"];

const C_QUALIFIERS: [&[u8]; 15] = [
    b"const",
    b"volatile",
    b"restrict",
    b"static",
    b"inline",
    b"extern",
    b"register",
    b"_Noreturn",
    b"_Atomic",
    b"_Thread_local",
    b"thread_local",
    b"constexpr",
    b"struct",
    b"union",
    b"enum",
];

const QUALIFIER_KEYS: [&[u8]; 19] = [
    b"const",
    b"volatile",
    b"static",
    b"inline",
    b"virtual",
    b"explicit",
    b"friend",
    b"constexpr",
    b"consteval",
    b"constinit",
    b"extern",
    b"mutable",
    b"typename",
    b"thread_local",
    b"register",
    b"struct",
    b"class",
    b"enum",
    b"union",
];

const PRIMITIVE_KEYS: [&[u8]; 15] = [
    b"void",
    b"bool",
    b"char",
    b"wchar_t",
    b"char8_t",
    b"char16_t",
    b"char32_t",
    b"short",
    b"int",
    b"long",
    b"float",
    b"double",
    b"signed",
    b"unsigned",
    b"auto",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Ident,
    Str,
    Other,
    /// A preprocessor directive line: a declaration may start after it.
    Directive,
    Punct(u8),
    Scope,
}

/// How a qualifying macro is overwritten.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Form {
    /// Spaces. Used in class heads, where the class node already starts at
    /// the `class` keyword, and after a specifier keyword, where the
    /// declaration already starts at that keyword. An attribute would add
    /// nothing there and breaks some heads (`friend class [[a]] W;`).
    Spaces,
    /// `[[a   ]]`: a C++11 attribute of the same length. At the start of a
    /// declaration the attribute keeps the definition node starting where
    /// the macro starts, so symbol spans, `col_start`, leading-comment
    /// rationale (which needs the comment on the row above the node), and
    /// `edit_check`'s replaced byte range all still cover the macro, as
    /// they do for any other attribute. `[[ ]]` with no name does not parse.
    Attribute,
    CSpecifier,
}

type MacroSpan = (usize, usize, Form);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Token {
    pub(crate) kind: Kind,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// Return a same-length copy of `source` with export macros blanked, or
/// `None` when nothing qualified (the common case, decided by a substring
/// scan before any tokenizing).
pub(crate) fn neutralize(source: &[u8]) -> Option<Vec<u8>> {
    if !SUFFIXES
        .iter()
        .any(|s| source.windows(s.len()).any(|w| w == *s))
        && !mentions_shared_macro(source)
    {
        return None;
    }
    let tokens = tokenize(source);
    let mut spans = blank_spans(&tokens, source);
    spans.extend(shared_spans(&tokens, source));
    overwrite_spans(source, spans)
}

pub(crate) fn neutralize_c(source: &[u8]) -> Option<Vec<u8>> {
    if !SUFFIXES
        .iter()
        .chain(C_MACROS.iter())
        .chain([&C_ATTRIBUTE_PREFIX])
        .any(|s| source.windows(s.len()).any(|w| w == *s))
        && !mentions_shared_macro(source)
    {
        return None;
    }
    let tokens = tokenize(source);
    let mut spans = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let start = i;
        let previous = i.checked_sub(1).and_then(|p| tokens.get(p));
        let declaration_start = match previous.map(|t| t.kind) {
            None | Some(Kind::Directive | Kind::Punct(b';' | b'{' | b'}')) => true,
            Some(Kind::Ident) => ident_is(
                previous,
                source,
                &[b"static", b"inline", b"extern", b"_Noreturn"],
            ),
            _ => false,
        };
        if declaration_start
            && let Some((end, head_spans)) = c_function_head(&tokens, source, start)
        {
            spans.extend(head_spans);
            i = end;
        } else {
            i += 1;
        }
    }
    spans.extend(shared_spans(&tokens, source));
    overwrite_spans(source, spans)
}

/// Repairs that do not depend on the language.
fn shared_spans(tokens: &[Token], source: &[u8]) -> Vec<MacroSpan> {
    let mut spans = list_macro_spans(tokens, source);
    spans.extend(lone_macro_spans(tokens, source));
    spans
}

fn mentions_shared_macro(source: &[u8]) -> bool {
    source
        .windows(INLINE_SUFFIX.len() + 1)
        .any(|w| (w[0].is_ascii_alphanumeric() || w[0] == b'_') && ends_with_inline(w))
        || LIST_SUFFIXES
            .iter()
            .chain([&C_ATTRIBUTE_PREFIX])
            .any(|s| source.windows(s.len()).any(|w| w == *s))
        || has_lone_macro_line(source)
}

fn has_lone_macro_line(source: &[u8]) -> bool {
    let mut after_macro = false;
    source
        .split(|b| *b == b'\n')
        .map(<[u8]>::trim_ascii)
        .filter(|line| !line.is_empty())
        .any(|line| {
            let found = after_macro && line.starts_with(b"#");
            after_macro = is_macro_word(line);
            found
        })
}

fn is_macro_word(text: &[u8]) -> bool {
    text.first().is_some_and(u8::is_ascii_uppercase)
        && text.contains(&b'_')
        && text
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
}

/// A macro with no semicolon between a file-scope declaration and a directive,
/// such as `ZEND_DIAGNOSTIC_IGNORED_END` above `#endif`. The parser takes it
/// for the type of the code after the directive and can lose hundreds of lines.
/// Inside braces the word may be an enumerator or an initializer.
fn lone_macro_spans(tokens: &[Token], source: &[u8]) -> Vec<MacroSpan> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    for (i, t) in tokens.iter().enumerate() {
        match t.kind {
            Kind::Punct(b'{') => depth += 1,
            Kind::Punct(b'}') => depth = depth.saturating_sub(1),
            Kind::Ident
                if depth == 0
                    && is_macro_word(text(t, source))
                    && tokens.get(i + 1).map(|t| t.kind) == Some(Kind::Directive)
                    && i.checked_sub(1)
                        .is_some_and(|p| matches!(tokens[p].kind, Kind::Punct(b';' | b'}'))) =>
            {
                spans.push((t.start, t.end, Form::Spaces));
            }
            _ => {}
        }
    }
    spans
}

fn ends_with_inline(text: &[u8]) -> bool {
    text.len()
        .checked_sub(INLINE_SUFFIX.len())
        .is_some_and(|at| text[at..].eq_ignore_ascii_case(INLINE_SUFFIX))
}

/// Macros after the last item of a parenthesized list. They expand to further
/// items, so the text holds no comma before them and the list does not parse.
fn list_macro_spans(tokens: &[Token], source: &[u8]) -> Vec<MacroSpan> {
    let is_list_macro = |t: &Token| {
        let word = text(t, source);
        t.kind == Kind::Ident
            && is_macro_word(word)
            && LIST_SUFFIXES.iter().any(|s| word.ends_with(s))
    };
    let mut spans = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let start = i;
        while tokens.get(i).is_some_and(is_list_macro) {
            i += 1;
        }
        if i == start {
            i += 1;
            continue;
        }
        let after_item = start.checked_sub(1).is_some_and(|p| {
            matches!(
                tokens[p].kind,
                Kind::Ident | Kind::Str | Kind::Other | Kind::Punct(b')' | b']')
            )
        });
        if after_item && tokens.get(i).map(|t| t.kind) == Some(Kind::Punct(b')')) {
            spans.extend(
                tokens[start..i]
                    .iter()
                    .map(|t| (t.start, t.end, Form::Spaces)),
            );
        }
    }
    spans
}

fn c_function_head(
    tokens: &[Token],
    source: &[u8],
    start: usize,
) -> Option<(usize, Vec<MacroSpan>)> {
    let mut spans = Vec::new();
    let mut i = start;
    for _ in 0..MAX_MACRO_RUN {
        let t = tokens.get(i)?;
        if t.kind != Kind::Ident
            || !(is_candidate(text(t, source))
                || C_MACROS.contains(&text(t, source))
                || text(t, source).starts_with(C_ATTRIBUTE_PREFIX)
                || is_inline_macro(text(t, source)))
        {
            break;
        }
        let next = after_args(tokens, i)?;
        let form = if spans.is_empty() {
            Form::CSpecifier
        } else {
            Form::Spaces
        };
        spans.push((t.start, t.end, form));
        if tokens[next - 1].end > t.end {
            spans.push((t.end, tokens[next - 1].end, Form::Spaces));
        }
        i = next;
    }
    if spans.is_empty() {
        return None;
    }
    let mut idents = 0;
    let mut primitive = false;
    while i < start + MAX_HEAD_TOKENS {
        let t = tokens.get(i)?;
        match t.kind {
            Kind::Ident => {
                let word = text(t, source);
                if C_STATEMENT_KEYS.contains(&word) {
                    return None;
                }
                if (C_MACROS[1..].contains(&word) || is_inline_macro(word))
                    && tokens.get(i + 1).map(|t| t.kind) != Some(Kind::Punct(b'('))
                {
                    spans.push((t.start, t.end, Form::Spaces));
                } else if PRIMITIVE_KEYS.contains(&word) || word == b"_Bool" {
                    primitive = true;
                } else if !C_QUALIFIERS.contains(&word) {
                    idents += 1;
                }
            }
            Kind::Punct(b'*') => {}
            Kind::Punct(b'(') => {
                // C has no constructor head: removing the sole type in
                // `MY_TYPE_API const *f(void)` must never qualify.
                return (idents + usize::from(primitive) == 2).then_some((i, spans));
            }
            _ => return None,
        }
        i += 1;
    }
    None
}

fn overwrite_spans(source: &[u8], spans: Vec<MacroSpan>) -> Option<Vec<u8>> {
    if spans.is_empty() {
        return None;
    }
    let mut out = source.to_vec();
    for (start, end, form) in spans {
        // A candidate is at least six bytes (`XX_API`), so `[[a` always
        // overwrites its own name; `]]` falls back to spaces when an argument
        // list ends on a line break, which the attribute cannot absorb.
        let attribute = form == Form::Attribute
            && end - start >= 5
            && !source[end - 2..end]
                .iter()
                .any(|b| matches!(b, b'\n' | b'\r'));
        let span = &mut out[start..end];
        for b in span.iter_mut() {
            if *b != b'\n' && *b != b'\r' {
                *b = b' ';
            }
        }
        if attribute {
            let n = span.len();
            span[..3].copy_from_slice(b"[[a");
            span[n - 2..].copy_from_slice(b"]]");
        } else if form == Form::CSpecifier {
            // C attributes can become a recovered statement's body after a
            // malformed preprocessor tail; `extern` forces a declaration.
            span[..6].copy_from_slice(b"extern");
        }
    }
    Some(out)
}

fn is_candidate(text: &[u8]) -> bool {
    if !text.first().is_some_and(u8::is_ascii_uppercase)
        || !text
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
    {
        return false;
    }
    SUFFIXES
        .iter()
        .any(|s| text.len() >= s.len() + 2 && text.ends_with(s))
}

fn is_inline_macro(text: &[u8]) -> bool {
    ends_with_inline(text) && !INLINE_KEYS.contains(&text)
}

/// A macro the C++ pass blanks at the start of a declaration.
fn is_cpp_candidate(text: &[u8]) -> bool {
    is_candidate(text) || is_inline_macro(text) || text.starts_with(C_ATTRIBUTE_PREFIX)
}

fn text<'a>(t: &Token, source: &'a [u8]) -> &'a [u8] {
    &source[t.start..t.end]
}

fn ident_is(t: Option<&Token>, source: &[u8], words: &[&[u8]]) -> bool {
    t.is_some_and(|t| t.kind == Kind::Ident && words.contains(&text(t, source)))
}

/// Index just past a candidate's optional `( ... )` argument list, or `None`
/// when the list is unbalanced or longer than [`MAX_ARGS_BYTES`].
pub(crate) fn after_args(tokens: &[Token], i: usize) -> Option<usize> {
    let open = i + 1;
    if tokens.get(open).map(|t| t.kind) != Some(Kind::Punct(b'(')) {
        return Some(open);
    }
    let limit = tokens[open].start + MAX_ARGS_BYTES;
    let mut depth = 0usize;
    for (j, t) in tokens.iter().enumerate().skip(open) {
        if t.start > limit {
            return None;
        }
        match t.kind {
            Kind::Punct(b'(') => depth += 1,
            Kind::Punct(b')') => {
                depth -= 1;
                if depth == 0 {
                    return Some(j + 1);
                }
            }
            Kind::Punct(b';' | b'{' | b'}') | Kind::Directive => return None,
            _ => {}
        }
    }
    None
}

/// Skip a run of macro-shaped tokens (with arguments) starting at `j`,
/// at most [`MAX_MACRO_RUN`] of them.
fn skip_candidates(tokens: &[Token], source: &[u8], mut j: usize) -> usize {
    for _ in 0..MAX_MACRO_RUN {
        let Some(t) = tokens.get(j) else {
            break;
        };
        if t.kind != Kind::Ident || !is_cpp_candidate(text(t, source)) {
            break;
        }
        match after_args(tokens, j) {
            Some(next) => j = next,
            None => break,
        }
    }
    j
}

fn blank_spans(tokens: &[Token], source: &[u8]) -> Vec<(usize, usize, Form)> {
    let mut spans = Vec::new();
    // The last token that was not itself blanked: a run of export macros
    // (`FOO_API FOO_DEPRECATED void f();`) is judged against what precedes
    // the whole run.
    let mut prev: Option<usize> = None;
    let mut i = 0;
    while i < tokens.len() {
        let t = tokens[i];
        if t.kind == Kind::Ident
            && is_cpp_candidate(text(&t, source))
            && let Some(next) = after_args(tokens, i)
            && let Some(form) = qualifies(tokens, source, prev.map(|p| &tokens[p]), prev, next)
        {
            spans.push((t.start, tokens[next - 1].end, form));
            i = next;
            continue;
        }
        prev = Some(i);
        i += 1;
    }
    spans
}

fn qualifies(
    tokens: &[Token],
    source: &[u8],
    prev: Option<&Token>,
    prev_idx: Option<usize>,
    next: usize,
) -> Option<Form> {
    let head = skip_candidates(tokens, source, next);
    let first = tokens.get(head)?;
    let after = tokens.get(head + 1).map(|t| t.kind);

    // `class MACRO Name {` / `: base` / `final` / `<args>` / `ns::Name`.
    // Anything else after the name (`struct MY_API value;`) means the
    // macro-shaped word is itself the type name, and so does a "name" that
    // is really the `final` specifier (`class RENDER_API final {`).
    if ident_is(prev, source, &CLASS_KEYS) {
        // An explicit instantiation (`template class FOO_API Foo<int>;`,
        // `extern template ...`) parses cleanly as written and not blanked.
        let instantiation = prev_idx
            .and_then(|p| p.checked_sub(1))
            .is_some_and(|p| ident_is(tokens.get(p), source, &[b"template"]));
        let named = !instantiation
            && first.kind == Kind::Ident
            && !ident_is(Some(first), source, &[b"final"])
            && (matches!(after, Some(Kind::Punct(b'{' | b':' | b'<') | Kind::Scope))
                || ident_is(tokens.get(head + 1), source, &[b"final"]));
        return named.then_some(Form::Spaces);
    }

    let declaration_start = match prev.map(|t| t.kind) {
        None | Some(Kind::Directive) => true,
        Some(Kind::Punct(b';' | b'{' | b'}' | b':' | b'>' | b']')) => true,
        Some(Kind::Ident) => ident_is(prev, source, &SPECIFIER_KEYS),
        // `extern "C" MACRO int f();`
        Some(Kind::Str) => prev_idx
            .and_then(|p| p.checked_sub(1))
            .is_some_and(|p| ident_is(tokens.get(p), source, &[b"extern"])),
        _ => false,
    };
    if !declaration_start {
        return None;
    }
    // tree-sitter-cpp takes no attribute before `friend` in a member list.
    let form = if prev.map(|t| t.kind) == Some(Kind::Ident)
        || ident_is(Some(first), source, &[b"friend"])
    {
        Form::Spaces
    } else {
        Form::Attribute
    };
    let shaped = match first.kind {
        Kind::Punct(b'~') => true,
        // `MACRO type name ...`: a following `;`, `=`, `,`, `[`, `)`, brace,
        // or bit-field colon means `MACRO type` was itself a declaration of
        // `type`, so the macro-shaped word is a type name, not an attribute.
        Kind::Ident => {
            !matches!(
                after,
                None | Some(Kind::Punct(
                    b';' | b'=' | b',' | b'[' | b')' | b'{' | b'}' | b':'
                ))
            ) && declarator_head(tokens, source, head)
        }
        _ => false,
    };
    shaped.then_some(form)
}

/// What blanking leaves must be one declaration head: a type and a
/// declarator name (`int f(`, `const Foo& get(`, `A& operator=(`), or a bare
/// name opening a parameter list (a constructor, `Foo(int)`), or a
/// destructor. A head that keeps a second type is refused:
/// `ZEND_API void ZEND_FASTCALL f()` blanked to `void ZEND_FASTCALL f()`
/// reads the calling-convention macro as a type, which tree-sitter-cpp
/// recovers worse than the original run. So is a head with no declarator
/// name: in `MY_TYPE_API const x;` the macro-shaped word is the type.
fn declarator_head(tokens: &[Token], source: &[u8], head: usize) -> bool {
    let mut idents = 0usize;
    let mut primitive = false;
    let mut after_scope = false;
    let mut j = head;
    let stop = loop {
        if j >= head + MAX_HEAD_TOKENS {
            return false;
        }
        let Some(t) = tokens.get(j) else {
            return false;
        };
        match t.kind {
            // Judged, and blanked, on its own when the scan reaches it.
            Kind::Ident
                if j > head
                    && is_cpp_candidate(text(t, source))
                    && ident_is(tokens.get(j - 1), source, &SPECIFIER_KEYS) => {}
            Kind::Ident => {
                let word = text(t, source);
                if word == b"operator" {
                    idents += 1;
                    break Kind::Punct(b'(');
                } else if PRIMITIVE_KEYS.contains(&word) {
                    primitive = true;
                } else if !QUALIFIER_KEYS.contains(&word) && !after_scope {
                    idents += 1;
                }
                after_scope = false;
            }
            Kind::Scope => after_scope = true,
            Kind::Punct(b'~') => return idents + usize::from(primitive) == 0,
            Kind::Punct(b'*' | b'&') => {}
            Kind::Punct(b'<') => {
                let mut depth = 0usize;
                while let Some(t) = tokens.get(j) {
                    match t.kind {
                        Kind::Punct(b'<') => depth += 1,
                        Kind::Punct(b'>') => depth -= 1,
                        Kind::Punct(b';' | b'{' | b'}') => return false,
                        _ => {}
                    }
                    if depth == 0 || j >= head + MAX_HEAD_TOKENS {
                        break;
                    }
                    j += 1;
                }
                if depth != 0 {
                    return false;
                }
            }
            kind => break kind,
        }
        j += 1;
    };
    match idents + usize::from(primitive) {
        2 => true,
        1 => stop == Kind::Punct(b'('),
        _ => false,
    }
}

fn tokenize(src: &[u8]) -> Vec<Token> {
    Lexer::new(src).collect()
}

/// Token stream over C/C++ source with comments skipped and each
/// preprocessor directive (continuations included) as one token. Shared with
/// `preproc_arms`, which needs the same view of strings, comments, and
/// directives without materializing the token list.
pub(crate) struct Lexer<'a> {
    src: &'a [u8],
    i: usize,
    line_start: bool,
    spliced_line_comments: bool,
}

impl<'a> Lexer<'a> {
    pub(crate) fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            i: 0,
            line_start: true,
            spliced_line_comments: false,
        }
    }

    pub(crate) fn with_spliced_line_comments(src: &'a [u8]) -> Self {
        Self {
            spliced_line_comments: true,
            ..Self::new(src)
        }
    }
}

impl Iterator for Lexer<'_> {
    type Item = Token;

    fn next(&mut self) -> Option<Token> {
        let src = self.src;
        let mut i = self.i;
        while i < src.len() {
            let b = src[i];
            if b == b'\n' {
                self.line_start = true;
                i += 1;
                continue;
            }
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            let start = i;
            if b == b'/' && src.get(i + 1) == Some(&b'/') {
                i = if self.spliced_line_comments {
                    skip_spliced_comment(src, i)
                } else {
                    skip_line(src, i)
                };
                continue;
            }
            if b == b'/' && src.get(i + 1) == Some(&b'*') {
                i = skip_block_comment(src, i);
                continue;
            }
            let at_line_start = std::mem::replace(&mut self.line_start, false);
            let kind = if b == b'#' && at_line_start {
                i = skip_directive(src, i);
                Kind::Directive
            } else if b == b'"' {
                i = skip_quoted(src, i, b'"');
                Kind::Str
            } else if b == b'\'' {
                i = skip_quoted(src, i, b'\'');
                Kind::Str
            } else if b.is_ascii_digit()
                || (b == b'.' && src.get(i + 1).is_some_and(u8::is_ascii_digit))
            {
                i = skip_number(src, i);
                Kind::Other
            } else if b.is_ascii_alphabetic() || b == b'_' || b >= 0x80 {
                while i < src.len()
                    && (src[i].is_ascii_alphanumeric() || src[i] == b'_' || src[i] >= 0x80)
                {
                    i += 1;
                }
                if src.get(i) == Some(&b'"')
                    && matches!(&src[start..i], b"R" | b"LR" | b"uR" | b"UR" | b"u8R")
                {
                    i = skip_raw_string(src, i);
                    Kind::Str
                } else {
                    Kind::Ident
                }
            } else if b == b':' && src.get(i + 1) == Some(&b':') {
                i += 2;
                Kind::Scope
            } else {
                i += 1;
                Kind::Punct(b)
            };
            self.i = i;
            return Some(Token {
                kind,
                start,
                end: i,
            });
        }
        self.i = i;
        None
    }
}

/// Retain literal directives at their original byte offsets without parsing
/// C++ expressions merely to establish header include evidence.
pub(crate) fn directives_only(src: &[u8]) -> Vec<u8> {
    let mut output: Vec<_> = src
        .iter()
        .map(|byte| {
            if matches!(byte, b'\n' | b'\r') {
                *byte
            } else {
                b' '
            }
        })
        .collect();
    let mut i = if src.starts_with(b"\xef\xbb\xbf") {
        3
    } else {
        0
    };
    let mut line_start = true;
    while i < src.len() {
        if let Some(length) = splice_len(src, i) {
            i += length;
            continue;
        }
        if src[i] == b'\n' {
            line_start = true;
            i += 1;
            continue;
        }
        if src[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if src.get(i..i + 2) == Some(b"//") {
            i = skip_spliced_comment(src, i);
            continue;
        }
        if src.get(i..i + 2) == Some(b"/*") {
            let end = skip_block_comment(src, i);
            let mut at = i;
            while at < end {
                if let Some(length) = splice_len(src, at) {
                    at += length;
                } else {
                    line_start |= src[at] == b'\n';
                    at += 1;
                }
            }
            i = end;
            continue;
        }
        if src[i] == b'#' && line_start {
            let start = i;
            i += 1;
            while i < src.len() && src[i] != b'\n' {
                if let Some(length) = splice_len(src, i) {
                    i += length;
                    continue;
                }
                if src.get(i..i + 2) == Some(b"//") {
                    i = skip_spliced_comment(src, i);
                } else if src.get(i..i + 2) == Some(b"/*") {
                    i = skip_block_comment(src, i);
                } else if matches!(src[i], b'\'' | b'"') {
                    i = skip_quoted(src, i, src[i]);
                } else {
                    i += 1;
                }
            }
            output[start..i].copy_from_slice(&src[start..i]);
            continue;
        }
        line_start = false;
        if matches!(src[i], b'\'' | b'"') {
            i = skip_quoted(src, i, src[i]);
        } else if src[i].is_ascii_alphabetic() || src[i] == b'_' {
            let start = i;
            while i < src.len() && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
                i += 1;
            }
            if src.get(i) == Some(&b'"')
                && matches!(&src[start..i], b"R" | b"LR" | b"uR" | b"UR" | b"u8R")
            {
                i = skip_raw_string(src, i);
            }
        } else if src[i].is_ascii_digit() {
            i = skip_number(src, i);
        } else {
            i += 1;
        }
    }
    output
}

fn splice_len(src: &[u8], i: usize) -> Option<usize> {
    if src.get(i..i + 2) == Some(b"\\\n") {
        Some(2)
    } else if src.get(i..i + 3) == Some(b"\\\r\n") {
        Some(3)
    } else {
        None
    }
}

fn skip_spliced_comment(src: &[u8], mut i: usize) -> usize {
    while i < src.len() && src[i] != b'\n' {
        i += splice_len(src, i).unwrap_or(1);
    }
    i
}

fn skip_line(src: &[u8], mut i: usize) -> usize {
    while i < src.len() && src[i] != b'\n' {
        i += 1;
    }
    i
}

fn skip_block_comment(src: &[u8], i: usize) -> usize {
    src[i + 2..]
        .windows(2)
        .position(|w| w == b"*/")
        .map_or(src.len(), |p| i + 2 + p + 2)
}

/// A directive runs to the first newline not escaped by a trailing
/// backslash; a block comment inside it may span lines.
fn skip_directive(src: &[u8], mut i: usize) -> usize {
    while i < src.len() {
        match src[i] {
            b'\n' => return i,
            b'\\' if src.get(i + 1) == Some(&b'\n') => i += 2,
            b'\\' if src.get(i + 1) == Some(&b'\r') && src.get(i + 2) == Some(&b'\n') => i += 3,
            b'/' if src.get(i + 1) == Some(&b'*') => i = skip_block_comment(src, i),
            b'/' if src.get(i + 1) == Some(&b'/') => return skip_line(src, i),
            _ => i += 1,
        }
    }
    i
}

/// An unterminated literal stops at the end of its line, as the compiler's
/// lexer would report it, so one stray quote cannot swallow the file.
fn skip_quoted(src: &[u8], mut i: usize, quote: u8) -> usize {
    i += 1;
    while i < src.len() {
        match src[i] {
            b'\\' => i += 2,
            b'\n' => return i,
            c if c == quote => return i + 1,
            _ => i += 1,
        }
    }
    src.len()
}

fn skip_raw_string(src: &[u8], quote: usize) -> usize {
    let delim_start = quote + 1;
    let Some(open) = src[delim_start..].iter().take(17).position(|&b| b == b'(') else {
        return skip_quoted(src, quote, b'"');
    };
    let delim = &src[delim_start..delim_start + open];
    let body = delim_start + open + 1;
    let mut close = Vec::with_capacity(delim.len() + 2);
    close.push(b')');
    close.extend_from_slice(delim);
    close.push(b'"');
    src[body..]
        .windows(close.len())
        .position(|w| w == close.as_slice())
        .map_or(src.len(), |p| body + p + close.len())
}

/// Numbers include digit separators (`1'000`) and exponent signs, so the
/// `'` inside one never opens a character literal.
fn skip_number(src: &[u8], mut i: usize) -> usize {
    while i < src.len() {
        let c = src[i];
        let exponent_sign =
            (c == b'+' || c == b'-') && matches!(src[i - 1], b'e' | b'E' | b'p' | b'P');
        if !(c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'\'') || exponent_sign) {
            break;
        }
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::neutralize;

    fn blanked(src: &str) -> String {
        let out = neutralize(src.as_bytes())
            .map_or_else(|| src.to_string(), |b| String::from_utf8(b).unwrap());
        assert_eq!(out.len(), src.len());
        let newlines = |s: &str| s.match_indices('\n').map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(newlines(&out), newlines(src));
        out
    }

    /// `src` with each listed macro text overwritten, newlines kept. A
    /// leading `@` marks the attribute form (`[[a` + spaces + `]]`).
    fn by_hand(src: &str, macros: &[&str]) -> String {
        let mut out = src.to_string();
        for m in macros {
            let (text, attribute) = match m.strip_prefix('@') {
                Some(text) => (text, true),
                None => (*m, false),
            };
            let mut blank: Vec<u8> = text
                .bytes()
                .map(|c| if c == b'\n' { c } else { b' ' })
                .collect();
            if attribute {
                let n = blank.len();
                blank[..3].copy_from_slice(b"[[a");
                blank[n - 2..].copy_from_slice(b"]]");
            }
            out = out.replacen(text, &String::from_utf8(blank).unwrap(), 1);
        }
        out
    }

    fn parses_cleanly(src: &str) -> bool {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&crate::parse::ts_language(codesage_protocol::Language::Cpp))
            .unwrap();
        !parser.parse(src, None).unwrap().root_node().has_error()
    }

    #[test]
    fn class_heads_and_declaration_specifiers_are_blanked() {
        for (src, macros) in [
            ("class MYLIB_API Widget {};", &["MYLIB_API"][..]),
            ("struct Q_DECL_EXPORT P : B {};", &["Q_DECL_EXPORT"]),
            ("class FOO_API final_t final {};", &["FOO_API"]),
            ("template <> class FOO_API Box<int> {};", &["FOO_API"]),
            ("friend class FOO_API W;", &[][..]),
            ("MYLIB_API int f(int);", &["@MYLIB_API"]),
            ("MYLIB_API\nint g(int a) { return a; }", &["@MYLIB_API"]),
            ("MYLIB_API std::string name();", &["@MYLIB_API"]),
            ("extern \"C\" CORE_API void g();", &["@CORE_API"]),
            (
                "template <typename T> ENGINE_API T get() { return T(); }",
                &["@ENGINE_API"],
            ),
            ("template <> ENGINE_API int get<int>();", &["@ENGINE_API"]),
            (
                "class A { public: LIB_API ~A(); LIB_API static A make(); };",
                &["@LIB_API", "@LIB_API"],
            ),
            ("static LIB_API int local() { return 0; }", &["LIB_API"]),
            (
                "FOO_API FOO_DEPRECATED void h();",
                &["@FOO_API", "@FOO_DEPRECATED"],
            ),
            (
                "class MYLIB_API MYLIB_DEPRECATED W {};",
                &["MYLIB_API", "MYLIB_DEPRECATED"],
            ),
            (
                "#include \"x.h\"\nclass FOO_DEPRECATED(\"a\\\"b\",\n  2) W {};",
                &["FOO_DEPRECATED(\"a\\\"b\",\n  2)"],
            ),
            (
                "FOO_DEPRECATED(\"a\",\n  2) void f();",
                &["@FOO_DEPRECATED(\"a\",\n  2)"],
            ),
            (
                "FOO_DEPRECATED(\"a\"\n) void f();",
                &["FOO_DEPRECATED(\"a\"\n)"],
            ),
            ("int n = 1'000; class MYLIB_API W {};", &["MYLIB_API"]),
            ("char q = '\\''; class MYLIB_API W {};", &["MYLIB_API"]),
            (
                "auto r = R\"x(\")x\"; class MYLIB_API W {};",
                &["MYLIB_API"],
            ),
            ("/* a */ class MYLIB_API W {};", &["MYLIB_API"]),
            (
                "MYLIB_API const std::vector<std::pair<int, int>>& all() const;",
                &["@MYLIB_API"],
            ),
            ("MYLIB_API unsigned long long count();", &["@MYLIB_API"]),
            (
                "MYLIB_API bool operator==(const A&, const A&);",
                &["@MYLIB_API"],
            ),
            (
                "class A { LIB_API A(int); LIB_API virtual ~A(); };",
                &["@LIB_API", "@LIB_API"],
            ),
            ("CORE_API ns::Foo::Foo() {}", &["@CORE_API"]),
            (
                "class A { LIB_API friend void f(A&); void m(); };",
                &["LIB_API"],
            ),
            (
                "static zend_always_inline zend_string *name(zend_ast *ast) { return 0; }",
                &["zend_always_inline"],
            ),
            (
                "ZEND_ATTRIBUTE_NONNULL static zend_always_inline zend_result del(HashTable *ht) { return 0; }",
                &["@ZEND_ATTRIBUTE_NONNULL", "zend_always_inline"],
            ),
            (
                "int a;\nLIB_DIAGNOSTIC_END\n#define X\nstatic zval *get() { return 0; }",
                &["LIB_DIAGNOSTIC_END"],
            ),
            (
                "LIB_FORCE_INLINE T get() { return T(); }",
                &["@LIB_FORCE_INLINE"],
            ),
            (
                "class A { static lib_really_inline A make(); };",
                &["lib_really_inline"],
            ),
            (
                "static zval *get(int op, int type EXECUTE_DATA_DC OPLINE_DC) { return f(1 A_CC); }",
                &["EXECUTE_DATA_DC", "OPLINE_DC", "A_CC"],
            ),
            ("template class FOO_API Foo<int>;", &[]),
            ("extern template class FOO_API Foo<int>;", &[]),
            ("extern template struct FOO_API Bar<int>;", &[]),
        ] {
            let expected = by_hand(src, macros);
            let out = blanked(src);
            assert_eq!(out, expected, "{src:?}");
            if !macros.is_empty() {
                assert_ne!(expected, src, "fixture {src:?} names no macro text");
                assert!(parses_cleanly(&out), "{out:?} does not parse cleanly");
            }
        }
    }

    #[test]
    fn values_type_names_directives_comments_and_strings_are_untouched() {
        for src in [
            "#define MYLIB_API __attribute__((visibility(\"default\")))\n",
            "#define WRAP(x) \\\n  class MYLIB_API x {}\n",
            "struct MY_API { int x; };",
            "struct MY_API value;",
            "struct NET_EXPORT *handle;",
            "enum E { FOO_API, BAR_EXPORT = 2 };",
            "int v = LIB_EXPORT;",
            "void f() { CONFIG_DEPRECATED(\"m\"); return LIB_EXPORT; }",
            "void f() { if (a > FOO_API) {} }",
            "MY_TYPE_API x;",
            "MY_TYPE_API x = 1;",
            "// class MYLIB_API Widget {};",
            "/* class MYLIB_API Widget {}; */",
            "const char *s = \"class MYLIB_API Widget {};\";",
            "auto r = R\"x(class MYLIB_API W {};)x\";",
            "class X_API W {};",
            "class Lib_Api W {};",
            "int n = 1'000; class MYLIB_API",
            "class Beta {}; MYLIB_API;",
            "ZEND_API void ZEND_FASTCALL f(int x) {}",
            "ZEND_API ZEND_COLD void g(int x) {}",
            "MYLIB_API BOOL WINAPI h();",
            "class RENDER_API final { void m(); };",
            "class RENDER_API final : public Base {};",
            "MY_TYPE_API const x;",
            "MY_TYPE_API const x = 1;",
            "MY_TYPE_API volatile y;",
            "MY_TYPE_API const *p;",
            "static inline int f(int x) { return x; }",
            "__forceinline int f(int x) { return x; }",
            "void run_inline(int x);",
            "void f() { run_inline(1); int is_inline = 1; }",
            "enum E { A_B,\n#ifdef X\n C_D\n#endif\n};",
            "int v[] = { 1,\n#ifdef X\n C_D\n#endif\n};",
            "int v = g(A_DC, B_DC) + (A_DC) + x * (y + A_DC);",
        ] {
            assert_eq!(blanked(src), src, "{src:?} was modified");
            assert!(neutralize(src.as_bytes()).is_none(), "{src:?}");
        }
    }

    #[test]
    fn unbalanced_or_oversized_arguments_are_left_alone() {
        let long = format!("class FOO_DEPRECATED(\"{}\") W {{}};", "x".repeat(600));
        assert_eq!(blanked(&long), long);
        let open = "class FOO_DEPRECATED( W {};";
        assert_eq!(blanked(open), open);
    }
}
