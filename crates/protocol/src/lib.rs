use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub mod describe;
pub mod handle;
mod js_builtins;
pub mod js_paths;
pub mod php;
pub mod python;
mod python_stdlib;
pub mod signature;
pub mod stat_cache;
pub mod target;
pub mod work;

pub use describe::{
    DescribeCard, DescribeCost, DescribeDetail, DescribeExpansion, DescribeIncomplete,
    DescribeResult, DescribeSection,
};
pub use handle::Handle;
pub use signature::{Arity, CallableSignature, Parameter};
pub use target::{CONFIDENT, ResolveVia, ResolvedTarget, TargetKind, TargetResolution};

pub const DEFAULT_EMBEDDING_DIM: usize = 384;

/// Generate `as_str` / `parse` / `Display` for a string-keyed enum. The literal
/// keys are the on-disk / DB representation, which is deliberately distinct from
/// the serde JSON wire format each enum owns via its own `#[serde(rename_all)]`
/// when a type needs a separate API spelling. Extra `| "alias"` literals are
/// accepted by `parse` but never emitted by `as_str`.
macro_rules! str_enum {
    ($name:ident { $($variant:ident => $s:literal $(| $alias:literal)* ),+ $(,)? }) => {
        impl $name {
            pub fn as_str(&self) -> &'static str {
                match self { $( $name::$variant => $s, )+ }
            }
            pub fn parse(s: &str) -> Option<Self> {
                match s { $( $s $(| $alias)* => Some($name::$variant), )+ _ => None }
            }
        }
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Php,
    Python,
    C,
    #[serde(alias = "c++", alias = "cxx")]
    Cpp,
    Java,
    Rust,
    #[serde(alias = "js")]
    JavaScript,
    #[serde(alias = "ts")]
    TypeScript,
    Go,
    Blood,
}

str_enum!(Language {
    Php => "php",
    Python => "python",
    C => "c",
    Cpp => "cpp" | "c++" | "cxx",
    Java => "java",
    Rust => "rust",
    JavaScript => "javascript" | "js",
    TypeScript => "typescript" | "ts",
    Go => "go",
    Blood => "blood",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SymbolKind {
    Function,
    Method,
    Class,
    Trait,
    Interface,
    Struct,
    Enum,
    Constant,
    Macro,
    Module,
    Namespace,
}

str_enum!(SymbolKind {
    Function => "function",
    Method => "method",
    Class => "class",
    Trait => "trait",
    Interface => "interface",
    Struct => "struct",
    Enum => "enum",
    Constant => "constant",
    Macro => "macro",
    Module => "module",
    Namespace => "namespace",
});

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileInfo {
    pub path: String,
    pub language: Language,
    pub content_hash: String,
    /// True when the discovery path heuristic classifies this file as a test
    /// (`tests/` directories, `*_test.go`, `*Test.php`, `*.spec.ts`, ...).
    /// Stored on `files.is_test`; every symbol in the file inherits it.
    /// Omitted from JSON when false, like `lazy` on references.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_test: bool,
}

/// The `#[serde]` attributes on this struct feed only the `JsonSchema` derive;
/// the wire format is the manual `Serialize` / `Deserialize` impls below,
/// which exist because `qualified_name` is dropped whenever it repeats `name`
/// (a per-field `skip_serializing_if` cannot see a sibling field) and because
/// `handle` is computed rather than stored.
#[derive(Debug, Clone, PartialEq, Eq, schemars::JsonSchema)]
#[schemars(transform = declare_symbol_handle)]
pub struct Symbol {
    pub name: String,
    /// Fully qualified name (`Class::method`, `Ns\Class`). Omitted from JSON
    /// when identical to `name`; a missing field means "same as `name`".
    #[serde(default)]
    pub qualified_name: String,
    pub kind: SymbolKind,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    /// Byte column of the definition node. Kept in SQLite but never emitted
    /// over JSON: it is the indentation column, not something an agent acts on.
    #[serde(skip)]
    pub col_start: u32,
    /// Byte column where the definition node ends (the closing brace). Same
    /// treatment as `col_start`.
    #[serde(skip)]
    pub col_end: u32,
    /// Decision-shape comments attached to this symbol's definition: lines
    /// the author wrote to explain WHY this code exists or NOTE-worthy
    /// constraints. Extracted from comments immediately adjacent to the
    /// symbol's definition range, filtered to lines whose first token is
    /// a recognized rationale marker (`WHY:`, `NOTE:`, `IMPORTANT:`,
    /// `FIXME:`, `HACK:`, `XXX:`, `TODO:`).
    ///
    /// **Two limitations callers should know about:**
    /// 1. Rationale rots when code changes. We extract whatever the source
    ///    says at index time; we cannot verify it's still accurate. Treat
    ///    as "what the author said at write-time", not ground truth.
    /// 2. Populated only on definitions, not on callsites/references.
    ///    Rationale is a property of where the code lives.
    ///
    /// Empty when the symbol has no rationale-shape comments. Skipped on
    /// JSON serialization in that case so existing consumers see no diff.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub rationale: Vec<RationaleEntry>,
    /// Declared reach of the definition, when the language and extractor
    /// record one (C/C++ `static`, Rust `pub` levels). `None` means unknown,
    /// never public; callee resolution admits unknown candidates unchanged.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub visibility: Option<Visibility>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub signature: Option<CallableSignature>,
    /// True when the definition is test code: its file is test-like, or the
    /// parser marked it (Rust test-only outer or item-body inner cfg gates
    /// and `#[test]`-family functions, Python `test_*` / `Test*` / `pytest` decorations,
    /// JavaScript/TypeScript `describe` / `it` / `test` bodies, Java `@Test`
    /// / `@ParameterizedTest` methods). Omitted from JSON when false.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_test: bool,
    /// True when another definition in `file_path` shares `qualified_name`,
    /// so the emitted `handle` needs `@line_start` to name this one. Set by
    /// [`handle::mark_overloads`] at the storage read boundary; never stored.
    #[serde(skip)]
    pub overloaded: bool,
    /// True when another definition in `file_path` shares both `qualified_name`
    /// and `line_start`, so even `@line_start` is ambiguous on retry. Set by
    /// [`handle::mark_overloads`] and storage lookups, and preserved when
    /// deserializing a wire payload whose `handle` was omitted or invalid so
    /// round-tripping never fabricates a suppressed handle; never stored.
    #[serde(skip)]
    pub same_line_overload: bool,
}

/// Estimated heap bytes of `symbols`, including the vector's own slots, for
/// callers that bound memoized rows by size.
pub fn symbols_heap_bytes(symbols: &Vec<Symbol>) -> usize {
    symbols.iter().fold(
        symbols
            .capacity()
            .saturating_mul(std::mem::size_of::<Symbol>()),
        |bytes, symbol| bytes.saturating_add(symbol.heap_bytes()),
    )
}

impl Symbol {
    /// Estimated heap bytes this symbol owns outside its own struct.
    pub fn heap_bytes(&self) -> usize {
        let optional = |value: &Option<String>| value.as_ref().map_or(0, String::capacity);
        let rationale = self.rationale.iter().fold(
            self.rationale
                .capacity()
                .saturating_mul(std::mem::size_of::<RationaleEntry>()),
            |bytes, entry| bytes.saturating_add(entry.text.capacity()),
        );
        let signature = self.signature.as_ref().map_or(0, |signature| {
            signature.parameters.iter().fold(
                signature
                    .declaration
                    .capacity()
                    .saturating_add(optional(&signature.returns))
                    .saturating_add(
                        signature
                            .parameters
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Parameter>()),
                    ),
                |bytes, parameter| {
                    bytes
                        .saturating_add(parameter.declaration.capacity())
                        .saturating_add(optional(&parameter.name))
                        .saturating_add(optional(&parameter.type_name))
                        .saturating_add(optional(&parameter.default_value))
                },
            )
        });
        self.name
            .capacity()
            .saturating_add(self.qualified_name.capacity())
            .saturating_add(self.file_path.capacity())
            .saturating_add(rationale)
            .saturating_add(signature)
    }

    /// `sym:<file_path>#<qualified_name>`, with `@<line_start>` only when
    /// `overloaded`. Falls back to `name` when `qualified_name` is empty.
    pub fn handle(&self) -> Handle {
        let qualified = if self.qualified_name.is_empty() {
            &self.name
        } else {
            &self.qualified_name
        };
        Handle::symbol(
            self.file_path.as_str(),
            qualified.as_str(),
            self.overloaded.then_some(self.line_start),
        )
    }

    /// Validated counterpart to [`Symbol::handle`]; `None` when `file_path`
    /// fails [`Handle::is_valid_path`], the effective symbol name is empty, or
    /// `same_line_overload` marks an ambiguous `@line_start` handle.
    pub fn try_handle(&self) -> Option<Handle> {
        if self.same_line_overload {
            return None;
        }
        let qualified = if self.qualified_name.is_empty() {
            &self.name
        } else {
            &self.qualified_name
        };
        Handle::try_symbol(
            self.file_path.as_str(),
            qualified.as_str(),
            self.overloaded.then_some(self.line_start),
        )
    }
}

fn declare_symbol_handle(schema: &mut schemars::Schema) {
    declare_omittable_string_property(
        schema,
        "handle",
        "`sym:<file_path>#<qualified_name>`; `@<line_start>` is appended only when several \
         definitions in the file share the qualified name. Omitted when the path or symbol \
         cannot form a unique valid handle.",
    );
}

/// Declare a string property that is omitted, never null, when unknown.
fn declare_omittable_string_property(schema: &mut schemars::Schema, name: &str, description: &str) {
    let Some(object) = schema.as_object_mut() else {
        return;
    };
    let properties = object
        .entry("properties")
        .or_insert_with(|| serde_json::Value::Object(Default::default()));
    if let Some(properties) = properties.as_object_mut() {
        properties.insert(
            name.to_string(),
            serde_json::json!({"type": "string", "description": description}),
        );
    }
}

fn declare_reference_handles(schema: &mut schemars::Schema) {
    declare_omittable_string_property(
        schema,
        "from",
        "`sym:<from_file>#<from_symbol>` handle of the enclosing symbol (`@<line_start>` when \
         that symbol is one of several same-named definitions in the file); omitted at file \
         scope.",
    );
}

fn declare_chunk_handle(schema: &mut schemars::Schema) {
    declare_omittable_string_property(
        schema,
        "handle",
        "`chunk:<file_path>:<start_line>-<end_line>` handle of this chunk; omitted when the \
         path or line range cannot form a valid handle.",
    );
}

fn declare_file_handle(schema: &mut schemars::Schema) {
    declare_omittable_string_property(
        schema,
        "handle",
        "`file:<path>` handle of this file; omitted when the path cannot form a valid handle.",
    );
}

/// Where a definition can be named from. Coarser than any one language's
/// rules; `Module` covers Rust private items (defining module and its
/// descendants), `File` covers C/C++ internal linkage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Visibility {
    Public,
    Private,
    Protected,
    Crate,
    Module,
    File,
}

str_enum!(Visibility {
    Public => "public",
    Private => "private",
    Protected => "protected",
    Crate => "crate",
    Module => "module",
    File => "file",
});

impl Serialize for Symbol {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let handle = self.try_handle().map(|h| h.to_string());
        let emit_qualified = self.qualified_name != self.name;
        let emit_rationale = !self.rationale.is_empty();
        let emit_visibility = self.visibility.is_some();
        let emit_signature = self.signature.is_some();
        let len = 5
            + usize::from(handle.is_some())
            + usize::from(emit_qualified)
            + usize::from(emit_rationale)
            + usize::from(emit_visibility)
            + usize::from(emit_signature)
            + usize::from(self.is_test);
        let mut s = serializer.serialize_struct("Symbol", len)?;
        if let Some(handle) = &handle {
            s.serialize_field("handle", handle)?;
        }
        s.serialize_field("name", &self.name)?;
        if emit_qualified {
            s.serialize_field("qualified_name", &self.qualified_name)?;
        }
        s.serialize_field("kind", &self.kind)?;
        s.serialize_field("file_path", &self.file_path)?;
        s.serialize_field("line_start", &self.line_start)?;
        s.serialize_field("line_end", &self.line_end)?;
        if emit_rationale {
            s.serialize_field("rationale", &self.rationale)?;
        }
        if emit_visibility {
            s.serialize_field("visibility", &self.visibility)?;
        }
        if emit_signature {
            s.serialize_field("signature", &self.signature)?;
        }
        if self.is_test {
            s.serialize_field("is_test", &self.is_test)?;
        }
        s.end()
    }
}

impl<'de> Deserialize<'de> for Symbol {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            name: String,
            #[serde(default)]
            qualified_name: Option<String>,
            kind: SymbolKind,
            file_path: String,
            line_start: u32,
            line_end: u32,
            #[serde(default)]
            col_start: u32,
            #[serde(default)]
            col_end: u32,
            #[serde(default)]
            rationale: Vec<RationaleEntry>,
            #[serde(default)]
            visibility: Option<Visibility>,
            #[serde(default)]
            signature: Option<CallableSignature>,
            #[serde(default)]
            is_test: bool,
            handle: Option<String>,
        }
        let w = Wire::deserialize(deserializer)?;
        let qualified_name = w.qualified_name.unwrap_or_else(|| w.name.clone());
        let effective_qualified = if qualified_name.is_empty() {
            w.name.as_str()
        } else {
            qualified_name.as_str()
        };
        let matching_handle = w.handle.as_deref().and_then(Handle::parse).filter(|h| {
            matches!(
                h,
                Handle::Symbol {
                    path,
                    qualified,
                    line,
                } if path == &w.file_path
                    && qualified == effective_qualified
                    && line.is_none_or(|l| l == w.line_start)
            )
        });
        let overloaded = matches!(matching_handle, Some(Handle::Symbol { line: Some(_), .. }));
        let same_line_overload = matching_handle.is_none();
        Ok(Symbol {
            qualified_name,
            name: w.name,
            kind: w.kind,
            file_path: w.file_path,
            line_start: w.line_start,
            line_end: w.line_end,
            col_start: w.col_start,
            col_end: w.col_end,
            rationale: w.rationale,
            visibility: w.visibility,
            signature: w.signature,
            is_test: w.is_test,
            overloaded,
            same_line_overload,
        })
    }
}

/// Marker class for a rationale comment. Lower-case JSON for stable
/// agent-facing strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum RationaleKind {
    Why,
    Note,
    Important,
    Fixme,
    Hack,
    Xxx,
    Todo,
}

impl RationaleKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            RationaleKind::Why => "why",
            RationaleKind::Note => "note",
            RationaleKind::Important => "important",
            RationaleKind::Fixme => "fixme",
            RationaleKind::Hack => "hack",
            RationaleKind::Xxx => "xxx",
            RationaleKind::Todo => "todo",
        }
    }

    /// Recognize a marker keyword (case-insensitive). The trailing colon is
    /// not part of the input; callers split it off before calling.
    pub fn from_marker(marker: &str) -> Option<Self> {
        match marker.to_ascii_uppercase().as_str() {
            "WHY" => Some(RationaleKind::Why),
            "NOTE" => Some(RationaleKind::Note),
            "IMPORTANT" => Some(RationaleKind::Important),
            "FIXME" => Some(RationaleKind::Fixme),
            "HACK" => Some(RationaleKind::Hack),
            "XXX" => Some(RationaleKind::Xxx),
            "TODO" => Some(RationaleKind::Todo),
            _ => None,
        }
    }
}

/// A single rationale comment attached to a symbol. `text` has the marker
/// stripped and is trimmed; `line_start`/`line_end` are the comment's
/// span in the source file (1-based, matching `Symbol`'s convention).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RationaleEntry {
    pub kind: RationaleKind,
    pub text: String,
    pub line_start: u32,
    pub line_end: u32,
}

/// A trust-boundary tag attached to a file (or aggregated to a feature). One
/// tag per kind of capability the file actually exercises through its imports
/// or calls. Used by `assess_risk` to add a security-shaped term to the score
/// (a file talking to the network + reading secrets is meaningfully more
/// risky than one that only touches strings).
///
/// Derivation is heuristic: a per-language rule table maps known module/symbol
/// names to tags (e.g. Rust `reqwest::*` → [Network, ExternalApi]; PHP `exec`
/// → [ProcessExec]). False positives are possible (a file that imports
/// `reqwest` but only uses its types, not its client). For the risk signal,
/// boundary count is more important than perfect attribution.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "kebab-case")]
pub enum TrustBoundary {
    /// Crosses the network (HTTP clients, raw sockets, gRPC, etc.).
    Network,
    /// Reads or writes the filesystem beyond compile-time embedded data.
    Filesystem,
    /// Spawns or controls processes (exec, fork, child_process, popen, system).
    ProcessExec,
    /// Reads environment variables, credentials, secret stores, or interacts
    /// with cryptography primitives.
    Secrets,
    /// Talks to a database (SQL drivers, ORMs, key-value stores with auth).
    Database,
    /// Accepts user-controlled input directly (CLI argv, HTTP request bodies,
    /// stdin parsers).
    UserInput,
    /// Calls a third-party external API, such as the AWS SDK, Stripe, or an
    /// OpenAI client. A more specific Network signal.
    ExternalApi,
    /// Performs serialization that crosses a trust boundary (XML, YAML
    /// loaders, pickle, deserialization of untrusted input).
    Serialization,
    /// Hand-rolled authentication / authorization paths (token validators,
    /// permission checks).
    Auth,
    /// Concurrency primitives that historically host data races (locks,
    /// atomics with non-trivial protocol, channels).
    Concurrency,
}

str_enum!(TrustBoundary {
    Network => "network",
    Filesystem => "filesystem",
    ProcessExec => "process-exec",
    Secrets => "secrets",
    Database => "database",
    UserInput => "user-input",
    ExternalApi => "external-api",
    Serialization => "serialization",
    Auth => "auth",
    Concurrency => "concurrency",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    Import,
    Include,
    Call,
    /// A Rust macro invocation, resolved in the macro namespace.
    MacroCall,
    /// A function used as a value, without evidence that it runs.
    FunctionValue,
    /// A module- or package-level constant, static, variable, or function
    /// used as a value, without evidence that it runs.
    #[serde(alias = "valueuse")]
    ValueUse,
    Instantiation,
    Inheritance,
    #[serde(alias = "traituse")]
    TraitUse,
    #[serde(alias = "typehint")]
    TypeHint,
    /// Framework routing edge: a route declaration bound to its handler
    /// method (e.g. Laravel `Route::get('/x', [Ctrl::class, 'show'])`).
    /// Synthesized by the feature mapper, not the tree-sitter parser, so
    /// `impact_analysis`/`find_references` traverse routing.
    #[serde(alias = "routehandler")]
    RouteHandler,
    /// The binding an import introduces, as opposed to the module it names:
    /// `import Foo from './foo.js'` records `./foo.js` as an `Import` and
    /// `Foo` as an `ImportBinding`. Kept distinct so file-level dependency
    /// listings keep showing modules while symbol lookups can still reach a
    /// file that imports a symbol and only uses it in a form no call or
    /// instantiation pattern captures.
    #[serde(alias = "importbinding")]
    ImportBinding,
}

str_enum!(ReferenceKind {
    Import => "import",
    Include => "include",
    Call => "call",
    MacroCall => "macro_call",
    FunctionValue => "function_value",
    ValueUse => "value_use",
    Instantiation => "instantiation",
    Inheritance => "inheritance",
    TraitUse => "trait_use",
    TypeHint => "type_hint",
    RouteHandler => "route_handler",
    ImportBinding => "import_binding",
});

/// The `Reference::macro_mask` value of a Blood reference whose bare spelling
/// names no definition: a method called on a value, or a name the enclosing
/// function binds as a local. Nothing binds such a row by name.
pub const BLOOD_UNBOUND_NAME: u16 = 1;

/// The `Reference::macro_mask` value of a JavaScript/TypeScript module
/// specifier loaded by `require(..)` or `import x = require(..)`. Any other
/// is loaded by an `import` or `export .. from`.
pub const JS_REQUIRED: u16 = 1;

/// Wire format is the manual `Serialize` impl below: it adds `from`, the
/// handle computed from `from_file` + `from_symbol`, next to the stored
/// fields; the custom `Deserialize` restores `from_line` and handle omission
/// from `from`.
#[derive(Debug, Clone, PartialEq, Eq, schemars::JsonSchema)]
#[schemars(transform = declare_reference_handles)]
pub struct Reference {
    pub from_file: String,
    pub from_symbol: Option<String>,
    pub to_name: String,
    pub kind: ReferenceKind,
    pub line: u32,
    /// Byte column of the reference. Kept in SQLite but never emitted over
    /// JSON; `line` is what agents navigate by.
    #[serde(skip)]
    pub col: u32,
    /// True for an import directive that loads nothing at module load time:
    /// a Python or JavaScript/TypeScript directive written inside a function,
    /// method, or arrow-function body that is not immediately invoked (the
    /// module is loaded on use), or a TypeScript type-only directive the
    /// compiler erases (`import type`, `export type { .. } from`, a clause of
    /// only `type` specifiers, or a binding's own `type` specifier), or a
    /// Python `TYPE_CHECKING`-guarded directive (see `type_checking`).
    /// Cycle detection drops a file pair whose import edges are all lazy;
    /// dependency listings, impact analysis, and call resolution keep them.
    /// A wrapper invoked where it is written (`(...)()`, `new`, `.call`,
    /// `.apply`, or a `.bind(...)` that is itself called) is load-time.
    /// Always false for other kinds and for languages whose imports,
    /// includes, or `use` aliases resolve at compile time (C, C++, Rust,
    /// PHP, Java, Go, Blood).
    #[serde(default, skip_serializing_if = "is_false")]
    pub lazy: bool,
    /// True for a Python import directive inside the body of
    /// `if TYPE_CHECKING:` or `if typing.TYPE_CHECKING:` (or an `elif` with
    /// that exact condition), which never executes at run time. Such a row is
    /// also `lazy`. Test reachability skips it; cycle detection drops it as a
    /// lazy row; dependency listings and impact analysis keep it. Stored as
    /// `refs.lazy = 2`; never sent over JSON.
    #[serde(skip)]
    pub type_checking: bool,
    /// True when the reference is made from test code: the enclosing
    /// definition (`from_symbol`) is a test symbol, or `from_file` is a test
    /// file. Derived at read time from the stored file and symbol flags,
    /// never stored on the reference row. Omitted from JSON when false, so a
    /// row without it is a product caller.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_test: bool,
    /// `sym:` handle of the definition this reference resolves to when the spelling is qualified, the definition is in the same file, or the caller file imports the definition or references its owning type; omitted otherwise, including when resolution was capped. Filled by the graph layer, never stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub to: Option<String>,
    /// `line_start` of the enclosing definition when it is one of several
    /// same-named definitions in `from_file`, so `from` carries `@line`.
    /// Filled by the graph layer, never stored or sent.
    #[serde(skip)]
    pub from_line: Option<u32>,
    /// One bit per bare std expression macro (`assert!`, `vec!`, ...) whose
    /// arguments the reference was read from, on the whole invocation chain;
    /// zero for a reference written outside such arguments. Bit order is
    /// `codesage_parser::references::rust_std_expression_macro_names`. Stored
    /// in `refs.macro_mask`, never sent.
    ///
    /// A Blood reference uses the column for [`BLOOD_UNBOUND_NAME`], and a
    /// JavaScript/TypeScript one for [`JS_REQUIRED`].
    #[serde(skip)]
    pub macro_mask: u16,
}

impl Reference {
    /// Sentinel value for [`Self::from_line`] indicating that the enclosing
    /// caller shares its `(file, qualified_name, line_start)` with another
    /// definition, so [`Self::from_handle`] must return `None` rather than emit
    /// an ambiguous `@line` handle (source lines are 1-based).
    pub const AMBIGUOUS_FROM_LINE: u32 = 0;

    /// `sym:<from_file>#<from_symbol>`, the enclosing symbol; `None` at file
    /// scope, when the path/symbol cannot form a valid handle, or when
    /// `from_line` marks a same-line overload collision. Carries `@<line_start>`
    /// when `from_line` is set to a 1-based line.
    pub fn from_handle(&self) -> Option<Handle> {
        if self.from_line == Some(Self::AMBIGUOUS_FROM_LINE) {
            return None;
        }
        self.from_symbol
            .as_deref()
            .and_then(|q| Handle::try_symbol(self.from_file.as_str(), q, self.from_line))
    }
}

impl Serialize for Reference {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let from = self.from_handle().map(|h| h.to_string());
        let to = self.to.as_deref().filter(|h| Handle::parse(h).is_some());
        let len = 5
            + usize::from(from.is_some())
            + usize::from(to.is_some())
            + usize::from(self.lazy)
            + usize::from(self.is_test);
        let mut s = serializer.serialize_struct("Reference", len)?;
        s.serialize_field("from_file", &self.from_file)?;
        s.serialize_field("from_symbol", &self.from_symbol)?;
        if let Some(from) = &from {
            s.serialize_field("from", from)?;
        }
        s.serialize_field("to_name", &self.to_name)?;
        if let Some(to) = to {
            s.serialize_field("to", to)?;
        }
        s.serialize_field("kind", &self.kind)?;
        s.serialize_field("line", &self.line)?;
        if self.lazy {
            s.serialize_field("lazy", &self.lazy)?;
        }
        if self.is_test {
            s.serialize_field("is_test", &self.is_test)?;
        }
        s.end()
    }
}

impl<'de> Deserialize<'de> for Reference {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            from_file: String,
            from_symbol: Option<String>,
            from: Option<String>,
            to_name: String,
            kind: ReferenceKind,
            line: u32,
            #[serde(default)]
            lazy: bool,
            #[serde(default)]
            is_test: bool,
            #[serde(default)]
            to: Option<String>,
        }
        let w = Wire::deserialize(deserializer)?;
        let from_line = if let Some(from_symbol) = w.from_symbol.as_deref() {
            match w.from.as_deref().and_then(Handle::parse) {
                Some(Handle::Symbol {
                    path,
                    qualified,
                    line: Some(line),
                }) if path == w.from_file
                    && qualified == from_symbol
                    && line != Self::AMBIGUOUS_FROM_LINE
                    && line <= w.line =>
                {
                    Some(line)
                }
                Some(Handle::Symbol {
                    path,
                    qualified,
                    line: None,
                }) if path == w.from_file && qualified == from_symbol => None,
                _ => Some(Self::AMBIGUOUS_FROM_LINE),
            }
        } else {
            None
        };
        Ok(Reference {
            from_file: w.from_file,
            from_symbol: w.from_symbol,
            to_name: w.to_name,
            kind: w.kind,
            line: w.line,
            col: 0,
            lazy: w.lazy,
            type_checking: false,
            is_test: w.is_test,
            to: w.to,
            from_line,
            macro_mask: 0,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FindSymbolRequest {
    pub name: String,
    pub kind: Option<SymbolKind>,
}

/// One near-clone of a queried function, scored by MinHash Jaccard similarity
/// over AST structure. Returned by `find_similar`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SimilarSymbol {
    pub name: String,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub kind: String,
    /// Estimated Jaccard similarity in [0, 1]; 1.0 is a structurally identical
    /// body (identifiers and literals are ignored).
    pub jaccard: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FindReferencesRequest {
    pub symbol_name: String,
    pub kind: Option<ReferenceKind>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DependencyEntry {
    /// `file:<file_path>`. Omitted when the path is not repository-relative.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    pub file_path: String,
    #[serde(default)]
    pub found: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Resolved internal file handles imported from product code.
    pub imports: Vec<String>,
    /// Resolved internal file handles imported only from test code.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub test_imports: Vec<String>,
    #[serde(default)]
    pub externals: ExternalDependencies,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unresolved_imports: Vec<UnresolvedImport>,
    /// Number of import spellings proven to refer only to this file.
    #[serde(default)]
    pub intra_file_imports: usize,
    /// Original indexed spellings, available at full detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_imports: Option<RawDependencyImports>,
    pub imported_by: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RawDependencyImports {
    pub imports: Vec<String>,
    pub test_imports: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExternalDependencies {
    /// Counts are distinct indexed import spellings, not installed packages.
    pub imports: usize,
    pub test_imports: usize,
    pub packages_total: usize,
    /// At most five packages, ordered by total import count then package name.
    pub top_packages: Vec<ExternalDependencyPackage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExternalDependencyPackage {
    pub package: String,
    pub imports: usize,
    pub test_imports: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UnresolvedImport {
    pub target: String,
    pub is_test: bool,
    /// Multiple candidates are evidence, not resolved dependency edges.
    pub candidates: Vec<String>,
    pub reason: String,
}

/// What a repository contains that indexing will not see.
///
/// Answers "what didn't I index", which neither `IndexStats` counter does:
/// `files_skipped` counts files unchanged since the last pass (freshness, not
/// coverage), and `files_failed` counts parse errors on files that were at
/// least recognized. Files whose extension maps to no supported language are
/// dropped at discovery and never reach either counter, so the largest
/// coverage gap is the one nothing reports.
#[derive(Debug, Default, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CoverageSurvey {
    /// Files that WOULD be indexed, per language.
    pub covered_by_language: std::collections::BTreeMap<String, usize>,
    /// Files skipped because no supported language matched, per extension.
    /// Extensionless files are keyed as `<none>`.
    pub uncovered_by_extension: std::collections::BTreeMap<String, usize>,
    /// Files matching a configured exclude pattern. Deliberate, not a gap.
    pub excluded: usize,
    /// Recognized language, but over the indexer's size cap.
    pub oversized: usize,
    /// Recognized language, but the indexer could not open the file.
    pub unreadable: usize,
    /// Non-excluded files skipped because their path cannot form a valid handle
    /// (for example, non-UTF-8 bytes, control characters, or a literal
    /// backslash on Unix).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub unsupported_paths: usize,
    /// Files in a supported language that gitignore hides from indexing.
    /// Usually intentional; the most common answer to "why isn't this indexed".
    pub gitignored_source: usize,
    /// Directories the walk could not traverse. Non-zero means the numbers
    /// below describe an incomplete tree.
    pub walk_errors: usize,
    pub covered_total: usize,
    pub uncovered_total: usize,
}

impl CoverageSurvey {
    /// Share of walked, non-excluded files that indexing can see, 0.0..=1.0.
    /// Includes non-excluded `unsupported_paths` in the denominator so skipped
    /// filenames reduce reported coverage. Returns 1.0 for an empty repo rather
    /// than dividing by zero.
    pub fn covered_fraction(&self) -> f64 {
        let total = self.covered_total + self.uncovered_total + self.unsupported_paths;
        if total == 0 {
            return 1.0;
        }
        self.covered_total as f64 / total as f64
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IndexStats {
    pub files_indexed: usize,
    pub files_skipped: usize,
    #[serde(default)]
    pub files_failed: usize,
    /// Repo-relative paths behind `files_failed`, so a persistent failure
    /// can be named in the summary instead of leaving the operator to
    /// grep the log.
    #[serde(default)]
    pub failed_paths: Vec<String>,
    /// Files indexed from a tree containing `ERROR` / `MISSING` nodes.
    /// Counted inside `files_indexed`, never in `files_failed`: symbols
    /// outside the damaged regions were extracted and stored.
    #[serde(default)]
    pub files_degraded: usize,
    /// Degraded files written by this pass, keyed by parser language. An empty
    /// map on an older producer does not establish zero degraded files.
    #[serde(default)]
    pub files_degraded_by_language: std::collections::BTreeMap<String, usize>,
    pub files_removed: usize,
    pub symbols_found: usize,
    pub references_found: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Chunk {
    pub text: String,
    pub start_line: u32,
    pub end_line: u32,
    pub start_byte: usize,
    pub end_byte: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchRequest {
    pub query: String,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
    pub languages: Option<Vec<Language>>,
    pub paths: Option<Vec<String>>,
    /// When true, truncate the page at the relevance cliff (largest relative
    /// score drop that rounds to 20% or more) instead of returning exactly
    /// `limit` rows.
    /// Only applies when the cliff is sharp enough to rate `confidence: high`;
    /// a flat ranking still returns the full page.
    #[serde(default)]
    pub adaptive_limit: bool,
    /// Include score provenance and per-stage explanations without changing ranking.
    #[serde(default)]
    pub explain: bool,
    /// When true, and `offset` is 0 with `limit` in 10..20, rank as for limit 20
    /// and return deduplicated files from rows after `limit` up to place 20 in
    /// `SearchResults::more_files`. Ignored when the reranker runs on CPU.
    #[serde(default)]
    pub name_more_files: bool,
}

/// Ranking-flatness signal on a `search` page. `High` means the returned
/// scores have a sharp relative drop (one that rounds to 20% or more)
/// somewhere on the page, so the rows above it stand out from the rest;
/// `Low` means the scores are flat and the page is a starting point rather
/// than a ranked answer.
///
/// This is a property of the score distribution only. It is not evidence that
/// the answer exists in the corpus: ripwire measured a similar signal at
/// AUROC ~0.5 for answerability, i.e. no better than chance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SearchConfidence {
    High,
    Low,
}

/// Numeric evidence captured before retrieval or reranking overwrites its inputs.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchScoreSignals {
    /// One-based rank in the bounded dense candidate list, after request filters.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub dense_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub dense_score: Option<f32>,
    /// One-based rank in the filtered BM25 candidate list.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub bm25_rank: Option<usize>,
    /// SQLite FTS5's raw BM25 value (lower is better).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub bm25_score: Option<f32>,
    /// Reciprocal-rank fusion score before rescaling onto the dense score span.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub fused_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reranker_raw: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reranker_normalized: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reranker_weight: Option<f32>,
}

/// One observed score transition. A missing `before` marks candidate admission.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchTrace {
    pub stage: String,
    pub before: Option<f32>,
    pub after: f32,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub signals: Option<SearchScoreSignals>,
}

/// Wire format is the manual `Serialize` impl below, which adds the computed
/// `chunk:` `handle`; the derived `Deserialize` ignores it.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[schemars(transform = declare_chunk_handle)]
pub struct SearchResult {
    pub file_path: String,
    pub language: Language,
    pub content: String,
    pub start_line: u32,
    pub end_line: u32,
    pub score: f32,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub symbols: Vec<SymbolSummary>,
    /// Present only when search explanation was requested.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub trace: Option<Vec<SearchTrace>>,
}

impl SearchResult {
    /// `chunk:<file_path>:<start_line>-<end_line>`.
    pub fn handle(&self) -> Handle {
        Handle::chunk(self.file_path.as_str(), self.start_line, self.end_line)
    }

    /// Validated counterpart to [`SearchResult::handle`]; `None` when
    /// `file_path` fails [`Handle::is_valid_path`] or `start_line > end_line`.
    pub fn try_handle(&self) -> Option<Handle> {
        Handle::try_chunk(self.file_path.as_str(), self.start_line, self.end_line)
    }
}

impl Serialize for SearchResult {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let handle = self.try_handle().map(|h| h.to_string());
        let emit_symbols = !self.symbols.is_empty();
        let mut s = serializer.serialize_struct(
            "SearchResult",
            6 + usize::from(handle.is_some())
                + usize::from(emit_symbols)
                + usize::from(self.trace.is_some()),
        )?;
        if let Some(handle) = &handle {
            s.serialize_field("handle", handle)?;
        }
        s.serialize_field("file_path", &self.file_path)?;
        s.serialize_field("language", &self.language)?;
        s.serialize_field("content", &self.content)?;
        s.serialize_field("start_line", &self.start_line)?;
        s.serialize_field("end_line", &self.end_line)?;
        s.serialize_field("score", &self.score)?;
        if emit_symbols {
            s.serialize_field("symbols", &self.symbols)?;
        }
        if let Some(trace) = &self.trace {
            s.serialize_field("trace", trace)?;
        }
        s.end()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SymbolSummary {
    pub name: String,
    pub qualified_name: String,
    pub kind: SymbolKind,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SemanticIndexStats {
    pub files_processed: usize,
    pub files_skipped: usize,
    #[serde(default)]
    pub files_failed: usize,
    /// Repo-relative paths behind `files_failed`, so a persistent failure
    /// can be found without a debug log.
    #[serde(default)]
    pub failed_paths: Vec<String>,
    pub files_removed: usize,
    /// Chunks written for the processed files, embedded or reused.
    pub chunks_created: usize,
    /// Chunks whose text already had a vector in the index, so no model call
    /// was made for them. `chunks_created - chunks_reused` is the number of
    /// texts actually embedded this pass.
    #[serde(default)]
    pub chunks_reused: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FileCategory {
    Source,
    Test,
    Config,
}

impl FileCategory {
    pub fn classify(path: &str) -> Self {
        let lower_owned = path.to_lowercase();
        let lower = lower_owned
            .strip_prefix("./")
            .unwrap_or(lower_owned.as_str());
        let has_dir = |seg: &str| {
            lower.contains(&format!("/{seg}/")) || lower.starts_with(&format!("{seg}/"))
        };
        if has_dir("test")
            || has_dir("tests")
            || has_dir("__tests__")
            || has_dir("spec")
            || lower.ends_with(".test.ts")
            || lower.ends_with(".test.tsx")
            || lower.ends_with(".test.js")
            || lower.ends_with(".test.jsx")
            || lower.ends_with(".test.mjs")
            || lower.ends_with(".test.cjs")
            || lower.ends_with(".spec.ts")
            || lower.ends_with(".spec.tsx")
            || lower.ends_with(".spec.js")
            || lower.ends_with(".spec.jsx")
            || lower.ends_with(".spec.mjs")
            || lower.ends_with(".spec.cjs")
            // Case-sensitive Test/Tests avoids treating Latest.java or Manifests.java as tests.
            || path.ends_with("Test.php")
            || path.ends_with("Test.java")
            || path.ends_with("Tests.java")
            || lower.ends_with("_test.py")
            || lower.ends_with("_test.go")
            || lower.ends_with("_tests.blood")
            || lower.ends_with(".phpt")
        {
            return FileCategory::Test;
        }
        let basename = lower.rsplit('/').next().unwrap_or(lower);
        if basename.starts_with("test_") {
            return FileCategory::Test;
        }
        if basename.ends_with(".toml")
            || basename.ends_with(".yaml")
            || basename.ends_with(".yml")
            || basename.ends_with(".json")
            || basename.ends_with(".ini")
            || basename.ends_with(".env")
            || basename == ".env"
            || basename.ends_with(".conf")
        {
            return FileCategory::Config;
        }
        FileCategory::Source
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ImpactTarget {
    Symbol { name: String },
    File { path: String },
}

impl ImpactTarget {
    /// Build from a user-supplied hint. `is_file=Some(true|false)` honors the explicit flag;
    /// `None` falls back to a conservative path heuristic. Dotted method symbols are common
    /// in Python/Go/JS, so a bare `.` is not enough to classify a target as a file.
    /// Callers with a CLI-style bool flag should pass `Some(true)` only when the user set it,
    /// else `None` (so an unset-false doesn't force a Symbol classification).
    /// A handle names its own kind, so it outranks both the flag and the
    /// heuristic: `sym:crates/g/src/a.rs#f` carries slashes and would read as
    /// a path. `file:` unwraps to the path the resolver takes as written.
    /// `dir:`, `chunk:`, and `feat_` stay verbatim so the resolver reads
    /// their kind and the tool refuses them as a parameter error; unwrapping
    /// a directory to its path would turn that refusal into a not-found on a
    /// path that was never a file.
    pub fn from_hint(target: String, is_file: Option<bool>) -> Self {
        if let Some(handle) = Handle::parse(&target) {
            return match handle {
                Handle::Symbol { .. } | Handle::Feature { .. } => {
                    ImpactTarget::Symbol { name: target }
                }
                Handle::File { path } => ImpactTarget::File { path },
                Handle::Dir { .. } | Handle::Chunk { .. } => ImpactTarget::File { path: target },
            };
        }
        let looks_like_file = is_file.unwrap_or_else(|| looks_like_file_target(&target));
        if looks_like_file {
            ImpactTarget::File { path: target }
        } else {
            ImpactTarget::Symbol { name: target }
        }
    }
}

fn looks_like_file_target(target: &str) -> bool {
    if target.contains('/') {
        return true;
    }

    let Some((_, ext)) = target.rsplit_once('.') else {
        return false;
    };
    let ext = ext.to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "c" | "cc"
            | "cpp"
            | "cxx"
            | "h"
            | "hh"
            | "hpp"
            | "hxx"
            | "java"
            | "go"
            | "js"
            | "jsx"
            | "mts"
            | "mjs"
            | "cjs"
            | "cts"
            | "ts"
            | "tsx"
            | "php"
            | "py"
            | "rs"
            | "blood"
            | "toml"
            | "json"
            | "yaml"
            | "yml"
            | "ini"
            | "conf"
            | "env"
            | "md"
    )
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImpactRequest {
    pub target: ImpactTarget,
    #[serde(default = "default_impact_depth")]
    pub depth: usize,
    #[serde(default)]
    pub source_only: bool,
}

fn default_impact_depth() -> usize {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImpactReason {
    pub via_symbol: String,
    pub kind: ReferenceKind,
    pub line: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImpactEntry {
    /// `file:<file_path>`. Omitted when the path is not repository-relative.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    pub file_path: String,
    pub distance: u32,
    pub category: FileCategory,
    pub reasons: Vec<ImpactReason>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExportRequest {
    pub query: Option<String>,
    pub symbol: Option<String>,
    #[serde(default = "default_export_limit")]
    pub limit: usize,
    #[serde(default)]
    pub include_callers: bool,
    #[serde(default)]
    pub include_callees: bool,
}

impl ExportRequest {
    /// Build from a user-supplied target + is_symbol toggle. Centralizes the
    /// "exactly one of query/symbol" invariant so CLI and MCP can't drift.
    pub fn from_target(
        target: String,
        is_symbol: bool,
        limit: usize,
        include_callers: bool,
        include_callees: bool,
    ) -> Self {
        // A `sym:` handle names a definition outright; embedding it as a
        // search query would answer a question nobody asked.
        let is_symbol = is_symbol || matches!(Handle::parse(&target), Some(Handle::Symbol { .. }));
        if is_symbol {
            Self {
                query: None,
                symbol: Some(target),
                limit,
                include_callers,
                include_callees,
            }
        } else {
            Self {
                query: Some(target),
                symbol: None,
                limit,
                include_callers,
                include_callees,
            }
        }
    }
}

fn default_export_limit() -> usize {
    5
}

fn default_found() -> bool {
    true
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContextBundle {
    /// True when caller/callee expansion omitted evidence at a resolution bound.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bounded: bool,
    /// False when the requested target (symbol or feature_id) does not
    /// exist in the index; the bundle is empty in that case.
    #[serde(default = "default_found")]
    pub found: bool,
    pub target_description: String,
    pub primary: Vec<SearchResult>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub related: Vec<SearchResult>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub symbol_definitions: Vec<Symbol>,
}

/// One co-changing file pair, ranked by exponentially-decayed weight.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CoChangeEntry {
    /// `file:<file>`. Omitted when the path is not repository-relative.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    pub file: String,
    /// Raw decayed co-change weight. `find_coupling` ranks by this value
    /// halved when the pair is not `recurring`, so a recurring pair outranks
    /// a one-off mass commit of equal weight; the reported value is the raw
    /// one.
    pub weight: f64,
    pub count: u32,
    pub last_observed_at: Option<i64>,
    /// Number of distinct 90-day windows (fixed calendar grid from the unix
    /// epoch) in which the pair co-changed. Informational: two commits
    /// seconds apart can straddle a grid boundary and read 2, so
    /// `recurring` is decided by `span_days` instead. Identical under
    /// `--full` and `--incremental`. Reads 1 on rows indexed before the field
    /// existed (rerun `codesage git-index --full` to populate).
    #[serde(default = "default_recurrence")]
    pub recurrence: u32,
    /// Days between the pair's oldest and newest shared commit. 0 when the
    /// shared commits fall inside one day, and 0 with `span_known: false` on
    /// rows indexed before the field existed: incremental passes leave such
    /// rows unbaselined, so only `codesage git-index --full` populates it.
    #[serde(default)]
    pub span_days: u32,
    /// False when the pair was indexed before recurrence tracking and no
    /// `--full` pass has baselined it yet; `span_days` and `recurring` then
    /// carry no information (a `note` says so). Absent on older payloads,
    /// which read true.
    #[serde(default = "default_span_known")]
    pub span_known: bool,
    /// DEPRECATED, still emitted: read `p_cochange`. The name
    /// collides with `search`'s `confidence`, which reports ranking flatness,
    /// not a probability.
    #[serde(default)]
    pub confidence: f32,
    /// DEPRECATED, still emitted: read `p_reverse`.
    #[serde(default)]
    pub reverse_confidence: f32,
    /// P(`file` changes | the queried file changes): `count` divided by the
    /// queried file's total commits. 0.0 when that total is unknown. A lower
    /// bound: commits touching more than 30 files contribute no pair
    /// evidence but do count in the denominator.
    #[serde(default)]
    pub p_cochange: f32,
    /// P(the queried file changes | `file` changes): `count` divided by
    /// `file`'s total commits. 0.0 when that total is unknown. Same lower
    /// bound as `p_cochange`.
    #[serde(default)]
    pub p_reverse: f32,
    /// `span_days >= 30`: the pair kept co-changing over at least a month
    /// rather than in one commit or a short burst. False on rows indexed
    /// before `span_days` existed.
    #[serde(default)]
    pub recurring: bool,
}

fn default_recurrence() -> u32 {
    1
}

fn default_span_known() -> bool {
    true
}

/// Result envelope for `find_coupling`. Wraps the ranked list with enough
/// context for an agent to tell apart the three empty-result causes:
///
/// - file never indexed (not tracked, or no commits yet): `file_indexed=false`
/// - file has history but no co-change pair above the min-count threshold:
///   `file_indexed=true, file_commits>0, coupled=[]`, note explains
/// - file-path shape doesn't match the index (wrong case, leading slash,
///   etc.): typically `file_indexed=false` with a note suggesting the caller
///   verify the path
///
/// Non-empty `coupled` responses still include the indexed-state fields so an
/// agent can distinguish a thin result (`coupled.len() < limit`) from a full
/// one.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CouplingReport {
    /// False when the requested file does not exist in the git-history
    /// index (mirrors `file_indexed`; structured replacement for
    /// substring-matching the `note` prose).
    #[serde(default = "default_found")]
    pub found: bool,
    pub coupled: Vec<CoChangeEntry>,
    /// True when the file has at least one row in `git_files`.
    pub file_indexed: bool,
    /// Total commits tracked for the file. 0 when not indexed.
    pub file_commits: u32,
    /// Human-readable hint when `coupled` is empty; when any returned pair has
    /// `span_known: false` (indexed before recurrence tracking, run
    /// `codesage git-index --full`); or when no returned pair is `recurring`
    /// (the indexed history is too short to observe recurrence, or the
    /// coupling is short-burst evidence). `None` otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// One symbol inside a file that contributes to its risk score, ranked by
/// the heuristic `ln(1 + line_count) + ref_count + (in_cycle ? 1.0 : 0.0)`.
/// `ref_count` is the import-aware resolved product-caller count, not a name
/// match: a same-named definition in another file lends no callers here, and
/// test callsites never count. It is a lower bound of the true
/// caller set: a spelling the resolver cannot tie to this definition is
/// dropped, and Rust `extern_crate::item` spellings from other workspace
/// crates do not resolve yet, so a library symbol called mostly from other
/// crates reads low.
/// The `why` string is a one-line human-readable explanation the agent can
/// quote in a PR description (e.g. `"hot: 142 lines, 38 refs, in 7-file cycle"`).
/// Capped at five entries per file in the producing pipeline so a heavy file
/// doesn't drown the response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TopSymbol {
    pub name: String,
    pub line: u32,
    /// Lowercase symbol kind ("function", "class", "struct", …). Kept as a
    /// raw string rather than the typed `SymbolKind` enum so consumers can
    /// pattern-match on it without depending on the protocol enum.
    pub kind: String,
    pub why: String,
    /// Several definitions in this same file answer to this short name and at
    /// least one counted callsite resolves to more than one of them
    /// (overloads, same-named methods on different impls, a `#[cfg(test)]`
    /// twin called from product code). The count then covers that set, not
    /// this definition alone. Cross-file name collisions are resolved away and
    /// never set this.
    #[serde(default, skip_serializing_if = "is_false")]
    pub shared: bool,
    /// Resolution never reached this row: the per-file cap (symbols, rows, or
    /// wall clock) or the shared multi-file `assess_risk`
    /// request budget ran out first, or this name's own row count exceeded
    /// what was left of the row budget. The count is then the name-based
    /// upper bound rather than a resolved caller count.
    #[serde(default, skip_serializing_if = "is_false")]
    pub bounded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AuthorConcentration {
    pub author_count: usize,
    pub dominant_share: f64,
    pub effective_authors: f64,
    pub bus_factor: usize,
    pub half_life_days: u32,
    pub history_days: u32,
    pub as_of: i64,
}

/// Risk decomposition for a file. Score is the weighted sum; components let the agent
/// see WHY a file is risky, not just the magnitude.
///
/// The engine always fills every field. What reaches the wire depends on
/// [`RiskAssessment::verbose`]: the per-signal scalars (`churn_score` through
/// `cycle_size`) and `top_coupled` are emitted only when it is true. The CLI
/// keeps it true; the MCP tools clear it unless the caller passed
/// `verbose: true`, because agents branch on `score`, `notes`,
/// `trust_boundaries`, and `top_symbols` and the rest was measured at ~48% of
/// a multi-file `assess_risk` payload. `cycle_files` is NOT gated: the `notes[]`
/// cycle lines name its members, and the staleness scan discovers those
/// members only through the serialized field. `Serialize` is hand-written
/// below to apply the switch; the `#[serde]` attributes here drive
/// `Deserialize` and the `JsonSchema` derive.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[schemars(transform = declare_file_handle)]
pub struct RiskAssessment {
    /// Informational commit-author concentration; does not affect `score`.
    /// Identities are normalized emails, falling back to names, not verified people.
    /// Bus factor counts the fewest identities covering at least half the decayed commits.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub author_concentration: Option<AuthorConcentration>,
    /// False when the requested file does not exist in the structural or
    /// git-history index. A missing path is unknown, not low-risk.
    #[serde(default = "default_found")]
    pub found: bool,
    pub file: String,
    pub score: f64,
    /// True when this file has no `git_files` row, so every history-derived
    /// term of `score` (churn percentile, fix ratio, and coupling pressure,
    /// 0.59 of the composite weight) was never measured. `score` then
    /// carries the structural terms alone and is not a low-risk verdict:
    /// absence of history is absence of evidence. Four situations produce it:
    /// a brand-new file, a path excluded from git indexing, `codesage
    /// git-index` never run, and history that fell outside the indexer's
    /// window. A `notes[]` line names the state. Aggregate `assess_risk`
    /// excludes these files from `max_score` / `mean_score` and lists them
    /// under `unscored_files`. Not gated by `verbose`: it qualifies `score`
    /// itself, so it must reach every caller that reads the score.
    #[serde(default, skip_serializing_if = "is_false")]
    pub unscored: bool,
    /// Wire switch, not a measurement: when false the decomposition scalars
    /// and `top_coupled` are left out of the serialized form. Never
    /// serialized itself, and defaults to false when parsed: a trimmed
    /// payload that claimed `verbose=true` with zeroed scalars would
    /// re-emit fabricated measurements on the next hop.
    #[serde(skip, default)]
    pub verbose: bool,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub churn_score: f64,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub churn_percentile: f64,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub fix_ratio: f64,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub total_commits: u32,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub fix_count: u32,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub dependent_files: u32,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub coupled_files: u32,
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub test_gap: bool,
    /// True when the file participates in a non-trivial import cycle (SCC of
    /// size ≥ 2 in the file-level import graph). Cycle membership is a strong
    /// structural signal that a change here can ripple unexpectedly through
    /// the cycle's other members; included as a 0.10-weighted input to `score`.
    /// Present only when the caller asked for `verbose` output.
    #[serde(default)]
    pub in_cycle: bool,
    /// Number of files in the SCC this file belongs to (including this file).
    /// Zero when `in_cycle` is false. Larger cycles get a larger contribution
    /// to `score`, capped at size 5. Present only when the caller asked for
    /// `verbose` output.
    #[serde(default)]
    pub cycle_size: u32,
    /// Other members of the import cycle (excluding this file), so the agent
    /// can name them in PR descriptions or follow up to assess whether the
    /// cycle should be broken. Empty when `in_cycle` is false. Not gated by
    /// `verbose`: the `notes[]` cycle lines name these files, and the
    /// response staleness scan reaches them only through this field.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub cycle_files: Vec<String>,
    /// Lazy-only import pairs (every directive a function-body or TypeScript
    /// type-only import) with
    /// this file as an endpoint that would close or enlarge an import cycle if
    /// counted as load-time edges, and were therefore excluded from cycle
    /// detection. Emitted only when nonzero, regardless of `verbose`, so an
    /// unaffected assessment serializes byte-identically.
    #[serde(default)]
    pub lazy_edges: u32,
    /// Top co-changers, useful for the agent to know which tests/files to also
    /// touch. Present only when the caller asked for `verbose` output; use
    /// `find_coupling` or `recommend_tests` for the same data on demand.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub top_coupled: Vec<CoChangeEntry>,
    /// Trust-boundary tags derived from this file's imports/includes/calls.
    /// Each tag denotes a capability the file's structural dependencies imply
    /// it exercises (network, filesystem, secrets, process-exec, etc.).
    /// Contributes a `0.10 * min(count/5, 1.0)` term to `score`. Sorted by
    /// enum discriminant; empty when the file matches no boundary rule or
    /// has never been derived (run `codesage index` to populate).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub trust_boundaries: Vec<TrustBoundary>,
    /// Human-readable rationale lines so the agent can quote them in PR descriptions.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub notes: Vec<String>,
    /// Top symbols inside this file ranked by a heuristic that blends symbol
    /// length, reference count, and cycle membership. Answers the agent
    /// follow-up "the file scored high; which symbols inside it drive that?"
    /// in one round-trip. Capped at 5. Empty when the file has no indexed
    /// symbols (text files, generated files, files not yet indexed), and then
    /// omitted from JSON so older agents see no schema churn.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub top_symbols: Vec<TopSymbol>,
}

impl RiskAssessment {
    /// Flip the wire verbosity switch; see the struct docs for what it hides.
    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = verbose;
    }
}

impl Serialize for RiskAssessment {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let emit_cycle_files = !self.cycle_files.is_empty();
        let emit_top_coupled = self.verbose && !self.top_coupled.is_empty();
        let emit_trust = !self.trust_boundaries.is_empty();
        let emit_notes = !self.notes.is_empty();
        let emit_top_symbols = !self.top_symbols.is_empty();
        let emit_lazy_edges = self.lazy_edges > 0;
        let len = 3
            + usize::from(self.author_concentration.is_some())
            + usize::from(self.unscored)
            + if self.verbose { 10 } else { 0 }
            + usize::from(emit_cycle_files)
            + usize::from(emit_lazy_edges)
            + usize::from(emit_top_coupled)
            + usize::from(emit_trust)
            + usize::from(emit_notes)
            + usize::from(emit_top_symbols);
        let handle = Handle::file(self.file.as_str()).map(|h| h.to_string());
        let mut s =
            serializer.serialize_struct("RiskAssessment", len + usize::from(handle.is_some()))?;
        s.serialize_field("found", &self.found)?;
        s.serialize_field("file", &self.file)?;
        if let Some(handle) = &handle {
            s.serialize_field("handle", handle)?;
        }
        s.serialize_field("score", &self.score)?;
        if self.unscored {
            s.serialize_field("unscored", &self.unscored)?;
        }
        if let Some(authors) = &self.author_concentration {
            s.serialize_field("author_concentration", authors)?;
        }
        if self.verbose {
            s.serialize_field("churn_score", &self.churn_score)?;
            s.serialize_field("churn_percentile", &self.churn_percentile)?;
            s.serialize_field("fix_ratio", &self.fix_ratio)?;
            s.serialize_field("total_commits", &self.total_commits)?;
            s.serialize_field("fix_count", &self.fix_count)?;
            s.serialize_field("dependent_files", &self.dependent_files)?;
            s.serialize_field("coupled_files", &self.coupled_files)?;
            s.serialize_field("test_gap", &self.test_gap)?;
            s.serialize_field("in_cycle", &self.in_cycle)?;
            s.serialize_field("cycle_size", &self.cycle_size)?;
        }
        if emit_cycle_files {
            s.serialize_field("cycle_files", &self.cycle_files)?;
        }
        if emit_lazy_edges {
            s.serialize_field("lazy_edges", &self.lazy_edges)?;
        }
        if emit_top_coupled {
            s.serialize_field("top_coupled", &self.top_coupled)?;
        }
        if emit_trust {
            s.serialize_field("trust_boundaries", &self.trust_boundaries)?;
        }
        if emit_notes {
            s.serialize_field("notes", &self.notes)?;
        }
        if emit_top_symbols {
            s.serialize_field("top_symbols", &self.top_symbols)?;
        }
        s.end()
    }
}

/// Aggregate risk for a set of files (typically the file list of a patch or PR).
/// Lets an agent ask "how risky is this change?" once instead of making
/// per-file round-trips and aggregating by hand.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RiskDiffAssessment {
    /// True when the caller supplied no files. Empty input is a usage signal,
    /// not a clean low-risk patch.
    #[serde(default, skip_serializing_if = "is_false")]
    pub empty_input: bool,
    /// Per-file decomposition. Same shape as each per-file `assess_risk` entry.
    pub files: Vec<RiskAssessment>,
    /// Highest score among the patch's *scored* files. The signal that should
    /// drive the agent's caution: split the patch, add tests, request review.
    /// Files with no indexed git history are excluded (see `unscored_files`);
    /// 0.0 when `scored_file_count` is 0.
    pub max_score: f64,
    /// Mean score over the patch's *scored* files; `scored_file_count` is the
    /// denominator. 0.0 when nothing in the patch was scored.
    pub mean_score: f64,
    /// File contributing `max_score`. None when the patch is empty or no file
    /// in it was scored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_risk_file: Option<String>,
    /// Patch files whose history signals were never measured
    /// ([`RiskAssessment::unscored`]). They are excluded from `max_score` /
    /// `mean_score`, because averaging their structural-only score reports a
    /// reassuring number for a patch whose riskiest file merely has no
    /// indexed history. They are named here so they stay visible. They remain in
    /// `files` with their structural score, and in the structural rollups
    /// (`test_gap_files`, `wide_blast_files`).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub unscored_files: Vec<String>,
    /// How many files contributed to `max_score` / `mean_score`: the mean's
    /// denominator. `0` means no file in this patch had indexed git history,
    /// so both aggregates are 0.0 by convention rather than measurements.
    /// Read `unscored_files` and run `codesage git-index`.
    #[serde(default)]
    pub scored_file_count: u32,
    /// Files with `test_gap == true`. Adding tests for these closes the most
    /// common reviewer concern.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub test_gap_files: Vec<String>,
    /// Files with `dependent_files >= 10` (depth-2). Wide blast radius.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub wide_blast_files: Vec<String>,
    /// Files with `fix_ratio >= 0.4 && total_commits >= 5`. Historically buggy.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub fix_heavy_files: Vec<String>,
    /// Files with `churn_percentile >= 0.75`. Pain points.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub hotspot_files: Vec<String>,
    /// Aggregate notes the agent can paste verbatim into a PR description.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub summary_notes: Vec<String>,
    /// When a patch touches 5+ files from a single directory, the per-file
    /// entries for that directory move out of `files` into one cluster here.
    /// The top 3 by score stay fully detailed; the rest are listed by name
    /// only. Rollup arrays (`test_gap_files`, `wide_blast_files`, etc.) still
    /// include every clustered file, so no information is lost.
    ///
    /// Empty when no directory hits the threshold (small patches keep the
    /// original shape, agent prompts written against the old schema keep
    /// working without changes).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub clustered_directories: Vec<ClusteredDirectory>,
    /// Strongly-connected components in the file-level import graph that
    /// include at least one file from the patch. See [`CycleEntry`] docs
    /// for the "touches a cycle vs. introduces a cycle" distinction.
    /// Empty when no cycle overlaps the patch file set.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub cycles_touching_patch: Vec<CycleEntry>,
    /// Short-code legend for repeated categorical notes. When a note
    /// string repeats verbatim in ≥3 files of a single response, the
    /// per-file `notes[]` entries are replaced with a short code
    /// (e.g. `"T"`, `"NG"`); this map resolves each code back to its
    /// full string. Saves bytes on patches that touch many files in
    /// similar states (e.g. a refactor where every touched file lacks
    /// a co-located test). Templated notes (`"hotspot: churn 80%"`,
    /// `"in import cycle of 4 files: …"`) are not aliased; only
    /// non-templated categorical notes are eligible. Empty when no
    /// note repeated enough to trigger aliasing.
    #[serde(
        skip_serializing_if = "BTreeMap::is_empty",
        default,
        rename = "_legend"
    )]
    pub legend: BTreeMap<String, String>,
}

impl RiskDiffAssessment {
    /// Apply [`RiskAssessment::set_verbose`] to every per-file entry,
    /// including the detailed `top_files` kept inside directory clusters.
    pub fn set_verbose(&mut self, verbose: bool) {
        for f in &mut self.files {
            f.set_verbose(verbose);
        }
        for cluster in &mut self.clustered_directories {
            for f in &mut cluster.top_files {
                f.set_verbose(verbose);
            }
        }
    }
}

/// Result of `assess_risk` without `aggregate`: per-file decomposition for a list of
/// files, no patch-level aggregation. Use when the agent has a list of
/// files (e.g. from impact analysis or coupling) and wants individual
/// risk scores for each in one round-trip, avoiding the per-file MCP
/// overhead that dominates `assess_risk` call volume.
///
/// Differs from [`RiskDiffAssessment`] in that it does *not* compute
/// max/mean across the set, rollup arrays, summary notes, cycles, or
/// directory clustering; those are patch-aggregate concerns. If the
/// agent wants "is this patch risky as a whole?", call `assess_risk` with
/// `aggregate: true` instead. If it wants "give me each of these files'
/// scores", omit `aggregate`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RiskBatchAssessment {
    /// Per-file decomposition, in the order of the request's targets.
    /// One [`RiskAssessment`] per input path. Ordering preserved so the
    /// agent can zip with its own list. There is no cross-file aggregate to
    /// correct here, so an unmeasured file is disclosed per entry:
    /// [`RiskAssessment::unscored`] plus its `notes[]` line.
    pub files: Vec<RiskAssessment>,
    /// Same shape and semantics as [`RiskDiffAssessment::legend`]: short
    /// codes for categorical notes that repeated in ≥3 files. Empty when
    /// no aliasing fired.
    #[serde(
        skip_serializing_if = "BTreeMap::is_empty",
        default,
        rename = "_legend"
    )]
    pub legend: BTreeMap<String, String>,
}

impl RiskBatchAssessment {
    /// Apply [`RiskAssessment::set_verbose`] to every per-file entry.
    pub fn set_verbose(&mut self, verbose: bool) {
        for f in &mut self.files {
            f.set_verbose(verbose);
        }
    }
}

/// A strongly-connected component in the file-level import graph that
/// contains at least one file from a patch. Reported by aggregate `assess_risk`
/// as `cycles_touching_patch` when any member of the patch participates
/// in a cycle. Members are mutually reachable through `import`,
/// `include`, `inheritance`, or `trait_use` references, so they can't
/// be compiled / type-checked / loaded independently. `max_churn_file`
/// is a heuristic pointer at the best refactor target: the historically
/// most-modified file usually accumulates the most cross-cutting
/// dependencies and extracting it tends to break the cycle.
///
/// This does not compute "cycles newly introduced by the patch". It reports
/// cycles that *include* a patch file, some of which are pre-existing.
/// Agents should frame PR guidance as "this patch touches an existing cycle"
/// unless they can confirm the cycle didn't exist on the base branch.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CycleEntry {
    pub members: Vec<String>,
    pub size: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_churn_file: Option<String>,
    /// Lazy-only import pairs (every directive a function-body or TypeScript
    /// type-only import) with
    /// at least one endpoint among `members` that would enlarge this SCC if
    /// counted as load-time edges. Absent when zero.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub lazy_edges: u32,
}

/// A directory that contributed ≥5 files to a patch. The top-3 files by
/// risk score are detailed; the rest are listed by name.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ClusteredDirectory {
    /// `dir:<directory>`. Omitted when the path is not repository-relative.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    pub directory: String,
    pub count: u32,
    pub top_files: Vec<RiskAssessment>,
    /// Files in this directory whose detail was omitted. Cross-reference
    /// against the top-level rollups to see which ones trigger concerns.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub omitted_files: Vec<String>,
}

/// A test file recommended for a change, with the reason it was suggested.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CoupledTestEntry {
    /// `file:<file>`. Omitted when the path is not repository-relative.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    pub file: String,
    /// Raw decayed co-change weight with `source`. The bucket is ordered by
    /// this value halved when the pair is not `recurring` (the same key
    /// `find_coupling` ranks by); the reported value is the raw one.
    pub weight: f64,
    pub count: u32,
    /// Which file in the changed set this test couples with. Lets the agent
    /// explain "I ran X.test.ts because it co-changes with X.ts (8 times)".
    pub source: String,
    /// Days between the oldest and newest commit shared with `source`. 0 with
    /// `span_known: false` on rows indexed before the field existed; only
    /// `codesage git-index --full` populates it.
    #[serde(default)]
    pub span_days: u32,
    /// False when the pair predates recurrence tracking and has not been
    /// baselined by a `--full` pass; `recurring` then carries no information
    /// and the entry ranks at half weight. Absent on older payloads, which
    /// read true.
    #[serde(default = "default_span_known")]
    pub span_known: bool,
    /// `span_days >= 30`: the pair kept co-changing over at least a month.
    /// A one-off (single mass commit or short burst) reads false and ranks
    /// at half weight.
    #[serde(default)]
    pub recurring: bool,
}

/// A test file that transitively references one of the changed files through
/// resolved call/import edges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReachableTestEntry {
    /// `file:<path>`. Omitted when the path is not repository-relative.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    /// Repo-relative path of the test file, as the index stores it.
    pub path: String,
    /// Reverse-dependency hops from `via` to this test (1 = the test
    /// references the changed file directly; 2 = through one intermediate).
    pub distance: u32,
    /// Distinct resolved edges from this test into `via`'s reverse-dependency
    /// walk (uncapped). Higher means more of the test's code touches that
    /// changed file; edges toward other changed files are not added in.
    pub edge_count: u32,
    /// The changed file this test reaches: the earliest input in the request
    /// order that reaches it at the shortest distance. Index spelling
    /// (`src/x.php`), which may differ from the spelling passed
    /// (`./src/x.php`, an absolute path).
    pub via: String,
}

/// Tests an agent should run after editing a set of files. Splits into
/// sibling-convention matches (high confidence), historical co-change
/// (medium confidence; surfaces tests that other test heuristics miss), and
/// graph reachability (tests whose code resolves to the changed files).
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TestRecommendations {
    /// Sibling tests resolved by language conventions (FooTest.php,
    /// foo.test.ts, test_foo.py, foo_test.go), plus any input file that is
    /// itself a test (reachability variant only). Always run these.
    pub primary: Vec<String>,
    /// Tests that historically change with one of the input files. Worth
    /// running when sibling tests don't exist or when behavior crosses
    /// component boundaries.
    pub coupled: Vec<CoupledTestEntry>,
    /// Tests that reach one of the input files through resolved call/import
    /// edges within two hops, excluding anything already in `primary` or
    /// `coupled`. Sorted by distance, then edge count descending, then path;
    /// at most 50 entries. Empty from the cheap `recommend_tests` variant
    /// that skips the graph walk.
    #[serde(default)]
    pub reachable: Vec<ReachableTestEntry>,
    /// Reachable tests found before the 50-entry list cap.
    #[serde(default)]
    pub reachable_total: usize,
    /// `true` when `reachable_total` exceeds the entries in `reachable`.
    #[serde(default)]
    pub reachable_capped: bool,
    /// `true` when the answer is incomplete for at least one input: the walk
    /// stopped early (frontier cap, the shared step pool ran out, or the
    /// wall-clock deadline), or the input is unindexed or defines no symbols.
    /// The pool is drawn in request order, so put the files you care about
    /// first; later inputs are the ones that end up unwalked. `reachable` is
    /// then a lower bound and `unmodelled` carries no information: a truncated
    /// walk cannot assert "no edge" about anything it never visited. One
    /// incomplete case is not covered: when `indexed_test_files` is 0 the
    /// walk never ran and `reachable` is a lower bound, but the skipped walk
    /// alone does not set this flag; the note names it.
    #[serde(default)]
    pub reach_walk_capped: bool,
    /// Input files that received no walk at all: their budget share was zero
    /// or the deadline had already passed when their turn came.
    #[serde(default)]
    pub unwalked_files: Vec<String>,
    /// Input files whose walk started and was cut short by budget, deadline,
    /// or the frontier cap.
    #[serde(default)]
    pub partial_files: Vec<String>,
    /// Input files with a supported language that the index does not hold:
    /// a file created since the last index pass, a path that is not
    /// repo-relative, or one excluded by `[index] exclude_patterns`; a
    /// changed test the index has not seen counts too. The graph
    /// holds no edges for them, so nothing can be said about which tests
    /// reach them. `reach_walk_capped` is `true` iff any of `unwalked_files`,
    /// `partial_files`, this, or `no_symbol_files` is non-empty.
    #[serde(default)]
    pub unindexed_files: Vec<String>,
    /// Input files that are indexed but define no symbols (empty or
    /// declaration-free files): nothing exists for a test to reach, so an
    /// empty result for them is not a finding.
    #[serde(default)]
    pub no_symbol_files: Vec<String>,
    /// Input files with no parser for their extension (CHANGELOG.md,
    /// lockfiles, config): skipped. Never indexed, so their absence says
    /// nothing about the walk; they do not set `reach_walk_capped`.
    #[serde(default)]
    pub unsupported_files: Vec<String>,
    /// Indexed test files with no resolved edge into the changed set that are
    /// also absent from `primary` and `coupled`: the graph cannot vouch for
    /// them either way. Changed files that are themselves tests are excluded.
    /// Meaningful only when `reach_walk_capped` is `false`; always 0 from the
    /// cheap `recommend_tests` variant, which does not scan the index, and 0
    /// with `indexed_test_files` when no input was usable (every input blank,
    /// the project root, or without a parser): the pair then describes the
    /// request, not the index.
    #[serde(default)]
    pub unmodelled: usize,
    /// Test files in the index (test-category paths plus convention-resolved
    /// siblings the category rule misses); the denominator for `unmodelled`.
    /// Always 0 from the cheap `recommend_tests` variant, and 0 when no input
    /// was usable even though the index may hold tests.
    #[serde(default)]
    pub indexed_test_files: usize,
    /// Runnable shell commands derived from `primary`, `reachable`, the
    /// inline test modules of the changed files, and the `test_command` of
    /// any mapped feature owning a changed file. Suggestions built from
    /// paths and manifests; nothing is executed. Paths and names are
    /// single-quoted when they hold anything outside `[A-Za-z0-9_./:@%+=,-]`;
    /// feature `test_command` values are re-exported verbatim (one holding a
    /// line break or NUL is dropped and named in `notes`). Deduplicated, in
    /// a stable order: inline commands for the changed files' own test
    /// modules, then feature commands, then convention commands. Rust modules
    /// discovered only through indexed test marks follow these established
    /// commands (they may require additional cfg flags). A string
    /// produced by two sources keeps the more specific one
    /// (`feature_test_command` > `inline` > `convention`). Empty from the
    /// cheap `recommend_tests` variant.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub commands: Vec<TestCommand>,
    /// Test modules living inside the changed files themselves: Rust
    /// `#[cfg(test)] mod tests` blocks and Python `test_*` functions. These
    /// never appear in `primary`, since the file is not a test file, yet a
    /// change to the file is a change to them.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub inline_test_modules: Vec<InlineTestModule>,
    /// Human-readable rationale.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub notes: Vec<String>,
}

/// One runnable test command suggested by `recommend_tests`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TestCommand {
    /// Shell command, relative to the project root (`cargo test -p acme
    /// --test integration`, `pytest tests/test_x.py`, `go test ./pkg/util`);
    /// a nested JavaScript package's runner is wrapped as
    /// `(cd -- ./<dir> && ...)`.
    pub command: String,
    /// What the command exercises: test file paths; a `.phpt` directory
    /// withheld from `primary` for size (`ext/standard/tests`); module ids
    /// for inline modules (`search::tests`); or, for a feature command, the
    /// changed files the feature owns, as the caller spelled them.
    pub covers: Vec<String>,
    /// Runner family: `cargo`, `pytest`, `phpunit`, `artisan`, `run-tests`,
    /// `go`, `vitest`, `jest`, `mocha`, `node:test`, `bun`, `playwright`,
    /// `maven`, `gradle`; for feature commands, the command's first token.
    pub framework: String,
    /// `convention` (from `primary` / `reachable` paths), `inline` (a test
    /// module inside a changed file), or `feature_test_command` (the mapped
    /// feature's own runner).
    pub source: String,
}

/// A test module inside a changed source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InlineTestModule {
    /// Repo-relative path of the changed file.
    pub file: String,
    /// Rust: the crate-relative module path (`search::tests`). Python: the
    /// dotted module of the file (`pkg.mod`).
    pub module: String,
    /// Rust: functions carrying `#[test]`, `#[tokio::test]`, `#[rstest]`,
    /// `#[sqlx::test]`, `#[async_std::test]`, or `#[test_case]` when the
    /// source is readable and at most 1 MiB; otherwise indexed functions
    /// inside the module whose names start with `test` (an undercount for
    /// modules that do not follow that naming).
    /// Python: indexed `test_*` functions and methods in the file.
    pub test_count: usize,
}

/// One file in `SessionSnapshot.top_risk_files`. Captured at session start
/// so a `session` end can compute per-file risk-score deltas without needing
/// to re-derive the snapshot's risk inputs.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionRiskEntry {
    pub file: String,
    pub score: f64,
}

/// Snapshot of repo structural state captured by a `session` start. Persisted
/// as JSON under `.codesage/sessions/<session_id>.json` and consumed by the
/// matching `session` end call to compute a `SessionDiff`. The snapshot is
/// intentionally compact (no per-symbol detail) so even large monorepos
/// produce ≤ a few MB per session.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionSnapshot {
    pub session_id: String,
    /// Unix epoch seconds.
    pub created_at: i64,
    pub file_count: u32,
    pub symbol_count: u32,
    /// Indexed paths replaced with current working-tree structural facts.
    /// Git history retains its indexed window.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub structural_overlay_paths: Vec<String>,
    /// Sorted full list of indexed file paths. Required to detect new /
    /// removed files in the diff. On a 10k-file repo this serializes to
    /// ~500 KB; sessions GC is deferred to a follow-up.
    pub files: Vec<String>,
    /// Cycles in the file-level import graph. Each inner Vec is sorted;
    /// the outer Vec is sorted by (descending size, members) for stable
    /// equality across snapshot/recompute cycles.
    pub cycles: Vec<Vec<String>>,
    /// Lazy-only import pairs (every directive a function-body or TypeScript
    /// type-only import) that
    /// would close or enlarge a cycle if counted as load-time edges, excluded
    /// from `cycles`. Absent when zero.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub lazy_edges: u32,
    /// Top-N highest-risk files at snapshot time. Used as the baseline set
    /// for `risk_regressions` in the diff. Files outside this set don't
    /// get a per-file risk delta even if their risk goes up, which keeps the
    /// snapshot bounded on big repos.
    pub top_risk_files: Vec<SessionRiskEntry>,
    /// Best-effort `git rev-parse HEAD` at snapshot time. None when not in
    /// a git repo or git isn't on PATH.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
    /// Working-tree changes against `git_head` at snapshot time, so
    /// `session` `end` can tell edits made during the session from changes
    /// that already existed. Absent outside Git and in older snapshots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree: Option<SessionWorktree>,
}

/// Paths that differed from `HEAD` (or were untracked) when the snapshot was
/// taken, each with its Git blob id, or `None` when the path was deleted.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionWorktree {
    pub changes: Vec<SessionWorktreeChange>,
    /// The change list stopped at its cap; later paths are unrecorded.
    #[serde(default, skip_serializing_if = "is_false")]
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct SessionWorktreeChange {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
}

/// Correlation between the files CodeSage served during a session (from the
/// `.codesage/sessions/<id>.calls.jsonl` ledger) and the files edited since
/// `session` `start`. Correlation, not causality.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionActedOn {
    /// `recorded` (ledger read), `absent` (no ledger file for this session),
    /// or `disabled` (`CODESAGE_SESSION_LEDGER=0`).
    pub ledger: String,
    /// Ledger calls made since `session` `start`.
    pub calls: u32,
    /// How edited files were determined (`disabled` when the ledger is off,
    /// with every count zero): `worktree` (Git diff against the
    /// snapshot HEAD, minus changes already present at `session` `start`),
    /// `git_head` (Git diff against the snapshot HEAD; the snapshot predates
    /// the start-of-session change record, so pre-existing changes count),
    /// or `index` (no Git: indexed files added or removed).
    pub edited_source: String,
    /// Indexed files that were served and then edited.
    pub fetched_then_edited: u32,
    /// Indexed files edited without having been served.
    pub edited_unfetched: u32,
    /// Files served but not edited.
    pub fetched_unedited: u32,
    /// Edited files that are in neither the snapshot nor the current index,
    /// so CodeSage could not have served them. Excluded from the counts above.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub edited_unindexed: u32,
    /// Paths changed at `session` `start` whose content could not be
    /// rechecked at `end` (re-hashing failed or missed its deadline). They are
    /// counted neither as edited nor as unedited.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub edited_unknown: u32,
    /// Distinct files returned by check tools: `assess_risk` with
    /// `aggregate: true` or more than one target (ledger tool
    /// `assess_risk:check`), `recommend_tests`, `review_rehearsal`, and
    /// `edit_check`. Their input is the caller's own patch or file list, so
    /// they are excluded from the fetched counts above.
    #[serde(default)]
    pub checked: u32,
    /// Checked files that were edited.
    #[serde(default)]
    pub checked_edited: u32,
    /// Edited test files that a `recommend_tests` call had returned.
    pub recommended_tests_edited: u32,
    /// The first 50 paths behind `fetched_then_edited`, sorted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fetched_then_edited_files: Vec<String>,
    /// The first 50 paths behind `edited_unfetched`, sorted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edited_unfetched_files: Vec<String>,
    /// The first 50 paths behind `recommended_tests_edited`, sorted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recommended_tests_edited_files: Vec<String>,
    /// Per-tool call count, distinct files returned, and how many of those
    /// were edited, check tools included.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub per_tool: std::collections::BTreeMap<String, SessionToolActedOn>,
    /// The ledger reached its size cap, so later calls were not recorded
    /// and served counts are a lower bound.
    #[serde(default, skip_serializing_if = "is_false")]
    pub ledger_capped: bool,
    /// The start-of-session change record stopped at its cap.
    #[serde(default, skip_serializing_if = "is_false")]
    pub worktree_truncated: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct SessionToolActedOn {
    pub calls: u32,
    pub fetched: u32,
    pub fetched_then_edited: u32,
}

/// Compact MCP response for a `session` start. The full snapshot is still
/// persisted on disk as `SessionSnapshot`; the tool response deliberately
/// avoids returning the full file list so MCP budget truncation cannot make
/// the advertised shape ambiguous.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionStartReport {
    pub session_id: String,
    pub created_at: i64,
    pub file_count: u32,
    pub symbol_count: u32,
    pub cycle_count: usize,
    pub top_risk_file_count: usize,
    pub snapshot_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
}

/// Per-file risk regression observed between a `session` start and end.
/// Only emitted for files that appeared in `SessionSnapshot.top_risk_files`
/// (the baseline set) and whose risk score went up by at least 0.05.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionRiskRegression {
    pub file: String,
    pub before: f64,
    pub after: f64,
    pub delta: f64,
}

/// Diff between a `SessionSnapshot` and the current state of the repo,
/// returned by a `session` end. The headline `pass` flag closes the loop: an
/// agent that starts a session before edits and ends it after sees
/// `pass=false` when its work introduced cycles or regressed top-risk
/// files materially.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionDiff {
    pub session_id: String,
    /// Wall-clock seconds between snapshot creation and diff computation.
    pub duration_seconds: i64,
    /// Pass when no new cycles were introduced AND no top-risk file
    /// regressed by ≥ 0.10 AND every top-risk baseline file still indexed
    /// was rescored; a rescoring failure fails closed. Conservative; tune
    /// after running on real session traces.
    pub pass: bool,
    pub file_count_before: u32,
    pub file_count_after: u32,
    pub symbol_count_before: u32,
    pub symbol_count_after: u32,
    /// Files indexed at session end that were not in the snapshot.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub new_files: Vec<String>,
    /// Files in the snapshot that are not in the index at session end.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub removed_files: Vec<String>,
    /// Cycles that exist now and didn't at snapshot time. Each inner Vec
    /// is the sorted member list. Single new cycle is enough to fail.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub new_cycles: Vec<Vec<String>>,
    /// Cycles that existed at snapshot time and don't now (broken by
    /// the agent's edits). Reported for completeness; doesn't affect pass.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub resolved_cycles: Vec<Vec<String>>,
    /// Lazy-only import pairs (every directive a function-body or TypeScript
    /// type-only import) that
    /// would close or enlarge a cycle if counted as load-time edges, excluded
    /// from cycle detection at session end. Absent when zero.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub lazy_edges: u32,
    /// Per-file risk-score regressions (delta ≥ 0.05) for files in the
    /// snapshot's top-risk baseline.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub risk_regressions: Vec<SessionRiskRegression>,
    /// Largest delta in `risk_regressions`. Zero when none.
    pub max_risk_regression: f64,
    /// Aggregate notes the agent can paste into a PR description or a
    /// session-end report.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub summary_notes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_head_before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_head_after: Option<String>,
    /// Served-versus-edited correlation from the session call ledger.
    #[serde(default)]
    pub acted_on: SessionActedOn,
}

/// Stats from a git history indexing pass. Mirrors IndexStats shape.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GitIndexStats {
    pub commits_scanned: usize,
    pub files_tracked: usize,
    pub co_change_pairs: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// The "shape" of a feature slice. Maps to the agent-facing reason the
/// feature exists: what someone would call the entrypoint when describing
/// what it does.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "kebab-case")]
pub enum FeatureKind {
    /// Executable command (CLI tool, `main()`, package bin). Run-it shape.
    CliCommand,
    /// HTTP/RPC route. Request-response shape.
    Route,
    /// Long-running service or daemon.
    Service,
    /// Library / module surface (no top-level entrypoint, importable API).
    Library,
    /// Test target (test suite, integration tests, .phpt fixture set).
    TestSuite,
    /// Build/release/config artifact (Cargo.toml, composer.json, CMakeLists.txt).
    Config,
    /// Background job / queue worker / scheduled task.
    Job,
    /// Catch-all for shapes the mapper can't classify confidently.
    Unknown,
}

str_enum!(FeatureKind {
    CliCommand => "cli-command",
    Route => "route",
    Service => "service",
    Library => "library",
    TestSuite => "test-suite",
    Config => "config",
    Job => "job",
    Unknown => "unknown",
});

/// Confidence that the mapper got this feature right. `High` means the
/// signal is unambiguous (a `[[bin]]` in Cargo.toml, a `composer.json`
/// `bin` entry). `Medium` is heuristic (a top-level `main.go`). `Low` is
/// best-effort (a directory pattern match).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FeatureConfidence {
    High,
    Medium,
    Low,
}

str_enum!(FeatureConfidence {
    High => "high",
    Medium => "medium",
    Low => "low",
});

/// Role of a file within a feature.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum FeatureFileRole {
    /// The entrypoint file itself (always exactly one).
    Entry,
    /// Files directly implementing the feature.
    Owned,
    /// Supporting files: imports, shared helpers, configs the feature reads.
    Context,
    /// Test files associated with this feature.
    Test,
}

str_enum!(FeatureFileRole {
    Entry => "entry",
    Owned => "owned",
    Context => "context",
    Test => "test",
});

/// A file attached to a feature with its role and optional reason. `reason`
/// is a short human-readable note ("entrypoint", "nearby test", "imported
/// by entry") the mapper recorded when including this file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FeatureFileRef {
    pub path: String,
    pub role: FeatureFileRole,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A callable entrypoint retained inside a grouped feature.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct FeatureEntrypoint {
    pub path: String,
    pub symbol: String,
}

/// One behavior-keyed slice of the repository. Produced deterministically by
/// per-language mappers (no LLM in the seed path). The `feature_id` is
/// stable across re-runs as long as the entrypoint and kind don't change,
/// so an agent can quote it in conversation and have the same record
/// surface in the next session.
///
/// Designed as a *retrieval surface*, not a workflow object: `features` with
/// a target answers "what feature owns this file?", `bundle` returns the
/// curated context an agent would want before reviewing or modifying the
/// slice. A file may appear in multiple features (a shared helper imported
/// by two routes); the goal is recall, not partition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FeatureRecord {
    /// Stable SHA-256-derived id. Format: `feat_<16-hex>`. Computed from
    /// `(kind, source, entry_path, command|route|symbol)` so renaming an
    /// entry file regenerates the id, but the same file producing the
    /// same feature across re-runs keeps it.
    pub feature_id: String,
    /// Human-readable title ("Rust binary `codesage`", "PHP route `GET /login`").
    pub title: String,
    /// One-line summary suitable for listing.
    pub summary: String,
    pub kind: FeatureKind,
    /// Mapper-defined source token: `cargo-bin`, `composer-bin`,
    /// `laravel-route`, `php-ext`, `c-main`, `cmake-target`, etc. Lets the
    /// caller filter by detection source without parsing the title.
    pub source: String,
    pub confidence: FeatureConfidence,
    pub entry_path: String,
    /// Symbol the entrypoint anchors on (Rust `main`, C `main`, Python
    /// `if __name__`, etc.). `None` for features without a code-level
    /// entry symbol (config files, route registrations).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_symbol: Option<String>,
    /// All callable anchors when a source group spans multiple APIs.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub entrypoints: Vec<FeatureEntrypoint>,
    /// HTTP route, queue topic, or URL template (Laravel `GET /users/{id}`,
    /// Express `/api/login`). `None` for non-route features.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_route: Option<String>,
    /// CLI command/subcommand name (`codesage`, `composer install`, the
    /// argv[0]-shape token). `None` for non-CLI features.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_command: Option<String>,
    /// Full shell command an agent should run to exercise this feature's
    /// tests (e.g. `pnpm --dir packages/api test`, `go test ./pkg/util/...`,
    /// `uv run pytest`). `None` when no test runner is detectable for the
    /// feature's language/manifest. Distinct from `entry_command`: that's
    /// an argv[0]-shape token used in feature-ID hashing; this is a free-
    /// form shell command that may change as the project's test config
    /// evolves without affecting feature identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_command: Option<String>,
    pub language: Language,
    /// Free-form taxonomy tags the mapper attached (`["rust", "cli"]`,
    /// `["php", "framework:laravel"]`). Sorted, deduped.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tags: Vec<String>,
    /// Trust boundaries aggregated across the feature's owned files. Same
    /// shape as `RiskAssessment.trust_boundaries`; sorted dedupe.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub trust_boundaries: Vec<TrustBoundary>,
    /// Files attached to the feature with role classification. Directory
    /// anchors identify bounded source groups without owning the whole subtree.
    pub files: Vec<FeatureFileRef>,
}

/// Envelope around `Vec<FeatureRecord>` for the `features` MCP tool, in the
/// `{"results": [...]}` shape `render_with_kind` produces.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FeatureListResults {
    pub results: Vec<FeatureRecord>,
}

/// Returned by `codesage map`. Counts mirror the prior indexing-stats shape.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FeatureMapStats {
    pub created: usize,
    pub updated: usize,
    pub removed: usize,
    pub total_features: usize,
}

/// `{"results": [...]}` envelope around `Vec<Symbol>`. Exists only to back the
/// MCP `outputSchema` for `find_symbol`. The MCP server wraps bare-array
/// responses into this shape in `render_with_kind`, so the schema describes
/// what the agent receives.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FindSymbolResults {
    pub results: Vec<Symbol>,
    /// What the queried name resolved to: one candidate handle per indexed
    /// definition, `ambiguous` when several carry the name, `candidates_total`
    /// before the candidate cap, and `overloads` when some share one file and
    /// qualified name. Module declarations (`mod x;`) are excluded from
    /// `results` and from these candidates unless they were asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<TargetResolution>,
}

/// `{"results": [...]}` envelope around `Vec<Reference>`. See [`FindSymbolResults`].
///
/// The extra fields disclose what the row list cannot: reference edges come
/// from name-based extraction, so the count is a floor, and a bare name may
/// match several definitions, in which case the rows are their union.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FindReferencesResults {
    pub results: Vec<Reference>,
    /// Always `true`: edges come from name-based tree-sitter extraction, so
    /// dynamic dispatch, reflection, callback tables, and macro-generated call
    /// sites leave no row. A zero means none found, never none exists.
    #[serde(default = "default_true")]
    pub counts_floor: bool,
    /// Indexed definitions sharing the queried name (kind-unfiltered, same
    /// lookup as `find_symbol`). Zero means the references target an
    /// external or unindexed symbol.
    #[serde(default)]
    pub definition_count: usize,
    /// `definition_count > 1`: the rows are the union across every same-named
    /// definition, not the callers of any one of them.
    #[serde(default)]
    pub ambiguous: bool,
    /// How to read an ambiguous or definition-less result; absent otherwise.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
    /// Present only when per-row `to` resolution stopped early: rows past
    /// the cap carry no `to`, which then means "not resolved", not
    /// "resolves to nothing".
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub to_resolution: Option<ToResolution>,
    /// The same ambiguity `ambiguous` and `note` describe, in the shape every
    /// tool now uses: one handle per definition, so a caller can split the
    /// union itself. `ambiguous`, `definition_count`, and `note` remain for
    /// this release.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<TargetResolution>,
}

/// Why some `find_references` rows lack `to`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ToResolution {
    /// Distinct (caller file, spelling) pairs that were resolved.
    pub resolved_pairs: usize,
    /// True when the pair cap, time budget, or Rust module-context limit stopped resolution.
    pub capped: bool,
}

fn default_true() -> bool {
    true
}

/// `{"results": [...]}` envelope around `Vec<SearchResult>`. See [`FindSymbolResults`].
///
/// The relevance-cliff fields describe ranking flatness only, not whether
/// the answer exists (see [`SearchConfidence`]). Optional fields default to
/// absent so older search responses still deserialize.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchResults {
    pub results: Vec<SearchResult>,
    /// The files ranked after the rows of this page, up to place 20, best first,
    /// without files that already have a row.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub more_files: Vec<String>,
    /// BM25 lookup failed and the page retained dense candidates. Present
    /// even when the page is empty; absent for a successful lookup with no hits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lexical_fallback_reason: Option<String>,
    /// `high` when the page has a relative score drop that rounds to 20% or
    /// more between adjacent rows, `low` when the ranking is flat. A flatness
    /// signal, not evidence the answer exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<SearchConfidence>,
    /// Largest adjacent relative score drop on the page, in whole percent
    /// (`round((s_i - s_{i+1}) / s_i * 100)`). 0 for zero or one rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_pct: Option<u8>,
    /// Rows above the cliff, counted over the ranked page: the full page when
    /// `confidence` is `low`, the kept prefix when `adaptive_limit` cut it.
    /// Render-layer budget truncation can shrink `results` afterwards, so
    /// after truncation `_meta.returned`, not this field, says how many rows
    /// are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cliff_at: Option<usize>,
}

/// `{"results": [...]}` envelope around `Vec<SimilarSymbol>`. See [`FindSymbolResults`].
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FindSimilarResults {
    pub results: Vec<SimilarSymbol>,
    /// Input resolution. Clone seeds include every fingerprint sharing its
    /// resolved bare names, so a unique input can still produce a name union.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<TargetResolution>,
}

/// `{"results": [...]}` envelope around `Vec<ImpactEntry>`. See [`FindSymbolResults`].
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImpactAnalysisResults {
    pub results: Vec<ImpactEntry>,
}

/// Optional controls for the richer `impact_analysis` report. All default off,
/// so the report reduces to the classic reverse-impact list.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImpactOptions {
    /// Also include the target's forward dependencies: the import targets
    /// (modules/symbols) its file imports.
    pub include_forward: bool,
    /// Also include the symbols defined alongside the target in the same file.
    pub include_siblings: bool,
    /// Cap the reverse-impact `results` list to this many entries.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub limit: Option<usize>,
    /// Drop per-reason detail (keep one exemplar reason per file) and attach a
    /// `summary` rollup, which keeps the response small on wide blast radii.
    pub summary_only: bool,
}

/// A symbol defined in the same file as the impact target. Signature-level
/// (name + kind + line, no body) so a dense file collapses to a compact list.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SiblingSymbol {
    /// `sym:` handle of the sibling's definition; omitted when invalid.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    pub name: String,
    pub kind: SymbolKind,
    pub line: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DistanceCount {
    pub distance: u32,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CategoryCount {
    pub category: FileCategory,
    pub count: usize,
}

/// Rollup over the reverse-impact results, attached when `summary_only` is set.
/// `total_affected` is the count before any `limit` truncation.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImpactSummary {
    pub total_affected: usize,
    pub by_distance: Vec<DistanceCount>,
    pub by_category: Vec<CategoryCount>,
}

/// What is worth telling an agent about a file it is ABOUT to edit, assembled
/// in one invocation from facts that are already counted.
///
/// Deliberately excludes anything derived from `assess_risk`: that walks import
/// cycles and per-symbol reference counts and was measured at 464-675ms on real
/// indexes, which is not a per-edit budget. It also excludes `test_gap`, whose
/// false-positive rate measured 15-25%.
///
/// Every field here is history- or convention-derived, so an unsaved edit to
/// the file does not invalidate it. `stale` is therefore informational, not a
/// reason to suppress.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EditBrief {
    pub file_path: String,
    /// True when there is nothing worth an agent's context. A caller that
    /// serves this unasked must emit NOTHING in that case.
    pub empty: bool,
    /// The file ranks high on churn AND has enough commits for that rank to
    /// mean something. Churn percentile is a within-repo rank, so on its own it
    /// always promotes the top quartile of any repo, however young: a file
    /// with two commits can sit at the 90th percentile. Renderers should key on
    /// this rather than re-deriving a threshold from `churn_percentile`.
    pub hotspot: bool,
    /// 0.0-1.0. Present only when the file has git history indexed.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub churn_percentile: Option<f64>,
    /// Commits touching this file whose message looks like a fix.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub fix_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub commits: Option<u32>,
    /// Files that historically change with this one, most-coupled first.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub coupled: Vec<String>,
    /// Tests to run after the edit: sibling-convention matches first, then
    /// co-change matches.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tests: Vec<String>,
    /// The file on disk differs from what was indexed. Does not invalidate
    /// anything above, which is why these signals were the ones chosen.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub stale: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub branch_overlap: Option<BranchOverlapReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BranchOverlapReport {
    pub current_commit: Option<String>,
    pub scanned_refs: usize,
    pub total_refs: Option<usize>,
    pub complete: bool,
    pub matching_branches: usize,
    pub branches: Vec<BranchOverlap>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
    /// The time limit stopped the scan; `note` says so in the serialized form.
    #[serde(skip)]
    pub timed_out: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BranchOverlap {
    pub branch: String,
    pub commit: String,
    pub merge_base: String,
    pub files: Vec<String>,
    pub files_total: usize,
    pub basis: String,
}

/// One symbol on a call chain, with the line in the *previous* step's body
/// where it is invoked. `call_line` is None on the first step, which is the
/// origin and is not called by anything in the path.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CallPathStep {
    /// `sym:` handle of this step's definition; omitted when invalid.
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    pub name: String,
    pub qualified_name: String,
    pub file_path: String,
    pub line_start: u32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub call_line: Option<u32>,
}

/// Shortest call chain between two symbols, or the reason there is none.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CallPathReport {
    pub found: bool,
    /// Symbols from origin to target inclusive. Empty when `found` is false.
    pub steps: Vec<CallPathStep>,
    /// Edge count: one less than `steps.len()`.
    pub length: usize,
    /// Why a path was not found, or how a resolution bound limits the result.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
    /// True when a search or resolution bound omitted evidence. A missing
    /// path may exist, and a found path may have an omitted shorter alternative.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub bounded: bool,
    /// Always `true`: the walk follows resolved name-based callee edges only,
    /// so a `found: false` means no path via those edges, not that no path
    /// exists (dynamic dispatch, reflection, and callbacks leave no edge).
    #[serde(default = "default_true")]
    pub counts_floor: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CallPathRequest {
    pub from: String,
    pub to: String,
    #[serde(default = "default_call_path_depth")]
    pub max_depth: usize,
}

fn default_call_path_depth() -> usize {
    6
}

/// Input to `from_trace`: a pasted stack trace or sanitizer report.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FromTraceRequest {
    /// Raw trace text. Format is detected per line (python, php, rust, java,
    /// go, node, gdb/asan); unrecognized lines are skipped.
    pub trace: String,
    /// Maximum frames returned, innermost-first. `None` or `0` returns every
    /// parsed frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

/// How a trace frame mapped onto the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TraceFrameStatus {
    /// The frame's file is in the index, or the frame's qualified name agrees
    /// with exactly one indexed definition; `symbol`, when present, is that
    /// definition. A resolved frame may still carry `symbol: null` when the
    /// line falls between definitions (module-level code).
    Resolved,
    /// The file suffix matched several indexed files, the qualified name
    /// agreed with several definitions, or only a bare function name matched
    /// (even a single same-named definition is a lead, not a location);
    /// `candidates` lists them and `symbol` is left empty rather than guessed.
    Ambiguous,
    /// The file is not indexed (vendor, stdlib, runtime internals) or the frame
    /// carried nothing the index could match.
    Unresolved,
}

str_enum!(TraceFrameStatus {
    Resolved => "resolved",
    Ambiguous => "ambiguous",
    Unresolved => "unresolved",
});

/// The indexed definition a trace frame landed on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TraceSymbol {
    /// Bare definition name (`save`, `cmd_search`).
    pub name: String,
    /// Fully qualified name as the index stores it (`Type::method`,
    /// `Ns\Class\method`, `pkg.Class.method`); equal to `name` for an
    /// unqualified definition.
    pub qualified_name: String,
    /// Definition kind (function, method, class, struct, …).
    pub kind: SymbolKind,
    /// Project-relative path of the definition.
    pub path: String,
    /// First line of the definition, 1-based.
    pub line_start: u32,
    /// Last line of the definition, 1-based, inclusive.
    pub line_end: u32,
}

/// One frame of a parsed trace, mapped onto the index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TraceFrame {
    /// `file:<path>` of the indexed file the frame resolved to (the matched symbol's file when resolution came from a qualified name); omitted for ambiguous and unresolved frames.
    #[serde(
        skip_serializing_if = "crate::handle::is_unparseable_handle_opt",
        default
    )]
    #[schemars(with = "String")]
    pub handle: Option<String>,
    /// Position in `frames`, 0 = innermost frame of stack 0 (see
    /// `FromTraceReport.root_cause_first` for what stack 0 means).
    pub index: usize,
    /// Which stack of a multi-stack report the frame belongs to. Java: the
    /// deepest `Caused by:` is stack 0, the primary exception last among the
    /// causes, and `Suppressed:` blocks (siblings, not causes) after all of
    /// them. Python: the first traceback printed (the one `During handling …`
    /// / `The above exception was the direct cause …` refers back to); an
    /// exception group's own traceback follows its sub-exceptions'. In a
    /// `faulthandler` dump, `Current thread` comes before the other threads.
    /// ASan: the access stack, then `freed by`, then `previously allocated by`.
    /// Go: the `[running]` goroutine, then the rest as printed. Rust: one stack
    /// per `thread '…' panicked at` header. PHP `Next` chains: as printed; a
    /// Monolog or Laravel log entry: its last `[previous exception]` first.
    /// `FromTraceReport.root_cause_first` says whether stack 0 is a cause or
    /// merely first.
    pub stack: u32,
    /// The trace line(s) this frame was parsed from, verbatim.
    pub raw: String,
    /// Function or method named by the frame, as printed (path-qualified for
    /// Rust/Java/Go/PHP), or `None` when the frame names none (`<module>`,
    /// `{main}`, `??`). For gdb and sanitizers, without the return type,
    /// parameters, and template arguments.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub function: Option<String>,
    /// File named by the frame. Project-relative when it resolved to an indexed
    /// file; otherwise as printed.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub file: Option<String>,
    /// Line named by the frame. For PHP `#N file(line): func()` frames this is
    /// the call site of `func`, not a line inside it; for every other format it
    /// is a line inside `function`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub line: Option<u32>,
    /// How the frame mapped onto the index: `resolved`, `ambiguous`, or
    /// `unresolved` (see [`TraceFrameStatus`]).
    pub status: TraceFrameStatus,
    /// The definition the frame landed on. Empty when `status` is not
    /// `resolved`, and also when the file resolved but no indexed symbol spans
    /// the line (module-level code). It may not span `line`: when the printed
    /// name disagrees with the spanning symbol (a closure, lambda, or trait
    /// impl the parser did not record), a same-file definition of the printed
    /// name wins; for PHP call-site frames it is the callee's definition,
    /// possibly in another file, or the function that declares the closure for
    /// a PHP 8.4 `{closure:Ns\Class::method():12}`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub symbol: Option<TraceSymbol>,
    /// On `ambiguous`: the indexed file paths that share the frame's path
    /// suffix, or the `path:line` of each candidate definition when the
    /// function name matched several (or only a bare name matched one).
    /// At most 10 entries (5 when the frame names no file); `candidates_total`
    /// carries the full count. Empty otherwise.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub candidates: Vec<String>,
    /// How many candidates matched before `candidates` was capped; 0 when
    /// the frame is not `ambiguous`. Always present.
    pub candidates_total: usize,
}

/// `from_trace` result: every recognized frame, innermost-first.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FromTraceReport {
    /// Frames in `order`, capped at the request's `limit`.
    pub frames: Vec<TraceFrame>,
    /// Detected trace format: `python`, `php`, `php-xdebug`, `rust`, `java`,
    /// `go`, `node`, `gdb-asan`, or `unknown` when no line parsed.
    pub format: String,
    /// Always `innermost-first`: `frames[0]` is the innermost frame of stack
    /// 0 (see `TraceFrame.stack` and `root_cause_first`). Python tracebacks and
    /// Xdebug print outermost-first and are reversed to match.
    pub order: String,
    /// Stacks found in the input (1 for a plain trace; more for Java
    /// `Caused by`, Python chained tracebacks and `faulthandler` threads, ASan
    /// freed/allocated stacks, Go goroutine dumps, Rust multi-thread panics,
    /// PHP `Next` and `[previous exception]` chains and log entries).
    pub stacks: usize,
    /// True when the format's semantics make stack 0 the root cause (a Java
    /// cause chain; a Go dump whose `[running]` goroutine was found). False
    /// when stack 0 only comes first in `TraceFrame.stack`'s order. Set by
    /// format even for a single-stack report (true for any Java trace), where
    /// it carries no ordering information. Always present.
    pub root_cause_first: bool,
    /// Frames recognized in the input before `limit` was applied.
    pub parsed: usize,
    /// Count of `resolved` frames among the frames kept by `limit` (not the
    /// whole input; only `parsed` counts that).
    pub resolved: usize,
    /// Frames among those kept by `limit` that carry a `symbol`;
    /// `resolved - with_symbol` frames landed in an indexed file between
    /// definitions.
    pub with_symbol: usize,
    /// Count of `ambiguous` frames among the frames kept by `limit`.
    pub ambiguous: usize,
    /// Count of `unresolved` frames among the frames kept by `limit`.
    pub unresolved: usize,
    /// Set when nothing parsed or when `limit` dropped frames.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
}

/// Adaptive `impact_analysis` output. `results` is the existing reverse-impact
/// list (so callers reading `.results` keep working); the other fields populate
/// only when the matching [`ImpactOptions`] flag is set.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImpactReport {
    /// True when graph expansion or Rust module resolution stopped at a bound.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bounded: bool,
    /// Reverse impact: files affected by changing the target, by distance.
    pub results: Vec<ImpactEntry>,
    /// Forward dependencies: the import targets (modules/symbols) the target's
    /// file imports. Present with `include_forward`.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub forward_dependencies: Vec<String>,
    /// Symbols in the target's own file(s). Present with `include_siblings`.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub sibling_symbols: Vec<SiblingSymbol>,
    /// True when `limit` dropped entries from `results`.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub truncated: bool,
    /// Rollup counts; present with `summary_only`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub summary: Option<ImpactSummary>,
    /// Always `true`: reverse edges come from name-based extraction, so every
    /// count here is a floor. An empty `results` means no dependents found,
    /// never none exist.
    #[serde(default = "default_true")]
    pub counts_floor: bool,
}

impl Default for ImpactReport {
    fn default() -> Self {
        Self {
            bounded: false,
            results: Vec::new(),
            forward_dependencies: Vec::new(),
            sibling_symbols: Vec::new(),
            truncated: false,
            summary: None,
            counts_floor: true,
        }
    }
}

/// One-call orientation snapshot for an agent starting work on a project.
/// Aggregates already-indexed facts (languages, freshness, features, risk,
/// trust boundaries, conventions) plus suggested next tool calls. Every list
/// is capped.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ProjectOverview {
    /// Absolute canonical project root.
    pub project_root: String,
    /// Per-language file counts, descending.
    pub languages: Vec<LanguageStat>,
    /// Total indexed files.
    pub file_count: usize,
    /// Total indexed symbols.
    pub symbol_count: usize,
    /// Structural + semantic index freshness vs git HEAD.
    pub freshness: FreshnessInfo,
    /// Mapped feature count by kind, descending.
    pub feature_summary: Vec<FeatureKindCount>,
    /// Total mapped features.
    pub feature_count: usize,
    /// Package roots or top-level directories, ranked by product symbols.
    pub module_map: Vec<OverviewModule>,
    /// Highest-risk files (capped), descending by score. Missing Git history
    /// leaves structural scores only; `recovery` carries the history command.
    pub top_risk_files: Vec<SessionRiskEntry>,
    /// Highest-risk test files, kept separate even when `include_tests` merges them.
    pub top_risk_tests: Vec<SessionRiskEntry>,
    /// Product definitions ranked by name-based reference sites, not resolved calls.
    pub hot_symbols: Vec<OverviewHotSymbol>,
    /// CLI recovery derived from missing or stale evidence; never static routing.
    pub recovery: Vec<OverviewRecovery>,
    /// Trust-boundary file counts across the project, descending. Surfaces the
    /// security-sensitive clusters (network, secrets, process-exec, …).
    pub trust_boundary_clusters: Vec<TrustBoundaryCount>,
    /// Test-file naming conventions an agent should expect, one hint per
    /// indexed language.
    pub test_conventions: Vec<String>,
    /// A sample of mapped entrypoints (routes, CLI commands, services,
    /// libraries): the agent-facing surface area. Capped.
    pub entrypoints: Vec<EntrypointSummary>,
    /// Git-hook indexing health: installed codesage hooks, the last logged
    /// run, and the single-flight lock state. Read-only here; `codesage
    /// doctor` reaps a dead-pid lock. Absent when the project is not a Git
    /// repository.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub hook_health: Option<HookHealth>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OverviewModule {
    #[serde(
        skip_serializing_if = "crate::handle::is_unparseable_handle_opt",
        default
    )]
    pub handle: Option<String>,
    pub path: String,
    pub files: usize,
    /// Lines in measured working-tree source. Consult `unmeasured_files`.
    pub lines: usize,
    /// Files unreadable or outside the 10 MiB/file and 32 MiB/project read budget.
    pub unmeasured_files: usize,
    pub symbols: usize,
    pub product_symbols: usize,
    pub languages: Vec<LanguageStat>,
    /// Fraction of indexed files marked as tests, in [0, 1].
    pub test_share: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OverviewHotSymbol {
    #[serde(
        default,
        skip_serializing_if = "crate::handle::is_unparseable_handle_str"
    )]
    pub handle: String,
    /// Symbol name; emitted when `handle` is omitted so the ranked row remains identifiable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Repository-relative file path; emitted when `handle` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    /// 1-based start line; emitted when `handle` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_start: Option<u32>,
    /// 0-based start column; emitted when `handle` is omitted to distinguish same-line definitions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col_start: Option<u32>,
    pub fan_in: u32,
    /// Name-based reference sites can conflate definitions and omit dynamic uses.
    pub counts_floor: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OverviewRecovery {
    pub command: String,
    pub why: String,
}

/// Health of the `codesage install-hooks` indexing hooks, derived from the
/// hooks directory, `.codesage/hooks.log`, and `.codesage/hook-index.lock`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HookHealth {
    /// Hook names carrying the codesage marker, in installation order.
    pub installed_hooks: Vec<String>,
    /// Timestamp text of the newest `hook start` line in `hooks.log`, as the
    /// hook logged it. `None` when no run was logged or the log is unreadable.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub last_run: Option<String>,
    /// Exit status of that run's `hook exit=` line. `None` when the run has
    /// not logged an exit: still running, killed before its EXIT trap, or
    /// written by a hook older than exit logging.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub last_exit: Option<i32>,
    /// State of the single-flight lock directory.
    pub lock: HookLockState,
}

/// The `.codesage/hook-index.lock` directory as observed. `held_dead` and
/// `held_no_pid` describe a lock no running hook owns: the hook reaps the
/// former on its next fire and the latter once it is 30 minutes old.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HookLockState {
    /// `absent`, `held_live`, `held_dead`, or `held_no_pid`.
    pub state: String,
    /// Pid recorded inside the lock, when present and well-formed.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pid: Option<u32>,
    /// Lock directory modification time as Unix seconds.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub since_unix: Option<u64>,
    /// `since_unix` rendered as UTC ISO 8601.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub since: Option<String>,
    /// Seconds the lock has been held, relative to the observation.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub age_secs: Option<u64>,
    /// True when the observer removed a dead-pid lock (only `codesage doctor`
    /// does; `project_overview` never reaps).
    pub reaped: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LanguageStat {
    pub language: Language,
    pub file_count: usize,
}

/// Index freshness. Structural drift is measured against git HEAD; semantic
/// coverage is reported as the number of files with embedding chunks.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FreshnessInfo {
    /// Drift classification: `fresh`, `behind_head`, `unrelated_ancestor`,
    /// `never_indexed`, `not_git`, or `unknown`.
    pub structural_kind: String,
    /// Human-readable one-line summary of the structural drift state.
    pub structural_summary: String,
    /// Commits between the indexed SHA and HEAD when behind on the same line.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub commits_behind: Option<u32>,
    /// Indexed files whose HEAD content differs from the indexed content.
    /// `commits_behind` counts commits, most of which may touch nothing the
    /// index holds; this counts the files a reindex would actually change.
    /// Absent when the comparison could not run.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub indexed_files_behind: Option<usize>,
    /// The comparison stopped at its candidate cap or time budget, so
    /// `indexed_files_behind` is a lower bound.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub indexed_files_behind_bounded: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub indexed_sha: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub head_sha: Option<String>,
    /// Files with at least one semantic chunk indexed.
    pub semantic_indexed_files: usize,
    /// True when any semantic chunks exist (a model is configured and the
    /// semantic pass has run).
    pub semantic_indexed: bool,
    /// Why semantic coverage could not be measured (for example a damaged or
    /// legacy `semantic_files` table). When present, `semantic_indexed_files`
    /// and `semantic_indexed` are not measurements; `codesage index --full`
    /// rebuilds the semantic state.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub semantic_unavailable: Option<String>,
    /// A full Git history rebuild saved across bounded `codesage git-index`
    /// runs. Absent when none is saved.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub history_rebuild: Option<HistoryRebuild>,
}

/// A full Git history rebuild that reads its commits in slices across
/// bounded `git-index` runs. Until it completes, history facts (churn, fixes,
/// coupling, authorship) describe the previously indexed head, or are absent
/// when history was never indexed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HistoryRebuild {
    /// `progressing`: the last run that worked on it saved commits or shrank
    /// its slice, and the next hook run continues it. A run that reached the
    /// rebuild but discarded what it read, because the numstat environment
    /// moved or its re-check exceeded its allowance, leaves the state as it
    /// was and records `note`, `last_discard_unix`, `discarding_since_unix`, and
    /// `discard_cause`; a re-check that ran out of time also halves the next
    /// slice. `no_progress`: that run
    /// saved nothing; `stalled` says why and a larger
    /// `CODESAGE_GIT_HISTORY_TIMEOUT_MS` is needed. `failed`: that run stopped
    /// on an error other than its deadline, which `stalled` holds. `parked`: a later pass
    /// brought history up to date without it, or `target_sha` is neither HEAD
    /// nor an ancestor of HEAD (or no longer exists), so no pass from HEAD
    /// resumes it; it is kept so a rebuild toward `target_sha` reuses the
    /// saved commits.
    pub state: String,
    /// `first_build` (no history indexed yet), `diverged` (the stored history
    /// head is not an ancestor of HEAD), `range_too_long` (reading the commits
    /// after the stored head exceeded the budget), or `full` (`git-index
    /// --full`, a changed history policy, or a rename an incremental pass
    /// cannot re-key).
    pub cause: String,
    /// Commit the rebuild indexes history at.
    pub target_sha: String,
    /// Stored history head when the rebuild started; absent on a first build.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stored_sha: Option<String>,
    pub commits_saved: usize,
    pub commits_total: usize,
    /// Commits the next run reads in its first slice.
    pub next_slice_commits: usize,
    /// Commits the last run that worked on it saved.
    pub last_run_saved: usize,
    /// Unix seconds of the last run that saved progress on it or changed its
    /// state; a run that only discarded what it read does not move it.
    pub updated_at_unix: i64,
    /// Why the last run saved nothing (`no_progress`) or the error it stopped
    /// on (`failed`). On a `parked` rebuild, the last such reason, kept for
    /// information.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stalled: Option<String>,
    /// Why a run stopped without changing this rebuild's state: one toward
    /// another commit that did not reach it, or one that discarded a plan or
    /// slice because the numstat environment changed while it was read or its
    /// re-check exceeded the re-check allowance. Informational.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
    /// Unix seconds of the last run that reached this rebuild but discarded
    /// what it read, when no run has saved progress on it since.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub last_discard_unix: Option<i64>,
    /// Unix seconds of the first such run since the last that saved progress.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub discarding_since_unix: Option<i64>,
    /// Why the last discarding run discarded what it read:
    /// `environment_changed` or `recheck_timeout`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub discard_cause: Option<String>,
    /// Consecutive re-plans that found no commits saved under their numstat
    /// environment while output was saved under another environment; a
    /// branch switch under an unchanged environment does not count. Saved
    /// output is kept for at most four environments, so a count of four or
    /// more means the environment changes between runs, or more environments
    /// alternate than are kept, and saved progress does not grow. Reset when
    /// a run resumes the rebuild under its environment and saves progress, and
    /// by any re-plan that is not a restart.
    #[serde(skip_serializing_if = "is_zero_usize", default)]
    pub restarts: usize,
}

fn is_zero_usize(count: &usize) -> bool {
    *count == 0
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FeatureKindCount {
    pub kind: FeatureKind,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TrustBoundaryCount {
    pub boundary: TrustBoundary,
    pub file_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EntrypointSummary {
    pub feature_id: String,
    pub kind: FeatureKind,
    pub title: String,
    pub entry_path: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub command: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub route: Option<String>,
}

/// Severity of a predicted review objection. Declaration order is the sort
/// order: `High` first.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ReviewSeverity {
    High,
    Medium,
    Low,
}

impl ReviewSeverity {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReviewSeverity::High => "high",
            ReviewSeverity::Medium => "medium",
            ReviewSeverity::Low => "low",
        }
    }
}

/// One predicted review objection for a patch. Composed from the same signals
/// that back aggregate `assess_risk`, `recommend_tests`, session checks, and feature
/// mapping; it adds no new analysis.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReviewObjection {
    pub severity: ReviewSeverity,
    /// Short machine code: `missing-tests`, `high-risk-file`, `blast-radius`,
    /// `fix-prone`, `hotspot`, `import-cycle`, `trust-boundary`,
    /// `feature-test-gap`, `stale-index`, `removed-symbol-callers`.
    pub category: String,
    /// One-line human-readable objection.
    pub title: String,
    /// Concrete evidence lines (counts, scores, file lists) a reviewer can check.
    pub evidence: Vec<String>,
    /// Files this objection concerns.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub files: Vec<String>,
    /// `true` when the objection's counts come from name-based reference
    /// extraction and are lower bounds: dynamic dispatch, reflection, and
    /// generated call sites leave no row. Omitted when `false`.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub counts_floor: bool,
}

/// Predicted review objections for a patch, severity-ranked. Read-only,
/// pre-commit. Reuses aggregate `assess_risk`, `recommend_tests`, drift, and feature
/// mapping rather than duplicating their logic.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReviewRehearsal {
    /// The files considered (the patch / working-tree set).
    pub files: Vec<String>,
    /// Objections, `High` first.
    pub objections: Vec<ReviewObjection>,
    /// Paste-ready summary lines (headline + risk summary + tests to run).
    pub summary_notes: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_category_classifies_tests() {
        assert_eq!(FileCategory::classify("tests/foo.rs"), FileCategory::Test);
        assert_eq!(
            FileCategory::classify("app/tests/UserTest.php"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("src/components/Button.test.tsx"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("src/utils.spec.ts"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("app/tests/UserTest.php"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("src/ext/iconv/tests/bug_001.phpt"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("pkg/auth_test.py"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("src/test/java/UserServiceTest.java"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("app/__tests__/helper.js"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("src/spec/helpers.rb"),
            FileCategory::Test
        );
    }

    #[test]
    fn reference_kind_json_uses_stable_snake_case_names() {
        assert_eq!(
            serde_json::to_string(&ReferenceKind::TraitUse).unwrap(),
            "\"trait_use\""
        );
        assert_eq!(
            serde_json::to_string(&ReferenceKind::TypeHint).unwrap(),
            "\"type_hint\""
        );
        assert_eq!(
            serde_json::to_string(&ReferenceKind::RouteHandler).unwrap(),
            "\"route_handler\""
        );

        assert_eq!(
            serde_json::from_str::<ReferenceKind>("\"trait_use\"").unwrap(),
            ReferenceKind::TraitUse
        );
        assert_eq!(
            serde_json::from_str::<ReferenceKind>("\"type_hint\"").unwrap(),
            ReferenceKind::TypeHint
        );
        assert_eq!(
            serde_json::from_str::<ReferenceKind>("\"route_handler\"").unwrap(),
            ReferenceKind::RouteHandler
        );

        assert_eq!(
            serde_json::from_str::<ReferenceKind>("\"traituse\"").unwrap(),
            ReferenceKind::TraitUse
        );
        assert_eq!(
            serde_json::from_str::<ReferenceKind>("\"typehint\"").unwrap(),
            ReferenceKind::TypeHint
        );
        assert_eq!(
            serde_json::from_str::<ReferenceKind>("\"routehandler\"").unwrap(),
            ReferenceKind::RouteHandler
        );
    }

    #[test]
    fn macro_call_reference_kind_round_trips_storage_and_json() {
        assert_eq!(ReferenceKind::MacroCall.as_str(), "macro_call");
        assert_eq!(
            ReferenceKind::parse("macro_call"),
            Some(ReferenceKind::MacroCall)
        );
        assert_eq!(
            serde_json::to_string(&ReferenceKind::MacroCall).unwrap(),
            "\"macro_call\""
        );
        assert_eq!(
            serde_json::from_str::<ReferenceKind>("\"macro_call\"").unwrap(),
            ReferenceKind::MacroCall
        );
    }

    #[test]
    fn file_category_does_not_misclassify_source_files_named_like_tests() {
        assert_eq!(
            FileCategory::classify("src/main/java/com/acme/Latest.java"),
            FileCategory::Source
        );
        assert_eq!(
            FileCategory::classify("src/main/java/com/acme/Manifests.java"),
            FileCategory::Source
        );
        assert_eq!(
            FileCategory::classify("app/Models/Latest.php"),
            FileCategory::Source
        );
        assert_eq!(
            FileCategory::classify("src/main/java/com/acme/UserServiceTest.java"),
            FileCategory::Test
        );
        assert_eq!(
            FileCategory::classify("src/main/java/com/acme/UserServiceTests.java"),
            FileCategory::Test
        );
    }

    #[test]
    fn file_category_classifies_configs() {
        assert_eq!(FileCategory::classify("Cargo.toml"), FileCategory::Config);
        assert_eq!(FileCategory::classify(".env"), FileCategory::Config);
        assert_eq!(
            FileCategory::classify("config/database.yml"),
            FileCategory::Config
        );
        assert_eq!(FileCategory::classify("package.json"), FileCategory::Config);
        assert_eq!(FileCategory::classify("nginx.conf"), FileCategory::Config);
    }

    #[test]
    fn file_category_classifies_source() {
        assert_eq!(FileCategory::classify("src/main.rs"), FileCategory::Source);
        assert_eq!(
            FileCategory::classify("app/Services/AuthService.php"),
            FileCategory::Source
        );
        assert_eq!(
            FileCategory::classify("pkg/handlers.py"),
            FileCategory::Source
        );
        assert_eq!(
            FileCategory::classify("src/components/Button.tsx"),
            FileCategory::Source
        );
    }

    #[test]
    fn impact_target_serializes_with_discriminator() {
        let sym = ImpactTarget::Symbol { name: "Foo".into() };
        let json = serde_json::to_string(&sym).unwrap();
        assert!(json.contains("\"type\":\"symbol\""));
        assert!(json.contains("\"name\":\"Foo\""));

        let file = ImpactTarget::File {
            path: "src/a.rs".into(),
        };
        let json = serde_json::to_string(&file).unwrap();
        assert!(json.contains("\"type\":\"file\""));
        assert!(json.contains("\"path\":\"src/a.rs\""));
    }

    #[test]
    fn a_handle_outranks_the_file_heuristic_and_the_flag() {
        match ImpactTarget::from_hint("sym:src/a.rs#run".into(), None) {
            ImpactTarget::Symbol { name } => assert_eq!(name, "sym:src/a.rs#run"),
            other => panic!("a symbol handle carries slashes but names a symbol: {other:?}"),
        }
        match ImpactTarget::from_hint("sym:src/a.rs#run".into(), Some(true)) {
            ImpactTarget::Symbol { name } => assert_eq!(name, "sym:src/a.rs#run"),
            other => panic!("the handle outranks an explicit file flag: {other:?}"),
        }
        match ImpactTarget::from_hint("file:src/a.rs".into(), None) {
            ImpactTarget::File { path } => assert_eq!(path, "src/a.rs", "the handle is unwrapped"),
            other => panic!("a file handle names a file: {other:?}"),
        }
        for kept in ["dir:src", "chunk:src/a.rs:1-9"] {
            match ImpactTarget::from_hint(kept.into(), Some(true)) {
                ImpactTarget::File { path } => assert_eq!(
                    path, kept,
                    "a handle the walk cannot seed from is kept for the resolver to refuse"
                ),
                other => panic!("{kept}: {other:?}"),
            }
        }
        match ImpactTarget::from_hint("feat_0123456789abcdef".into(), Some(true)) {
            ImpactTarget::Symbol { name } => assert_eq!(name, "feat_0123456789abcdef"),
            other => panic!("a feature handle is kept verbatim: {other:?}"),
        }

        let bundle = ExportRequest::from_target("sym:src/a.rs#run".into(), false, 5, false, false);
        assert_eq!(bundle.symbol.as_deref(), Some("sym:src/a.rs#run"));
        assert_eq!(bundle.query, None, "a handle is never a search query");
    }

    #[test]
    fn impact_target_heuristic_keeps_dotted_symbols_as_symbols() {
        match ImpactTarget::from_hint("Repository.find".into(), None) {
            ImpactTarget::Symbol { name } => assert_eq!(name, "Repository.find"),
            other => panic!("dotted method target must stay a symbol, got {other:?}"),
        }

        match ImpactTarget::from_hint("fmt.Println".into(), None) {
            ImpactTarget::Symbol { name } => assert_eq!(name, "fmt.Println"),
            other => panic!("Go selector target must stay a symbol, got {other:?}"),
        }

        match ImpactTarget::from_hint("App\\Repository\\find".into(), None) {
            ImpactTarget::Symbol { name } => assert_eq!(name, "App\\Repository\\find"),
            other => panic!("PHP qualified target must stay a symbol, got {other:?}"),
        }
    }

    #[test]
    fn impact_target_heuristic_still_detects_file_like_targets() {
        match ImpactTarget::from_hint("src/main.rs".into(), None) {
            ImpactTarget::File { path } => assert_eq!(path, "src/main.rs"),
            other => panic!("slash path must be a file target, got {other:?}"),
        }

        match ImpactTarget::from_hint("Cargo.toml".into(), None) {
            ImpactTarget::File { path } => assert_eq!(path, "Cargo.toml"),
            other => panic!("known file extension must be a file target, got {other:?}"),
        }

        match ImpactTarget::from_hint("UserService.java".into(), None) {
            ImpactTarget::File { path } => assert_eq!(path, "UserService.java"),
            other => panic!(".java target must be a file target, got {other:?}"),
        }
    }

    #[test]
    fn impact_target_heuristic_detects_mts_cts_targets() {
        for name in ["worker.mts", "legacy.cts", "worker.mjs", "legacy.cjs"] {
            match ImpactTarget::from_hint(name.into(), None) {
                ImpactTarget::File { path } => assert_eq!(path, name),
                other => panic!("{name} must be a file target, got {other:?}"),
            }
        }
    }

    /// Regression trap: the `legend` field on RiskDiffAssessment / RiskBatchAssessment
    /// is serialized as `_legend` (not `legend`). Agent prompts and downstream
    /// docs reference the underscore form. If the `serde(rename = "_legend")`
    /// annotation is dropped, the JSON key changes silently and every prompt
    /// that mentions `_legend` becomes wrong.
    #[test]
    fn legend_serializes_with_underscore_prefix() {
        let assert_underscored = |json: &str| {
            assert!(
                json.contains("\"_legend\""),
                "expected `_legend` key in JSON, got {json}"
            );
            assert!(
                !json.contains("\"legend\""),
                "the unprefixed `legend` key must NOT leak into JSON, got {json}"
            );
        };

        let mut diff = RiskDiffAssessment::default();
        diff.legend
            .insert("T".to_string(), "test gap: …".to_string());
        assert_underscored(&serde_json::to_string(&diff).unwrap());

        let mut batch = RiskBatchAssessment::default();
        batch
            .legend
            .insert("NG".to_string(), "no git history…".to_string());
        assert_underscored(&serde_json::to_string(&batch).unwrap());
    }

    #[test]
    fn empty_legend_is_omitted_from_json() {
        let a = RiskDiffAssessment::default();
        let json = serde_json::to_string(&a).unwrap();
        assert!(
            !json.contains("_legend"),
            "empty legend must be omitted, got {json}"
        );

        let b = RiskBatchAssessment::default();
        let json = serde_json::to_string(&b).unwrap();
        assert!(
            !json.contains("_legend"),
            "empty legend must be omitted, got {json}"
        );
    }

    /// Backward compatibility: payloads serialized before the structured
    /// `found` field existed must deserialize as `found=true`; absence of
    /// the field meant a success result under the old prose-sentinel scheme.
    #[test]
    fn found_defaults_to_true_when_absent() {
        let bundle: ContextBundle =
            serde_json::from_str(r#"{"target_description":"symbol: foo","primary":[]}"#).unwrap();
        assert!(bundle.found);
        assert!(!bundle.bounded);
        assert!(
            serde_json::to_value(&bundle)
                .unwrap()
                .get("bounded")
                .is_none()
        );
        assert!(
            serde_json::to_value(ImpactReport::default())
                .unwrap()
                .get("bounded")
                .is_none()
        );

        let report: CouplingReport =
            serde_json::from_str(r#"{"coupled":[],"file_indexed":true,"file_commits":4}"#).unwrap();
        assert!(report.found);
    }

    /// A `find_coupling` row serialized before recurrence and confidence
    /// existed must still deserialize: recurrence reads 1 (one window, the
    /// pre-column meaning), the probabilities 0.0 (unknown), `recurring`
    /// false.
    #[test]
    fn co_change_entry_defaults_recurrence_fields_when_absent() {
        let entry: CoChangeEntry = serde_json::from_str(
            r#"{"file":"src/b.rs","weight":2.5,"count":4,"last_observed_at":1700000000}"#,
        )
        .unwrap();
        assert_eq!(entry.recurrence, 1);
        assert_eq!(entry.span_days, 0);
        assert!(
            entry.span_known,
            "absent field means a pre-span payload, read as known"
        );
        assert_eq!(entry.confidence, 0.0);
        assert_eq!(entry.reverse_confidence, 0.0);
        assert_eq!(entry.p_cochange, 0.0);
        assert_eq!(entry.p_reverse, 0.0);
        assert!(!entry.recurring);

        let round_trip: CoChangeEntry = serde_json::from_str(
            &serde_json::to_string(&CoChangeEntry {
                handle: "file:src/b.rs".to_string(),
                file: "src/b.rs".to_string(),
                weight: 2.5,
                count: 4,
                last_observed_at: None,
                recurrence: 3,
                span_days: 200,
                span_known: true,
                confidence: 0.4,
                reverse_confidence: 1.0,
                p_cochange: 0.4,
                p_reverse: 1.0,
                recurring: true,
            })
            .unwrap(),
        )
        .unwrap();
        assert_eq!(round_trip.recurrence, 3);
        assert!(round_trip.recurring);
        assert_eq!(round_trip.confidence, 0.4);
        assert_eq!(round_trip.reverse_confidence, 1.0);
        assert_eq!(round_trip.p_cochange, 0.4);
        assert_eq!(round_trip.p_reverse, 1.0);
    }

    /// Shaped like a real hotspot: ten coupled files (the `co_changes_for`
    /// cap), a small cycle, two boundaries, notes, one top symbol.
    fn risk_fixture() -> RiskAssessment {
        RiskAssessment {
            author_concentration: None,
            found: true,
            file: "src/lib.rs".to_string(),
            score: 0.61,
            unscored: false,
            verbose: true,
            churn_score: 12.5,
            churn_percentile: 0.94,
            fix_ratio: 0.31,
            total_commits: 16,
            fix_count: 5,
            dependent_files: 5,
            coupled_files: 10,
            test_gap: false,
            in_cycle: true,
            cycle_size: 3,
            cycle_files: vec!["src/a.rs".to_string(), "src/b.rs".to_string()],
            lazy_edges: 0,
            top_coupled: (0..10)
                .map(|i| CoChangeEntry {
                    handle: format!("file:src/coupled_{i}.rs"),
                    file: format!("src/coupled_{i}.rs"),
                    weight: 7.5 - f64::from(i) * 0.4,
                    count: 12 - i,
                    last_observed_at: Some(1_788_000_000),
                    recurrence: 2,
                    span_days: 120,
                    span_known: true,
                    confidence: 0.5,
                    reverse_confidence: 0.75,
                    p_cochange: 0.5,
                    p_reverse: 0.75,
                    recurring: true,
                })
                .collect(),
            trust_boundaries: vec![TrustBoundary::Filesystem, TrustBoundary::Database],
            notes: vec![
                "hotspot: churn percentile 94%".to_string(),
                "in import cycle of 3 files: src/a.rs, src/b.rs".to_string(),
            ],
            top_symbols: vec![TopSymbol {
                name: "run".to_string(),
                line: 10,
                kind: "function".to_string(),
                why: "hot: 142 lines, 38 refs, in 3-file cycle".to_string(),
                shared: false,
                bounded: false,
            }],
        }
    }

    const RISK_VERBOSE_ONLY_KEYS: [&str; 11] = [
        "churn_score",
        "churn_percentile",
        "fix_ratio",
        "total_commits",
        "fix_count",
        "dependent_files",
        "coupled_files",
        "test_gap",
        "in_cycle",
        "cycle_size",
        "top_coupled",
    ];

    fn json_keys(json: &str) -> Vec<String> {
        // serde_json's Map is sorted, so read key order off the wire text.
        let value: serde_json::Value = serde_json::from_str(json).unwrap();
        let mut keyed: Vec<(usize, String)> = value
            .as_object()
            .unwrap()
            .keys()
            .map(|k| (json.find(&format!("\"{k}\":")).unwrap(), k.clone()))
            .collect();
        keyed.sort();
        keyed.into_iter().map(|(_, k)| k).collect()
    }

    /// The MCP default hides the decomposition and `top_coupled` but keeps
    /// `cycle_files` (the staleness scan and the cycle notes depend on it);
    /// `verbose` keeps the pre-trim field set and order.
    #[test]
    fn risk_assessment_verbose_switch_gates_wire_fields() {
        let full = risk_fixture();
        let full_json = serde_json::to_string(&full).unwrap();
        assert_eq!(
            json_keys(&full_json),
            [
                "found",
                "file",
                "handle",
                "score",
                "churn_score",
                "churn_percentile",
                "fix_ratio",
                "total_commits",
                "fix_count",
                "dependent_files",
                "coupled_files",
                "test_gap",
                "in_cycle",
                "cycle_size",
                "cycle_files",
                "top_coupled",
                "trust_boundaries",
                "notes",
                "top_symbols",
            ]
        );
        assert!(!full_json.contains("\"verbose\""));

        let mut trimmed = risk_fixture();
        trimmed.set_verbose(false);
        let trimmed_json = serde_json::to_string(&trimmed).unwrap();
        assert_eq!(
            json_keys(&trimmed_json),
            [
                "found",
                "file",
                "handle",
                "score",
                "cycle_files",
                "trust_boundaries",
                "notes",
                "top_symbols"
            ]
        );
        for key in RISK_VERBOSE_ONLY_KEYS {
            assert!(
                !trimmed_json.contains(&format!("\"{key}\"")),
                "`{key}` leaked into the trimmed payload: {trimmed_json}"
            );
        }

        // The hidden fields measured ~48% of a real assess_risk_batch payload.
        let saved = full_json.len() - trimmed_json.len();
        assert!(
            saved * 100 >= full_json.len() * 48,
            "expected >=48% reduction, got {saved}/{} bytes",
            full_json.len()
        );
    }

    /// `unscored` qualifies `score`, so the verbose switch must not hide it
    /// and the hand-written `Serialize` must place it beside the number it
    /// disclaims. A scored assessment keeps the key off the wire entirely.
    #[test]
    fn risk_assessment_unscored_reaches_the_wire_in_both_verbosities() {
        let mut scored = risk_fixture();
        for verbose in [true, false] {
            scored.set_verbose(verbose);
            let json = serde_json::to_string(&scored).unwrap();
            assert!(
                !json.contains("unscored"),
                "a scored assessment must not emit the key: {json}"
            );
        }

        let mut unscored = risk_fixture();
        unscored.unscored = true;
        for verbose in [true, false] {
            unscored.set_verbose(verbose);
            let json = serde_json::to_string(&unscored).unwrap();
            let keys = json_keys(&json);
            assert_eq!(
                &keys[..5],
                ["found", "file", "handle", "score", "unscored"],
                "unscored must sit next to the score it qualifies: {json}"
            );
            let mut back: RiskAssessment = serde_json::from_str(&json).unwrap();
            back.set_verbose(verbose);
            assert!(back.unscored, "unscored must round-trip: {json}");
            if verbose {
                assert_eq!(format!("{back:?}"), format!("{unscored:?}"));
            }
        }
    }

    /// A caller-echoed path that is not repository-relative gets no handle,
    /// since `Handle::parse` would reject it.
    #[test]
    fn risk_assessment_omits_handle_for_paths_outside_the_repository() {
        for hostile in ["../../../etc/passwd", "/etc/passwd", "src\\x.rs"] {
            let mut risk = risk_fixture();
            risk.file = hostile.to_string();
            risk.found = false;
            let json: serde_json::Value = serde_json::to_value(&risk).unwrap();
            assert!(json.get("handle").is_none(), "{hostile}: {json}");
            assert_eq!(json["file"], hostile);
        }
        let json: serde_json::Value = serde_json::to_value(risk_fixture()).unwrap();
        assert_eq!(json["handle"], "file:src/lib.rs");
    }

    /// Guards the hand-written `Serialize`: a field added to the struct but
    /// forgotten in the impl would come back at its default here and fail the
    /// `Debug` comparison. `verbose` is the exception: it never reaches the
    /// wire, so it parses back false and is re-armed before comparing.
    #[test]
    fn risk_assessment_verbose_round_trips_every_field() {
        let full = risk_fixture();
        let json = serde_json::to_string(&full).unwrap();
        let mut back: RiskAssessment = serde_json::from_str(&json).unwrap();
        assert!(
            !back.verbose,
            "verbose is a wire switch, never serialized: parsing must not claim it"
        );
        back.set_verbose(true);
        assert_eq!(format!("{back:?}"), format!("{full:?}"));
    }

    /// A trimmed payload (what an agent gets by default) still deserializes:
    /// the hidden scalars fall back to their defaults, and the parsed value
    /// must not claim `verbose`, since re-emitting it would fabricate the
    /// zeroed scalars as measurements.
    #[test]
    fn risk_assessment_trimmed_payload_deserializes() {
        let mut trimmed = risk_fixture();
        trimmed.set_verbose(false);
        let json = serde_json::to_string(&trimmed).unwrap();
        let back: RiskAssessment = serde_json::from_str(&json).unwrap();
        assert!(back.found);
        assert!(
            !back.verbose,
            "a trimmed payload must parse as non-verbose, or re-serializing it fabricates scalars"
        );
        assert_eq!(back.score, 0.61);
        assert_eq!(back.churn_score, 0.0);
        assert_eq!(back.cycle_size, 0);
        assert_eq!(
            back.cycle_files.len(),
            2,
            "cycle_files is not verbose-gated"
        );
        assert!(back.top_coupled.is_empty());
        assert_eq!(back.notes.len(), 2);
        let trimmed_again = serde_json::to_string(&back).unwrap();
        assert_eq!(
            json_keys(&trimmed_again),
            json_keys(&json),
            "re-emitting a parsed trimmed payload must not fabricate verbose fields"
        );
    }

    /// Batch and diff containers propagate the switch into every entry,
    /// including the detail kept inside directory clusters.
    #[test]
    fn risk_containers_propagate_verbose_switch() {
        let mut batch = RiskBatchAssessment {
            files: vec![risk_fixture(), risk_fixture()],
            legend: BTreeMap::new(),
        };
        batch.set_verbose(false);
        let json = serde_json::to_string(&batch).unwrap();
        assert!(!json.contains("\"top_coupled\""), "{json}");

        let mut diff = RiskDiffAssessment {
            files: vec![risk_fixture()],
            clustered_directories: vec![ClusteredDirectory {
                handle: "dir:src".to_string(),
                directory: "src".to_string(),
                count: 5,
                top_files: vec![risk_fixture()],
                omitted_files: vec!["src/x.rs".to_string()],
            }],
            ..RiskDiffAssessment::default()
        };
        diff.set_verbose(false);
        let json = serde_json::to_string(&diff).unwrap();
        assert!(!json.contains("\"top_coupled\""), "{json}");
        assert!(!json.contains("\"churn_score\""), "{json}");
    }

    fn symbol_fixture(qualified_name: &str) -> Symbol {
        Symbol {
            name: "open".to_string(),
            qualified_name: qualified_name.to_string(),
            kind: SymbolKind::Method,
            file_path: "src/db.rs".to_string(),
            line_start: 10,
            line_end: 20,
            col_start: 4,
            col_end: 5,
            rationale: Vec::new(),
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        }
    }

    /// `qualified_name` travels only when it adds information; columns never
    /// do. Both directions restore the struct.
    #[test]
    fn symbol_wire_drops_columns_and_redundant_qualified_name() {
        let bare = symbol_fixture("open");
        let json = serde_json::to_string(&bare).unwrap();
        assert_eq!(
            json,
            r#"{"handle":"sym:src/db.rs#open","name":"open","kind":"method","file_path":"src/db.rs","line_start":10,"line_end":20}"#
        );
        let back: Symbol = serde_json::from_str(&json).unwrap();
        assert_eq!(back.qualified_name, "open");
        assert_eq!(back.col_start, 0);
        assert!(!back.overloaded);

        let qualified = symbol_fixture("Database::open");
        let json = serde_json::to_string(&qualified).unwrap();
        assert_eq!(
            json_keys(&json),
            [
                "handle",
                "name",
                "qualified_name",
                "kind",
                "file_path",
                "line_start",
                "line_end"
            ]
        );
        assert!(
            json.contains(r#""handle":"sym:src/db.rs#Database::open""#),
            "{json}"
        );
        let back: Symbol = serde_json::from_str(&json).unwrap();
        assert_eq!(back.qualified_name, "Database::open");
        assert_eq!(back.name, "open");

        // Pre-trim payloads that still carry columns are accepted.
        let legacy: Symbol = serde_json::from_str(
            r#"{"name":"open","qualified_name":"open","kind":"method","file_path":"src/db.rs","line_start":10,"line_end":20,"col_start":4,"col_end":5}"#,
        )
        .unwrap();
        assert_eq!(legacy.col_start, 4);
        assert_eq!(legacy.col_end, 5);
    }

    /// `visibility` travels only when known, last on the wire, and an absent
    /// key reads back as unknown.
    #[test]
    fn symbol_wire_emits_visibility_only_when_known() {
        let mut known = symbol_fixture("open");
        known.visibility = Some(Visibility::File);
        let value = serde_json::to_value(&known).unwrap();
        assert_eq!(value["visibility"], "file", "{value}");
        let json = serde_json::to_string(&known).unwrap();
        assert_eq!(
            json_keys(&json),
            [
                "handle",
                "name",
                "kind",
                "file_path",
                "line_start",
                "line_end",
                "visibility"
            ]
        );
        let back: Symbol = serde_json::from_value(value).unwrap();
        assert_eq!(back.visibility, Some(Visibility::File));

        let unknown = serde_json::to_value(symbol_fixture("open")).unwrap();
        assert!(unknown.get("visibility").is_none(), "{unknown}");
        let back: Symbol = serde_json::from_value(unknown).unwrap();
        assert_eq!(back.visibility, None);
    }

    /// An overloaded definition emits `@line_start` and the flag survives a
    /// round trip through the wire.
    #[test]
    fn symbol_wire_carries_overload_line_in_handle() {
        let mut sym = symbol_fixture("Database::open");
        sym.overloaded = true;
        let json = serde_json::to_string(&sym).unwrap();
        assert!(
            json.contains(r#""handle":"sym:src/db.rs#Database::open@10""#),
            "{json}"
        );
        let back: Symbol = serde_json::from_str(&json).unwrap();
        assert!(back.overloaded);
        assert!(!back.same_line_overload);
        assert_eq!(back.handle().to_string(), "sym:src/db.rs#Database::open@10");

        // A handleless same-line overload must remain handleless across a wire
        // round trip rather than fabricating a bare `sym:` handle.
        let mut colliding = symbol_fixture("Database::open");
        colliding.overloaded = true;
        colliding.same_line_overload = true;
        let wire = serde_json::to_string(&colliding).unwrap();
        assert!(!wire.contains("\"handle\""), "{wire}");
        let round_tripped: Symbol = serde_json::from_str(&wire).unwrap();
        assert!(round_tripped.same_line_overload);
        assert_eq!(round_tripped.try_handle(), None);
        let reserialized = serde_json::to_string(&round_tripped).unwrap();
        assert!(!reserialized.contains("\"handle\""), "{reserialized}");

        // A mismatched `handle` (wrong path, name, or line) must not fabricate
        // a bare or `@line` handle for the declared symbol.
        let mut mismatched: serde_json::Value = serde_json::to_value(&sym).unwrap();
        mismatched["handle"] = serde_json::json!("sym:src/other.rs#Other::open@99");
        let decoded_mismatch: Symbol = serde_json::from_value(mismatched).unwrap();
        assert!(decoded_mismatch.same_line_overload);
        assert_eq!(decoded_mismatch.try_handle(), None);
    }

    #[test]
    fn symbol_wire_keeps_rationale_when_present() {
        let mut sym = symbol_fixture("open");
        sym.rationale.push(RationaleEntry {
            kind: RationaleKind::Why,
            text: "keeps the pool warm".to_string(),
            line_start: 8,
            line_end: 9,
        });
        let json = serde_json::to_string(&sym).unwrap();
        assert!(json.contains("\"rationale\""), "{json}");
        assert!(!json.contains("\"col_start\""), "{json}");
        assert!(!json.contains("\"col_end\""), "{json}");
        let back: Symbol = serde_json::from_str(&json).unwrap();
        let expected = Symbol {
            col_start: 0,
            col_end: 0,
            ..sym
        };
        assert_eq!(back, expected);
    }

    #[test]
    fn reference_wire_drops_column() {
        let r = Reference {
            macro_mask: 0,
            from_file: "src/a.rs".to_string(),
            from_symbol: Some("a::run".to_string()),
            to_name: "open".to_string(),
            kind: ReferenceKind::Call,
            line: 12,
            col: 8,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        };
        let json = serde_json::to_string(&r).unwrap();
        assert!(!json.contains("\"col\""), "{json}");
        let back: Reference = serde_json::from_str(&json).unwrap();
        assert_eq!(back.col, 0);
        assert_eq!(back.line, 12);
    }

    /// `from` derives from the stored caller (plus `from_line` for an
    /// overloaded caller); `to` travels only once the graph layer resolves
    /// it. Both are omitted, not null, when absent.
    #[test]
    fn reference_wire_carries_from_and_to_handles() {
        let mut r = Reference {
            macro_mask: 0,
            lazy: false,
            type_checking: false,
            from_file: "src/a.rs".to_string(),
            from_symbol: Some("a::run".to_string()),
            to_name: "open".to_string(),
            kind: ReferenceKind::Call,
            line: 12,
            col: 8,
            to: None,
            from_line: None,
            is_test: false,
        };
        let json: serde_json::Value = serde_json::to_value(&r).unwrap();
        assert_eq!(json["from"], "sym:src/a.rs#a::run");
        assert!(json.get("to").is_none(), "{json}");
        assert_eq!(
            json_keys(&serde_json::to_string(&r).unwrap()),
            [
                "from_file",
                "from_symbol",
                "from",
                "to_name",
                "kind",
                "line"
            ]
        );

        r.to = Some("sym:src/db.rs#Database::open".to_string());
        r.from_line = Some(10);
        let json: serde_json::Value = serde_json::to_value(&r).unwrap();
        assert_eq!(json["from"], "sym:src/a.rs#a::run@10");
        assert_eq!(json["to"], "sym:src/db.rs#Database::open");
        let back: Reference = serde_json::from_value(json).unwrap();
        assert_eq!(back.to.as_deref(), Some("sym:src/db.rs#Database::open"));
        assert_eq!(back.from_line, Some(10));
        assert_eq!(
            back.from_handle().map(|h| h.to_string()).as_deref(),
            Some("sym:src/a.rs#a::run@10")
        );

        // Same-line overload suppression (`AMBIGUOUS_FROM_LINE`) must survive
        // deserialization so re-serializing does not fabricate a bare `from`.
        r.from_line = Some(Reference::AMBIGUOUS_FROM_LINE);
        let suppressed_json = serde_json::to_value(&r).unwrap();
        assert!(suppressed_json.get("from").is_none(), "{suppressed_json}");
        let round_tripped: Reference = serde_json::from_value(suppressed_json).unwrap();
        assert_eq!(
            round_tripped.from_line,
            Some(Reference::AMBIGUOUS_FROM_LINE)
        );
        assert_eq!(round_tripped.from_handle(), None);
        let reserialized = serde_json::to_value(&round_tripped).unwrap();
        assert!(reserialized.get("from").is_none(), "{reserialized}");

        // A `from` handle whose path, symbol, or line disagrees with the
        // declared caller or reference position must not attach its line or
        // clear suppression.
        for bogus in [
            "sym:src/other.rs#a::run@10",
            "sym:src/a.rs#other::run@10",
            "sym:src/other.rs#a::run",
            "sym:src/a.rs#a::run@99",
            "sym:src/a.rs#a::run@0",
        ] {
            let mut mismatched = serde_json::to_value(&r).unwrap();
            mismatched["from"] = serde_json::json!(bogus);
            let decoded: Reference = serde_json::from_value(mismatched).unwrap();
            assert_eq!(
                decoded.from_line,
                Some(Reference::AMBIGUOUS_FROM_LINE),
                "{bogus}"
            );
            assert_eq!(decoded.from_handle(), None, "{bogus}");
            assert!(
                serde_json::to_value(&decoded)
                    .unwrap()
                    .get("from")
                    .is_none(),
                "{bogus}"
            );
        }

        r.from_symbol = None;
        r.from_line = None;
        let json: serde_json::Value = serde_json::to_value(&r).unwrap();
        assert!(json.get("from").is_none(), "{json}");
        let file_scope: Reference = serde_json::from_value(json).unwrap();
        assert_eq!(file_scope.from_line, None);
        assert_eq!(file_scope.from_handle(), None);
    }

    #[test]
    fn search_result_wire_carries_chunk_handle() {
        let result = SearchResult {
            trace: None,
            file_path: "src/lib.rs".to_string(),
            language: Language::Rust,
            content: "fn main() {}".to_string(),
            start_line: 3,
            end_line: 9,
            score: 0.5,
            symbols: Vec::new(),
        };
        let json: serde_json::Value = serde_json::to_value(&result).unwrap();
        assert_eq!(json["handle"], "chunk:src/lib.rs:3-9");
        assert!(json.get("symbols").is_none(), "{json}");
        let back: SearchResult = serde_json::from_value(json).unwrap();
        assert_eq!(back.handle().to_string(), "chunk:src/lib.rs:3-9");
    }

    #[test]
    fn wire_omits_handles_when_path_is_unparseable() {
        let mut sym = symbol_fixture("open");
        sym.file_path = "src/a\\b.rs".to_string();
        let sym_json = serde_json::to_value(&sym).unwrap();
        assert!(
            sym_json.get("handle").is_none(),
            "Symbol must omit unparseable handle: {sym_json}"
        );

        let r = Reference {
            macro_mask: 0,
            from_file: "src/a\\b.rs".to_string(),
            from_symbol: Some("caller".to_string()),
            to_name: "open".to_string(),
            kind: ReferenceKind::Call,
            line: 12,
            col: 0,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        };
        let ref_json = serde_json::to_value(&r).unwrap();
        assert!(
            ref_json.get("from").is_none(),
            "Reference must omit unparseable from handle: {ref_json}"
        );

        let chunk = SearchResult {
            trace: None,
            file_path: "src/a\\b.rs".to_string(),
            language: Language::Rust,
            content: "fn main() {}".to_string(),
            start_line: 3,
            end_line: 9,
            score: 0.5,
            symbols: Vec::new(),
        };
        let chunk_json = serde_json::to_value(&chunk).unwrap();
        assert!(
            chunk_json.get("handle").is_none(),
            "SearchResult must omit unparseable handle: {chunk_json}"
        );

        let inverted = SearchResult {
            file_path: "src/lib.rs".to_string(),
            start_line: 9,
            end_line: 3,
            ..chunk
        };
        let inverted_json = serde_json::to_value(&inverted).unwrap();
        assert!(
            inverted_json.get("handle").is_none(),
            "SearchResult must omit inverted-range handle: {inverted_json}"
        );
    }

    #[test]
    fn reference_to_omits_nonempty_invalid_handles_and_preserves_valid_ones() {
        for bad in [
            "sym:src/a\\b.rs#foo",
            "sym:src/a\nb.rs#foo",
            "sym:src/a#b.rs#foo",
            "",
            "not-a-handle",
        ] {
            let r = Reference {
                macro_mask: 0,
                from_file: "src/a.rs".to_string(),
                from_symbol: Some("caller".to_string()),
                to_name: "foo".to_string(),
                kind: ReferenceKind::Call,
                line: 12,
                col: 0,
                lazy: false,
                type_checking: false,
                to: Some(bad.to_string()),
                from_line: None,
                is_test: false,
            };
            let json = serde_json::to_value(&r).unwrap();
            assert!(
                json.get("to").is_none(),
                "Reference.to must omit invalid handle {bad:?}: {json}"
            );
            assert_eq!(json["from"], "sym:src/a.rs#caller");
        }

        let valid = Reference {
            macro_mask: 0,
            from_file: "src/a.rs".to_string(),
            from_symbol: Some("caller".to_string()),
            to_name: "foo".to_string(),
            kind: ReferenceKind::Call,
            line: 12,
            col: 0,
            lazy: false,
            type_checking: false,
            to: Some("sym:src/b.rs#foo".to_string()),
            from_line: None,
            is_test: false,
        };
        let json = serde_json::to_value(&valid).unwrap();
        assert_eq!(json["to"], "sym:src/b.rs#foo");
    }

    #[test]
    fn remaining_handle_fields_omit_invalid_handles_and_schemas_match_wire() {
        for bad in [
            "sym:src/a\\b.rs#foo",
            "sym:src/a\nb.rs#foo",
            "sym:src/a#b.rs#foo",
            "",
            "not-a-handle",
        ] {
            let sibling = SiblingSymbol {
                handle: bad.to_string(),
                name: "foo".to_string(),
                kind: SymbolKind::Function,
                line: 1,
            };
            let sibling_json = serde_json::to_value(&sibling).unwrap();
            assert!(
                sibling_json.get("handle").is_none(),
                "SiblingSymbol must omit invalid handle {bad:?}: {sibling_json}"
            );

            let step = CallPathStep {
                handle: bad.to_string(),
                name: "foo".to_string(),
                qualified_name: "foo".to_string(),
                file_path: "src/a.rs".to_string(),
                line_start: 1,
                call_line: None,
            };
            let step_json = serde_json::to_value(&step).unwrap();
            assert!(
                step_json.get("handle").is_none(),
                "CallPathStep must omit invalid handle {bad:?}: {step_json}"
            );

            let hot = OverviewHotSymbol {
                handle: bad.to_string(),
                name: Some("foo".to_string()),
                file_path: Some("src/a.rs".to_string()),
                line_start: Some(1),
                col_start: Some(4),
                fan_in: 3,
                counts_floor: true,
            };
            let hot_json = serde_json::to_value(&hot).unwrap();
            assert!(
                hot_json.get("handle").is_none(),
                "OverviewHotSymbol must omit invalid handle {bad:?}: {hot_json}"
            );
            assert_eq!(hot_json["name"], "foo");
            assert_eq!(hot_json["file_path"], "src/a.rs");
            assert_eq!(hot_json["line_start"], 1);
            assert_eq!(hot_json["col_start"], 4);

            let card = DescribeCard {
                handle: bad.to_string(),
                kind: TargetKind::Symbol,
                sections: std::collections::BTreeMap::new(),
            };
            let card_json = serde_json::to_value(&card).unwrap();
            assert!(
                card_json.get("handle").is_none(),
                "DescribeCard must omit invalid handle {bad:?}: {card_json}"
            );
        }

        let valid_sibling = serde_json::to_value(SiblingSymbol {
            handle: "sym:src/a.rs#foo".to_string(),
            name: "foo".to_string(),
            kind: SymbolKind::Function,
            line: 1,
        })
        .unwrap();
        assert_eq!(valid_sibling["handle"], "sym:src/a.rs#foo");

        let valid_step = serde_json::to_value(CallPathStep {
            handle: "sym:src/a.rs#foo".to_string(),
            name: "foo".to_string(),
            qualified_name: "foo".to_string(),
            file_path: "src/a.rs".to_string(),
            line_start: 1,
            call_line: None,
        })
        .unwrap();
        assert_eq!(valid_step["handle"], "sym:src/a.rs#foo");

        let valid_hot = serde_json::to_value(OverviewHotSymbol {
            handle: "sym:src/a.rs#foo".to_string(),
            name: None,
            file_path: None,
            line_start: None,
            col_start: None,
            fan_in: 3,
            counts_floor: true,
        })
        .unwrap();
        assert_eq!(valid_hot["handle"], "sym:src/a.rs#foo");
        assert!(valid_hot.get("name").is_none());
        assert!(valid_hot.get("col_start").is_none());

        // Schemas for types that can omit `handle` must declare `handle` as optional string.
        for (name, schema) in [
            ("Symbol", schemars::schema_for!(Symbol)),
            ("SearchResult", schemars::schema_for!(SearchResult)),
            ("RiskAssessment", schemars::schema_for!(RiskAssessment)),
            ("SiblingSymbol", schemars::schema_for!(SiblingSymbol)),
            ("CallPathStep", schemars::schema_for!(CallPathStep)),
            (
                "OverviewHotSymbol",
                schemars::schema_for!(OverviewHotSymbol),
            ),
            ("DescribeCard", schemars::schema_for!(DescribeCard)),
        ] {
            let value = serde_json::to_value(&schema).unwrap();
            assert_eq!(
                value["properties"]["handle"]["type"],
                serde_json::json!("string"),
                "{name}: schema must declare string `handle`: {value}"
            );
            assert!(
                !value["required"]
                    .as_array()
                    .is_some_and(|req| req.iter().any(|k| k == "handle")),
                "{name}: omittable `handle` must not be required in schema: {value}"
            );
        }
    }

    #[test]
    fn coverage_fraction_counts_unsupported_paths_in_denominator() {
        let survey = CoverageSurvey {
            covered_total: 1,
            uncovered_total: 0,
            unsupported_paths: 2,
            ..CoverageSurvey::default()
        };
        assert!((survey.covered_fraction() - (1.0 / 3.0)).abs() < 1e-9);
    }
}

#[cfg(test)]
mod search_explanation_wire_tests {
    #[test]
    fn search_trace_roundtrips_without_changing_legacy_rows() {
        let legacy = serde_json::json!({
            "file_path": "src/a.rs", "language": "rust", "content": "fn a() {}",
            "start_line": 1, "end_line": 1, "score": 0.75
        });
        let row: super::SearchResult = serde_json::from_value(legacy.clone()).unwrap();
        assert!(serde_json::to_value(row).unwrap().get("trace").is_none());
        let mut explained = legacy;
        explained["trace"] = serde_json::json!([{
            "stage": "dense", "before": null, "after": 0.75,
            "reason": "dense retrieval", "signals": {"dense_rank": 1, "dense_score": 0.75}
        }]);
        let row: super::SearchResult = serde_json::from_value(explained.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(row).unwrap()["trace"],
            explained["trace"]
        );
    }
}
