; Pattern 0: use declaration with scoped path (use std::io::Read)
(use_declaration argument: (scoped_identifier) @ref)

; Pattern 1: use declaration with simple identifier (use SomeTrait)
(use_declaration argument: (identifier) @ref)

; Pattern 2: function call (simple name)
(call_expression function: (identifier) @ref)

; Pattern 3: function call (scoped path like module::func)
(call_expression function: (scoped_identifier) @ref)

; Pattern 4: macro invocation (simple name like println!)
(macro_invocation macro: (identifier) @ref)

; Pattern 5: macro invocation (scoped like std::println!)
(macro_invocation macro: (scoped_identifier) @ref)

; Pattern 6: method call (obj.method())
(call_expression function: (field_expression field: (field_identifier) @ref))

; Pattern 7: trait implemented for a type (impl Trait for Type)
(impl_item trait: (type_identifier) @ref)

; Pattern 8: type of an impl block (impl Type / impl Trait for Type)
(impl_item type: (type_identifier) @ref)

; Pattern 9: renamed use (use x::y as z), captures the source path
(use_declaration argument: (use_as_clause path: (_) @ref))

; Pattern 10: glob use, including nested groups and super::*
(use_wildcard) @ref

; Pattern 11: grouped use (use a::b::{X, Y as Z}): one ref per source name;
; the enclosing scoped_use_list path is prepended in references.rs.
(scoped_use_list list: (use_list [
  (identifier) @ref
  (scoped_identifier) @ref
  (use_as_clause path: (_) @ref)
]))

; Pattern 12: braced use without a leading path (use {a, b as c})
(use_declaration argument: (use_list [
  (identifier) @ref
  (scoped_identifier) @ref
  (use_as_clause path: (_) @ref)
]))

; Pattern 13: external module declaration, excluding inline module bodies
(mod_item name: (identifier) @ref !body)

; Pattern 14: function or method called with explicit type arguments
(call_expression function: (generic_function function: [
  (identifier) @ref
  (scoped_identifier) @ref
  (field_expression field: (field_identifier) @ref)
]))
