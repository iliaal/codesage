; Keep top-level pattern order synchronized with `c_ref_kind` in references.rs.

; Pattern 0: #include <lib.h>
(preproc_include path: (system_lib_string) @ref)

; Pattern 1: #include "header.h"
(preproc_include path: (string_literal) @ref)

; Pattern 2: function call
(call_expression function: (identifier) @ref)

; Patterns 3–7: bare callback values, filtered to same-file static definitions.
(init_declarator value: (identifier) @ref)
(initializer_list (identifier) @ref)
(initializer_pair value: (identifier) @ref)
(assignment_expression operator: "=" right: (identifier) @ref)
(call_expression arguments: (argument_list (identifier) @ref))
