; Pattern order is coupled to blood_ref_kind in references.rs. Each capture is
; a candidate that blood.rs expands into zero or more reference rows.
(call_expr function: (_) @ref)

(generic_call_expr function: (_) @ref)

(construct_expr . (_) @ref)

(type_path) @ref

(impl_item trait: (type_path) @ref)

(layer_item service: (type_path) @ref)

(needs_clause (brace_list) @ref)

(fails_clause (brace_list) @ref)

(fails_clause (path) @ref)

(bundle_item items: (brace_list) @ref)

(layer_item bundle: (brace_list) @ref)

(primary (path) @ref)

(member_expr) @ref
