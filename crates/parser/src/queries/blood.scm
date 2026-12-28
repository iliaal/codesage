; Pattern order is coupled to blood_kind_map in extract.rs.
; A declared name can be a dotted path (`fn Cell.get`), so one definition
; matches once per segment; definition_capture keeps the last segment.
(namespace_item [(identifier) (raw_identifier)] @name) @def

(fn_item name: [(identifier) (raw_identifier)] @name) @def

(struct_item name: [(identifier) (raw_identifier)] @name) @def

(enum_item name: [(identifier) (raw_identifier)] @name) @def

(trait_item name: [(identifier) (raw_identifier)] @name) @def

(type_item name: [(identifier) (raw_identifier)] @name) @def

(const_item name: [(identifier) (raw_identifier)] @name) @def

(test_item name: (string) @name) @def

(service_item name: [(identifier) (raw_identifier)] @name) @def

(layer_item name: [(identifier) (raw_identifier)] @name) @def

(bundle_item name: [(identifier) (raw_identifier)] @name) @def

(variant name: [(identifier) (raw_identifier)] @name) @def
