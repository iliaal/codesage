; Pattern 0: import statement (import os)
(import_statement name: (dotted_name) @ref)

; Pattern 1: from import module (from os.path import join)
(import_from_statement module_name: (dotted_name) @ref)

; Pattern 2: from import specific name (from os.path import join)
(import_from_statement name: (dotted_name) @ref)

; Pattern 3: from import aliased name (from os.path import join as j)
(import_from_statement name: (aliased_import name: (dotted_name) @ref))

; Pattern 4: function/method call
(call function: (identifier) @ref)

; Pattern 5: attribute method call (self.db.find(...))
(call function: (attribute attribute: (identifier) @ref))

; Pattern 6: relative import module (from .models import User / from . import helpers)
; The captured text keeps the leading dots so the consumer can resolve it
; relative to the importing file.
(import_from_statement module_name: (relative_import) @ref)

; Patterns 7-10: decorators → Call, capturing the applied name, not the receiver.
; Pattern 7: bare decorator (@property)
(decorator (identifier) @ref)

; Pattern 8: decorator with arguments (@retry(tries=3))
(decorator (call function: (identifier) @ref))

; Pattern 9: dotted decorator (@app.route, no call)
(decorator (attribute attribute: (identifier) @ref))

; Pattern 10: dotted decorator with arguments (@app.route("/x"))
(decorator (call function: (attribute attribute: (identifier) @ref)))

; Pattern 11: class bases; references.rs unwraps generic/parenthesized bases
; and rejects keyword arguments and dynamic factory expressions.
(class_definition superclasses: (argument_list (_) @ref))

; Pattern 12: plain aliased import (import unittest.mock as mock)
(import_statement name: (aliased_import name: (dotted_name) @ref))

; Pattern 13: class named without a call, decorator, or base clause (annotations,
; except clauses, isinstance arguments); references.rs selects the positions.
(identifier) @ref
