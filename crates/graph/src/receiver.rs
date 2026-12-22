//! Binds a method call through what the source declares about its receiver.
//!
//! The parser stores the receiver as a dotted path
//! ([`PythonBindingTarget::receiver`]); [`bind_method`] walks its segments
//! against the index. A language supplies [`ReceiverScope`].

use anyhow::Result;
use codesage_protocol::Symbol;
use codesage_protocol::python::{MAX_RECEIVER_SEGMENTS, PythonBindingTarget};
use codesage_storage::Database;

/// The type a walk has reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Receiver {
    /// A type the index defines.
    Type(Box<Symbol>),
    /// A named type no indexed file defines.
    Outside(String),
}

/// One language's name lookup and declared result types.
pub trait ReceiverScope {
    /// The type `name` names in `module`, or in `file`'s own scope without
    /// one. `None` when the name cannot be decided.
    fn named_type(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<&str>,
        name: &str,
    ) -> Result<Option<Receiver>>;

    /// The function `name` names, looked up as [`Self::named_type`] does.
    fn function(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<&str>,
        name: &str,
    ) -> Result<Option<Symbol>>;

    /// What `owner`'s `name` method is: several rows when the index holds
    /// several definitions of it, none when the type has no such method.
    fn methods(&mut self, db: &Database, owner: &Receiver, name: &str) -> Result<Vec<Symbol>>;

    /// The type `callee`'s signature declares as its result, or as result
    /// number `result`. `owner` is the type the method was called on.
    fn result_type(
        &mut self,
        db: &Database,
        callee: &Symbol,
        owner: Option<&Receiver>,
        result: Option<usize>,
    ) -> Result<Option<Receiver>>;

    /// The declared type of `owner`'s field `name`.
    fn field(
        &mut self,
        _db: &Database,
        _owner: &Receiver,
        _name: &str,
    ) -> Result<Option<Receiver>> {
        Ok(None)
    }

    /// Whether `owner`, for which [`Self::methods`] gives no method `name`, may
    /// still have one that the index does not show.
    fn may_have(&mut self, _db: &Database, _owner: &Receiver, _name: &str) -> Result<bool> {
        Ok(false)
    }

    /// Whether a call whose receiver type the walk does not reach is left to
    /// resolution by name, instead of staying unbound.
    fn unreached_binds_by_name(&self) -> bool {
        false
    }

    /// The result of calling `name` on a type that defines no such method,
    /// where the language fixes it.
    fn undeclared_result(&self, _owner: &Receiver, _name: &str) -> Option<Receiver> {
        None
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Segment<'a> {
    /// A type at the start of the path, a field of what precedes it after.
    Name(&'a str),
    Call(&'a str, Option<usize>),
}

/// `Open()[0].Use` as its leading segments and the method they end in.
fn split_receiver(name: &str) -> Option<(Vec<Segment<'_>>, &str)> {
    let (path, method) = name.rsplit_once('.')?;
    if method.is_empty() || method.contains('(') {
        return None;
    }
    let mut segments = Vec::new();
    for part in path.split('.') {
        segments.push(match part.split_once("()") {
            None if part.is_empty() => return None,
            None => Segment::Name(part),
            Some((callee, "")) => Segment::Call(callee, None),
            Some((callee, result)) => Segment::Call(
                callee,
                Some(result.strip_prefix('[')?.strip_suffix(']')?.parse().ok()?),
            ),
        });
    }
    (segments.len() <= MAX_RECEIVER_SEGMENTS).then_some((segments, method))
}

/// The methods the call bound by `target` in `file` reaches: those of the
/// first candidate receiver that has one, none when no candidate does.
/// `None` leaves the call to resolution by name: a candidate's type is out of
/// reach, and the language asks for that.
pub fn bind_method(
    db: &Database,
    scope: &mut dyn ReceiverScope,
    file: &str,
    target: &PythonBindingTarget,
) -> Result<Option<Vec<Symbol>>> {
    let mut candidate = Some(target);
    let mut unreached = false;
    while let Some(target) = candidate {
        codesage_protocol::work::checkpoint()?;
        if let Some((segments, method)) = split_receiver(&target.name)
            && let Some(receiver) = walk(db, scope, file, target.module.as_deref(), &segments)?
        {
            let methods = scope.methods(db, &receiver, method)?;
            if !methods.is_empty() {
                return Ok(Some(methods));
            }
            unreached |= scope.may_have(db, &receiver, method)?;
        } else {
            unreached = true;
        }
        candidate = target.fallback.as_deref();
    }
    Ok((!unreached || !scope.unreached_binds_by_name()).then(Vec::new))
}

fn walk(
    db: &Database,
    scope: &mut dyn ReceiverScope,
    file: &str,
    module: Option<&str>,
    segments: &[Segment<'_>],
) -> Result<Option<Receiver>> {
    let mut reached: Option<Receiver> = None;
    for segment in segments {
        codesage_protocol::work::checkpoint()?;
        reached = match (segment, &reached) {
            (Segment::Name(name), None) => scope.named_type(db, file, module, name)?,
            (Segment::Name(name), Some(owner)) => scope.field(db, owner, name)?,
            (Segment::Call(name, result), None) => match scope.function(db, file, module, name)? {
                Some(callee) => scope.result_type(db, &callee, None, *result)?,
                None => None,
            },
            (Segment::Call(name, result), Some(owner)) => {
                let callees = scope.methods(db, owner, name)?;
                match callees.as_slice() {
                    [] if result.is_none() => scope.undeclared_result(owner, name),
                    [] => None,
                    [first, rest @ ..] => {
                        let declared = |symbol: &Symbol| {
                            symbol.signature.as_ref().and_then(|s| s.returns.clone())
                        };
                        if rest.iter().any(|other| declared(other) != declared(first)) {
                            None
                        } else {
                            scope.result_type(db, first, Some(owner), *result)?
                        }
                    }
                }
            }
        };
        if reached.is_none() {
            return Ok(None);
        }
    }
    Ok(reached)
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::{CallableSignature, SymbolKind};

    fn symbol(qualified: &str, returns: Option<&str>) -> Symbol {
        Symbol {
            name: qualified.rsplit('.').next().unwrap().into(),
            qualified_name: qualified.into(),
            kind: SymbolKind::Method,
            file_path: "a.go".into(),
            line_start: 1,
            line_end: 1,
            col_start: 0,
            col_end: 0,
            rationale: Vec::new(),
            visibility: None,
            is_test: false,
            signature: returns.map(|returns| CallableSignature {
                declaration: String::new(),
                arity: None,
                parameters: Vec::new(),
                returns: Some(returns.into()),
            }),
            overloaded: false,
            same_line_overload: false,
        }
    }

    /// `make` returns `(Box, error)`, `Box.lid` returns `Lid`, and both
    /// types define `open`.
    struct Fixture;

    impl ReceiverScope for Fixture {
        fn named_type(
            &mut self,
            _: &Database,
            _: &str,
            module: Option<&str>,
            name: &str,
        ) -> Result<Option<Receiver>> {
            Ok(match (module, name) {
                (Some("boxes"), "Box") | (None, "Lid") => {
                    Some(Receiver::Type(Box::new(symbol(name, None))))
                }
                (None, "error") => Some(Receiver::Outside(name.into())),
                _ => None,
            })
        }

        fn function(
            &mut self,
            _: &Database,
            _: &str,
            module: Option<&str>,
            name: &str,
        ) -> Result<Option<Symbol>> {
            Ok((module == Some("boxes") && name == "make")
                .then(|| symbol("make", Some("Box,error"))))
        }

        fn methods(&mut self, _: &Database, owner: &Receiver, name: &str) -> Result<Vec<Symbol>> {
            let Receiver::Type(owner) = owner else {
                return Ok(Vec::new());
            };
            Ok(match (owner.qualified_name.as_str(), name) {
                ("Box", "lid") => vec![symbol("Box.lid", Some("Lid"))],
                ("Box" | "Lid", "open") => {
                    vec![symbol(&format!("{}.open", owner.qualified_name), None)]
                }
                _ => Vec::new(),
            })
        }

        fn result_type(
            &mut self,
            db: &Database,
            callee: &Symbol,
            _: Option<&Receiver>,
            result: Option<usize>,
        ) -> Result<Option<Receiver>> {
            let returns = callee.signature.as_ref().and_then(|s| s.returns.as_deref());
            let mut results = returns.unwrap_or_default().split(',');
            let count = results.clone().count();
            let name = match result {
                None if count > 1 => return Ok(None),
                index => results.nth(index.unwrap_or(0)),
            };
            match name {
                Some("Box") => self.named_type(db, "a.go", Some("boxes"), "Box"),
                Some(name) => self.named_type(db, "a.go", None, name),
                None => Ok(None),
            }
        }
    }

    #[test]
    fn a_receiver_path_binds_the_method_of_the_type_it_reaches() {
        let db = Database::open_in_memory().unwrap();
        for (candidates, expected) in [
            (vec![(Some("boxes"), "Box.open")], Some("Box.open")),
            (vec![(None, "Lid.open")], Some("Lid.open")),
            (vec![(Some("boxes"), "make()[0].open")], Some("Box.open")),
            (vec![(Some("boxes"), "Box.lid().open")], Some("Lid.open")),
            (
                vec![(Some("boxes"), "make()[0].lid().open")],
                Some("Lid.open"),
            ),
            (
                vec![(None, "error.open"), (Some("boxes"), "Box.open")],
                Some("Box.open"),
            ),
            (vec![(Some("boxes"), "make()[1].open")], None),
            (vec![(Some("boxes"), "make()[2].open")], None),
            (vec![(Some("boxes"), "make().open")], None),
            (vec![(Some("boxes"), "Box.missing().open")], None),
            (vec![(Some("boxes"), "Box.close")], None),
            (vec![(None, "Box.open")], None),
            (vec![(Some("boxes"), "Box.Lid.open")], None),
            (vec![(Some("boxes"), "make()x.open")], None),
            (vec![(Some("boxes"), "open")], None),
        ] {
            let target = PythonBindingTarget::receiver(
                candidates
                    .iter()
                    .map(|(module, name)| (module.map(str::to_string), name.to_string())),
            )
            .unwrap();
            let bound = bind_method(&db, &mut Fixture, "a.go", &target)
                .unwrap()
                .unwrap();
            assert_eq!(
                bound.first().map(|symbol| symbol.qualified_name.as_str()),
                expected,
                "{candidates:?}"
            );
        }
    }
}
