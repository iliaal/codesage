//! Convert tree-sitter byte columns to Unicode codepoint columns.

use tree_sitter::Node;

/// Column at an absolute byte offset; invalid UTF-8 falls back to byte count.
pub(crate) fn utf8_column_for_byte(source: &[u8], byte_offset: usize) -> u32 {
    let byte_offset = byte_offset.min(source.len());
    let line_start = line_start_before(source, byte_offset);
    let prefix = &source[line_start..byte_offset];
    match std::str::from_utf8(prefix) {
        Ok(s) => s.chars().count() as u32,
        Err(_) => prefix.len() as u32,
    }
}

fn line_start_before(source: &[u8], byte_offset: usize) -> usize {
    source[..byte_offset]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |i| i + 1)
}

/// Codepoint columns for offsets read mostly in source order. A call counts
/// from the previous offset when both are on one line and the text between is
/// valid UTF-8, so reading a minified file's nodes in source order no longer
/// rescans its one long line from the start for every node. Results equal
/// `utf8_column_for_byte` for every offset.
pub struct Utf8Columns<'a> {
    source: &'a [u8],
    // `source[line_start..byte]` holds no newline and is valid UTF-8 of `col` chars.
    line_start: usize,
    byte: usize,
    col: u32,
}

impl<'a> Utf8Columns<'a> {
    pub fn new(source: &'a [u8]) -> Self {
        Self {
            source,
            line_start: 0,
            byte: 0,
            col: 0,
        }
    }

    pub fn column(&mut self, byte_offset: usize) -> u32 {
        let byte_offset = byte_offset.min(self.source.len());
        let line_start = if byte_offset >= self.byte {
            let span = &self.source[self.byte..byte_offset];
            match span.iter().rposition(|&b| b == b'\n') {
                Some(i) => self.byte + i + 1,
                None => match std::str::from_utf8(span) {
                    Ok(text) => {
                        self.col += text.chars().count() as u32;
                        self.byte = byte_offset;
                        return self.col;
                    }
                    Err(_) => self.line_start,
                },
            }
        } else if byte_offset >= self.line_start {
            if let Ok(text) = std::str::from_utf8(&self.source[byte_offset..self.byte]) {
                self.col -= text.chars().count() as u32;
                self.byte = byte_offset;
                return self.col;
            }
            self.line_start
        } else {
            line_start_before(self.source, byte_offset)
        };
        let prefix = &self.source[line_start..byte_offset];
        match std::str::from_utf8(prefix) {
            Ok(text) => {
                self.line_start = line_start;
                self.byte = byte_offset;
                self.col = text.chars().count() as u32;
                self.col
            }
            Err(_) => prefix.len() as u32,
        }
    }

    /// Same as [`node_start_utf8`].
    pub fn node_start(&mut self, node: &Node) -> (u32, u32) {
        (
            node.start_position().row as u32,
            self.column(node.start_byte()),
        )
    }

    /// Same as [`node_end_utf8`].
    pub fn node_end(&mut self, node: &Node) -> (u32, u32) {
        (node.end_position().row as u32, self.column(node.end_byte()))
    }
}

/// (row, column) for the start of `node`. Row is zero-based (matches
/// tree-sitter's `Point.row`); column is a UTF-8 character index, not bytes.
pub fn node_start_utf8(node: &Node, source: &[u8]) -> (u32, u32) {
    let row = node.start_position().row as u32;
    let col = utf8_column_for_byte(source, node.start_byte());
    (row, col)
}

/// (row, column) for the end of `node`. Same semantics as `node_start_utf8`.
pub fn node_end_utf8(node: &Node, source: &[u8]) -> (u32, u32) {
    let row = node.end_position().row as u32;
    let col = utf8_column_for_byte(source, node.end_byte());
    (row, col)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_column_matches_byte_column() {
        let source = b"fn main() {}\n";
        assert_eq!(utf8_column_for_byte(source, 0), 0);
        assert_eq!(utf8_column_for_byte(source, 3), 3);
        assert_eq!(utf8_column_for_byte(source, 12), 12);
    }

    #[test]
    fn cjk_codepoints_count_as_one_column() {
        let source = "日本語 = 1;\n".as_bytes();
        let after_cjk = "日本語".len(); // 9 bytes
        assert_eq!(utf8_column_for_byte(source, after_cjk), 3);
    }

    #[test]
    fn emoji_counts_as_one_column() {
        let source = "🦀 crab\n".as_bytes();
        let after_crab = "🦀".len(); // 4 bytes
        assert_eq!(utf8_column_for_byte(source, after_crab), 1);
    }

    #[test]
    fn column_resets_at_each_line() {
        let source = b"alpha\nbeta\n";
        let beta_offset = "alpha\n".len(); // 6
        assert_eq!(utf8_column_for_byte(source, beta_offset), 0);
        let after_beta = "alpha\nbeta".len(); // 10
        assert_eq!(utf8_column_for_byte(source, after_beta), 4);
    }

    #[test]
    fn cursor_columns_match_rescans_in_any_order() {
        let pieces: [&[u8]; 7] = [
            b"a",
            b"\n",
            "\u{e9}".as_bytes(),
            "\u{65e5}".as_bytes(),
            "\u{1f980}".as_bytes(),
            &[0xFF],
            &[0x80],
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        for case in 0..2_000 {
            let mut source = Vec::new();
            for _ in 0..next(40) {
                // Mostly valid text; invalid bytes only in every fourth case.
                let piece = next(if case % 4 == 0 { 7 } else { 5 });
                source.extend_from_slice(pieces[piece]);
            }
            let mut columns = Utf8Columns::new(&source);
            let mut offset = 0;
            for _ in 0..30 {
                offset = match next(4) {
                    0 => next(source.len() + 3),
                    1 => offset.saturating_sub(next(6)),
                    _ => offset + next(6),
                };
                assert_eq!(
                    columns.column(offset),
                    utf8_column_for_byte(&source, offset),
                    "case {case}, offset {offset}, source {source:?}"
                );
            }
        }
    }

    #[test]
    fn cursor_node_positions_match_rescans_on_one_line() {
        let source = "const \u{e9}t\u{e9} = f('\u{65e5}'); function g(\u{1f980}) { return new C(\u{e9}t\u{e9}); }\nlet x = g(1);";
        let tree =
            crate::parse::parse_file(source.as_bytes(), codesage_protocol::Language::JavaScript)
                .unwrap();
        let mut nodes = Vec::new();
        let mut stack = vec![tree.root_node()];
        while let Some(node) = stack.pop() {
            nodes.push(node);
            stack.extend(
                node.children(&mut node.walk())
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev(),
            );
        }
        let mut columns = Utf8Columns::new(source.as_bytes());
        for node in nodes.iter().chain(nodes.iter().rev()) {
            assert_eq!(
                columns.node_start(node),
                node_start_utf8(node, source.as_bytes())
            );
            assert_eq!(
                columns.node_end(node),
                node_end_utf8(node, source.as_bytes())
            );
        }
    }

    #[test]
    fn invalid_utf8_prefix_falls_back_to_bytes() {
        let mut source = b"abc".to_vec();
        source.push(0xFF); // not a valid UTF-8 start byte
        source.push(b'd');
        assert_eq!(utf8_column_for_byte(&source, 5), 5);
    }
}
