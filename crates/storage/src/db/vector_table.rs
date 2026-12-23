//! One committed state of a chunk table's vectors, held in memory. A KNN over
//! it returns what vec0 returns, without reading every vector from the file.

use std::ops::Range;

use anyhow::{Context, Result};
use codesage_protocol::work;
use rusqlite::Connection;

use crate::schema::quote_ident;

/// vec0 refuses a larger `k`; such a query is left to it.
pub(super) const MAX_K: usize = 4096;
const LANES: usize = 16;

unsafe extern "C" {
    fn codesage_l2_distances(
        rows: *const f32,
        count: usize,
        dims: usize,
        query: *const f32,
        out: *mut f32,
    );
}

/// Rows sit in the order vec0 prefers them at equal distance: chunks in scan
/// order, and within a chunk the last slot first.
#[derive(Debug)]
pub(super) struct VectorTable {
    dims: usize,
    vectors: Vec<f32>,
    ids: Vec<i64>,
    /// vec0 chunks hold one partition key (the language) each.
    chunks: Vec<(String, Range<usize>)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Neighbor<'a> {
    pub(super) id: i64,
    pub(super) language: &'a str,
    pub(super) distance: f32,
}

/// The columns of a hit besides its language and distance, by rowid: file
/// path, content, start line, end line. vec0's own point lookup prepares a
/// statement per auxiliary column. [`VectorTable::load`] checks the mapping.
pub(super) fn hit_sql(table: &str) -> String {
    format!(
        "SELECT value00, value01, value02, value03 FROM main.\"{}_auxiliary\" WHERE rowid = ?1",
        quote_ident(table)
    )
}

/// The squared distance summed in lanes. It adds the same rounded terms as
/// the exact function in another order, so for `n` dimensions the two sums
/// differ by less than `n * 2^-23` of their value.
fn rough_squared_distance(row: &[f32], query: &[f32]) -> f32 {
    let mut sums = [0f32; LANES];
    let (rows, row_rest) = row.as_chunks::<LANES>();
    let (queries, query_rest) = query.as_chunks::<LANES>();
    for (a, b) in rows.iter().zip(queries) {
        for lane in 0..LANES {
            let t = a[lane] - b[lane];
            sums[lane] += t * t;
        }
    }
    let rest: f32 = row_rest
        .iter()
        .zip(query_rest)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    sums.iter().sum::<f32>() + rest
}

impl VectorTable {
    /// The memory [`Self::load`] takes for `table`.
    pub(super) fn estimate_bytes(conn: &Connection, table: &str) -> Result<usize> {
        let t = quote_ident(table);
        let (live, vectors, slots): (i64, i64, i64) = conn.query_row(
            &format!(
                "SELECT (SELECT count(*) FROM main.\"{t}_rowids\"),
                        (SELECT COALESCE(SUM(length(vectors)), 0) FROM main.\"{t}_vector_chunks00\"),
                        (SELECT COALESCE(SUM(length(rowids)), 0) / 8 FROM main.\"{t}_chunks\")"
            ),
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        let per_row = vectors / slots.max(1) + size_of::<i64>() as i64;
        Ok(usize::try_from(live.saturating_mul(per_row))?)
    }

    /// Read every valid vector of `table` in the caller's read snapshot.
    pub(super) fn load(conn: &Connection, table: &str) -> Result<Self> {
        let t = quote_ident(table);
        let live: i64 = conn.query_row(
            &format!("SELECT count(*) FROM main.\"{t}_rowids\""),
            [],
            |row| row.get(0),
        )?;
        let live = usize::try_from(live)?;
        // The statement vec0 iterates chunks with, so both see one order.
        let mut chunk_rows = conn.prepare(&format!(
            "SELECT chunk_id, validity, rowids, partition00 FROM main.\"{t}_chunks\""
        ))?;
        let mut vector_row = conn.prepare(&format!(
            "SELECT vectors FROM main.\"{t}_vector_chunks00\" WHERE rowid = ?1"
        ))?;
        let mut loaded = Self {
            dims: 0,
            vectors: Vec::new(),
            ids: Vec::with_capacity(live),
            chunks: Vec::new(),
        };
        let mut rows = chunk_rows.query([])?;
        while let Some(row) = rows.next()? {
            work::checkpoint()?;
            let chunk_id: i64 = row.get(0)?;
            let validity = row.get_ref(1)?.as_blob()?;
            let (rowids, rest) = row.get_ref(2)?.as_blob()?.as_chunks::<8>();
            let slots = rowids.len();
            anyhow::ensure!(
                rest.is_empty() && slots > 0 && validity.len() * 8 == slots,
                "vec0 chunk {chunk_id} has {} validity and {slots} rowid slots",
                validity.len() * 8
            );
            let start = loaded.ids.len();
            vector_row
                .query_row([chunk_id], |vectors| {
                    Ok(loaded.append(
                        vectors.get_ref(0)?.as_blob()?,
                        slots,
                        validity,
                        rowids,
                        live,
                    ))
                })
                .with_context(|| format!("reading the vectors of vec0 chunk {chunk_id}"))??;
            loaded.chunks.push((row.get(3)?, start..loaded.ids.len()));
        }
        anyhow::ensure!(
            loaded.ids.len() == live,
            "vec0 lists {live} rows but its chunks hold {}",
            loaded.ids.len()
        );
        if let Some(id) = loaded.ids.first() {
            type Hit = (String, String, i64, i64);
            let hit = |row: &rusqlite::Row<'_>| -> rusqlite::Result<Hit> {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            };
            let through_vec0: Hit = conn.query_row(
                &format!(
                    "SELECT file_path, content, start_line, end_line FROM \"{t}\" WHERE id = ?1"
                ),
                [id],
                hit,
            )?;
            anyhow::ensure!(
                conn.query_row(&hit_sql(table), [id], hit)? == through_vec0,
                "the auxiliary columns are not in the expected order"
            );
        }
        Ok(loaded)
    }

    fn append(
        &mut self,
        blob: &[u8],
        slots: usize,
        validity: &[u8],
        rowids: &[[u8; 8]],
        live: usize,
    ) -> Result<()> {
        let (values, rest) = blob.as_chunks::<4>();
        anyhow::ensure!(
            rest.is_empty() && !values.is_empty() && values.len().is_multiple_of(slots),
            "a vector blob of {} bytes does not fill {slots} slots",
            blob.len()
        );
        let dims = values.len() / slots;
        if self.dims == 0 {
            self.dims = dims;
            self.vectors.reserve_exact(live * dims);
        }
        anyhow::ensure!(self.dims == dims, "vec0 chunks differ in dimension");
        let loaded_from = self.vectors.len();
        for slot in (0..slots).rev() {
            if validity[slot / 8] >> (slot % 8) & 1 == 0 {
                continue;
            }
            self.ids.push(i64::from_le_bytes(rowids[slot]));
            self.vectors.extend(
                values[slot * dims..(slot + 1) * dims]
                    .iter()
                    .map(|value| f32::from_le_bytes(*value)),
            );
        }
        // vec0's selection depends on scan state once a distance is NaN.
        anyhow::ensure!(
            self.vectors[loaded_from..].iter().all(|v| v.is_finite()),
            "a stored vector is not finite"
        );
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(self.vectors.as_slice()) + std::mem::size_of_val(self.ids.as_slice())
    }

    pub(super) fn dims(&self) -> usize {
        self.dims
    }

    /// The `k` rows vec0 selects for `query`, nearest first.
    pub(super) fn nearest(
        &self,
        query: &[f32],
        k: usize,
        language: Option<&str>,
    ) -> Result<Vec<Neighbor<'_>>> {
        anyhow::ensure!(query.len() == self.dims, "query dimension differs");
        // (squared distance, row, chunk)
        let mut rough: Vec<(f32, usize, usize)> = Vec::new();
        for (chunk, (partition, rows)) in self.chunks.iter().enumerate() {
            if language.is_some_and(|wanted| partition != wanted) {
                continue;
            }
            work::checkpoint()?;
            let vectors = &self.vectors[rows.start * self.dims..rows.end * self.dims];
            rough.extend(
                vectors
                    .chunks_exact(self.dims)
                    .zip(rows.clone())
                    .map(|(row, at)| (rough_squared_distance(row, query), at, chunk)),
            );
        }
        if k < rough.len() {
            let (_, kth, _) = rough.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            // Rows whose exact distance can be among the k smallest: twice
            // the error above on either side, with room to spare.
            // The added term covers squares too small for relative rounding.
            let reach =
                kth.0 * (1.0 + self.dims as f32 * 1e-6) + self.dims as f32 * f32::MIN_POSITIVE;
            rough.retain(|row| row.0 <= reach);
        }
        let mut found: Vec<(f32, usize, usize)> = rough
            .into_iter()
            .map(|(_, at, chunk)| (self.exact_distance(at, query), at, chunk))
            .collect();
        found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        found.truncate(k);
        Ok(found
            .into_iter()
            .map(|(distance, at, chunk)| Neighbor {
                id: self.ids[at],
                language: &self.chunks[chunk].0,
                distance,
            })
            .collect())
    }

    /// The distance vec0 reports for a row, to the last bit.
    fn exact_distance(&self, at: usize, query: &[f32]) -> f32 {
        let row = &self.vectors[at * self.dims..(at + 1) * self.dims];
        assert_eq!(row.len(), query.len());
        let mut distance = 0f32;
        // SAFETY: `row` and `query` both hold `row.len()` floats (asserted),
        // the callee writes one float for one row, and keeps no pointer.
        unsafe {
            codesage_l2_distances(
                row.as_ptr(),
                1,
                row.len(),
                query.as_ptr(),
                &raw mut distance,
            );
        }
        distance
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::db::{Database, PathSidecarVerdicts, RawSearchRow, embedding_to_bytes};

    const MODEL: &str = "codesage-test/model";
    /// Two full lane blocks and a remainder.
    const DIMS: usize = 40;

    /// Few distinct vectors, so most distances tie across chunks; every
    /// fourth file's differ from those only in the last bits.
    fn vector(file: usize, i: usize) -> [f32; DIMS] {
        let seed = file * 5 + i;
        std::array::from_fn(|d| {
            let value = ((seed * 7 + d * 3) % 5) as f32 * 0.1 + 0.013;
            let noise = (seed * 7919 + d * 104_729) % 1009;
            match file % 4 {
                3 => value + noise as f32 * 1e-9,
                _ => value,
            }
        })
    }

    fn writer(path: &Path) -> Database {
        Database::open_for_model(path, MODEL, DIMS).unwrap()
    }

    fn reader(cache: &PathSidecarVerdicts, path: &Path) -> Database {
        let db = Database::open_read_only_for_existing_model(path, MODEL).unwrap();
        cache.attach(&db, path);
        db
    }

    /// Search once, let the load that starts finish, and return a handle
    /// attached to what it left.
    fn reader_after_load(cache: &PathSidecarVerdicts, path: &Path) -> Database {
        let query = embedding_to_bytes(&vector(0, 0));
        reader(cache, path).search_knn(&query, 1, None).unwrap();
        cache.finish_loading_vectors_for_tests();
        reader(cache, path)
    }

    fn fill(db: &Database, files: Range<usize>) {
        db.execute_batch(|db| {
            for file in files.clone() {
                let language = ["rust", "php", "go"][file % 3];
                let vectors: Vec<_> = (0..6).map(|i| vector(file, i)).collect();
                let chunks: Vec<_> = vectors
                    .iter()
                    .zip(1u32..)
                    .map(|(v, line)| ("text", line, line + 9, v.as_slice()))
                    .collect();
                db.insert_chunks(&format!("src/{file}"), language, &chunks)?;
            }
            Ok(())
        })
        .unwrap();
    }

    fn exact(rows: &[RawSearchRow]) -> Vec<(&str, &str, &str, u32, u32, u32)> {
        rows.iter()
            .map(|r| {
                (
                    r.file_path.as_str(),
                    r.language.as_str(),
                    r.content.as_str(),
                    r.start_line,
                    r.end_line,
                    r.distance.to_bits(),
                )
            })
            .collect()
    }

    #[test]
    fn memory_and_vec0_select_the_same_rows_bit_for_bit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db = writer(&path);
        fill(&db, 0..900);
        for file in (0..900).step_by(7) {
            db.delete_chunks_for_file(&format!("src/{file}")).unwrap();
        }
        fill(&db, 900..960);
        let cache = PathSidecarVerdicts::new();
        let db = reader_after_load(&cache, &path);
        for seed in 0..6 {
            let mut query = vector(seed, 0);
            query[seed] += 0.0371 * (seed % 2) as f32;
            let query = embedding_to_bytes(&query);
            for k in [1, 5, 50, 1000, 1500, MAX_K] {
                for language in [None, Some("rust"), Some("php"), Some("cobol")] {
                    let memory = db.knn_in_memory(&query, k, language).unwrap().unwrap();
                    let file = db.knn_from_file(&query, k, language).unwrap();
                    assert_eq!(exact(&memory), exact(&file), "k {k}, {language:?}");
                    assert_eq!(memory.is_empty(), language == Some("cobol"));
                }
            }
        }
        assert!(db.knn_in_memory(&[0; 4], 5, None).unwrap().is_none());
        let query = embedding_to_bytes(&vector(1, 0));
        assert!(db.knn_in_memory(&query, MAX_K + 1, None).unwrap().is_none());
    }

    #[test]
    fn a_commit_is_visible_to_the_next_search_of_any_handle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let writer = writer(&path);
        fill(&writer, 0..20);
        let cache = PathSidecarVerdicts::new();
        let wanted = [9.0f32; DIMS];
        let query = embedding_to_bytes(&wanted);
        let nearest = |db: &Database| db.search_knn(&query, 1, None).unwrap()[0].file_path.clone();
        let early = reader_after_load(&cache, &path);
        assert!(early.knn_in_memory(&query, 1, None).unwrap().is_some());

        writer
            .insert_chunks("src/new", "rust", &[("x", 1, 1, wanted.as_slice())])
            .unwrap();
        for db in [
            &early,
            &reader(&cache, &path),
            &reader_after_load(&cache, &path),
        ] {
            assert_eq!(nearest(db), "src/new");
        }
        let reloaded = reader_after_load(&cache, &path);
        assert!(
            reloaded.knn_in_memory(&query, 1, None).unwrap().is_some(),
            "the vectors must be held again after a commit"
        );
        writer.delete_chunks_for_file("src/new").unwrap();
        for db in [
            &early,
            &reader(&cache, &path),
            &reader_after_load(&cache, &path),
        ] {
            assert_ne!(nearest(db), "src/new");
        }
        let reloaded = reader_after_load(&cache, &path);
        assert!(
            reloaded.knn_in_memory(&query, 1, None).unwrap().is_some(),
            "the vectors must be held again after a commit"
        );
    }

    #[test]
    fn a_commit_before_a_deferred_snapshot_is_not_missed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        fill(&writer(&path), 0..20);
        let cache = PathSidecarVerdicts::new();
        let db = reader_after_load(&cache, &path);
        let wanted = [9.0f32; DIMS];
        let query = embedding_to_bytes(&wanted);
        assert!(db.knn_in_memory(&query, 1, None).unwrap().is_some());
        let commit = {
            let path = path.clone();
            move || {
                writer(&path)
                    .insert_chunks("src/new", "rust", &[("x", 1, 1, wanted.as_slice())])
                    .unwrap();
            }
        };
        crate::db::semantic::BEFORE_DEFERRED_SNAPSHOT
            .with(|hook| *hook.borrow_mut() = Some(Box::new(commit)));
        db.execute_batch(|db| {
            assert_eq!(db.search_knn(&query, 1, None)?[0].file_path, "src/new");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn uncommitted_rows_and_other_models_do_not_use_the_held_vectors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db = writer(&path);
        fill(&db, 0..20);
        let cache = PathSidecarVerdicts::new();
        reader_after_load(&cache, &path);
        cache.attach(&db, &path);
        let wanted = [9.0f32; DIMS];
        let query = embedding_to_bytes(&wanted);
        assert!(db.knn_in_memory(&query, 1, None).unwrap().is_some());
        db.execute_batch(|db| {
            db.insert_chunks("src/new", "rust", &[("x", 1, 1, wanted.as_slice())])?;
            assert!(db.knn_in_memory(&query, 1, None)?.is_none());
            assert_eq!(db.search_knn(&query, 1, None)?[0].file_path, "src/new");
            Ok(())
        })
        .unwrap();

        let other = Database::open_for_model(&path, "codesage-test/other", DIMS).unwrap();
        other
            .insert_chunks("src/other", "rust", &[("x", 1, 1, wanted.as_slice())])
            .unwrap();
        cache.attach(&other, &path);
        for from_memory in [false, true] {
            assert_eq!(
                other.knn_in_memory(&query, 9, None).unwrap().is_some(),
                from_memory
            );
            let rows = other.search_knn(&query, 9, None).unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].file_path, "src/other");
            cache.finish_loading_vectors_for_tests();
        }
    }

    #[test]
    fn a_replaced_index_is_not_held_for_the_file_it_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let [path, next] = ["index.db", "next.db"].map(|name| dir.path().join(name));
        fill(&writer(&path), 0..20);
        fill(&writer(&next), 40..60);
        let cache = PathSidecarVerdicts::new();
        let old = reader(&cache, &path);
        std::fs::rename(&next, &path).unwrap();
        let query = embedding_to_bytes(&vector(1, 0));
        for _ in 0..2 {
            assert!(old.knn_in_memory(&query, 9, None).unwrap().is_none());
            cache.finish_loading_vectors_for_tests();
        }
        assert_eq!(cache.vector_bytes_for_tests(), 0);
        let new = reader_after_load(&cache, &path);
        let memory = new.knn_in_memory(&query, 9, None).unwrap().unwrap();
        assert_eq!(
            exact(&memory),
            exact(&new.knn_from_file(&query, 9, None).unwrap())
        );
    }

    #[test]
    fn a_search_beside_a_busy_writer_reads_its_own_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        fill(&writer(&path), 0..30);
        let cache = PathSidecarVerdicts::new();
        struct Done(AtomicBool);
        impl Drop for SetDone<'_> {
            fn drop(&mut self) {
                self.0.0.store(true, Ordering::Relaxed);
            }
        }
        struct SetDone<'a>(&'a Done);
        let done = Done(AtomicBool::new(false));
        let from_memory = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    let query = embedding_to_bytes(&vector(3, 0));
                    while !done.0.load(Ordering::Relaxed) {
                        let db = reader(&cache, &path);
                        let _snapshot = db.read_snapshot().unwrap();
                        if let Some(memory) = db.knn_in_memory(&query, 40, None).unwrap() {
                            let file = db.knn_from_file(&query, 40, None).unwrap();
                            assert_eq!(exact(&memory), exact(&file));
                            from_memory.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
            // Also when the writer panics, or the readers never stop.
            let _set_done = SetDone(&done);
            let db = writer(&path);
            for round in 0..60 {
                fill(&db, 100 + round..101 + round);
                db.delete_chunks_for_file(&format!("src/{}", round / 2))
                    .unwrap();
                let seen = from_memory.load(Ordering::Relaxed);
                for _ in 0..500 {
                    if from_memory.load(Ordering::Relaxed) > seen {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        });
        assert!(from_memory.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn held_vectors_stay_within_the_budget_and_leave_when_idle() {
        let dir = tempfile::tempdir().unwrap();
        let paths = ["a.db", "b.db"].map(|name| dir.path().join(name));
        for path in &paths {
            fill(&writer(path), 0..20);
        }
        let query = embedding_to_bytes(&vector(1, 0));
        let held = |cache: &PathSidecarVerdicts, path: &Path| {
            reader_after_load(cache, path)
                .knn_in_memory(&query, 3, None)
                .unwrap()
                .is_some()
        };
        let db = Database::open_read_only_for_existing_model(&paths[0], MODEL).unwrap();
        let one = VectorTable::estimate_bytes(&db.conn, &db.chunk_table).unwrap();

        let cache = PathSidecarVerdicts::with_vector_budget(one + one / 2);
        assert!(held(&cache, &paths[0]));
        assert_eq!(cache.vector_bytes_for_tests(), one, "the estimate is exact");
        assert!(held(&cache, &paths[1]));
        assert_eq!(cache.vector_bytes_for_tests(), one, "the first table left");
        assert_eq!(cache.release_idle_vectors(Duration::from_secs(60)), 0);
        assert_eq!(cache.release_idle_vectors(Duration::ZERO), one);
        assert_eq!(cache.vector_bytes_for_tests(), 0);

        for budget in [0, one - 1] {
            let cache = PathSidecarVerdicts::with_vector_budget(budget);
            for _ in 0..2 {
                assert!(!held(&cache, &paths[0]));
            }
            assert_eq!(cache.vector_bytes_for_tests(), 0);
            assert!(
                cache.vector_loads_for_tests() <= 1,
                "a refusal is remembered"
            );
        }
    }
}
