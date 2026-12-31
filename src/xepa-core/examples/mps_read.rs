//! Time model ingestion separately from solving. The comparison fingerprint
//! covers every parsed field, including signed zero, row order and names.
//! Compare only within the same Rust toolchain and target.
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::time::Instant;
use xepa_core::mps::parse_mps_file;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: mps_read THREADS MODEL...";
    let threads: usize = args.next().ok_or(usage)?.to_str().ok_or(usage)?.parse()?;
    if threads == 0 || args.len() == 0 {
        return Err(usage.into());
    }
    for file in args.map(PathBuf::from) {
        let start = Instant::now();
        let p = if threads == 1 {
            parse_mps_file(&file)?
        } else {
            xepa_core::execution::run(threads, || parse_mps_file(&file))??
        };
        let elapsed = start.elapsed().as_secs_f64();
        let mut h = DefaultHasher::new();
        (p.name, p.maximize, p.obj_name, p.obj_offset.to_bits()).hash(&mut h);
        (p.num_rows, p.num_cols, p.num_nonzeros).hash(&mut h);
        (p.row_names, p.col_names, p.col_integer).hash(&mut h);
        p.row_indices.hash(&mut h);
        p.col_indices.hash(&mut h);
        for t in p.row_types {
            (t as u8).hash(&mut h);
        }
        for field in [
            p.values,
            p.obj_coeffs,
            p.rhs,
            p.ranges,
            p.col_lower,
            p.col_upper,
        ] {
            field.len().hash(&mut h);
            for v in field {
                v.to_bits().hash(&mut h);
            }
        }
        println!(
            "{}\t{}\t{}\t{}\t{:.6}\t{:016x}",
            file.file_name().unwrap_or_default().to_string_lossy(),
            p.num_rows,
            p.num_cols,
            p.num_nonzeros,
            elapsed,
            h.finish()
        );
    }
    Ok(())
}
