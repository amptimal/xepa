//! Production-quality MPS file parser for LP/MILP problems.
//!
//! Supports both fixed-format (column-aligned) and free-format MPS files,
//! including gzip-compressed `.mps.gz` files from MIPLIB 2017 and other
//! standard benchmark libraries.
//!
//! # MPS Format Overview
//!
//! The MPS (Mathematical Programming System) format is the de facto standard
//! for exchanging LP/MILP instances. It consists of named sections:
//!
//! - **NAME**: Problem name
//! - **ROWS**: Constraint declarations (type + name)
//! - **COLUMNS**: Constraint matrix coefficients (variable -> row -> value)
//! - **RHS**: Right-hand side values
//! - **RANGES**: Range values for double-bounded constraints
//! - **BOUNDS**: Variable bound declarations
//! - **ENDATA**: End marker
//!
//! # Example
//!
//! ```
//! use xepa_core::mps::parse_mps_str;
//!
//! let mps = r#"
//! NAME          example
//! ROWS
//!  N  obj
//!  L  c1
//!  G  c2
//! COLUMNS
//!     x1  obj  1.0  c1  2.0
//!     x1  c2   3.0
//!     x2  obj  4.0  c1  1.0
//! RHS
//!     rhs  c1  10.0  c2  6.0
//! BOUNDS
//!  UP  bnd  x1  5.0
//! ENDATA
//! "#;
//!
//! let parsed = parse_mps_str(mps).unwrap();
//! assert_eq!(parsed.num_rows, 2);
//! assert_eq!(parsed.num_cols, 2);
//! assert_eq!(parsed.num_nonzeros, 3); // matrix entries excluding objective
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use flate2::read::GzDecoder;
use thiserror::Error;
use tracing::{debug, info};

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/// Errors that can occur during MPS parsing.
#[derive(Debug, Error)]
pub enum MpsError {
    #[error("time limit reached reading MPS file")]
    TimeLimit,

    #[error("I/O error reading MPS file: {0}")]
    Io(#[from] std::io::Error),

    #[error("line {line}: {message}")]
    Parse { line: usize, message: String },

    #[error("MPS file is empty or contains no sections")]
    Empty,

    #[error("missing required section: {0}")]
    MissingSection(String),

    #[error("duplicate row name: '{0}' at line {1}")]
    DuplicateRow(String, usize),

    #[error("unknown row '{row}' referenced at line {line}")]
    UnknownRow { row: String, line: usize },

    #[error("unknown column '{col}' referenced in BOUNDS at line {line}")]
    UnknownColumn { col: String, line: usize },

    #[error("invalid number '{text}' at line {line}: {reason}")]
    InvalidNumber {
        text: String,
        line: usize,
        reason: String,
    },

    #[error("unexpected section '{0}' at line {1}")]
    UnexpectedSection(String, usize),

    #[error("ENDATA not found — file may be truncated")]
    NoEndata,

    #[error("objective coefficient overflow")]
    ObjectiveOverflow,

    #[error("nonfinite range endpoint on row '{0}'")]
    RangeOverflow(String),
}

/// Result type alias for MPS parsing.
pub type MpsResult<T> = Result<T, MpsError>;

// ---------------------------------------------------------------------------
// Row / bound types
// ---------------------------------------------------------------------------

/// Constraint row type in MPS format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowType {
    /// Objective function (free row, no constraint).
    Objective,
    /// Less-than-or-equal constraint (<=).
    Le,
    /// Greater-than-or-equal constraint (>=).
    Ge,
    /// Equality constraint (=).
    Eq,
}

impl RowType {
    fn from_char(c: char) -> Option<Self> {
        match c {
            'N' => Some(Self::Objective),
            'L' => Some(Self::Le),
            'G' => Some(Self::Ge),
            'E' => Some(Self::Eq),
            _ => None,
        }
    }
}

/// Bound type in MPS format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundType {
    /// Lower bound.
    Lo,
    /// Upper bound.
    Up,
    /// Fixed value (lower = upper).
    Fx,
    /// Free variable (-inf to +inf).
    Fr,
    /// Minus infinity lower bound.
    Mi,
    /// Binary variable (0/1).
    Bv,
    /// Integer lower bound.
    Li,
    /// Integer upper bound.
    Ui,
    /// Semi-continuous variable.
    Sc,
    /// Plus infinity upper bound.
    Pl,
}

impl BoundType {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "LO" => Some(Self::Lo),
            "UP" => Some(Self::Up),
            "FX" => Some(Self::Fx),
            "FR" => Some(Self::Fr),
            "MI" => Some(Self::Mi),
            "BV" => Some(Self::Bv),
            "LI" => Some(Self::Li),
            "UI" => Some(Self::Ui),
            "SC" => Some(Self::Sc),
            "PL" => Some(Self::Pl),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Parsed output
// ---------------------------------------------------------------------------

/// A fully parsed MPS problem in coordinate (COO) sparse format.
///
/// The constraint matrix is stored as three parallel vectors
/// (`row_indices`, `col_indices`, `values`) with `num_nonzeros` entries.
/// Objective coefficients are stored separately in `obj_coeffs`.
#[derive(Debug, Clone)]
pub struct ParsedMps {
    /// Explicit maximization objective (OBJSENSE MAX).
    pub maximize: bool,
    /// Problem name from the NAME section.
    pub name: String,

    // -- Dimensions ----------------------------------------------------------
    /// Number of constraint rows (excludes the objective row).
    pub num_rows: usize,
    /// Number of variables (columns).
    pub num_cols: usize,
    /// Number of structural non-zeros in the constraint matrix.
    pub num_nonzeros: usize,

    // -- Constraint matrix in COO format -------------------------------------
    /// Row indices of non-zero entries (0-based, length = num_nonzeros).
    pub row_indices: Vec<usize>,
    /// Column indices of non-zero entries (0-based, length = num_nonzeros).
    pub col_indices: Vec<usize>,
    /// Coefficient values of non-zero entries (length = num_nonzeros).
    pub values: Vec<f64>,

    // -- Row data ------------------------------------------------------------
    /// Constraint type for each row (length = num_rows).
    pub row_types: Vec<RowType>,
    /// Constraint name for each row (length = num_rows).
    pub row_names: Vec<String>,
    /// Right-hand side value for each row (length = num_rows, default 0.0).
    pub rhs: Vec<f64>,
    /// Range values for each row (length = num_rows, default 0.0).
    pub ranges: Vec<f64>,

    // -- Column / variable data ----------------------------------------------
    /// Variable names (length = num_cols).
    pub col_names: Vec<String>,
    /// Lower bounds (length = num_cols, default 0.0).
    pub col_lower: Vec<f64>,
    /// Upper bounds (length = num_cols, default +inf).
    pub col_upper: Vec<f64>,
    /// Whether the variable is integer-constrained (length = num_cols).
    pub col_integer: Vec<bool>,

    // -- Objective -----------------------------------------------------------
    /// Name of the objective row.
    pub obj_name: String,
    /// Objective coefficients (length = num_cols, default 0.0).
    pub obj_coeffs: Vec<f64>,
    /// Constant offset for the objective (from the N-row's RHS value).
    pub obj_offset: f64,
}

impl ParsedMps {
    /// Number of integer variables.
    pub fn num_integers(&self) -> usize {
        self.col_integer.iter().filter(|&&b| b).count()
    }

    /// Whether this is a pure LP (no integer variables).
    pub fn is_lp(&self) -> bool {
        self.num_integers() == 0
    }

    /// Whether this is a MIP (has integer variables).
    pub fn is_mip(&self) -> bool {
        !self.is_lp()
    }

    /// Matrix density (fraction of non-zero entries).
    pub fn density(&self) -> f64 {
        if self.num_rows == 0 || self.num_cols == 0 {
            return 0.0;
        }
        self.num_nonzeros as f64 / (self.num_rows as f64 * self.num_cols as f64)
    }
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Parse an MPS file from a filesystem path.
///
/// Automatically detects gzip compression from the `.gz` extension and
/// decompresses on the fly. Convert encoded inputs to standard MPS first.
pub fn parse_mps_file(path: &Path) -> MpsResult<ParsedMps> {
    parse_mps_file_until(path, None)
}

pub(crate) fn check_read_deadline(deadline: Option<std::time::Instant>) -> MpsResult<()> {
    if deadline.is_some_and(|t| std::time::Instant::now() >= t) || crate::execution::cancelled() {
        return Err(MpsError::TimeLimit);
    }
    Ok(())
}

// Verify the gzip trailer under the same deadline as the parser.
fn drain_until(
    mut source: impl Read,
    mut destination: impl std::io::Write,
    deadline: Option<std::time::Instant>,
) -> MpsResult<()> {
    let mut buf = [0u8; 65536];
    loop {
        check_read_deadline(deadline)?;
        match source.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => destination.write_all(&buf[..n])?,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Stream standard MPS, checking the caller's wall deadline every 4096 lines.
pub fn parse_mps_file_until(
    path: &Path,
    deadline: Option<std::time::Instant>,
) -> MpsResult<ParsedMps> {
    check_read_deadline(deadline)?;
    let file = File::open(path)?;
    let gzip = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    let input: Box<dyn Read> = if gzip {
        Box::new(GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let capacity = if parser_workers() > 1 { 2 << 20 } else { 65536 };
    let mut reader = BufReader::with_capacity(capacity, input);
    if reader.fill_buf()?.is_empty() {
        return Err(MpsError::Empty);
    }
    let parsed = MpsParser::new().parse(&mut reader, deadline)?;
    if gzip {
        // Verify the gzip trailer even when ENDATA preceded the last block.
        drain_until(reader, std::io::sink(), deadline)?;
    }
    Ok(parsed)
}

/// Parse an MPS problem from an in-memory string.
pub fn parse_mps_str(s: &str) -> MpsResult<ParsedMps> {
    let reader = BufReader::new(s.as_bytes());
    parse_mps_reader(reader)
}

/// Parse an MPS problem from any buffered reader.
pub fn parse_mps_reader<R: Read>(reader: BufReader<R>) -> MpsResult<ParsedMps> {
    MpsParser::new().parse(reader, None)
}

// ---------------------------------------------------------------------------
// Section state machine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Sense,
    ObjectiveName,
    None,
    Name,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
}

// ---------------------------------------------------------------------------
// Parser implementation
// ---------------------------------------------------------------------------

fn parse_sense(s: &str, line: usize) -> MpsResult<bool> {
    match s.to_ascii_uppercase().as_str() {
        "MAX" | "MAXIMIZE" => Ok(true),
        "MIN" | "MINIMIZE" => Ok(false),
        _ => Err(MpsError::Parse {
            line,
            message: format!("invalid objective sense {s}"),
        }),
    }
}

/// Generated models often number their rows and columns consecutively.
/// Use the suffix only as a hint. Check the whole name (including padding)
/// at both possible positions before consulting the irregular-name map.
fn ordinal(name: &str) -> Option<usize> {
    // Keep the suffix as a hint only. lookup compares the full name,
    // including leading zeros and any nonnumeric prefix.
    let mut place = 1u64;
    let mut number = 0;
    for b in name.bytes().rev().take(10) {
        if !b.is_ascii_digit() {
            break;
        }
        number += u64::from(b - b'0') * place;
        place *= 10;
    }
    (place > 1).then_some(number as usize)
}

/// Most large MPS files number their rows and columns, but some emit
/// columns in a permutation. Keep an index into the model-owned names
/// for these cases. Every hit must match the full original name.
#[derive(Default)]
struct NameIndex {
    permuted: Vec<u32>,
    other: HashMap<String, usize>,
}

fn lookup(names: &[String], index: &NameIndex, name: &str) -> Option<usize> {
    if let Some(i) = ordinal(name) {
        if let Some(&slot) = index.permuted.get(i)
            && slot != 0
            && names[slot as usize - 1] == name
        {
            return Some(slot as usize - 1);
        }
        for idx in [i.wrapping_sub(1), i] {
            if names.get(idx).is_some_and(|s| s == name) {
                return Some(idx);
            }
        }
    }
    index.other.get(name).copied()
}

fn remember(names: &mut Vec<String>, index: &mut NameIndex, name: &str) {
    let idx = names.len();
    names.push(name.to_owned());
    if let Some(i) = ordinal(name) {
        if i == idx || i == idx + 1 {
            return;
        }
        // Never allocate according to an untrusted suffix alone. Sparse
        // suffixes and names sharing a number use the ordinary map.
        if i < names.len().saturating_mul(4).max(4096)
            && let Ok(slot) = u32::try_from(names.len())
        {
            if i >= index.permuted.len() {
                index.permuted.resize(i + 1, 0);
            }
            if index.permuted[i] == 0 {
                index.permuted[i] = slot;
                return;
            }
        }
    }
    index.other.insert(name.to_owned(), idx);
}

/// Keep one overflow field so a third pair cannot disappear at the end
/// of a record. A standalone $ introduces an inline comment.
/// Avoid allocating token vectors in the hot path. Preserve Unicode
/// whitespace handling for free-format files with non-ASCII characters.
fn fields<'a, 'b>(line: &'a str, buffer: &'b mut [&'a str; 6]) -> &'b [&'a str] {
    let mut n = 0;
    if line.is_ascii() && !line.as_bytes().contains(&0x0b) {
        for (dst, v) in buffer.iter_mut().zip(line.split_ascii_whitespace()) {
            if v == "$" && n >= 2 {
                break;
            }
            *dst = v;
            n += 1;
        }
    } else {
        for (dst, v) in buffer.iter_mut().zip(line.split_whitespace()) {
            if v == "$" && n >= 2 {
                break;
            }
            *dst = v;
            n += 1;
        }
    }
    &buffer[..n]
}

// In a solver invocation use only its own worker pool. Standalone
// readers should not create a global thread pool just to parse a file.
fn parser_workers() -> usize {
    if rayon::current_thread_index().is_some() {
        rayon::current_num_threads()
    } else {
        1
    }
}

enum Record<'a> {
    Entry(&'a str, usize, f64),
    Pair(&'a str, usize, f64, usize, f64),
    Bound(&'a str, usize, BoundType, f64),
    Rhs(&'a str, usize, f64),
    General(&'a str),
}

/// A common single-coefficient layout uses aligned names and a numeric
/// field wider than fixed MPS allows. Recognize it only when the fixed and
/// free interpretations agree. Leave markers and paired entries untouched.
fn single_entry(line: &str) -> Option<(&str, &str, &str)> {
    let s = line.as_bytes();
    if s.len() < 25
        || !s.starts_with(b"    ")
        || &s[12..14] != b"  "
        || &s[22..24] != b"  "
        || !s.is_ascii()
        || s.contains(&0x0b)
    {
        return None;
    }
    let column = line[4..12].trim_ascii();
    let row = line[14..22].trim_ascii();
    let value = line[24..].trim_ascii();
    if row == "'MARKER'"
        || [column, row, value]
            .iter()
            .any(|v| v.is_empty() || v.as_bytes().iter().any(u8::is_ascii_whitespace))
    {
        return None;
    }
    Some((column, row, value))
}

fn column_fields<'a, 'b>(line: &'a str, buf: &'b mut [&'a str; 6]) -> &'b [&'a str] {
    if line.len() >= 25
        && line.as_bytes().get(12..14) == Some(b"  ")
        && let Some(f) = fixed_fields(line, Section::Columns)
    {
        buf[..5].copy_from_slice(&f);
        let n = if !f[4].is_empty() {
            5
        } else if !f[3].is_empty() {
            4
        } else {
            3
        };
        &buf[..n]
    } else {
        fields(line, buf)
    }
}

// In fixed MPS the name fields occupy bytes 5-12, 15-22 and 40-47.
// Only use fixed fields when every separator is present. A free-form
// line may also be indented and may contain arbitrarily long names.
fn fixed_fields(line: &str, section: Section) -> Option<[&str; 5]> {
    let s = line.trim_end();
    if !s.is_ascii() || s.len() < 5 || s.len() > 61 || s.contains('\t') {
        return None;
    }
    let part = |l: usize, h: usize| s.get(l..h.min(s.len())).unwrap_or("").trim();
    if !part(3, 4).is_empty()
        || !part(12, 14).is_empty()
        || !part(22, 24).is_empty()
        || !part(36, 39).is_empty()
        || !part(47, 49).is_empty()
    {
        return None;
    }
    let name = part(4, 12);
    let row = part(14, 22);
    let value = part(24, 36);
    let row2 = part(39, 47);
    let val2 = part(49, 61);
    match section {
        Section::Rows if s.len() <= 12 && !name.is_empty() && part(1, 3).len() == 1 => {
            Some([part(1, 3), name, "", "", ""])
        }
        Section::Bounds
            if !row.is_empty()
                && s.len() <= 36
                && part(1, 3).len() == 2
                && (!value.is_empty() || matches!(part(1, 3), "MI" | "BV" | "FR" | "PL")) =>
        {
            Some([part(1, 3), name, row, value, ""])
        }
        Section::Columns | Section::Rhs | Section::Ranges
            if !row.is_empty()
                && !value.is_empty()
                && part(0, 4).is_empty()
                && row2.is_empty() == val2.is_empty() =>
        {
            Some([name, row, value, row2, val2])
        }
        _ => None,
    }
}

// Use the first vector independently for each section, including unnamed sets.
fn selected(vector: &mut Option<String>, name: &str) -> bool {
    vector.get_or_insert_with(|| name.to_owned()) == name
}

pub(crate) struct MpsParser {
    rhs_name: Option<String>,
    ranges_name: Option<String>,
    bounds_name: Option<String>,
    explicit_lower: Vec<bool>,
    explicit_upper: Vec<bool>,
    maximize: bool,
    // Problem name
    name: String,

    // Row tracking: irregular name -> index.  Index is into the constraint
    // arrays for constraint rows; the objective row gets index usize::MAX.
    row_map: NameIndex,
    row_names: Vec<String>,
    row_types: Vec<RowType>,
    obj_name: String,
    requested_objective: Option<String>,

    // Column tracking: name -> index
    col_map: NameIndex,
    col_names: Vec<String>,

    // COO matrix entries (constraint rows only)
    row_indices: Vec<usize>,
    col_indices: Vec<usize>,
    values: Vec<f64>,

    // Objective coefficients (indexed by column)
    obj_coeffs: Vec<f64>,
    // Objective offset (RHS value for the N-row)
    obj_offset: f64,

    // RHS and ranges (indexed by constraint row)
    rhs: Vec<f64>,
    ranges: Vec<f64>,

    // Bounds (indexed by column)
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    col_integer: Vec<bool>,

    explicit_bound: Vec<bool>,
    // Integer marker state for INTORG/INTEND
    in_integer_block: bool,

    // Track whether we saw critical sections
    saw_rows: bool,
    saw_columns: bool,
    saw_endata: bool,
}

impl MpsParser {
    fn new() -> Self {
        Self {
            rhs_name: None,
            ranges_name: None,
            bounds_name: None,
            explicit_lower: vec![],
            explicit_upper: vec![],
            maximize: false,
            name: String::new(),
            row_map: NameIndex::default(),
            row_names: Vec::new(),
            row_types: Vec::new(),
            obj_name: String::new(),
            requested_objective: None,
            col_map: NameIndex::default(),
            col_names: Vec::new(),
            row_indices: Vec::new(),
            col_indices: Vec::new(),
            values: Vec::new(),
            obj_coeffs: Vec::new(),
            obj_offset: 0.0,
            rhs: Vec::new(),
            ranges: Vec::new(),
            col_lower: Vec::new(),
            col_upper: Vec::new(),
            col_integer: Vec::new(),
            explicit_bound: Vec::new(),
            in_integer_block: false,
            saw_rows: false,
            saw_columns: false,
            saw_endata: false,
        }
    }

    /// Main parse loop. Reads lines, detects section headers, and dispatches.
    fn parse<R: BufRead>(
        mut self,
        mut reader: R,
        deadline: Option<std::time::Instant>,
    ) -> MpsResult<ParsedMps> {
        let mut section = Section::None;
        let mut line_num: usize = 0;

        let mut raw_line = String::new();
        loop {
            if line_num % 4096 == 0 {
                check_read_deadline(deadline)?;
            }
            // Borrow complete indented matrix records directly. A split
            // record, a header or a comment goes through the general path.
            if matches!(
                section,
                Section::Columns | Section::Rows | Section::Bounds | Section::Rhs
            ) {
                let bytes = reader.fill_buf()?;
                let used = if section != Section::Rows
                    && bytes.len() >= 256 * 1024
                    && parser_workers() > 1
                {
                    self.parallel_records(section, bytes, &mut line_num, deadline)?
                } else {
                    self.record_block(section, bytes, &mut line_num)?
                };
                if used != 0 {
                    reader.consume(used);
                    continue;
                }
            }
            raw_line.clear();
            if reader.read_line(&mut raw_line)? == 0 {
                break;
            }
            line_num += 1;

            // Only a star in column one starts an MPS comment. Indented
            // names like *RHS* in irish-electricity carry model data.
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || raw_line.starts_with('*') {
                continue;
            }

            // Encoded files have a numeric statistics record after NAME.
            // Reject it before interpreting any subsequent bytes as MPS.
            if section == Section::Name
                && trimmed
                    .split_whitespace()
                    .next()
                    .is_some_and(|s| s.parse::<i64>().is_ok())
            {
                return Err(MpsError::Parse {
                    line: line_num,
                    message: "unsupported EMPS input. Convert to standard MPS first".into(),
                });
            }
            if matches!(section, Section::Sense) {
                self.maximize = parse_sense(trimmed, line_num)?;
                section = Section::None;
                continue;
            }
            if section == Section::ObjectiveName {
                self.requested_objective = Some(trimmed.to_owned());
                section = Section::None;
                continue;
            }
            // Section headers start in column 1 (no leading whitespace) in
            // fixed format, or are simply non-indented keywords in free format.
            if !raw_line.starts_with(' ') && !raw_line.starts_with('\t') {
                let keyword = trimmed.split_whitespace().next().unwrap_or("");
                match keyword {
                    "NAME" => {
                        // NAME can have the problem name on the same line
                        self.name = trimmed
                            .strip_prefix("NAME")
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        section = Section::Name;
                        continue;
                    }
                    "OBJSENSE" => {
                        if let Some(word) = trimmed.split_whitespace().nth(1) {
                            self.maximize = parse_sense(word, line_num)?;
                        } else {
                            section = Section::Sense;
                        }
                        continue;
                    }
                    "OBJNAME" => {
                        if self.saw_rows || self.requested_objective.is_some() {
                            return Err(MpsError::UnexpectedSection(keyword.to_owned(), line_num));
                        }
                        let name = trimmed[keyword.len()..].trim();
                        if name.is_empty() {
                            section = Section::ObjectiveName;
                        } else {
                            self.requested_objective = Some(name.to_owned());
                            section = Section::None;
                        }
                        continue;
                    }
                    "ROWS" => {
                        section = Section::Rows;
                        self.saw_rows = true;
                        continue;
                    }
                    "COLUMNS" => {
                        section = Section::Columns;
                        self.saw_columns = true;
                        // Pre-allocate objective vector now that we know rows
                        continue;
                    }
                    "RHS" => {
                        section = Section::Rhs;
                        continue;
                    }
                    "RANGES" => {
                        section = Section::Ranges;
                        continue;
                    }
                    "BOUNDS" => {
                        section = Section::Bounds;
                        continue;
                    }
                    "ENDATA" => {
                        self.saw_endata = true;
                        break;
                    }
                    _ => {
                        // Silently skipping a section can change the feasible set or objective.
                        return Err(MpsError::Parse {
                            line: line_num,
                            message: format!("unsupported MPS section {keyword}"),
                        });
                    }
                }
            }

            self.commit_line(section, &raw_line, line_num)?;
        }

        if !self.saw_rows {
            return Err(MpsError::MissingSection("ROWS".to_string()));
        }
        if !self.saw_columns {
            return Err(MpsError::MissingSection("COLUMNS".to_string()));
        }
        if !self.saw_endata {
            return Err(MpsError::NoEndata);
        }
        if let Some(name) = &self.requested_objective
            && self.obj_name != *name
        {
            return Err(MpsError::Parse {
                line: line_num,
                message: format!("OBJNAME requires an N row named '{name}'"),
            });
        }

        // INTORG columns without any bound record default to binary.
        for j in 0..self.col_integer.len() {
            if self.col_integer[j] && !self.explicit_bound[j] {
                self.col_upper[j] = 1.;
            }
        }
        self.build_result()
    }

    // -- ROWS section --------------------------------------------------------

    fn parse_row_line(&mut self, line: &str, line_num: usize) -> MpsResult<()> {
        let fixed = fixed_fields(line, Section::Rows);
        let mut tokens = line.split_whitespace();

        let type_str = tokens.next().ok_or_else(|| MpsError::Parse {
            line: line_num,
            message: "expected row type (N/L/G/E)".to_string(),
        })?;

        // Row type is always a single character
        let type_char = type_str.chars().next().unwrap_or(' ');
        let row_type = RowType::from_char(type_char).ok_or_else(|| MpsError::Parse {
            line: line_num,
            message: format!("unknown row type '{type_str}', expected N/L/G/E"),
        })?;

        let name = fixed
            .map(|v| v[1])
            .or_else(|| tokens.next())
            .ok_or_else(|| MpsError::Parse {
                line: line_num,
                message: "expected row name after row type".to_string(),
            })?;

        if lookup(&self.row_names, &self.row_map, name).is_some() {
            return Err(MpsError::DuplicateRow(name.to_owned(), line_num));
        }
        if row_type == RowType::Objective
            && self.obj_name.is_empty()
            && self
                .requested_objective
                .as_deref()
                .is_none_or(|wanted| wanted == name)
        {
            self.obj_name = name.to_owned();
            self.row_map.other.insert(name.to_owned(), usize::MAX);
        } else {
            // Additional N rows are unconstrained rows, not objectives.
            remember(&mut self.row_names, &mut self.row_map, name);
            self.row_types.push(row_type);
        }
        Ok(())
    }

    // Decode complete blocks in parallel, applying stateful records in file order.
    fn commit_line(&mut self, section: Section, line: &str, line_num: usize) -> MpsResult<()> {
        if line.trim_start().is_empty() {
            return Ok(());
        }
        match section {
            Section::Rows => self.parse_row_line(line, line_num),
            Section::Columns => self.parse_column_line(line, line_num),
            Section::Bounds => self.parse_bounds_line(line, line_num),
            Section::Rhs => self.parse_rhs_line(line, line_num),
            Section::Ranges => self.parse_ranges_line(line, line_num),
            Section::None | Section::Name | Section::Sense | Section::ObjectiveName => Ok(()),
        }
    }

    fn decode_line<'a>(&self, section: Section, line: &'a str) -> Option<Record<'a>> {
        match section {
            Section::Columns => self.decode_column(line),
            Section::Rhs => {
                let (vector, name, number) = single_entry(line)?;
                let row = lookup(&self.row_names, &self.row_map, name)?;
                Some(Record::Rhs(vector, row, parse_f64(number, 0).ok()?))
            }
            Section::Bounds => {
                let mut buffer = [""; 6];
                let fixed = fixed_fields(line, Section::Bounds);
                let tokens = match fixed.as_ref() {
                    Some(f) => &f[..],
                    None => fields(line, &mut buffer),
                };
                if fixed.is_none() && tokens.len() != 4 {
                    return None;
                }
                let &[kind, vector, name, number, ..] = tokens else {
                    return None;
                };
                let kind = BoundType::from_str(kind)?;
                if !matches!(
                    kind,
                    BoundType::Lo | BoundType::Up | BoundType::Fx | BoundType::Li | BoundType::Ui
                ) {
                    return None;
                }
                let col = lookup(&self.col_names, &self.col_map, name)?;
                Some(Record::Bound(vector, col, kind, parse_f64(number, 0).ok()?))
            }
            _ => None,
        }
    }

    fn decode_column<'a>(&self, line: &'a str) -> Option<Record<'a>> {
        let resolve = |row: &str, number: &str| {
            Some((
                lookup(&self.row_names, &self.row_map, row)?,
                parse_f64(number, 0).ok()?,
            ))
        };
        if let Some((col, row, number)) = single_entry(line) {
            let (i, v) = resolve(row, number)?;
            return Some(Record::Entry(col, i, v));
        }
        let mut buf = [""; 6];
        let fields = column_fields(line, &mut buf);
        // Malformed records must be replayed by the serial parser, which
        // reports the original line number in input order.
        if !matches!(fields.len(), 3 | 5) || fields[1] == "'MARKER'" {
            return None;
        }
        let col = buf[0];
        let (i, v) = resolve(buf[1], buf[2])?;
        if buf[4].is_empty() {
            Some(Record::Entry(col, i, v))
        } else {
            let (j, w) = resolve(buf[3], buf[4])?;
            Some(Record::Pair(col, i, v, j, w))
        }
    }

    // Resolve row names and parse values concurrently. Only the ordered
    // commit changes column numbering, integer markers and objective sums.
    // A worker that encounters a noncanonical line leaves it to the usual
    // parser so the first reported error and line number never change.
    fn parallel_records(
        &mut self,
        section: Section,
        bytes: &[u8],
        line_num: &mut usize,
        deadline: Option<std::time::Instant>,
    ) -> MpsResult<usize> {
        use rayon::prelude::*;
        if !matches!(bytes.first(), Some(b' ' | b'\t')) {
            return Ok(0);
        }
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < bytes.len() {
            let end = (start + 64 * 1024).min(bytes.len());
            let Some(last) = bytes[start..end].iter().rposition(|&b| b == b'\n') else {
                break;
            };
            chunks.push(&bytes[start..=start + last]);
            start += last + 1;
        }
        let batches: Vec<_> = chunks
            .par_iter()
            .map(|chunk| {
                let mut entries = Vec::with_capacity(chunk.len() / 40);
                let mut used = 0;
                if let Ok(text) = std::str::from_utf8(chunk) {
                    for line in text.split_inclusive('\n') {
                        if !matches!(line.as_bytes().first(), Some(b' ' | b'\t')) {
                            break;
                        }
                        entries.push(
                            self.decode_line(section, line)
                                .unwrap_or(Record::General(line)),
                        );
                        used += line.len();
                    }
                }
                (used, entries)
            })
            .collect();
        let mut consumed = 0;
        for (chunk, (used, entries)) in chunks.into_iter().zip(batches) {
            check_read_deadline(deadline)?;
            for entry in entries {
                *line_num += 1;
                match entry {
                    Record::Entry(name, row, value) => {
                        let column = self.get_or_create_column(name);
                        self.store_coefficient(column, row, value);
                    }
                    Record::Pair(name, i, v, j, w) => {
                        let column = self.get_or_create_column(name);
                        self.store_coefficient(column, i, v);
                        self.store_coefficient(column, j, w);
                    }
                    Record::Bound(vector, col, kind, value) => {
                        if selected(&mut self.bounds_name, vector) {
                            self.apply_bound(col, kind, value, *line_num)?;
                        }
                    }
                    Record::Rhs(vector, row, value) => {
                        if selected(&mut self.rhs_name, vector) {
                            self.apply_rhs(row, value);
                        }
                    }
                    Record::General(line) => self.commit_line(section, line, *line_num)?,
                }
            }
            consumed += used;
            if used != chunk.len() {
                break;
            }
        }
        Ok(consumed)
    }

    fn record_block(
        &mut self,
        section: Section,
        bytes: &[u8],
        line_num: &mut usize,
    ) -> MpsResult<usize> {
        if !matches!(bytes.first(), Some(b' ' | b'\t')) {
            return Ok(0);
        }
        let Some(end) = bytes.iter().rposition(|&b| b == b'\n') else {
            return Ok(0);
        };
        // If validation fails, read_line must decide whether the bad byte
        // is part of the model or appears after ENDATA.
        let Ok(block) = std::str::from_utf8(&bytes[..=end]) else {
            return Ok(0);
        };
        let mut consumed = 0;
        for line in block.split_inclusive('\n') {
            if !matches!(line.as_bytes().first(), Some(b' ' | b'\t')) {
                break;
            }
            *line_num += 1;
            self.commit_line(section, line, *line_num)?;
            consumed += line.len();
            if *line_num % 4096 == 0 {
                break;
            }
        }
        Ok(consumed)
    }

    fn parse_column_line(&mut self, line: &str, line_num: usize) -> MpsResult<()> {
        if let Some((column, row, value)) = single_entry(line) {
            let index = self.get_or_create_column(column);
            return self.add_coefficient(index, row, value, line_num);
        }
        let mut buffer = [""; 6];
        let tokens = column_fields(line, &mut buffer);
        if !matches!(tokens.len(), 3 | 5) || (tokens[1] == "'MARKER'" && tokens.len() != 3) {
            return Err(MpsError::Parse {
                line: line_num,
                message:
                    "expected a column name and one or two complete row/value pairs in COLUMNS"
                        .into(),
            });
        }

        // Check for INTORG / INTEND markers.
        // Format: <marker_name> 'MARKER' 'INTORG'|'INTEND'
        if tokens[1] == "'MARKER'" {
            let marker_type = tokens[2].trim_matches('\'');
            match marker_type {
                "INTORG" => {
                    self.in_integer_block = true;
                    debug!(line = line_num, "entering integer block");
                }
                "INTEND" => {
                    self.in_integer_block = false;
                    debug!(line = line_num, "leaving integer block");
                }
                other => {
                    return Err(MpsError::Parse {
                        line: line_num,
                        message: format!("unknown integer marker {other}"),
                    });
                }
            }
            return Ok(());
        }

        let col_name = tokens[0];
        let col_idx = self.get_or_create_column(col_name);

        // Parse first (row, value) pair
        self.add_coefficient(col_idx, tokens[1], tokens[2], line_num)?;

        // Parse optional second (row, value) pair
        if tokens.len() >= 5 {
            self.add_coefficient(col_idx, tokens[3], tokens[4], line_num)?;
        }

        Ok(())
    }

    /// Get the column index for a name, creating a new column if needed.
    pub(crate) fn get_or_create_column(&mut self, name: &str) -> usize {
        if self.col_names.last().is_some_and(|last| last == name) {
            return self.col_names.len() - 1;
        }
        if let Some(idx) = lookup(&self.col_names, &self.col_map, name) {
            return idx;
        }
        let idx = self.col_names.len();
        remember(&mut self.col_names, &mut self.col_map, name);
        self.obj_coeffs.push(0.0);
        self.col_lower.push(0.0);
        self.col_upper.push(f64::INFINITY);
        self.explicit_bound.push(false);
        self.explicit_lower.push(false);
        self.explicit_upper.push(false);
        self.col_integer.push(self.in_integer_block);
        idx
    }

    /// Add a single coefficient entry for a (column, row) pair.
    fn add_coefficient(
        &mut self,
        col_idx: usize,
        row_name: &str,
        val_str: &str,
        line_num: usize,
    ) -> MpsResult<()> {
        let value = parse_f64(val_str, line_num)?;

        // Skip exact zeros — they contribute nothing to sparse storage
        if value == 0.0 {
            return Ok(());
        }

        let row_idx = lookup(&self.row_names, &self.row_map, row_name).ok_or_else(|| {
            MpsError::UnknownRow {
                row: row_name.to_string(),
                line: line_num,
            }
        })?;

        self.store_coefficient(col_idx, row_idx, value);
        Ok(())
    }

    pub(crate) fn store_coefficient(&mut self, col_idx: usize, row_idx: usize, value: f64) {
        if value == 0. {
            return;
        }
        if row_idx == usize::MAX {
            // This is the objective row
            self.obj_coeffs[col_idx] += value;
        } else {
            // Constraint matrix entry
            self.row_indices.push(row_idx);
            self.col_indices.push(col_idx);
            self.values.push(value);
        }
    }

    // -- RHS section ---------------------------------------------------------

    fn parse_rhs_line(&mut self, line: &str, line_num: usize) -> MpsResult<()> {
        let mut buffer = [""; 6];
        let fixed = fixed_fields(line, Section::Rhs);
        let tokens = if let Some(ref f) = fixed {
            &f[..if f[4].is_empty() {
                if f[3].is_empty() { 3 } else { 4 }
            } else {
                5
            }]
        } else {
            fields(line, &mut buffer)
        };
        let unnamed;
        let tokens = if matches!(tokens.len(), 2 | 4) {
            unnamed = [
                "",
                tokens[0],
                tokens[1],
                *tokens.get(2).unwrap_or(&""),
                *tokens.get(3).unwrap_or(&""),
            ];
            &unnamed[..tokens.len() + 1]
        } else {
            tokens
        };

        if !matches!(tokens.len(), 3 | 5) {
            return Err(MpsError::Parse {
                line: line_num,
                message: "invalid field count in RHS".into(),
            });
        }

        if !selected(&mut self.rhs_name, tokens[0]) {
            return Ok(());
        }

        // First pair
        self.set_rhs_value(tokens[1], tokens[2], line_num)?;

        // Optional second pair
        if tokens.len() >= 5 {
            self.set_rhs_value(tokens[3], tokens[4], line_num)?;
        }

        Ok(())
    }

    fn set_rhs_value(&mut self, row_name: &str, val_str: &str, line_num: usize) -> MpsResult<()> {
        let value = parse_f64(val_str, line_num)?;

        let row_idx = lookup(&self.row_names, &self.row_map, row_name).ok_or_else(|| {
            MpsError::UnknownRow {
                row: row_name.to_string(),
                line: line_num,
            }
        })?;

        self.apply_rhs(row_idx, value);
        Ok(())
    }

    fn apply_rhs(&mut self, row_idx: usize, value: f64) {
        // RHS for the objective row is a constant offset.
        // MPS convention: the N-row RHS is subtracted from the objective,
        // so offset = -rhs_N. E.g. rhs=-7.113 means obj = c'x + 7.113.
        if row_idx == usize::MAX {
            self.obj_offset = -value;
        } else {
            // Ensure rhs vector is large enough
            if self.rhs.len() <= row_idx {
                self.rhs.resize(row_idx + 1, 0.0);
            }
            self.rhs[row_idx] = value;
        }
    }

    // -- RANGES section ------------------------------------------------------

    fn parse_ranges_line(&mut self, line: &str, line_num: usize) -> MpsResult<()> {
        let mut buffer = [""; 6];
        let fixed = fixed_fields(line, Section::Ranges);
        let tokens = if let Some(ref f) = fixed {
            &f[..if f[4].is_empty() {
                if f[3].is_empty() { 3 } else { 4 }
            } else {
                5
            }]
        } else {
            fields(line, &mut buffer)
        };
        let unnamed;
        let tokens = if matches!(tokens.len(), 2 | 4) {
            unnamed = [
                "",
                tokens[0],
                tokens[1],
                *tokens.get(2).unwrap_or(&""),
                *tokens.get(3).unwrap_or(&""),
            ];
            &unnamed[..tokens.len() + 1]
        } else {
            tokens
        };

        if !matches!(tokens.len(), 3 | 5) {
            return Err(MpsError::Parse {
                line: line_num,
                message: "invalid field count in RANGES".into(),
            });
        }

        if !selected(&mut self.ranges_name, tokens[0]) {
            return Ok(());
        }

        // First pair
        self.set_range_value(tokens[1], tokens[2], line_num)?;

        // Optional second pair
        if tokens.len() >= 5 {
            self.set_range_value(tokens[3], tokens[4], line_num)?;
        }

        Ok(())
    }

    fn set_range_value(&mut self, row_name: &str, val_str: &str, line_num: usize) -> MpsResult<()> {
        let value = parse_f64(val_str, line_num)?;

        let row_idx = lookup(&self.row_names, &self.row_map, row_name).ok_or_else(|| {
            MpsError::UnknownRow {
                row: row_name.to_string(),
                line: line_num,
            }
        })?;

        if row_idx != usize::MAX {
            if self.ranges.len() <= row_idx {
                self.ranges.resize(row_idx + 1, 0.0);
            }
            self.ranges[row_idx] = value;
        }

        Ok(())
    }

    // -- BOUNDS section ------------------------------------------------------

    fn parse_bounds_line(&mut self, line: &str, line_num: usize) -> MpsResult<()> {
        let mut buffer = [""; 6];
        let fixed = fixed_fields(line, Section::Bounds);
        let tokens = if let Some(ref f) = fixed {
            &f[..if f[4].is_empty() {
                if f[3].is_empty() { 3 } else { 4 }
            } else {
                5
            }]
        } else {
            fields(line, &mut buffer)
        };

        if !matches!(tokens.len(), 3 | 4) {
            return Err(MpsError::Parse {
                line: line_num,
                message: "invalid field count in BOUNDS".into(),
            });
        }

        let bound_type = BoundType::from_str(tokens[0]).ok_or_else(|| MpsError::Parse {
            line: line_num,
            message: format!("unknown bound type '{}'", tokens[0]),
        })?;

        if !selected(&mut self.bounds_name, tokens[1]) {
            return Ok(());
        }
        let col_name = tokens[2];

        let col_idx = lookup(&self.col_names, &self.col_map, col_name).ok_or_else(|| {
            MpsError::UnknownColumn {
                col: col_name.to_string(),
                line: line_num,
            }
        })?;

        let value = match bound_type {
            BoundType::Fr | BoundType::Bv | BoundType::Mi | BoundType::Pl => 0.,
            _ => {
                // All other bound types require a value
                if tokens.len() < 4 {
                    return Err(MpsError::Parse {
                        line: line_num,
                        message: format!(
                            "bound type '{}' requires a value (4 tokens minimum)",
                            tokens[0]
                        ),
                    });
                }
                parse_f64(tokens[3], line_num)?
            }
        };
        self.apply_bound(col_idx, bound_type, value, line_num)
    }

    fn apply_bound(
        &mut self,
        col_idx: usize,
        bound_type: BoundType,
        value: f64,
        line_num: usize,
    ) -> MpsResult<()> {
        self.explicit_bound[col_idx] = true;
        match bound_type {
            BoundType::Mi | BoundType::Lo | BoundType::Li => self.explicit_lower[col_idx] = true,
            BoundType::Pl | BoundType::Up | BoundType::Ui => self.explicit_upper[col_idx] = true,
            _ => {
                self.explicit_lower[col_idx] = true;
                self.explicit_upper[col_idx] = true;
            }
        }
        // BV and FR don't require a value
        match bound_type {
            BoundType::Fr => {
                self.col_lower[col_idx] = f64::NEG_INFINITY;
                self.col_upper[col_idx] = f64::INFINITY;
            }
            BoundType::Bv => {
                self.col_lower[col_idx] = 0.0;
                self.col_upper[col_idx] = 1.0;
                self.col_integer[col_idx] = true;
            }
            BoundType::Mi => {
                if !self.explicit_upper[col_idx] {
                    self.col_upper[col_idx] = 0.;
                }
                self.col_lower[col_idx] = f64::NEG_INFINITY;
            }
            BoundType::Pl => {
                // PL sets upper bound to +inf (no upper bound).
                self.col_upper[col_idx] = f64::INFINITY;
            }
            BoundType::Lo => {
                self.col_lower[col_idx] = value;
            }
            BoundType::Up => {
                if !self.explicit_lower[col_idx] {
                    self.col_lower[col_idx] = if value < 0. { f64::NEG_INFINITY } else { 0. };
                }
                self.col_upper[col_idx] = value;
            }
            BoundType::Fx => {
                self.col_lower[col_idx] = value;
                self.col_upper[col_idx] = value;
            }
            BoundType::Li => {
                self.col_lower[col_idx] = value;
                self.col_integer[col_idx] = true;
            }
            BoundType::Ui => {
                self.col_upper[col_idx] = value;
                self.col_integer[col_idx] = true;
            }
            BoundType::Sc => {
                return Err(MpsError::Parse {
                    line: line_num,
                    message: "unsupported semi-continuous domain".into(),
                });
            }
        }

        Ok(())
    }

    // -- Build final result --------------------------------------------------

    fn build_result(self) -> MpsResult<ParsedMps> {
        let num_rows = self.row_names.len();
        let num_cols = self.col_names.len();
        let num_nonzeros = self.values.len();

        // Individual finite entries may still overflow on aggregation or
        // when converting a ranged row to its two endpoints.
        if self.obj_coeffs.iter().any(|v| !v.is_finite()) {
            return Err(MpsError::ObjectiveOverflow);
        }
        // Pad rhs and ranges to full row count
        let mut rhs = self.rhs;
        rhs.resize(num_rows, 0.0);

        let mut ranges = self.ranges;
        ranges.resize(num_rows, 0.0);

        for (i, &r) in ranges.iter().enumerate() {
            if r == 0. {
                continue;
            }
            let end = match self.row_types[i] {
                RowType::Le => rhs[i] - r.abs(),
                RowType::Ge => rhs[i] + r.abs(),
                RowType::Eq => rhs[i] + r,
                RowType::Objective => continue,
            };
            if !end.is_finite() {
                return Err(MpsError::RangeOverflow(self.row_names[i].clone()));
            }
        }

        info!(
            name = %self.name,
            num_rows = num_rows,
            num_cols = num_cols,
            num_nonzeros = num_nonzeros,
            num_integers = self.col_integer.iter().filter(|&&b| b).count(),
            "MPS parsing complete"
        );

        Ok(ParsedMps {
            maximize: self.maximize,
            name: self.name,
            num_rows,
            num_cols,
            num_nonzeros,
            row_indices: self.row_indices,
            col_indices: self.col_indices,
            values: self.values,
            row_types: self.row_types,
            row_names: self.row_names,
            rhs,
            ranges,
            col_names: self.col_names,
            col_lower: self.col_lower,
            col_upper: self.col_upper,
            col_integer: self.col_integer,
            obj_name: self.obj_name,
            obj_coeffs: self.obj_coeffs,
            obj_offset: self.obj_offset,
        })
    }
}

// ---------------------------------------------------------------------------
// Utility: robust float parsing
// ---------------------------------------------------------------------------

/// Parse a floating-point number, handling MPS quirks like 'D' exponent
/// notation (Fortran-style) and numbers with no space before the exponent.
pub(crate) fn parse_f64(s: &str, line_num: usize) -> MpsResult<f64> {
    match s {
        "1" | "1.0" => return Ok(1.0),
        "-1" | "-1.0" => return Ok(-1.0),
        "0" | "0.0" => return Ok(0.0),
        _ => {}
    }
    let value = s.parse::<f64>().or_else(|_| {
        // Fortran exponents, e.g. 1.5D+03.
        s.replace(['D', 'd'], "E").parse::<f64>()
    });
    if let Ok(v) = value
        && v.is_finite()
    {
        return Ok(v);
    }
    Err(MpsError::InvalidNumber {
        text: s.to_string(),
        line: line_num,
        reason: "expected a finite floating-point number".to_string(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Classic small LP:
    ///   min  x1 + 4*x2
    ///   s.t. 2*x1 + x2 <= 10
    ///        3*x1 + x2 >= 6
    ///        x1 in [0, 5], x2 in [0, +inf)
    const SMALL_LP: &str = "\
NAME          small_lp
ROWS
 N  obj
 L  c1
 G  c2
COLUMNS
    x1  obj  1.0  c1  2.0
    x1  c2   3.0
    x2  obj  4.0  c1  1.0
    x2  c2   1.0
RHS
    rhs  c1  10.0  c2  6.0
BOUNDS
 UP  bnd  x1  5.0
ENDATA
";

    /// Small MIP with integer variable.
    const SMALL_MIP: &str = "\
NAME          small_mip
ROWS
 N  cost
 L  supply
 E  demand
COLUMNS
    INT1      'MARKER'                 'INTORG'
    y1  cost     1.0  supply   1.0
    y1  demand   1.0
    INT1END   'MARKER'                 'INTEND'
    x1  cost     2.5  supply   3.0
    x1  demand   2.0
RHS
    rhs  supply  10.0  demand  5.0
BOUNDS
 BV  bnd  y1
 LO  bnd  x1  0.0
 UP  bnd  x1  100.0
ENDATA
";

    /// MPS with RANGES section.
    const WITH_RANGES: &str = "\
NAME          ranges_test
ROWS
 N  obj
 L  r1
 G  r2
 E  r3
COLUMNS
    x1  obj  1.0  r1  2.0
    x1  r2   1.0  r3  1.0
    x2  obj  3.0  r1  1.0
    x2  r2   4.0  r3  2.0
RHS
    rhs  r1  10.0  r2  5.0
    rhs  r3  7.0
RANGES
    rng  r1  2.0   r2  3.0
BOUNDS
 FR  bnd  x1
 LO  bnd  x2  1.0
 UP  bnd  x2  50.0
ENDATA
";

    /// MPS with all bound types.
    const ALL_BOUNDS: &str = "\
NAME          all_bounds
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.0  c1  1.0
    x2  obj  2.0  c1  1.0
    x3  obj  3.0  c1  1.0
    x4  obj  4.0  c1  1.0
    x5  obj  5.0  c1  1.0
    x6  obj  6.0  c1  1.0
    x7  obj  7.0  c1  1.0
    x8  obj  8.0  c1  1.0
RHS
    rhs  c1  100.0
BOUNDS
 LO  bnd  x1  1.0
 UP  bnd  x2  10.0
 FX  bnd  x3  5.0
 FR  bnd  x4
 MI  bnd  x5
 BV  bnd  x6
 LI  bnd  x7  2.0
 UI  bnd  x8  7.0
ENDATA
";

    #[test]
    fn expired_reader_discards_partial_model() {
        let result = MpsParser::new().parse(SMALL_MIP.as_bytes(), Some(std::time::Instant::now()));
        assert!(matches!(result, Err(MpsError::TimeLimit)));
    }

    #[test]
    fn test_small_lp_dimensions() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert_eq!(parsed.name, "small_lp");
        assert_eq!(parsed.num_rows, 2); // c1, c2 (obj excluded)
        assert_eq!(parsed.num_cols, 2); // x1, x2
        assert_eq!(parsed.num_nonzeros, 4); // 2*x1+x2 in c1, 3*x1+x2 in c2
    }

    #[test]
    fn test_small_lp_is_lp() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert!(parsed.is_lp());
        assert!(!parsed.is_mip());
        assert_eq!(parsed.num_integers(), 0);
    }

    #[test]
    fn test_small_lp_objective() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert_eq!(parsed.obj_name, "obj");
        assert_eq!(parsed.obj_coeffs, vec![1.0, 4.0]);
    }

    #[test]
    fn test_small_lp_matrix() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();

        // Build a dense matrix for easy checking
        let mut dense = vec![vec![0.0; parsed.num_cols]; parsed.num_rows];
        for i in 0..parsed.num_nonzeros {
            dense[parsed.row_indices[i]][parsed.col_indices[i]] = parsed.values[i];
        }

        // c1: 2*x1 + 1*x2 <= 10
        assert_eq!(dense[0][0], 2.0); // x1 coeff in c1
        assert_eq!(dense[0][1], 1.0); // x2 coeff in c1

        // c2: 3*x1 + 1*x2 >= 6
        assert_eq!(dense[1][0], 3.0); // x1 coeff in c2
        assert_eq!(dense[1][1], 1.0); // x2 coeff in c2
    }

    #[test]
    fn test_small_lp_row_types() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert_eq!(parsed.row_types[0], RowType::Le); // c1 is <=
        assert_eq!(parsed.row_types[1], RowType::Ge); // c2 is >=
    }

    #[test]
    fn test_small_lp_rhs() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert_eq!(parsed.rhs[0], 10.0); // c1 rhs
        assert_eq!(parsed.rhs[1], 6.0); // c2 rhs
    }

    #[test]
    fn test_small_lp_bounds() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();

        // x1: [0, 5]
        assert_eq!(parsed.col_lower[0], 0.0);
        assert_eq!(parsed.col_upper[0], 5.0);

        // x2: [0, +inf) — default bounds
        assert_eq!(parsed.col_lower[1], 0.0);
        assert_eq!(parsed.col_upper[1], f64::INFINITY);
    }

    #[test]
    fn test_small_lp_row_names() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert_eq!(parsed.row_names, vec!["c1", "c2"]);
    }

    #[test]
    fn test_small_lp_col_names() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert_eq!(parsed.col_names, vec!["x1", "x2"]);
    }

    #[test]
    fn test_small_mip_integer_detection() {
        let parsed = parse_mps_str(SMALL_MIP).unwrap();
        assert!(parsed.is_mip());
        assert_eq!(parsed.num_integers(), 1);

        // y1 is inside INTORG/INTEND and also BV — integer
        assert!(parsed.col_integer[0]);
        // x1 is outside the integer block — continuous
        assert!(!parsed.col_integer[1]);
    }

    #[test]
    fn test_small_mip_dimensions() {
        let parsed = parse_mps_str(SMALL_MIP).unwrap();
        assert_eq!(parsed.name, "small_mip");
        assert_eq!(parsed.num_rows, 2); // supply, demand
        assert_eq!(parsed.num_cols, 2); // y1, x1
        assert_eq!(parsed.num_nonzeros, 4);
    }

    #[test]
    fn test_small_mip_bounds() {
        let parsed = parse_mps_str(SMALL_MIP).unwrap();

        // y1 is BV: [0, 1]
        assert_eq!(parsed.col_lower[0], 0.0);
        assert_eq!(parsed.col_upper[0], 1.0);

        // x1: [0, 100]
        assert_eq!(parsed.col_lower[1], 0.0);
        assert_eq!(parsed.col_upper[1], 100.0);
    }

    #[test]
    fn test_ranges_section() {
        let parsed = parse_mps_str(WITH_RANGES).unwrap();
        assert_eq!(parsed.ranges[0], 2.0); // r1
        assert_eq!(parsed.ranges[1], 3.0); // r2
        assert_eq!(parsed.ranges[2], 0.0); // r3 — no range specified
    }

    #[test]
    fn test_free_bounds() {
        let parsed = parse_mps_str(WITH_RANGES).unwrap();
        // x1 is FR: [-inf, +inf]
        assert_eq!(parsed.col_lower[0], f64::NEG_INFINITY);
        assert_eq!(parsed.col_upper[0], f64::INFINITY);
    }

    #[test]
    fn test_all_bound_types() {
        let parsed = parse_mps_str(ALL_BOUNDS).unwrap();

        // x1: LO 1.0 => [1, +inf)
        assert_eq!(parsed.col_lower[0], 1.0);
        assert_eq!(parsed.col_upper[0], f64::INFINITY);
        assert!(!parsed.col_integer[0]);

        // x2: UP 10.0 => [0, 10]
        assert_eq!(parsed.col_lower[1], 0.0);
        assert_eq!(parsed.col_upper[1], 10.0);
        assert!(!parsed.col_integer[1]);

        // x3: FX 5.0 => [5, 5]
        assert_eq!(parsed.col_lower[2], 5.0);
        assert_eq!(parsed.col_upper[2], 5.0);
        assert!(!parsed.col_integer[2]);

        // x4: FR => [-inf, +inf]
        assert_eq!(parsed.col_lower[3], f64::NEG_INFINITY);
        assert_eq!(parsed.col_upper[3], f64::INFINITY);
        assert!(!parsed.col_integer[3]);

        // x5: MI => [-inf, 0]
        assert_eq!(parsed.col_lower[4], f64::NEG_INFINITY);
        assert_eq!(parsed.col_upper[4], 0.);
        assert!(!parsed.col_integer[4]);

        // x6: BV => [0, 1], integer
        assert_eq!(parsed.col_lower[5], 0.0);
        assert_eq!(parsed.col_upper[5], 1.0);
        assert!(parsed.col_integer[5]);

        // x7: LI 2.0 => [2, +inf), integer
        assert_eq!(parsed.col_lower[6], 2.0);
        assert_eq!(parsed.col_upper[6], f64::INFINITY);
        assert!(parsed.col_integer[6]);

        // x8: UI 7.0 => [0, 7], integer
        assert_eq!(parsed.col_lower[7], 0.0);
        assert_eq!(parsed.col_upper[7], 7.0);
        assert!(parsed.col_integer[7]);
    }

    #[test]
    fn test_density_calculation() {
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        // 4 nonzeros in a 2x2 matrix = 100% dense
        assert!((parsed.density() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_missing_rows_section() {
        let mps = "NAME test\nCOLUMNS\nENDATA\n";
        let result = parse_mps_str(mps);
        assert!(result.is_err());
        match result.unwrap_err() {
            MpsError::MissingSection(s) => assert_eq!(s, "ROWS"),
            e => panic!("expected MissingSection, got: {e}"),
        }
    }

    #[test]
    fn test_missing_columns_section() {
        let mps = "NAME test\nROWS\n N obj\nENDATA\n";
        let result = parse_mps_str(mps);
        assert!(result.is_err());
        match result.unwrap_err() {
            MpsError::MissingSection(s) => assert_eq!(s, "COLUMNS"),
            e => panic!("expected MissingSection, got: {e}"),
        }
    }

    #[test]
    fn test_unknown_row_in_columns() {
        let mps = "\
NAME test
ROWS
 N obj
 L c1
COLUMNS
    x1  obj  1.0  nonexistent  2.0
ENDATA
";
        let result = parse_mps_str(mps);
        assert!(result.is_err());
        match result.unwrap_err() {
            MpsError::UnknownRow { row, .. } => assert_eq!(row, "nonexistent"),
            e => panic!("expected UnknownRow, got: {e}"),
        }
    }

    #[test]
    fn test_invalid_number() {
        let mps = "\
NAME test
ROWS
 N obj
 L c1
COLUMNS
    x1  obj  not_a_number
ENDATA
";
        let result = parse_mps_str(mps);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            MpsError::InvalidNumber { .. }
        ));
    }

    #[test]
    fn test_duplicate_row_name() {
        let mps = "\
NAME test
ROWS
 N obj
 L c1
 G c1
COLUMNS
ENDATA
";
        let result = parse_mps_str(mps);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), MpsError::DuplicateRow(..)));
    }

    #[test]
    fn test_comment_lines_ignored() {
        let mps = "\
* This is a comment
NAME  commented
* Another comment
ROWS
* Row comment
 N  obj
 L  c1
COLUMNS
* Column comment
    x1  obj  1.0  c1  2.0
RHS
    rhs  c1  5.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert_eq!(parsed.name, "commented");
        assert_eq!(parsed.num_rows, 1);
        assert_eq!(parsed.num_cols, 1);
    }

    #[test]
    fn test_empty_lines_ignored() {
        let mps = "\
NAME  spaces

ROWS

 N  obj
 L  c1

COLUMNS

    x1  obj  1.0  c1  2.0

RHS

    rhs  c1  5.0

ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert_eq!(parsed.num_rows, 1);
        assert_eq!(parsed.num_cols, 1);
    }

    #[test]
    fn test_fortran_d_exponent() {
        // Test that Fortran-style D exponent notation is handled
        let mps = "\
NAME  fortran
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.5D+02  c1  2.0D-01
RHS
    rhs  c1  1.0D+03
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert_eq!(parsed.obj_coeffs[0], 150.0);
        assert_eq!(parsed.rhs[0], 1000.0);

        // Check the matrix coefficient
        assert_eq!(parsed.values[0], 0.2);
    }

    #[test]
    fn test_equality_constraint() {
        let mps = "\
NAME  eq_test
ROWS
 N  obj
 E  balance
COLUMNS
    x1  obj  1.0  balance  1.0
    x2  obj  2.0  balance  -1.0
RHS
    rhs  balance  0.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert_eq!(parsed.row_types[0], RowType::Eq);
        assert_eq!(parsed.rhs[0], 0.0);
    }

    #[test]
    fn test_multiple_rhs_lines() {
        let mps = "\
NAME  multi_rhs
ROWS
 N  obj
 L  c1
 L  c2
 G  c3
COLUMNS
    x1  obj  1.0  c1  1.0
    x1  c2   1.0  c3  1.0
RHS
    rhs  c1  10.0  c2  20.0
    rhs  c3  30.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert_eq!(parsed.rhs[0], 10.0);
        assert_eq!(parsed.rhs[1], 20.0);
        assert_eq!(parsed.rhs[2], 30.0);
    }

    #[test]
    fn test_zero_coefficients_skipped() {
        let mps = "\
NAME  zeros
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.0  c1  0.0
    x2  obj  0.0  c1  3.0
RHS
    rhs  c1  10.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        // Only one nonzero in constraint matrix: x2 in c1 = 3.0
        // x1 in c1 = 0.0 is skipped, x2 in obj = 0.0 is skipped
        assert_eq!(parsed.num_nonzeros, 1);
        assert_eq!(parsed.values[0], 3.0);
        assert_eq!(parsed.obj_coeffs[0], 1.0); // x1 obj
        assert_eq!(parsed.obj_coeffs[1], 0.0); // x2 obj (zero)
    }

    #[test]
    fn test_unknown_column_in_bounds() {
        let mps = "\
NAME  test
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.0  c1  1.0
BOUNDS
 UP  bnd  nonexistent  5.0
ENDATA
";
        let result = parse_mps_str(mps);
        assert!(result.is_err());
        match result.unwrap_err() {
            MpsError::UnknownColumn { col, .. } => assert_eq!(col, "nonexistent"),
            e => panic!("expected UnknownColumn, got: {e}"),
        }
    }

    #[test]
    fn test_no_rhs_defaults_to_zero() {
        let mps = "\
NAME  no_rhs
ROWS
 N  obj
 L  c1
 G  c2
COLUMNS
    x1  obj  1.0  c1  2.0
    x1  c2   3.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert_eq!(parsed.rhs[0], 0.0);
        assert_eq!(parsed.rhs[1], 0.0);
    }

    #[test]
    fn test_no_bounds_defaults() {
        let mps = "\
NAME  no_bounds
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.0  c1  1.0
    x2  obj  2.0  c1  1.0
RHS
    rhs  c1  10.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        // Default bounds: [0, +inf)
        for i in 0..parsed.num_cols {
            assert_eq!(parsed.col_lower[i], 0.0);
            assert_eq!(parsed.col_upper[i], f64::INFINITY);
        }
    }

    #[test]
    fn test_scientific_notation() {
        let mps = "\
NAME  sci
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.5e+02  c1  -3.7E-04
RHS
    rhs  c1  1e3
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert!((parsed.obj_coeffs[0] - 150.0).abs() < 1e-10);
        assert!((parsed.values[0] - (-3.7e-4)).abs() < 1e-15);
        assert!((parsed.rhs[0] - 1000.0).abs() < 1e-10);
    }

    #[test]
    fn test_multiple_objective_rows() {
        // Some MPS files have multiple N rows. First becomes objective,
        // rest become free constraint rows.
        let mps = "\
NAME  multi_n
ROWS
 N  obj
 N  aux_obj
 L  c1
COLUMNS
    x1  obj  1.0  aux_obj  2.0
    x1  c1   3.0
RHS
    rhs  c1  10.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        assert_eq!(parsed.obj_name, "obj");
        // aux_obj becomes a constraint row
        assert_eq!(parsed.num_rows, 2); // aux_obj + c1
        assert_eq!(parsed.row_names[0], "aux_obj");
        assert_eq!(parsed.row_types[0], RowType::Objective);
        assert_eq!(parsed.row_names[1], "c1");
    }

    #[test]
    fn indented_star_names_are_data() {
        let input = SMALL_LP
            .replace("    rhs  ", "* skip this comment\n    *RHS*  ")
            .replace("    x1  ", "    *x1*  ")
            .replace("  x1  5.0", "  *x1*  5.0");
        let parsed = parse_mps_str(&input).unwrap();
        assert_eq!(parsed.rhs, vec![10.0, 6.0]);
        assert_eq!(parsed.col_names[0], "*x1*");
    }

    #[test]
    fn test_obj_offset_from_nrow_rhs() {
        // When the RHS section contains a value for the N-row (objective),
        // it should be stored as obj_offset (negated per MPS convention).
        let mps = "\
NAME  offset_test
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.0  c1  2.0
    x2  obj  4.0  c1  1.0
RHS
    rhs  obj  -7.113  c1  10.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        // MPS convention: offset = -rhs_N = -(-7.113) = 7.113
        assert!((parsed.obj_offset - 7.113).abs() < 1e-12);
        // Constraint RHS should still work normally
        assert_eq!(parsed.rhs[0], 10.0);
    }

    #[test]
    fn test_obj_offset_zero_when_no_nrow_rhs() {
        // When RHS has no entry for the N-row, obj_offset should be 0.0.
        let parsed = parse_mps_str(SMALL_LP).unwrap();
        assert_eq!(parsed.obj_offset, 0.0);
    }

    #[test]
    fn test_obj_offset_positive_rhs() {
        // Positive RHS on N-row should give negative offset.
        let mps = "\
NAME  pos_offset
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.0  c1  1.0
RHS
    rhs  obj  5.0  c1  10.0
ENDATA
";
        let parsed = parse_mps_str(mps).unwrap();
        // offset = -rhs_N = -(5.0) = -5.0
        assert!((parsed.obj_offset - (-5.0)).abs() < 1e-12);
    }
    #[test]
    fn ordinal_names_preserve_identity_padding_and_noncontiguous_columns() {
        let text = "NAME test\nROWS\n N c0\n L c1\n E c01\n G c2\n N obj\n L r99999999999999999\nCOLUMNS\n x1 c1 2 c0 4\n x01 c01 3\n x2 c2 -1\n x1 obj 1 c1 -2\n x2 r99999999999999999 1\nRHS\n rhs c0 5 c01 8\n rhs c2 7 c1 1\nBOUNDS\n UP b x01 7\n UP b x1 9\nENDATA\n";
        let p = parse_mps_str(text).unwrap();
        assert_eq!(
            p.row_names,
            ["c1", "c01", "c2", "obj", "r99999999999999999"]
        );
        assert_eq!(p.col_names, ["x1", "x01", "x2"]);
        assert_eq!(p.col_upper[..2], [9., 7.]);
        assert_eq!(p.obj_offset, -5.);
        assert_eq!(p.obj_coeffs, [4., 0., 0.]);
        assert_eq!(p.rhs[..3], [1., 8., 7.]);
        let lp = crate::LpProblem::from_owned_mps(p);
        assert_eq!(lp.a_matrix.col_ptrs, [0, 1, 2, 4]);
        assert_eq!(lp.a_matrix.row_indices, [3, 1, 2, 4]);
        assert_eq!(lp.a_matrix.values, [1., 3., -1., 1.]);
        assert!(matches!(
            parse_mps_str(&text.replace(" G c2", " G c1")),
            Err(MpsError::DuplicateRow(..))
        ));
        assert!(matches!(
            parse_mps_str(&text.replace(" N obj", " N c0")),
            Err(MpsError::DuplicateRow(..))
        ));
        assert!(matches!(
            parse_mps_str(&text.replace("x1 c1 2", "x1 c001 2")),
            Err(MpsError::UnknownRow { .. })
        ));
    }
    #[test]
    fn tokenization_accepts_mixed_whitespace() {
        let p=parse_mps_str("NAME w\nROWS\n N cost\n G row\nCOLUMNS\n x\u{2003}row\u{b}2 cost 1\nRHS\n r row 4\nENDATA\n").unwrap();
        assert_eq!(p.obj_coeffs, [1.]);
        assert_eq!(p.values, [2.]);
    }
}

#[test]
fn implicit_binary_and_explicit_integer_bounds() {
    let raw = "NAME t\nOBJSENSE MAX\nROWS\n N obj\n L cap\nCOLUMNS\n m 'MARKER' 'INTORG'\n x obj 1 cap 1\n y obj 1 cap 1\n m 'MARKER' 'INTEND'\nRHS\n rhs cap 4\nBOUNDS\n LO b y 2\nENDATA\n";
    let p = parse_mps_str(raw).unwrap();
    assert_eq!(p.col_upper, vec![1., f64::INFINITY]);
    assert!(p.maximize);
    assert!(parse_mps_str(&raw.replace("LO b", "SC b")).is_err());
}

#[test]
fn fixed_names_and_first_vectors() {
    let p=parse_mps_str("NAME test\nROWS\n N  my cost\n L  my row\nCOLUMNS\n    my var    my row    1\n    my var    my cost   2\n    my var    my cost   3\nRHS\n              my row    7\n    second    my row    9\nBOUNDS\n UP           my var    -2\n UP second    my var    10\nENDATA\n").unwrap();
    assert_eq!(p.obj_coeffs, [5.]);
    assert_eq!(p.rhs, [7.]);
    assert_eq!(p.col_upper, [-2.]);
    assert_eq!(p.col_lower, [f64::NEG_INFINITY]);
}

#[test]
fn ordered_endpoints_and_unnamed_rhs() {
    let p=parse_mps_str("NAME m\nROWS\n N c\n G r\nCOLUMNS\n x c 1 r 1\n y r 1\nRHS\n r -5\nBOUNDS\n UP b x 9\n MI b x\n LO b y -8\n UP b y -2\nENDATA\n").unwrap();
    assert_eq!(p.col_upper, [9., -2.]);
    assert_eq!(p.col_lower, [f64::NEG_INFINITY, -8.]);
    assert_eq!(p.rhs, [-5.]);
}

#[test]
fn minus_infinity_defaults_and_first_range_are_independent_of_rhs() {
    let p = parse_mps_str(concat!(
        "NAME multiple\nROWS\n N obj\n L row\nCOLUMNS\n x row 1\n y row 1\n",
        "RHS\n rhs1 row 9\n rhs2 row 1\nRANGES\n width1 row 7\n width2 row 2\n",
        "BOUNDS\n MI chosen x\n UP chosen y -4\n LO other x 2\nENDATA\n",
    ))
    .unwrap();
    assert_eq!(p.rhs, [9.]);
    assert_eq!(p.ranges, [7.]);
    assert_eq!(p.col_lower, [f64::NEG_INFINITY; 2]);
    assert_eq!(p.col_upper, [0., -4.]);
}

#[test]
fn column_blocks_keep_record_boundaries_and_marker_state() {
    let model = concat!(
        "NAME block\r\nROWS\r\n N obj\r\n L r0\r\n G r1\r\nCOLUMNS\r\n",
        "    marker    'MARKER'                 'INTORG'\r\n",
        "    c0        r0                             -1\r\n",
        "    c0        r1        3.25D+00\r\n",
        "* split after this line\r\n    \t\r\n",
        "    marker    'MARKER'                 'INTEND'\r\n",
        "    c1        r1        2              obj       3\r\n",
        "\tλ r0 4 obj 5\r\n",
        "RHS\r\n    B         r0        10\r\nENDATA",
    );
    for cap in (1..=128).chain([4096]) {
        let p = parse_mps_reader(BufReader::with_capacity(cap, model.as_bytes())).unwrap();
        assert_eq!(p.col_names, ["c0", "c1", "λ"]);
        assert_eq!(p.row_indices, [0, 1, 1, 0]);
        assert_eq!(p.col_indices, [0, 0, 1, 2]);
        assert_eq!(p.values, [-1., 3.25, 2., 4.]);
        assert_eq!(p.obj_coeffs, [0., 3., 5.]);
        assert_eq!(p.col_integer, [true, false, false]);
        assert_eq!(p.rhs, [10., 0.]);
    }
}

#[test]
fn column_block_checks_stop_at_endata_and_preserve_error_locations() {
    let mut bytes = b"NAME error\nROWS\n N obj\n L r\nCOLUMNS\n x r 1\n".to_vec();
    let good = bytes.len();
    bytes.extend_from_slice(b"    c2        missing   1\nENDATA\n");
    for cap in [1, 14, 65_536] {
        let err = parse_mps_reader(BufReader::with_capacity(cap, bytes.as_slice())).unwrap_err();
        assert!(matches!(err, MpsError::UnknownRow { line: 7, .. }));
    }
    bytes.truncate(good);
    bytes.extend_from_slice(b"ENDATA\n\xff\n");
    assert!(parse_mps_reader(BufReader::new(bytes.as_slice())).is_ok());
    bytes.truncate(good);
    bytes.extend_from_slice(b" bad r \xff\n");
    assert!(matches!(
        parse_mps_reader(BufReader::new(bytes.as_slice())),
        Err(MpsError::Io(_))
    ));
}

#[test]
fn parallel_batches_preserve_column_and_objective_order() {
    let mut text = String::from("NAME order\nROWS\n N obj\n E r\nCOLUMNS\n");
    for k in 0..15_000 {
        if k == 6533 {
            text.push_str("    flag      'MARKER'                 'INTORG'\n");
        }
        if k == 11_002 {
            text.push_str("    flag      'MARKER'                 'INTEND'\n");
        }
        text.push_str(&format!(
            "    c{k:<7}  r         -1             obj       1\n"
        ));
        text.push_str(" z obj 1e18\n z obj -1e18\n z obj 1\n");
    }
    text.push_str("RHS\n rhs r 2\nENDATA\n");
    let expected = parse_mps_str(&text).unwrap();
    let mut bytes = text.into_bytes();
    bytes.extend_from_slice(b"\xff\n");
    for workers in [2, 4] {
        let p = crate::execution::run(workers, || {
            parse_mps_reader(BufReader::with_capacity(524_288, bytes.as_slice()))
        })
        .unwrap()
        .unwrap();
        assert_eq!(p.col_names, expected.col_names);
        assert_eq!(p.row_indices, expected.row_indices);
        assert_eq!(p.col_indices, expected.col_indices);
        assert_eq!(p.values, expected.values);
        assert_eq!(p.obj_coeffs, expected.obj_coeffs);
        assert_eq!(p.col_integer, expected.col_integer);
        assert_eq!(p.col_upper, expected.col_upper);
        assert_eq!(p.rhs, [2.]);
        assert_eq!(p.obj_coeffs[1], 1.);
    }
}

#[test]
fn column_pair_counts_preserve_comments_and_report_bad_parallel_records() {
    let header = "NAME test\nROWS\n N obj\n L r\nCOLUMNS\n";
    parse_mps_str(&format!("{header} x r 1 $ inline comment\nENDATA\n")).unwrap();
    for bad in [
        " x obj 1 r",
        " x obj 1 r 1 r 2",
        "    x         r         1              r",
    ] {
        let mut text = format!("{header}{bad}\n");
        text.push_str(&"    x         r         1\n".repeat(15_000));
        text.push_str("ENDATA\n");
        let err = crate::execution::run(4, || {
            parse_mps_reader(BufReader::with_capacity(524_288, text.as_bytes()))
        })
        .unwrap()
        .unwrap_err();
        assert!(matches!(err, MpsError::Parse { line: 6, .. }), "{err}");
    }
}

#[test]
fn parallel_columns_report_the_first_error_in_input_order() {
    let mut text = String::from("NAME error\nROWS\n N obj\n L r\nCOLUMNS\n");
    text.push_str(&"    x         r         1\n".repeat(5000));
    text.push_str("    x         invalid   2\n");
    text.push_str(&"    x         r         1\n".repeat(10_000));
    text.push_str("    x         r         invalid\nENDATA\n");
    let err = crate::execution::run(4, || {
        parse_mps_reader(BufReader::with_capacity(524_288, text.as_bytes()))
    })
    .unwrap()
    .unwrap_err();
    assert!(matches!(err, MpsError::UnknownRow { line: 5006, .. }));
}

#[test]
fn permuted_names_use_full_identity_and_bounded_storage() {
    let mut names = Vec::new();
    let mut index = NameIndex::default();
    for name in ["x99", "x099", "x7", "different99", "x00007", "x4294967295"] {
        remember(&mut names, &mut index, name);
    }
    assert_eq!(index.permuted.len(), 100);
    for (i, name) in names.iter().enumerate() {
        assert_eq!(lookup(&names, &index, name), Some(i));
    }
    assert_eq!(lookup(&names, &index, "x00099"), None);
    assert_eq!(lookup(&names, &index, "x4294967294"), None);
    // A later direct ordinal can share a number with a prior indirect hit.
    remember(&mut names, &mut index, "y7");
    assert_eq!(lookup(&names, &index, "y7"), Some(6));
    assert_eq!(lookup(&names, &index, "x7"), Some(2));
}

#[test]
fn parallel_rhs_and_bounds_commit_selected_vectors_in_file_order() {
    let mut text = String::from(
        "NAME order\nROWS\n\t \n N obj\n L r21\nCOLUMNS\n x9 r21 1\n x09 r21 1\nRHS\n",
    );
    text.push_str(&"    rhs       r21       10\n".repeat(15000));
    text.push_str(" other missing invalid\n   \n rhs r21 -2 obj 17\nBOUNDS\n");
    text.push_str(&" UP first x9 100000000000\n".repeat(15000));
    text.push_str(" UP second bad invalid\n\t\n UP first x9 -4\n MI first x09\n LI first x09 2\n UI first x09 9\nENDATA\n");
    for (threads, capacity) in [(1, 13), (1, 65536), (4, 2 << 20)] {
        let parsed = crate::execution::run(threads, || {
            parse_mps_reader(BufReader::with_capacity(capacity, text.as_bytes()))
        })
        .unwrap()
        .unwrap();
        assert_eq!(parsed.rhs, [-2.]);
        assert_eq!(parsed.obj_offset, -17.);
        assert_eq!(parsed.col_lower, [f64::NEG_INFINITY, 2.]);
        assert_eq!(parsed.col_upper, [-4., 9.]);
        assert_eq!(parsed.col_integer, [false, true]);
    }
}

#[test]
fn parallel_bounds_replay_the_first_bad_record() {
    let mut text = String::from("NAME bad\nROWS\n N obj\n E r\nCOLUMNS\n x r 1\nBOUNDS\n");
    text.push_str(&" UP bound x 5\n".repeat(10_000));
    text.push_str(" UP bound absent 1\n");
    text.push_str(&" LO bound x 1\n".repeat(20_000));
    text.push_str(" FX bound x bad\nENDATA\n");
    let err = crate::execution::run(4, || {
        parse_mps_reader(BufReader::with_capacity(1 << 20, text.as_bytes()))
    })
    .unwrap()
    .unwrap_err();
    assert!(matches!(err, MpsError::UnknownColumn { line: 10008, .. }));
}

#[test]
fn named_objective_selects_its_own_cost_and_offset() {
    for directive in ["OBJNAME chosen", "OBJNAME\n chosen"] {
        let input = format!(
            "NAME test\n{directive}\nROWS\n N first\n N chosen\n G cap\nCOLUMNS\n x first 7 chosen -2\n x cap 1\nRHS\n b first 8 chosen -3\nENDATA\n"
        );
        let p = parse_mps_str(&input).unwrap();
        assert_eq!(p.obj_name, "chosen");
        assert_eq!(p.obj_coeffs, [-2.]);
        assert_eq!(p.obj_offset, 3.);
        assert_eq!(p.row_names, ["first", "cap"]);
        for other in ["missing", "cap", "first\nOBJNAME chosen"] {
            assert!(parse_mps_str(&input.replacen("chosen", other, 1)).is_err());
        }
    }
}

#[test]
fn reject_invalid_sections_numbers_and_overflow() {
    let input = "NAME test\nROWS\n N obj\n E row\nCOLUMNS\n x obj 1 row 2\nRHS\n b row 5\nENDATA\n";
    for invalid in ["NaN", "inf", "-Inf", "1e999", "-1D400"] {
        for token in ["1", "2", "5"] {
            assert!(matches!(
                parse_mps_str(&input.replace(token, invalid)),
                Err(MpsError::InvalidNumber { .. })
            ));
        }
    }
    for section in ["UNKNOWN", "QMATRIX", "OBJNAME obj"] {
        assert!(parse_mps_str(&input.replace("ENDATA", &format!("{section}\nENDATA"))).is_err());
    }
    assert!(parse_mps_str(&input.replace("row 5", "row 1e308\nRANGES\n r row 1e308")).is_err());
    assert!(parse_mps_str(&input.replace("obj 1", "obj 1e308\n x obj 1e308")).is_err());
}

#[test]
fn compressed_equality_ranges_preserve_both_endpoints() {
    use std::io::Write;
    for (r, expected) in [(3, (5., 8.)), (-3, (2., 5.)), (0, (5., 5.))] {
        let input = format!(
            "NAME test\nROWS\n N obj\n E row\nCOLUMNS\n x obj 1 row 1\nRHS\n b row 5\nRANGES\n rng row {r}\nENDATA\n"
        );
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("example.mps.gz");
        let mut writer = flate2::write::GzEncoder::new(
            File::create(&file).unwrap(),
            flate2::Compression::fast(),
        );
        writer.write_all(input.as_bytes()).unwrap();
        writer.finish().unwrap();
        let parsed = parse_mps_file(&file).unwrap();
        for p in [
            crate::LpProblem::from_parsed_mps(&parsed),
            crate::LpProblem::from_owned_mps(parsed),
        ] {
            assert_eq!((p.row_lower[0], p.row_upper[0]), expected);
        }
    }
}
