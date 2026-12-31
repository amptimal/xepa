//! Conflict-driven clause learning (CDCL) for MIP branch-and-bound.
//!
//! When a node LP relaxation is found infeasible, the conflict analyzer examines
//! which bound changes along the branch path were responsible. It then learns a
//! *conflict clause* — a disjunction of negated bound changes — that prevents the
//! solver from exploring the same infeasible combination again.
//!
//! The key components:
//! - [`ConflictAnalyzer`]: Manages learned clauses and checks nodes for pruning
//! - [`ConflictClause`]: A disjunction of literals (negated bound changes)
//! - [`Literal`]: A single bound change condition

use std::fmt;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Direction of a bound change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundType {
    /// Lower bound was tightened (x_j >= value).
    Lower,
    /// Upper bound was tightened (x_j <= value).
    Upper,
}

impl fmt::Display for BoundType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundType::Lower => write!(f, ">="),
            BoundType::Upper => write!(f, "<="),
        }
    }
}

/// A literal in a conflict clause: "variable j has bound_type bound at value".
///
/// In the context of CDCL for MIP, a literal represents a bound change that was
/// part of the branching path leading to infeasibility.
#[derive(Debug, Clone, PartialEq)]
pub struct Literal {
    /// Variable index.
    pub var: usize,
    /// Type of bound.
    pub bound_type: BoundType,
    /// Bound value.
    pub value: f64,
    /// Depth at which this bound was imposed.
    pub depth: usize,
}

impl Literal {
    /// Create a new literal.
    pub fn new(var: usize, bound_type: BoundType, value: f64, depth: usize) -> Self {
        Self {
            var,
            bound_type,
            value,
            depth,
        }
    }

    /// Returns the negation of this literal.
    ///
    /// If the original says "x_j >= v", the negation is "x_j <= v - 1" (for integers).
    /// If the original says "x_j <= v", the negation is "x_j >= v + 1" (for integers).
    pub fn negate_integer(&self) -> Literal {
        match self.bound_type {
            BoundType::Lower => Literal {
                var: self.var,
                bound_type: BoundType::Upper,
                value: self.value - 1.0,
                depth: self.depth,
            },
            BoundType::Upper => Literal {
                var: self.var,
                bound_type: BoundType::Lower,
                value: self.value + 1.0,
                depth: self.depth,
            },
        }
    }

    /// Check if a given bound assignment satisfies this literal.
    ///
    /// For a lower bound literal "x_j >= v", it's satisfied if the current lower
    /// bound of x_j is >= v.
    /// For an upper bound literal "x_j <= v", it's satisfied if the current upper
    /// bound of x_j is <= v.
    pub fn is_satisfied_by(&self, current_lb: f64, current_ub: f64) -> bool {
        match self.bound_type {
            BoundType::Lower => current_lb >= self.value - 1e-8,
            BoundType::Upper => current_ub <= self.value + 1e-8,
        }
    }
}

impl fmt::Display for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "x_{} {} {}", self.var, self.bound_type, self.value)
    }
}

/// A conflict clause: a disjunction of negated literals.
///
/// The clause represents: "at least one of these negated bound changes must hold".
/// In other words, the original set of bound changes (before negation) cannot all
/// be active simultaneously without causing infeasibility.
///
/// A clause is *violated* if all its literals evaluate to false under the current
/// node's bounds — meaning we'd be entering the same infeasible region.
///
/// A clause *prunes* a node if the clause is violated.
#[derive(Debug, Clone)]
pub struct ConflictClause {
    /// Negated literals: "at least one must hold" to avoid infeasibility.
    pub literals: Vec<Literal>,
    /// Number of times this clause has been used for pruning.
    pub activity: usize,
    /// Depth at which this clause was learned.
    pub learned_depth: usize,
}

impl ConflictClause {
    /// Create a new conflict clause from a set of negated literals.
    pub fn new(literals: Vec<Literal>, learned_depth: usize) -> Self {
        Self {
            literals,
            activity: 0,
            learned_depth,
        }
    }

    /// Check if this clause is violated by the current bounds.
    ///
    /// A clause is violated if all its literals are impossible,
    /// meaning we're heading toward the same infeasible combination.
    pub fn is_violated(&self, col_lower: &[f64], col_upper: &[f64]) -> bool {
        // The clause says: at least one of these negated literals must hold.
        // Unknown literals cannot be used to prune.
        self.literals.iter().all(|lit| {
            if lit.var >= col_lower.len() {
                return false; // out of bounds, don't consider violated
            }
            match lit.bound_type {
                BoundType::Lower => col_upper[lit.var] < lit.value - 1e-8,
                BoundType::Upper => col_lower[lit.var] > lit.value + 1e-8,
            }
        })
    }

    /// Number of literals in this clause.
    pub fn len(&self) -> usize {
        self.literals.len()
    }

    /// Whether the clause is empty.
    pub fn is_empty(&self) -> bool {
        self.literals.is_empty()
    }
}

impl fmt::Display for ConflictClause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts: Vec<String> = self.literals.iter().map(|l| format!("{l}")).collect();
        write!(f, "({})", parts.join(" OR "))
    }
}

// ---------------------------------------------------------------------------
// Implication tracking
// ---------------------------------------------------------------------------

/// An implication: "bound change A implies bound change B".
#[derive(Debug, Clone)]
pub struct Implication {
    /// The variable whose bound was changed as a consequence.
    pub target_var: usize,
    /// Type of bound changed on the target.
    pub target_bound: BoundType,
    /// Value of the bound change.
    pub target_value: f64,
    /// Depth at which this implication was discovered.
    pub depth: usize,
}

/// Tracks a single bound change decision along the branch path.
#[derive(Debug, Clone)]
pub struct BoundChange {
    /// Variable index.
    pub var: usize,
    /// Type of bound.
    pub bound_type: BoundType,
    /// Old bound value (before change).
    pub old_value: f64,
    /// New bound value (after change).
    pub new_value: f64,
    /// Depth at which this change occurred.
    pub depth: usize,
    /// Whether this was a branching decision (true) or a propagated bound (false).
    pub is_decision: bool,
}

// ---------------------------------------------------------------------------
// Conflict Analyzer
// ---------------------------------------------------------------------------

/// Conflict-Driven Clause Learning (CDCL) engine for MIP.
///
/// The analyzer:
/// 1. Receives reports of infeasible nodes along with their branch paths
/// 2. Analyzes which bound changes caused infeasibility
/// 3. Learns conflict clauses
/// 4. Uses learned clauses to prune future nodes
pub struct ConflictAnalyzer {
    /// Learned conflict clauses.
    clauses: Vec<ConflictClause>,
    /// Maximum number of clauses to keep (oldest removed first).
    max_clauses: usize,
    /// Total number of prunings done via conflict clauses.
    pub pruning_count: usize,
    /// Total number of clauses learned.
    pub clauses_learned: usize,
}

impl ConflictAnalyzer {
    /// Create a new conflict analyzer.
    pub fn new(max_clauses: usize) -> Self {
        Self {
            clauses: Vec::new(),
            max_clauses,
            pruning_count: 0,
            clauses_learned: 0,
        }
    }

    /// Number of currently stored clauses.
    pub fn num_clauses(&self) -> usize {
        self.clauses.len()
    }

    /// Get a reference to the learned clauses.
    pub fn clauses(&self) -> &[ConflictClause] {
        &self.clauses
    }

    /// Analyze an infeasible node and learn a conflict clause.
    ///
    /// The `bound_changes` should be the sequence of branching decisions that led
    /// to this node (from root to current node). The analyzer finds the subset
    /// that caused infeasibility and learns a clause to prevent it.
    ///
    /// Strategy: first-UIP (first Unique Implication Point) approximation.
    /// For simplicity in this initial implementation, we use a "last decision"
    /// heuristic: the conflict clause contains all bound changes from the
    /// branch path (decision-only).
    pub fn analyze_conflict(&mut self, bound_changes: &[BoundChange]) -> Option<ConflictClause> {
        if bound_changes.is_empty() {
            return None;
        }

        // Collect all decision-level bound changes (branching decisions only)
        let decision_changes: Vec<&BoundChange> =
            bound_changes.iter().filter(|bc| bc.is_decision).collect();

        if decision_changes.is_empty() {
            return None;
        }

        // Build the clause: negate each decision to prevent this combination.
        // "If we branched x_j >= v, the negated literal is x_j <= v-1".
        let literals: Vec<Literal> = decision_changes
            .iter()
            .map(|bc| {
                let orig = Literal::new(bc.var, bc.bound_type, bc.new_value, bc.depth);
                orig.negate_integer()
            })
            .collect();

        let learned_depth = bound_changes.iter().map(|bc| bc.depth).max().unwrap_or(0);

        let clause = ConflictClause::new(literals, learned_depth);
        self.add_clause(clause.clone());
        Some(clause)
    }

    /// Add a clause to the clause database.
    fn add_clause(&mut self, clause: ConflictClause) {
        self.clauses_learned += 1;
        self.clauses.push(clause);

        // Garbage collection: remove oldest clauses if over limit
        if self.clauses.len() > self.max_clauses {
            // Remove the least active clauses
            self.clauses.sort_by(|a, b| b.activity.cmp(&a.activity));
            self.clauses.truncate(self.max_clauses);
        }
    }

    /// Check if a node should be pruned based on learned conflict clauses.
    ///
    /// Returns true if ANY conflict clause is violated by the node's bounds,
    /// meaning the node would lead to a known-infeasible region.
    pub fn should_prune(&mut self, col_lower: &[f64], col_upper: &[f64]) -> bool {
        for clause in &mut self.clauses {
            if clause.is_violated(col_lower, col_upper) {
                clause.activity += 1;
                self.pruning_count += 1;
                return true;
            }
        }
        false
    }

    /// Compute the backjump level: the highest depth we can safely jump to
    /// without violating any clause.
    ///
    /// Given a violated clause, the backjump depth is the second-highest depth
    /// among the clause's literals. This allows us to skip intermediate nodes
    /// that would also be pruned.
    pub fn backjump_depth(&self, clause: &ConflictClause) -> usize {
        if clause.literals.len() <= 1 {
            return 0;
        }

        let mut depths: Vec<usize> = clause.literals.iter().map(|l| l.depth).collect();
        depths.sort_unstable();
        depths.dedup();

        if depths.len() >= 2 {
            depths[depths.len() - 2]
        } else {
            depths[0]
        }
    }

    /// Reset the analyzer, clearing all learned clauses.
    pub fn reset(&mut self) {
        self.clauses.clear();
        self.pruning_count = 0;
        self.clauses_learned = 0;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_display() {
        let lit = Literal::new(3, BoundType::Lower, 5.0, 2);
        assert_eq!(format!("{lit}"), "x_3 >= 5");

        let lit = Literal::new(1, BoundType::Upper, 3.0, 1);
        assert_eq!(format!("{lit}"), "x_1 <= 3");
    }

    #[test]
    fn literal_negate_integer() {
        // x_3 >= 5 negates to x_3 <= 4
        let lit = Literal::new(3, BoundType::Lower, 5.0, 2);
        let neg = lit.negate_integer();
        assert_eq!(neg.var, 3);
        assert_eq!(neg.bound_type, BoundType::Upper);
        assert_eq!(neg.value, 4.0);

        // x_1 <= 3 negates to x_1 >= 4
        let lit = Literal::new(1, BoundType::Upper, 3.0, 1);
        let neg = lit.negate_integer();
        assert_eq!(neg.var, 1);
        assert_eq!(neg.bound_type, BoundType::Lower);
        assert_eq!(neg.value, 4.0);
    }

    #[test]
    fn literal_satisfaction() {
        // "x_0 >= 5" is satisfied when lb >= 5
        let lit = Literal::new(0, BoundType::Lower, 5.0, 0);
        assert!(lit.is_satisfied_by(5.0, 10.0));
        assert!(lit.is_satisfied_by(6.0, 10.0));
        assert!(!lit.is_satisfied_by(4.0, 10.0));

        // "x_0 <= 3" is satisfied when ub <= 3
        let lit = Literal::new(0, BoundType::Upper, 3.0, 0);
        assert!(lit.is_satisfied_by(0.0, 3.0));
        assert!(lit.is_satisfied_by(0.0, 2.0));
        assert!(!lit.is_satisfied_by(0.0, 4.0));
    }

    #[test]
    fn clause_violation() {
        // Clause: (x_0 <= 4 OR x_1 >= 3)
        // Violated when x_0's lb > 4 AND x_1's ub < 3
        let clause = ConflictClause::new(
            vec![
                Literal::new(0, BoundType::Upper, 4.0, 1),
                Literal::new(1, BoundType::Lower, 3.0, 2),
            ],
            2,
        );

        // Both satisfied: x_0 ub=4, x_1 lb=3
        assert!(!clause.is_violated(&[0.0, 3.0], &[4.0, 10.0]));

        // First satisfied only
        assert!(!clause.is_violated(&[0.0, 0.0], &[4.0, 10.0]));

        // Second satisfied only
        assert!(!clause.is_violated(&[0.0, 3.0], &[10.0, 10.0]));

        // Both literals remain possible on this open domain.
        assert!(!clause.is_violated(&[0.0, 0.0], &[10.0, 10.0]));
        assert!(clause.is_violated(&[5.0, 0.0], &[10.0, 2.0]));
    }

    #[test]
    fn analyze_conflict_basic() {
        let mut analyzer = ConflictAnalyzer::new(100);

        let bound_changes = vec![
            BoundChange {
                var: 0,
                bound_type: BoundType::Lower,
                old_value: 0.0,
                new_value: 5.0,
                depth: 1,
                is_decision: true,
            },
            BoundChange {
                var: 1,
                bound_type: BoundType::Upper,
                old_value: 10.0,
                new_value: 3.0,
                depth: 2,
                is_decision: true,
            },
        ];

        let clause = analyzer.analyze_conflict(&bound_changes);
        assert!(clause.is_some());
        let clause = clause.unwrap();

        // The clause should have 2 negated literals:
        // Original: x_0 >= 5 AND x_1 <= 3
        // Negated clause: (x_0 <= 4 OR x_1 >= 4)
        assert_eq!(clause.len(), 2);
        assert_eq!(analyzer.num_clauses(), 1);
        assert_eq!(analyzer.clauses_learned, 1);
    }

    #[test]
    fn should_prune_with_clauses() {
        let mut analyzer = ConflictAnalyzer::new(100);

        // Learn a clause from a conflict: branching x_0>=5 AND x_1<=3 led to infeasibility
        let bound_changes = vec![
            BoundChange {
                var: 0,
                bound_type: BoundType::Lower,
                old_value: 0.0,
                new_value: 5.0,
                depth: 1,
                is_decision: true,
            },
            BoundChange {
                var: 1,
                bound_type: BoundType::Upper,
                old_value: 10.0,
                new_value: 3.0,
                depth: 2,
                is_decision: true,
            },
        ];
        analyzer.analyze_conflict(&bound_changes);

        // Clause is: (x_0 <= 4 OR x_1 >= 4)
        // A node with x_0 lb=5, x_1 ub=3 should be pruned
        // (x_0<=4 not satisfied since ub=10>4... wait, we check lb/ub of the node)
        // At a node with lb=[5,0] ub=[10,3]:
        //   x_0<=4 ? ub=10, not <=4, so not satisfied
        //   x_1>=4 ? lb=0, not >=4, so not satisfied
        // => violated => prune
        assert!(analyzer.should_prune(&[5.0, 0.0], &[10.0, 3.0]));
        assert_eq!(analyzer.pruning_count, 1);

        // A node with x_0 lb=0, ub=4 should NOT be pruned (x_0<=4 is satisfied)
        assert!(!analyzer.should_prune(&[0.0, 0.0], &[4.0, 3.0]));
    }

    #[test]
    fn empty_conflict_returns_none() {
        let mut analyzer = ConflictAnalyzer::new(100);
        assert!(analyzer.analyze_conflict(&[]).is_none());
    }

    #[test]
    fn non_decision_changes_ignored() {
        let mut analyzer = ConflictAnalyzer::new(100);

        let bound_changes = vec![BoundChange {
            var: 0,
            bound_type: BoundType::Lower,
            old_value: 0.0,
            new_value: 5.0,
            depth: 1,
            is_decision: false, // propagated, not a decision
        }];

        assert!(analyzer.analyze_conflict(&bound_changes).is_none());
    }

    #[test]
    fn clause_gc_limits_count() {
        let mut analyzer = ConflictAnalyzer::new(3); // max 3 clauses

        for i in 0..5 {
            let bound_changes = vec![BoundChange {
                var: i,
                bound_type: BoundType::Lower,
                old_value: 0.0,
                new_value: (i + 1) as f64,
                depth: i + 1,
                is_decision: true,
            }];
            analyzer.analyze_conflict(&bound_changes);
        }

        assert!(analyzer.num_clauses() <= 3);
    }

    #[test]
    fn backjump_depth_calculation() {
        let analyzer = ConflictAnalyzer::new(100);

        let clause = ConflictClause::new(
            vec![
                Literal::new(0, BoundType::Upper, 4.0, 1),
                Literal::new(1, BoundType::Lower, 4.0, 3),
                Literal::new(2, BoundType::Upper, 2.0, 5),
            ],
            5,
        );

        // Second highest depth is 3
        assert_eq!(analyzer.backjump_depth(&clause), 3);
    }

    #[test]
    fn backjump_single_literal() {
        let analyzer = ConflictAnalyzer::new(100);
        let clause = ConflictClause::new(vec![Literal::new(0, BoundType::Upper, 4.0, 3)], 3);
        assert_eq!(analyzer.backjump_depth(&clause), 0);
    }

    #[test]
    fn reset_clears_state() {
        let mut analyzer = ConflictAnalyzer::new(100);

        let bound_changes = vec![BoundChange {
            var: 0,
            bound_type: BoundType::Lower,
            old_value: 0.0,
            new_value: 5.0,
            depth: 1,
            is_decision: true,
        }];
        analyzer.analyze_conflict(&bound_changes);
        assert_eq!(analyzer.num_clauses(), 1);

        analyzer.reset();
        assert_eq!(analyzer.num_clauses(), 0);
        assert_eq!(analyzer.pruning_count, 0);
        assert_eq!(analyzer.clauses_learned, 0);
    }

    #[test]
    fn clause_display() {
        let clause = ConflictClause::new(
            vec![
                Literal::new(0, BoundType::Upper, 4.0, 1),
                Literal::new(1, BoundType::Lower, 4.0, 2),
            ],
            2,
        );
        let s = format!("{clause}");
        assert!(s.contains("x_0 <= 4"));
        assert!(s.contains("x_1 >= 4"));
        assert!(s.contains("OR"));
    }
}
