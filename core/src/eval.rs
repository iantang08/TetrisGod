//! Position evaluation for Tetris bot.
//!
//! Fast heuristic evaluation function for board states.
//! Used in beam search to score candidate positions.

use crate::board::{Board, VISIBLE_HEIGHT, WIDTH};
use crate::state::PlayerState;
use crate::strategy::Mode;
use serde::{Deserialize, Serialize};

/// Board features for evaluation
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BoardFeatures {
    // Board shape features
    pub max_height: f32,
    pub aggregate_height: f32,
    pub holes: f32,
    pub covered_holes: f32,
    pub bumpiness: f32,
    pub row_transitions: f32,
    pub col_transitions: f32,
    pub well_depth: f32,
    pub well_cells: f32,

    // Attack potential
    pub t_slot_count: f32,
    pub i_dependency: f32,
    pub clean_rows: f32,

    // Versus features
    pub incoming_soon: f32,
    pub net_garbage: f32,
    pub b2b_active: f32,
    pub b2b_count: f32,
    pub combo_count: f32,

    // Derived features
    pub surface_variance: f32,
    pub hole_depth: f32,
    pub clear_potential: f32,
}

/// Evaluation weights (tunable parameters)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalWeights {
    // Board shape weights (mostly negative)
    pub max_height: f32,
    pub aggregate_height: f32,
    pub holes: f32,
    pub covered_holes: f32,
    pub bumpiness: f32,
    pub row_transitions: f32,
    pub col_transitions: f32,
    pub well_depth: f32,
    pub well_cells: f32,

    // Attack potential weights
    pub t_slot_count: f32,
    pub i_dependency: f32,
    pub clean_rows: f32,

    // Versus weights
    pub incoming_soon: f32,
    pub net_garbage: f32,
    pub b2b_active: f32,
    pub b2b_count: f32,
    pub combo_count: f32,

    // Derived weights
    pub surface_variance: f32,
    pub hole_depth: f32,
    pub clear_potential: f32,
}

impl Default for EvalWeights {
    fn default() -> Self {
        Self {
            // Heavily penalize bad board states
            max_height: -0.5,
            aggregate_height: -0.1,
            holes: -5.0,
            covered_holes: -1.0,
            bumpiness: -0.3,
            row_transitions: -0.1,
            col_transitions: -0.15,
            well_depth: 0.2,  // Small bonus for well (for Tetrises)
            well_cells: -0.05,

            // Encourage attack potential
            t_slot_count: 0.8,
            i_dependency: -0.4,
            clean_rows: 0.1,

            // Versus features
            incoming_soon: -0.8,
            net_garbage: 1.0,
            b2b_active: 2.0,
            b2b_count: 0.5,
            combo_count: 0.4,

            // Derived
            surface_variance: -0.2,
            hole_depth: -0.3,
            clear_potential: 0.5,
        }
    }
}

impl EvalWeights {
    /// Adjust weights for a specific strategy mode
    pub fn for_mode(&self, mode: Mode) -> Self {
        let mut w = self.clone();

        match mode {
            Mode::Defend => {
                w.max_height *= 3.0;
                w.holes *= 2.0;
                w.incoming_soon *= 2.0;
                w.clear_potential *= 2.0;
                w.b2b_active *= 0.5; // Less important when defending
            }
            Mode::B2bFarm => {
                w.b2b_active *= 3.0;
                w.b2b_count *= 2.0;
                w.t_slot_count *= 2.0;
                w.well_depth *= 1.5; // Encourage Tetris well
            }
            Mode::FourWide => {
                // Encourage 4-wide setup
                w.well_depth *= -2.0; // We want a 4-wide gap, not a well
                w.well_cells *= -2.0;
                w.combo_count *= 5.0;
                w.bumpiness *= 0.5; // Less important
            }
            Mode::PcPressure => {
                w.holes *= 10.0; // Absolutely no holes for PC
                w.aggregate_height *= 2.0;
                w.clear_potential *= 5.0;
            }
            Mode::LstStable => {
                // Stable, efficient stacking
                w.bumpiness *= 1.5;
                w.surface_variance *= 1.5;
            }
            Mode::SpikeNow | Mode::SpikeSoon => {
                w.net_garbage *= 3.0;
                w.b2b_active *= 2.0;
                w.clear_potential *= 3.0;
            }
        }

        w
    }

    /// Create aggressive weights (for attacking)
    pub fn aggressive() -> Self {
        let mut w = Self::default();
        w.b2b_active *= 2.0;
        w.net_garbage *= 2.0;
        w.max_height *= 0.5;
        w
    }

    /// Create defensive weights
    pub fn defensive() -> Self {
        let mut w = Self::default();
        w.max_height *= 2.0;
        w.holes *= 2.0;
        w.incoming_soon *= 2.0;
        w
    }
}

/// Evaluator for scoring board positions
#[derive(Clone, Debug)]
pub struct Evaluator {
    weights: EvalWeights,
}

impl Default for Evaluator {
    fn default() -> Self {
        Self::new(EvalWeights::default())
    }
}

impl Evaluator {
    /// Create a new evaluator with given weights
    pub fn new(weights: EvalWeights) -> Self {
        Self { weights }
    }

    /// Extract features from a board
    pub fn extract_board_features(&self, board: &Board) -> BoardFeatures {
        let mut features = BoardFeatures::default();

        // Compute column heights
        let heights = board.column_heights();

        // Basic height features
        features.max_height = *heights.iter().max().unwrap_or(&0) as f32;
        features.aggregate_height = heights.iter().map(|&h| h as f32).sum();

        // Bumpiness
        for i in 0..(WIDTH - 1) {
            features.bumpiness +=
                (heights[i] as i32 - heights[i + 1] as i32).abs() as f32;
        }

        // Surface variance
        let avg_height = features.aggregate_height / WIDTH as f32;
        features.surface_variance = heights
            .iter()
            .map(|&h| (h as f32 - avg_height).powi(2))
            .sum::<f32>()
            / WIDTH as f32;

        // Holes and covered cells
        let mut hole_depths = Vec::new();
        for x in 0..WIDTH {
            let h = heights[x] as usize;
            let mut depth = 0u32;
            for y in (0..h).rev() {
                if board.get(x, y) {
                    depth = 0;
                } else {
                    depth += 1;
                    features.holes += 1.0;
                    features.covered_holes += depth as f32;
                    hole_depths.push(depth);
                }
            }
        }

        // Average hole depth
        if !hole_depths.is_empty() {
            features.hole_depth =
                hole_depths.iter().sum::<u32>() as f32 / hole_depths.len() as f32;
        }

        // Row and column transitions
        features.row_transitions = board.row_transitions() as f32;
        features.col_transitions = board.col_transitions() as f32;

        // Well detection
        let (well_depth, well_cells) = detect_well(board, &heights);
        features.well_depth = well_depth as f32;
        features.well_cells = well_cells as f32;

        // T-slot detection
        features.t_slot_count = count_t_slots(board) as f32;

        // I-dependency (cells only clearable with I piece)
        features.i_dependency = count_i_dependency(board, &heights) as f32;

        // Clean rows (rows with no holes below)
        features.clean_rows = count_clean_rows(board) as f32;

        // Clear potential (almost-full rows)
        features.clear_potential = count_clear_potential(board) as f32;

        features
    }

    /// Extract features from player state
    pub fn extract_features(&self, player: &PlayerState) -> BoardFeatures {
        let mut features = self.extract_board_features(&player.board);

        // Versus features
        features.incoming_soon = player.garbage.incoming_soon(3) as f32;
        features.net_garbage =
            player.garbage.total_outgoing() as f32 - player.garbage.total_incoming() as f32;
        features.b2b_active = if player.attack_state.b2b { 1.0 } else { 0.0 };
        features.b2b_count = player.attack_state.b2b_count as f32;
        features.combo_count = player.attack_state.combo as f32;

        features
    }

    /// Score features with current weights
    pub fn score(&self, features: &BoardFeatures) -> f32 {
        let w = &self.weights;

        w.max_height * features.max_height
            + w.aggregate_height * features.aggregate_height
            + w.holes * features.holes
            + w.covered_holes * features.covered_holes
            + w.bumpiness * features.bumpiness
            + w.row_transitions * features.row_transitions
            + w.col_transitions * features.col_transitions
            + w.well_depth * features.well_depth
            + w.well_cells * features.well_cells
            + w.t_slot_count * features.t_slot_count
            + w.i_dependency * features.i_dependency
            + w.clean_rows * features.clean_rows
            + w.incoming_soon * features.incoming_soon
            + w.net_garbage * features.net_garbage
            + w.b2b_active * features.b2b_active
            + w.b2b_count * features.b2b_count
            + w.combo_count * features.combo_count
            + w.surface_variance * features.surface_variance
            + w.hole_depth * features.hole_depth
            + w.clear_potential * features.clear_potential
    }

    /// Evaluate a board directly
    pub fn evaluate_board(&self, board: &Board) -> f32 {
        let features = self.extract_board_features(board);
        self.score(&features)
    }

    /// Evaluate a player state
    pub fn evaluate(&self, player: &PlayerState) -> f32 {
        let features = self.extract_features(player);
        self.score(&features)
    }

    /// Create evaluator adjusted for a mode
    pub fn with_mode(&self, mode: Mode) -> Self {
        Self {
            weights: self.weights.for_mode(mode),
        }
    }

    /// Update weights
    pub fn set_weights(&mut self, weights: EvalWeights) {
        self.weights = weights;
    }

    /// Get current weights
    pub fn weights(&self) -> &EvalWeights {
        &self.weights
    }
}

/// Detect well (single-column gap useful for Tetrises)
fn detect_well(board: &Board, heights: &[u8; WIDTH]) -> (u32, u32) {
    let mut best_well_depth = 0u32;
    let mut total_well_cells = 0u32;

    for x in 0..WIDTH {
        let left_height = if x == 0 {
            VISIBLE_HEIGHT as u8
        } else {
            heights[x - 1]
        };
        let right_height = if x == WIDTH - 1 {
            VISIBLE_HEIGHT as u8
        } else {
            heights[x + 1]
        };

        let min_neighbor = left_height.min(right_height);
        if heights[x] < min_neighbor {
            let depth = (min_neighbor - heights[x]) as u32;
            best_well_depth = best_well_depth.max(depth);
            total_well_cells += depth;
        }
    }

    (best_well_depth, total_well_cells)
}

/// Count T-spin slots (simplified detection)
fn count_t_slots(board: &Board) -> u32 {
    let mut count = 0;

    // Look for T-spin setups
    for y in 0..(VISIBLE_HEIGHT - 2) {
        for x in 0..(WIDTH - 2) {
            // Check for T-slot pattern:
            // Overhang with space for T
            if !board.get(x + 1, y) && !board.get(x + 1, y + 1) {
                let left_support = x == 0 || board.get(x, y);
                let right_support = x + 2 >= WIDTH || board.get(x + 2, y);

                if left_support && right_support {
                    count += 1;
                }
            }
        }
    }

    count
}

/// Count cells that require I piece to clear
fn count_i_dependency(board: &Board, heights: &[u8; WIDTH]) -> u32 {
    // Simplified: count cells in very deep wells (depth >= 3)
    let mut count = 0;

    for x in 0..WIDTH {
        let left_height = if x == 0 {
            VISIBLE_HEIGHT as u8
        } else {
            heights[x - 1]
        };
        let right_height = if x == WIDTH - 1 {
            VISIBLE_HEIGHT as u8
        } else {
            heights[x + 1]
        };

        let min_neighbor = left_height.min(right_height);
        if heights[x] + 3 <= min_neighbor {
            count += (min_neighbor - heights[x]) as u32;
        }
    }

    count
}

/// Count rows that can be cleared (7+ cells filled)
fn count_clean_rows(board: &Board) -> u32 {
    let mut count = 0;

    for y in 0..VISIBLE_HEIGHT {
        let filled = board.rows[y].count_ones();
        if filled >= 7 {
            count += 1;
        }
    }

    count
}

/// Count clear potential (rows almost complete)
fn count_clear_potential(board: &Board) -> u32 {
    let mut potential = 0;

    for y in 0..VISIBLE_HEIGHT {
        let filled = board.rows[y].count_ones();
        if filled >= 8 {
            potential += 2;
        } else if filled >= 6 {
            potential += 1;
        }
    }

    potential
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_board_features() {
        let board = Board::new();
        let eval = Evaluator::default();
        let features = eval.extract_board_features(&board);

        assert_eq!(features.max_height, 0.0);
        assert_eq!(features.holes, 0.0);
        assert_eq!(features.bumpiness, 0.0);
    }

    #[test]
    fn test_board_with_hole() {
        let mut board = Board::new();
        // Create a hole at (5, 0)
        board.set(5, 1);
        board.set(5, 2);

        let eval = Evaluator::default();
        let features = eval.extract_board_features(&board);

        assert_eq!(features.holes, 1.0);
        assert!(features.covered_holes > 0.0);
    }

    #[test]
    fn test_well_detection() {
        let mut board = Board::new();
        // Create a well at column 9
        for x in 0..9 {
            for y in 0..4 {
                board.set(x, y);
            }
        }

        let heights = board.column_heights();
        let (well_depth, _) = detect_well(&board, &heights);

        assert_eq!(well_depth, 4);
    }

    #[test]
    fn test_evaluation_score() {
        let board = Board::new();
        let eval = Evaluator::default();

        let score = eval.evaluate_board(&board);
        // Empty board should have neutral/positive score
        assert!(score >= 0.0);
    }

    #[test]
    fn test_mode_weight_adjustment() {
        let weights = EvalWeights::default();

        let defend_weights = weights.for_mode(Mode::Defend);
        assert!(defend_weights.max_height.abs() > weights.max_height.abs());

        let b2b_weights = weights.for_mode(Mode::B2bFarm);
        assert!(b2b_weights.b2b_active > weights.b2b_active);
    }
}
