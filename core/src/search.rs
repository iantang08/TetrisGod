//! Beam search implementation for move selection.
//!
//! Uses beam search to evaluate sequences of moves and select the best one.

use crate::board::Board;
use crate::eval::{EvalWeights, Evaluator};
use crate::movegen::{apply_placement, generate_all_moves, Placement, PlacementResult};
use crate::pieces::Piece;
use crate::rules::Rules;
use crate::attack::AttackState;
use crate::strategy::Mode;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::cmp::Ordering;

/// Search configuration
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchConfig {
    /// Number of pieces to look ahead
    pub horizon: usize,
    /// Number of candidates to keep per level
    pub beam_width: usize,
    /// Number of moves to consider per node
    pub per_node_prune: usize,
    /// Whether to use transposition table
    pub use_transposition: bool,
    /// Depth for perfect clear search
    pub pc_search_depth: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            horizon: 10,
            beam_width: 200,
            per_node_prune: 12,
            use_transposition: true,
            pc_search_depth: 6,
        }
    }
}

impl SearchConfig {
    /// Fast config for real-time play
    pub fn fast() -> Self {
        Self {
            horizon: 6,
            beam_width: 100,
            per_node_prune: 8,
            use_transposition: false,
            pc_search_depth: 4,
        }
    }

    /// Strong config for offline analysis
    pub fn strong() -> Self {
        Self {
            horizon: 12,
            beam_width: 500,
            per_node_prune: 20,
            use_transposition: true,
            pc_search_depth: 8,
        }
    }
}

/// State during search
#[derive(Clone, Debug)]
struct SearchNode {
    /// Current board state
    board: Board,
    /// Hold piece
    hold: Option<Piece>,
    /// Whether hold was used this turn
    hold_used: bool,
    /// Queue offset (pieces consumed)
    queue_offset: usize,
    /// Attack state (B2B, combo)
    attack_state: AttackState,
    /// Accumulated score
    score: f32,
    /// First move that led to this state
    root_move: Placement,
    /// Accumulated attack
    attack: u32,
    /// Depth in search tree
    depth: usize,
}

impl SearchNode {
    /// Create initial node from current state
    fn initial(board: Board, hold: Option<Piece>, attack_state: AttackState) -> Self {
        Self {
            board,
            hold,
            hold_used: false,
            queue_offset: 0,
            attack_state,
            score: 0.0,
            root_move: Placement::default(),
            attack: 0,
            depth: 0,
        }
    }

    /// Apply a move and create child node
    fn apply(&self, placement: &Placement, queue: &[Piece], rules: &Rules) -> (Self, PlacementResult) {
        let mut new_node = self.clone();
        new_node.depth += 1;

        // Handle hold
        if placement.used_hold {
            if self.hold.is_some() {
                let current = queue[self.queue_offset];
                new_node.hold = Some(current);
                new_node.queue_offset += 1;
            } else {
                new_node.hold = Some(queue[self.queue_offset]);
                new_node.queue_offset += 2;
            }
            new_node.hold_used = true;
        } else {
            new_node.queue_offset += 1;
            new_node.hold_used = false;
        }

        // Apply placement
        let (new_board, result) = apply_placement(&self.board, placement, rules);
        new_node.board = new_board;

        // Update attack state
        let clear_info = crate::attack::ClearInfo::from_result(&result);
        new_node.attack_state.update(&clear_info);

        // Accumulate attack
        let attack = crate::attack::calculate_attack(&clear_info, &self.attack_state, rules);
        new_node.attack += attack.total;

        // Store root move if this is first move
        if self.depth == 0 {
            new_node.root_move = *placement;
        }

        (new_node, result)
    }

    /// Get current piece from queue
    fn current_piece(&self, queue: &[Piece]) -> Piece {
        queue.get(self.queue_offset).copied().unwrap_or(Piece::I)
    }

    /// Get next piece
    fn next_piece(&self, queue: &[Piece]) -> Piece {
        queue.get(self.queue_offset + 1).copied().unwrap_or(Piece::I)
    }
}

/// Search result
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Best move found
    pub best_move: Placement,
    /// Score of best move
    pub score: f32,
    /// Attack potential
    pub attack: u32,
    /// Number of nodes evaluated
    pub nodes_evaluated: usize,
    /// Search depth reached
    pub depth_reached: usize,
    /// Alternative moves considered
    pub alternatives: Vec<(Placement, f32)>,
}

impl Default for SearchResult {
    fn default() -> Self {
        Self {
            best_move: Placement::default(),
            score: f32::NEG_INFINITY,
            attack: 0,
            nodes_evaluated: 0,
            depth_reached: 0,
            alternatives: Vec::new(),
        }
    }
}

/// Beam search implementation
#[derive(Clone, Debug)]
pub struct BeamSearch {
    config: SearchConfig,
    evaluator: Evaluator,
    rules: Rules,
}

impl BeamSearch {
    /// Create new beam search
    pub fn new(config: SearchConfig, weights: EvalWeights, rules: Rules) -> Self {
        Self {
            config,
            evaluator: Evaluator::new(weights),
            rules,
        }
    }

    /// Create with default config
    pub fn with_rules(rules: Rules) -> Self {
        Self::new(SearchConfig::default(), EvalWeights::default(), rules)
    }

    /// Update evaluator for a strategy mode
    pub fn with_mode(&mut self, mode: Mode) {
        self.evaluator = self.evaluator.with_mode(mode);
    }

    /// Set evaluator weights
    pub fn set_weights(&mut self, weights: EvalWeights) {
        self.evaluator.set_weights(weights);
    }

    /// Search for best move
    pub fn search(
        &self,
        board: &Board,
        hold: Option<Piece>,
        queue: &[Piece],
        attack_state: &AttackState,
    ) -> SearchResult {
        let mut result = SearchResult::default();

        if queue.is_empty() {
            return result;
        }

        let initial = SearchNode::initial(*board, hold, *attack_state);
        let mut beam: Vec<SearchNode> = vec![initial];

        let max_depth = self.config.horizon.min(queue.len());

        for depth in 0..max_depth {
            let mut next_beam: Vec<(SearchNode, f32)> = Vec::new();

            for node in &beam {
                // Check if we have queue visibility
                if node.queue_offset >= queue.len() {
                    continue;
                }

                // Generate moves
                let current = node.current_piece(queue);
                let next = node.next_piece(queue);

                let moves = generate_all_moves(
                    &node.board,
                    current,
                    node.hold,
                    next,
                    !node.hold_used,
                    &self.rules,
                );

                // Score and collect moves
                let mut scored: SmallVec<[(Placement, SearchNode, f32); 32]> = SmallVec::new();

                for placement in moves {
                    let (child, _result) = node.apply(&placement, queue, &self.rules);

                    // Evaluate
                    let board_score = self.evaluator.evaluate_board(&child.board);
                    let attack_bonus = child.attack as f32 * 0.5;
                    let b2b_bonus = if child.attack_state.b2b { 2.0 } else { 0.0 };
                    let score = board_score + attack_bonus + b2b_bonus;

                    scored.push((placement, child, score));
                }

                // Sort and prune
                scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));
                scored.truncate(self.config.per_node_prune);

                for (placement, mut child, score) in scored {
                    child.score = score;
                    if depth == 0 {
                        child.root_move = placement;
                    }
                    next_beam.push((child, score));
                }
            }

            result.nodes_evaluated += next_beam.len();

            // Sort by score and keep beam width
            next_beam.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            next_beam.truncate(self.config.beam_width);

            if next_beam.is_empty() {
                break;
            }

            beam = next_beam.into_iter().map(|(n, _)| n).collect();
            result.depth_reached = depth + 1;
        }

        // Find best result
        if let Some(best) = beam.first() {
            result.best_move = best.root_move;
            result.score = best.score;
            result.attack = best.attack;

            // Collect alternatives (different root moves)
            let mut seen_roots = std::collections::HashSet::new();
            for node in &beam {
                let encoded = node.root_move.encode();
                if !seen_roots.contains(&encoded) {
                    seen_roots.insert(encoded);
                    result.alternatives.push((node.root_move, node.score));
                }
            }
            result.alternatives.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        }

        result
    }

    /// Search with incoming garbage consideration
    pub fn search_with_garbage(
        &self,
        board: &Board,
        hold: Option<Piece>,
        queue: &[Piece],
        attack_state: &AttackState,
        incoming_soon: u32,
    ) -> SearchResult {
        // Adjust weights based on incoming
        let mut adjusted = self.evaluator.weights().clone();
        if incoming_soon >= 4 {
            adjusted.max_height *= 2.0;
            adjusted.holes *= 1.5;
        }

        let search = BeamSearch::new(self.config.clone(), adjusted, self.rules.clone());
        search.search(board, hold, queue, attack_state)
    }
}

/// Perfect clear search
pub struct PcSearch {
    config: SearchConfig,
    rules: Rules,
}

impl PcSearch {
    /// Create new PC search
    pub fn new(config: SearchConfig, rules: Rules) -> Self {
        Self { config, rules }
    }

    /// Search for perfect clear
    pub fn search(
        &self,
        board: &Board,
        hold: Option<Piece>,
        queue: &[Piece],
    ) -> Option<Vec<Placement>> {
        // Quick check: is PC possible?
        let filled = board.count_filled();
        if filled == 0 {
            return Some(Vec::new()); // Already PC
        }

        // Check if cells + pieces can result in PC
        let max_pieces = self.config.pc_search_depth.min(queue.len());
        let cells_to_add = max_pieces as u32 * 4;
        let total = filled + cells_to_add;

        if total % 10 != 0 {
            return None; // Cannot PC with these pieces
        }

        // DFS for PC
        self.pc_dfs(board, hold, queue, 0, Vec::new())
    }

    /// DFS for perfect clear
    fn pc_dfs(
        &self,
        board: &Board,
        hold: Option<Piece>,
        queue: &[Piece],
        depth: usize,
        path: Vec<Placement>,
    ) -> Option<Vec<Placement>> {
        // Check for PC
        if board.is_empty() {
            return Some(path);
        }

        // Depth limit
        if depth >= self.config.pc_search_depth || depth >= queue.len() {
            return None;
        }

        // Check for unreachable cells (prune)
        if board.has_unreachable_cells() {
            return None;
        }

        // Generate moves
        let current = queue[depth];
        let next = queue.get(depth + 1).copied().unwrap_or(Piece::I);
        let moves = generate_all_moves(board, current, hold, next, true, &self.rules);

        // Try each move
        for placement in moves {
            let new_hold = if placement.used_hold {
                Some(current)
            } else {
                hold
            };

            let (new_board, _) = apply_placement(board, &placement, &self.rules);

            let mut new_path = path.clone();
            new_path.push(placement);

            if let Some(result) = self.pc_dfs(&new_board, new_hold, queue, depth + 1, new_path) {
                return Some(result);
            }
        }

        None
    }
}

/// Simple move selector for fast decisions
pub struct QuickSearch {
    evaluator: Evaluator,
    rules: Rules,
}

impl QuickSearch {
    /// Create quick search
    pub fn new(rules: Rules) -> Self {
        Self {
            evaluator: Evaluator::default(),
            rules,
        }
    }

    /// Find best immediate move
    pub fn best_move(
        &self,
        board: &Board,
        current: Piece,
        hold: Option<Piece>,
        next: Piece,
    ) -> Option<Placement> {
        let moves = generate_all_moves(board, current, hold, next, true, &self.rules);

        moves
            .into_iter()
            .map(|p| {
                let (new_board, _) = apply_placement(board, &p, &self.rules);
                let score = self.evaluator.evaluate_board(&new_board);
                (p, score)
            })
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
            .map(|(p, _)| p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_queue() -> Vec<Piece> {
        vec![
            Piece::T, Piece::I, Piece::O, Piece::S, Piece::Z,
            Piece::J, Piece::L, Piece::T, Piece::I, Piece::O,
        ]
    }

    #[test]
    fn test_search_finds_move() {
        let rules = Rules::tetr_io();
        let search = BeamSearch::with_rules(rules);

        let board = Board::new();
        let queue = test_queue();
        let attack_state = AttackState::new();

        let result = search.search(&board, None, &queue, &attack_state);

        assert!(result.score > f32::NEG_INFINITY);
        assert!(result.nodes_evaluated > 0);
    }

    #[test]
    fn test_search_depth() {
        let config = SearchConfig {
            horizon: 5,
            beam_width: 50,
            per_node_prune: 5,
            use_transposition: false,
            pc_search_depth: 4,
        };
        let rules = Rules::tetr_io();
        let search = BeamSearch::new(config, EvalWeights::default(), rules);

        let board = Board::new();
        let queue = test_queue();
        let attack_state = AttackState::new();

        let result = search.search(&board, None, &queue, &attack_state);

        assert!(result.depth_reached <= 5);
    }

    #[test]
    fn test_quick_search() {
        let rules = Rules::tetr_io();
        let search = QuickSearch::new(rules);

        let board = Board::new();
        let result = search.best_move(&board, Piece::T, None, Piece::I);

        assert!(result.is_some());
    }

    #[test]
    fn test_pc_search_empty() {
        let config = SearchConfig::default();
        let rules = Rules::tetr_io();
        let search = PcSearch::new(config, rules);

        let board = Board::new();
        let queue = test_queue();

        let result = search.search(&board, None, &queue);
        assert!(result.is_some());
        assert!(result.unwrap().is_empty()); // Already PC
    }

    #[test]
    fn test_alternatives() {
        let rules = Rules::tetr_io();
        let search = BeamSearch::with_rules(rules);

        let board = Board::new();
        let queue = test_queue();
        let attack_state = AttackState::new();

        let result = search.search(&board, None, &queue, &attack_state);

        // Should have multiple alternatives
        assert!(result.alternatives.len() > 1);
    }
}
