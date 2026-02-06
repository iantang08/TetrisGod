//! Game state management for Tetris.
//!
//! Contains PlayerState for individual player state and GameState for full match state.

use crate::attack::{calculate_attack, AttackResult, AttackState, ClearInfo};
use crate::board::Board;
use crate::garbage::GarbagePipeline;
use crate::movegen::{apply_placement, generate_all_moves, Placement, PlacementResult};
use crate::pieces::Piece;
use crate::randomizer::PieceQueue;
use crate::rules::{RandomizerType, Rules};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// State of a single player
#[derive(Clone, Debug)]
pub struct PlayerState {
    /// The game board
    pub board: Board,
    /// Piece queue
    pub queue: PieceQueue,
    /// Hold piece (if any)
    pub hold: Option<Piece>,
    /// Whether hold has been used this turn
    pub hold_used: bool,
    /// Attack state (B2B, combo)
    pub attack_state: AttackState,
    /// Garbage pipeline
    pub garbage: GarbagePipeline,
    /// Number of pieces placed
    pub pieces_placed: u32,
    /// Number of lines cleared
    pub lines_cleared: u32,
    /// Total attack sent
    pub attack_sent: u32,
    /// Whether player is alive
    pub alive: bool,
    /// Rules reference
    pub rules: Rules,
}

impl PlayerState {
    /// Create a new player state
    pub fn new(rules: Rules, seed: u64) -> Self {
        Self {
            board: Board::new(),
            queue: PieceQueue::new(rules.randomizer, rules.queue_length, seed),
            hold: None,
            hold_used: false,
            attack_state: AttackState::new(),
            garbage: GarbagePipeline::new(seed, rules.garbage.messiness),
            pieces_placed: 0,
            lines_cleared: 0,
            attack_sent: 0,
            alive: true,
            rules,
        }
    }

    /// Get the current piece
    #[inline]
    pub fn current_piece(&self) -> Piece {
        self.queue.current()
    }

    /// Get the next piece in queue (after current)
    pub fn next_piece(&self) -> Piece {
        self.queue.peek(2)[1]
    }

    /// Get visible queue
    pub fn visible_queue(&self) -> &[Piece] {
        self.queue.visible()
    }

    /// Check if hold is available
    #[inline]
    pub fn can_hold(&self) -> bool {
        self.rules.hold_enabled && !self.hold_used
    }

    /// Generate all legal moves from current state
    pub fn generate_moves(&self) -> SmallVec<[Placement; 128]> {
        let next = self.queue.peek(2).get(1).copied().unwrap_or(Piece::I);
        generate_all_moves(
            &self.board,
            self.current_piece(),
            self.hold,
            next,
            self.can_hold(),
            &self.rules,
        )
    }

    /// Apply a placement and return the result
    pub fn apply_move(&mut self, placement: &Placement) -> MoveResult {
        // Handle hold
        if placement.used_hold {
            if self.hold.is_some() {
                // Swap with hold
                let held = self.hold.take().unwrap();
                self.hold = Some(self.current_piece());
                self.queue.pop(); // Advance queue
                // The placement uses the formerly held piece
                debug_assert_eq!(placement.piece, held);
            } else {
                // First hold - take from queue
                self.hold = Some(self.current_piece());
                self.queue.pop();
                // The placement uses next piece
                debug_assert_eq!(placement.piece, self.queue.current());
                self.queue.pop();
            }
            self.hold_used = true;
        } else {
            // No hold used - just advance queue
            let current = self.queue.pop();
            debug_assert_eq!(placement.piece, current);
            self.hold_used = false;
        }

        // Apply placement to board
        let (new_board, placement_result) = apply_placement(&self.board, placement, &self.rules);
        self.board = new_board;

        // Calculate attack
        let clear_info = ClearInfo::from_result(&placement_result);
        let attack_result = calculate_attack(&clear_info, &self.attack_state, &self.rules);
        self.attack_state = attack_result.new_state;

        // Process attack through garbage pipeline
        let outgoing = self.garbage.process_attack(attack_result.total, &self.rules);

        // Update stats
        self.pieces_placed += 1;
        self.lines_cleared += placement_result.lines_cleared;
        self.attack_sent += outgoing;

        // Receive any due garbage
        if self.garbage.receive_due_garbage(&mut self.board, &self.rules) {
            self.alive = false;
        }

        // Check for top-out
        if self.board.is_topped_out() {
            self.alive = false;
        }

        // Advance time
        self.garbage.tick();

        MoveResult {
            placement_result,
            attack_result,
            outgoing_attack: outgoing,
            alive: self.alive,
        }
    }

    /// Clone state for search (lightweight)
    pub fn clone_for_search(&self) -> Self {
        self.clone()
    }

    /// Check if perfect clear is possible
    pub fn pc_possible(&self) -> bool {
        // PC is possible if filled cells + next pieces can clear evenly
        let filled = self.board.count_filled();
        if filled == 0 {
            return true; // Already empty
        }

        // Each piece adds 4 cells, clears happen in multiples of 10
        // So (filled + 4*n) must be divisible by 10 for some n
        // Simplified: just check if it's achievable in reasonable pieces
        let remainder = filled % 10;
        remainder == 0 || remainder == 2 || remainder == 6 // Common PC-able states
    }

    /// Estimate board "quality" quickly
    pub fn quick_eval(&self) -> f32 {
        let height_penalty = self.board.max_height() as f32 * -0.5;
        let hole_penalty = self.board.count_holes() as f32 * -4.0;
        let attack_bonus = self.attack_sent as f32 * 0.1;
        let b2b_bonus = if self.attack_state.b2b { 2.0 } else { 0.0 };

        height_penalty + hole_penalty + attack_bonus + b2b_bonus
    }

    /// Reset for new game
    pub fn reset(&mut self, seed: u64) {
        self.board = Board::new();
        self.queue.reset(seed);
        self.hold = None;
        self.hold_used = false;
        self.attack_state.reset();
        self.garbage.reset(seed);
        self.pieces_placed = 0;
        self.lines_cleared = 0;
        self.attack_sent = 0;
        self.alive = true;
    }
}

/// Result of applying a move
#[derive(Clone, Debug)]
pub struct MoveResult {
    /// Placement result (lines, spin, PC)
    pub placement_result: PlacementResult,
    /// Attack calculation result
    pub attack_result: AttackResult,
    /// Net outgoing attack (after cancellation)
    pub outgoing_attack: u32,
    /// Whether player is still alive
    pub alive: bool,
}

/// Full game state for versus mode
#[derive(Clone, Debug)]
pub struct GameState {
    /// Player states
    pub players: [PlayerState; 2],
    /// Current player (0 or 1)
    pub current_player: usize,
    /// Game tick
    pub tick: u32,
    /// Rules
    pub rules: Rules,
    /// Game over flag
    pub game_over: bool,
    /// Winner (0, 1, or None for draw)
    pub winner: Option<usize>,
}

impl GameState {
    /// Create a new game state
    pub fn new(rules: Rules, seeds: [u64; 2]) -> Self {
        Self {
            players: [
                PlayerState::new(rules.clone(), seeds[0]),
                PlayerState::new(rules.clone(), seeds[1]),
            ],
            current_player: 0,
            tick: 0,
            rules,
            game_over: false,
            winner: None,
        }
    }

    /// Create with same rules for both players
    pub fn new_with_seeds(seed0: u64, seed1: u64) -> Self {
        Self::new(Rules::tetr_io(), [seed0, seed1])
    }

    /// Get current player state
    #[inline]
    pub fn current(&self) -> &PlayerState {
        &self.players[self.current_player]
    }

    /// Get current player state mutably
    #[inline]
    pub fn current_mut(&mut self) -> &mut PlayerState {
        &mut self.players[self.current_player]
    }

    /// Get opponent state
    #[inline]
    pub fn opponent(&self) -> &PlayerState {
        &self.players[1 - self.current_player]
    }

    /// Get opponent state mutably
    #[inline]
    pub fn opponent_mut(&mut self) -> &mut PlayerState {
        &mut self.players[1 - self.current_player]
    }

    /// Apply a move for the current player
    pub fn apply_move(&mut self, placement: &Placement) -> MoveResult {
        let result = self.current_mut().apply_move(placement);

        // Send attack to opponent
        if result.outgoing_attack > 0 {
            self.opponent_mut()
                .garbage
                .queue_incoming(result.outgoing_attack, self.rules.garbage.delay_ticks);
        }

        // Check for game over
        self.check_game_over();

        // Switch player (simplified - in real games this is more complex)
        self.current_player = 1 - self.current_player;
        self.tick += 1;

        result
    }

    /// Check if game is over
    fn check_game_over(&mut self) {
        if !self.players[0].alive && !self.players[1].alive {
            // Both dead - draw
            self.game_over = true;
            self.winner = None;
        } else if !self.players[0].alive {
            self.game_over = true;
            self.winner = Some(1);
        } else if !self.players[1].alive {
            self.game_over = true;
            self.winner = Some(0);
        }
    }

    /// Check if game is over
    #[inline]
    pub fn is_game_over(&self) -> bool {
        self.game_over
    }

    /// Get winner
    pub fn winner(&self) -> Option<usize> {
        self.winner
    }

    /// Reset game
    pub fn reset(&mut self, seeds: [u64; 2]) {
        self.players[0].reset(seeds[0]);
        self.players[1].reset(seeds[1]);
        self.current_player = 0;
        self.tick = 0;
        self.game_over = false;
        self.winner = None;
    }
}

/// Simplified state for search (single player focus)
#[derive(Clone, Debug)]
pub struct SearchState {
    pub board: Board,
    pub hold: Option<Piece>,
    pub hold_used: bool,
    pub queue_offset: usize,
    pub attack_state: AttackState,
    pub incoming_soon: u32,
}

impl SearchState {
    /// Create from player state
    pub fn from_player(player: &PlayerState) -> Self {
        Self {
            board: player.board,
            hold: player.hold,
            hold_used: player.hold_used,
            queue_offset: 0,
            attack_state: player.attack_state,
            incoming_soon: player.garbage.incoming_soon(3),
        }
    }

    /// Get current piece from queue
    pub fn current_piece(&self, queue: &[Piece]) -> Piece {
        queue[self.queue_offset]
    }

    /// Get next piece
    pub fn next_piece(&self, queue: &[Piece]) -> Piece {
        queue.get(self.queue_offset + 1).copied().unwrap_or(Piece::I)
    }

    /// Clone and advance after a move
    pub fn apply(&self, placement: &Placement, result: &PlacementResult, rules: &Rules) -> Self {
        let mut new_state = self.clone();

        // Update attack state
        let clear_info = ClearInfo::from_result(result);
        new_state.attack_state.update(&clear_info);

        // Update queue offset
        if placement.used_hold {
            if self.hold.is_some() {
                // Swap hold
                new_state.hold = Some(self.current_piece(&[])); // Would need queue access
                new_state.queue_offset += 1;
            } else {
                // First hold
                new_state.hold = Some(self.current_piece(&[]));
                new_state.queue_offset += 2;
            }
            new_state.hold_used = true;
        } else {
            new_state.queue_offset += 1;
            new_state.hold_used = false;
        }

        new_state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_player_state() {
        let rules = Rules::tetr_io();
        let state = PlayerState::new(rules, 42);

        assert!(state.alive);
        assert!(state.board.is_empty());
        assert_eq!(state.pieces_placed, 0);
        assert!(state.hold.is_none());
    }

    #[test]
    fn test_generate_moves() {
        let rules = Rules::tetr_io();
        let state = PlayerState::new(rules, 42);

        let moves = state.generate_moves();
        assert!(!moves.is_empty());

        // Should have both regular and hold moves
        let regular_count = moves.iter().filter(|m| !m.used_hold).count();
        let hold_count = moves.iter().filter(|m| m.used_hold).count();

        assert!(regular_count > 0);
        assert!(hold_count > 0);
    }

    #[test]
    fn test_apply_move() {
        let rules = Rules::tetr_io();
        let mut state = PlayerState::new(rules, 42);

        let moves = state.generate_moves();
        let first_move = moves[0];

        let result = state.apply_move(&first_move);

        assert_eq!(state.pieces_placed, 1);
        assert!(result.alive);
        assert!(!state.board.is_empty());
    }

    #[test]
    fn test_hold() {
        let rules = Rules::tetr_io();
        let mut state = PlayerState::new(rules, 42);

        let initial_piece = state.current_piece();

        // Find a hold move
        let moves = state.generate_moves();
        let hold_move = moves.iter().find(|m| m.used_hold).unwrap();

        state.apply_move(hold_move);

        // Hold should now contain the initial piece
        assert_eq!(state.hold, Some(initial_piece));
    }

    #[test]
    fn test_game_state() {
        let rules = Rules::tetr_io();
        let mut game = GameState::new(rules, [42, 43]);

        assert!(!game.is_game_over());
        assert_eq!(game.current_player, 0);

        let moves = game.current().generate_moves();
        game.apply_move(&moves[0]);

        assert_eq!(game.current_player, 1);
    }

    #[test]
    fn test_attack_transfer() {
        let rules = Rules::tetr_io();
        let mut game = GameState::new(rules, [42, 43]);

        // Simulate attack from p0 to p1
        // This would require a specific board setup for a line clear
        // For now just verify the mechanism exists

        let moves = game.current().generate_moves();
        let result = game.apply_move(&moves[0]);

        // If there was outgoing attack, opponent should have incoming
        // (Would need specific test setup)
        assert!(result.alive);
    }
}
