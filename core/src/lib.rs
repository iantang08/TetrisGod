//! TetrisGod Core Library
//!
//! High-performance Tetris game engine and AI core.
//!
//! # Overview
//!
//! This library provides:
//! - Fast bitboard-based board representation
//! - Complete SRS rotation system
//! - Versus mode with garbage and attack mechanics
//! - Beam search for move selection
//! - Adaptive strategy system
//! - Opponent modeling
//!
//! # Quick Start
//!
//! ```rust
//! use tetris_core::{Bot, PlayerState, Rules};
//!
//! // Create a game
//! let rules = Rules::tetr_io();
//! let mut player = PlayerState::new(rules.clone(), 42);
//! let mut bot = Bot::new(rules);
//!
//! // Get best move
//! let best_move = bot.find_best_move(&player);
//!
//! // Apply move
//! player.apply_move(&best_move.placement);
//! ```

#![warn(missing_docs)]
#![allow(dead_code)]

pub mod attack;
pub mod board;
pub mod bot;
pub mod eval;
pub mod garbage;
pub mod movegen;
pub mod opponent;
pub mod pieces;
pub mod randomizer;
pub mod rules;
pub mod search;
pub mod state;
pub mod strategy;

// Re-exports for convenience
pub use attack::{calculate_attack, AttackResult, AttackState, ClearInfo};
pub use board::Board;
pub use bot::{find_move, BlindBot, Bot, BotConfig, BotMove, BotStats};
pub use eval::{BoardFeatures, EvalWeights, Evaluator};
pub use garbage::GarbagePipeline;
pub use movegen::{apply_placement, generate_all_moves, Placement, PlacementResult};
pub use opponent::{OpponentFeatures, OpponentTracker};
pub use pieces::{get_shape, Piece, PieceShape, Rotation};
pub use randomizer::PieceQueue;
pub use rules::{AttackTable, Rules, SpinType};
pub use search::{BeamSearch, PcSearch, SearchConfig, SearchResult};
pub use state::{GameState, MoveResult, PlayerState};
pub use strategy::{Mode, StrategyConfig, StrategyController};

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Run a simple benchmark
#[cfg(feature = "benchmark")]
pub fn benchmark() {
    use std::time::Instant;

    let rules = Rules::tetr_io();
    let mut player = PlayerState::new(rules.clone(), 42);
    let mut bot = Bot::new(rules);

    let start = Instant::now();
    let iterations = 100;

    for _ in 0..iterations {
        let result = bot.find_best_move(&player);
        player.apply_move(&result.placement);

        if !player.alive {
            player.reset(rand::random());
        }
    }

    let elapsed = start.elapsed();
    println!(
        "Benchmark: {} moves in {:?} ({:.2} moves/sec)",
        iterations,
        elapsed,
        iterations as f64 / elapsed.as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_integration() {
        // Create game
        let rules = Rules::tetr_io();
        let mut player = PlayerState::new(rules.clone(), 42);
        let mut bot = Bot::new(rules);

        // Play 10 moves
        for _ in 0..10 {
            let result = bot.find_best_move(&player);
            player.apply_move(&result.placement);

            if !player.alive {
                break;
            }
        }

        // Should have made progress
        assert!(player.pieces_placed > 0);
    }

    #[test]
    fn test_versus() {
        let rules = Rules::tetr_io();
        let mut game = GameState::new(rules.clone(), [42, 43]);

        // Play a few moves
        for _ in 0..20 {
            if game.is_game_over() {
                break;
            }

            let moves = game.current().generate_moves();
            if !moves.is_empty() {
                game.apply_move(&moves[0]);
            }
        }

        // Game should have progressed
        assert!(game.tick > 0);
    }

    #[test]
    fn test_simple_api() {
        let board = Board::new();
        let rules = Rules::tetr_io();

        let result = find_move(&board, Piece::T, None, &[Piece::I, Piece::O], &rules);
        assert!(result.is_some());
    }
}
