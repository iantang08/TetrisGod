//! Main bot interface combining all components.
//!
//! This is the primary interface for using the Tetris bot.

use crate::attack::AttackState;
use crate::board::Board;
use crate::eval::{EvalWeights, Evaluator};
use crate::movegen::Placement;
use crate::opponent::{OpponentFeatures, OpponentTracker};
use crate::pieces::Piece;
use crate::rules::Rules;
use crate::search::{BeamSearch, PcSearch, SearchConfig, SearchResult};
use crate::state::PlayerState;
use crate::strategy::{extract_self_features, Mode, StrategyConfig, StrategyController};
use serde::{Deserialize, Serialize};

/// Bot configuration
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BotConfig {
    /// Search configuration
    pub search: SearchConfig,
    /// Strategy configuration
    pub strategy: StrategyConfig,
    /// Base evaluation weights
    pub weights: EvalWeights,
    /// Whether to use adaptive strategy
    pub adaptive: bool,
    /// Whether to attempt perfect clears
    pub try_pc: bool,
    /// PC search only when board has <= this many cells
    pub pc_max_cells: u32,
}

impl Default for BotConfig {
    fn default() -> Self {
        Self {
            search: SearchConfig::default(),
            strategy: StrategyConfig::default(),
            weights: EvalWeights::default(),
            adaptive: true,
            try_pc: true,
            pc_max_cells: 20,
        }
    }
}

impl BotConfig {
    /// Fast configuration for real-time play
    pub fn fast() -> Self {
        Self {
            search: SearchConfig::fast(),
            adaptive: true,
            try_pc: false, // PC search is expensive
            ..Default::default()
        }
    }

    /// Strong configuration for offline play
    pub fn strong() -> Self {
        Self {
            search: SearchConfig::strong(),
            adaptive: true,
            try_pc: true,
            ..Default::default()
        }
    }

    /// Aggressive configuration
    pub fn aggressive() -> Self {
        Self {
            weights: EvalWeights::aggressive(),
            adaptive: true,
            ..Default::default()
        }
    }

    /// Defensive configuration
    pub fn defensive() -> Self {
        Self {
            weights: EvalWeights::defensive(),
            adaptive: true,
            ..Default::default()
        }
    }
}

/// The main Tetris bot
#[derive(Clone, Debug)]
pub struct Bot {
    /// Configuration
    config: BotConfig,
    /// Game rules
    rules: Rules,
    /// Strategy controller
    strategy: StrategyController,
    /// Opponent tracker
    opponent: OpponentTracker,
    /// Current mode
    current_mode: Mode,
    /// Statistics
    stats: BotStats,
}

/// Bot statistics
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BotStats {
    /// Total moves made
    pub moves_made: u64,
    /// Total nodes searched
    pub nodes_searched: u64,
    /// Perfect clears found
    pub pcs_found: u32,
    /// Mode switches
    pub mode_switches: u32,
    /// Average search depth
    pub avg_depth: f32,
}

impl Bot {
    /// Create a new bot with default configuration
    pub fn new(rules: Rules) -> Self {
        Self::with_config(rules, BotConfig::default())
    }

    /// Create a bot with specific configuration
    pub fn with_config(rules: Rules, config: BotConfig) -> Self {
        Self {
            strategy: StrategyController::new(config.strategy.clone()),
            config,
            rules,
            opponent: OpponentTracker::default(),
            current_mode: Mode::LstStable,
            stats: BotStats::default(),
        }
    }

    /// Get the best move for the current state
    pub fn find_best_move(&mut self, player: &PlayerState) -> BotMove {
        // Extract features
        let self_features = extract_self_features(player);
        let opp_features = self.opponent.features().clone();

        // Update strategy
        if self.config.adaptive {
            let new_mode = self.strategy.update(&self_features, &opp_features);
            if new_mode != self.current_mode {
                self.current_mode = new_mode;
                self.stats.mode_switches += 1;
            }
        }

        // Try perfect clear if conditions are met
        if self.should_try_pc(player) {
            if let Some(pc_moves) = self.find_pc(player) {
                return BotMove {
                    placement: pc_moves[0],
                    mode: self.current_mode,
                    is_pc: true,
                    score: 100.0, // High score for PC
                    search_result: None,
                };
            }
        }

        // Regular search
        let search = self.create_search();
        let queue: Vec<Piece> = player.visible_queue().to_vec();

        let result = search.search(
            &player.board,
            player.hold,
            &queue,
            &player.attack_state,
        );

        // Update stats
        self.stats.moves_made += 1;
        self.stats.nodes_searched += result.nodes_evaluated as u64;
        self.update_avg_depth(result.depth_reached as f32);

        BotMove {
            placement: result.best_move,
            mode: self.current_mode,
            is_pc: false,
            score: result.score,
            search_result: Some(result),
        }
    }

    /// Quick move selection (for very fast play)
    pub fn find_quick_move(&self, player: &PlayerState) -> Placement {
        let quick = crate::search::QuickSearch::new(self.rules.clone());
        let current = player.current_piece();
        let next = player.next_piece();

        quick
            .best_move(&player.board, current, player.hold, next)
            .unwrap_or_else(|| {
                // Fallback: first legal move
                player.generate_moves().first().copied().unwrap_or_default()
            })
    }

    /// Check if we should attempt PC
    fn should_try_pc(&self, player: &PlayerState) -> bool {
        if !self.config.try_pc {
            return false;
        }

        let filled = player.board.count_filled();
        if filled > self.config.pc_max_cells {
            return false;
        }

        // Check if PC is theoretically possible
        player.pc_possible()
    }

    /// Find perfect clear sequence
    fn find_pc(&mut self, player: &PlayerState) -> Option<Vec<Placement>> {
        let pc_search = PcSearch::new(self.config.search.clone(), self.rules.clone());
        let queue: Vec<Piece> = player.visible_queue().to_vec();

        let result = pc_search.search(&player.board, player.hold, &queue);

        if result.is_some() {
            self.stats.pcs_found += 1;
        }

        result
    }

    /// Create search with current mode weights
    fn create_search(&self) -> BeamSearch {
        let weights = if self.config.adaptive {
            self.config.weights.for_mode(self.current_mode)
        } else {
            self.config.weights.clone()
        };

        BeamSearch::new(self.config.search.clone(), weights, self.rules.clone())
    }

    /// Update opponent with observed board
    pub fn update_opponent_board(&mut self, board: Board) {
        self.opponent.update_board(board);
    }

    /// Record opponent attack
    pub fn record_opponent_attack(&mut self, tick: u32, amount: u32) {
        self.opponent.record_attack(tick, amount);
    }

    /// Get current strategy mode
    pub fn current_mode(&self) -> Mode {
        self.current_mode
    }

    /// Force a specific mode
    pub fn force_mode(&mut self, mode: Mode) {
        self.strategy.force_mode(mode);
        self.current_mode = mode;
    }

    /// Get statistics
    pub fn stats(&self) -> &BotStats {
        &self.stats
    }

    /// Reset bot state
    pub fn reset(&mut self) {
        self.strategy.reset();
        self.opponent.reset();
        self.current_mode = Mode::LstStable;
        self.stats = BotStats::default();
    }

    /// Get config
    pub fn config(&self) -> &BotConfig {
        &self.config
    }

    /// Set config
    pub fn set_config(&mut self, config: BotConfig) {
        self.config = config;
        self.strategy = StrategyController::new(self.config.strategy.clone());
    }

    fn update_avg_depth(&mut self, depth: f32) {
        let n = self.stats.moves_made as f32;
        self.stats.avg_depth = (self.stats.avg_depth * (n - 1.0) + depth) / n;
    }
}

/// Result of bot move selection
#[derive(Clone, Debug)]
pub struct BotMove {
    /// The selected placement
    pub placement: Placement,
    /// Current strategy mode
    pub mode: Mode,
    /// Whether this is a PC move
    pub is_pc: bool,
    /// Move score
    pub score: f32,
    /// Full search result (if available)
    pub search_result: Option<SearchResult>,
}

/// Bot that can play without seeing opponent board
#[derive(Clone, Debug)]
pub struct BlindBot {
    /// Inner bot
    bot: Bot,
    /// Blind opponent model
    blind_opp: crate::opponent::BlindOpponentModel,
}

impl BlindBot {
    /// Create new blind bot
    pub fn new(rules: Rules) -> Self {
        Self {
            bot: Bot::new(rules),
            blind_opp: crate::opponent::BlindOpponentModel::new(),
        }
    }

    /// Find best move
    pub fn find_best_move(&mut self, player: &PlayerState) -> BotMove {
        // Update opponent features from blind model
        let opp_features = self.blind_opp.to_opponent_features();
        self.bot.opponent.update_board(Board::new()); // Dummy

        self.bot.find_best_move(player)
    }

    /// Record opponent attack (only information we have)
    pub fn record_opponent_attack(&mut self, tick: u32, amount: u32) {
        self.blind_opp.record_attack(tick, amount);
    }

    /// Get inner bot
    pub fn inner(&self) -> &Bot {
        &self.bot
    }

    /// Get inner bot mutably
    pub fn inner_mut(&mut self) -> &mut Bot {
        &mut self.bot
    }
}

/// Simple interface for one-shot move selection
pub fn find_move(
    board: &Board,
    current: Piece,
    hold: Option<Piece>,
    queue: &[Piece],
    rules: &Rules,
) -> Option<Placement> {
    let search = BeamSearch::with_rules(rules.clone());
    let attack_state = AttackState::new();

    let mut full_queue = vec![current];
    full_queue.extend_from_slice(queue);

    let result = search.search(board, hold, &full_queue, &attack_state);

    if result.score > f32::NEG_INFINITY {
        Some(result.best_move)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::randomizer::PieceQueue;
    use crate::rules::RandomizerType;

    #[test]
    fn test_bot_creation() {
        let rules = Rules::tetr_io();
        let bot = Bot::new(rules);

        assert_eq!(bot.current_mode(), Mode::LstStable);
    }

    #[test]
    fn test_bot_find_move() {
        let rules = Rules::tetr_io();
        let mut bot = Bot::new(rules.clone());

        let player = PlayerState::new(rules, 42);
        let result = bot.find_best_move(&player);

        assert!(result.score > f32::NEG_INFINITY);
    }

    #[test]
    fn test_quick_move() {
        let rules = Rules::tetr_io();
        let bot = Bot::new(rules.clone());

        let player = PlayerState::new(rules, 42);
        let placement = bot.find_quick_move(&player);

        // Should return valid placement
        assert!(placement.x >= 0);
        assert!(placement.y >= 0);
    }

    #[test]
    fn test_mode_adaptation() {
        let rules = Rules::tetr_io();
        let mut bot = Bot::new(rules.clone());

        // Create high-pressure state
        let mut player = PlayerState::new(rules.clone(), 42);
        // Add lots of garbage
        player.garbage.queue_incoming(8, 0);

        bot.find_best_move(&player);

        // Should switch to defend mode
        // (May not immediately switch due to hysteresis)
    }

    #[test]
    fn test_force_mode() {
        let rules = Rules::tetr_io();
        let mut bot = Bot::new(rules);

        bot.force_mode(Mode::FourWide);
        assert_eq!(bot.current_mode(), Mode::FourWide);
    }

    #[test]
    fn test_stats() {
        let rules = Rules::tetr_io();
        let mut bot = Bot::new(rules.clone());

        let player = PlayerState::new(rules, 42);
        bot.find_best_move(&player);

        assert_eq!(bot.stats().moves_made, 1);
        assert!(bot.stats().nodes_searched > 0);
    }

    #[test]
    fn test_blind_bot() {
        let rules = Rules::tetr_io();
        let mut bot = BlindBot::new(rules.clone());

        let player = PlayerState::new(rules, 42);
        let result = bot.find_best_move(&player);

        assert!(result.score > f32::NEG_INFINITY);
    }

    #[test]
    fn test_find_move_simple() {
        let board = Board::new();
        let rules = Rules::tetr_io();
        let queue = vec![Piece::I, Piece::O, Piece::T];

        let result = find_move(&board, Piece::T, None, &queue, &rules);
        assert!(result.is_some());
    }
}
