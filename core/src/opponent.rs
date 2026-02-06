//! Opponent modeling and tracking.
//!
//! Analyzes opponent board state and attack patterns to inform strategy.

use crate::board::{Board, WIDTH};
use crate::strategy::OpponentFeatures;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Attack event from opponent
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AttackEvent {
    /// Tick when attack was sent
    pub tick: u32,
    /// Amount of attack
    pub amount: u32,
}

/// Opponent tracker for analyzing opponent behavior
#[derive(Clone, Debug)]
pub struct OpponentTracker {
    /// Opponent's board (if visible)
    pub board: Board,
    /// Attack history
    attack_history: VecDeque<AttackEvent>,
    /// Maximum history size
    history_size: usize,
    /// Current tick
    current_tick: u32,
    /// Cached features
    cached_features: OpponentFeatures,
    /// Whether features need recalculation
    features_dirty: bool,
    /// Estimated APM (attacks per minute proxy)
    apm_estimate: f32,
    /// Detected patterns
    patterns: DetectedPatterns,
}

/// Detected opponent patterns
#[derive(Clone, Debug, Default)]
pub struct DetectedPatterns {
    /// Opponent appears to be doing 4-wide
    pub four_wide: bool,
    /// Confidence in 4-wide detection (0-1)
    pub four_wide_confidence: f32,
    /// Opponent is farming B2B
    pub b2b_farming: bool,
    /// B2B chain estimate
    pub b2b_chain: u32,
    /// Opponent is playing aggressively
    pub aggressive: bool,
    /// Opponent is playing defensively
    pub defensive: bool,
    /// Opponent appears to be struggling
    pub struggling: bool,
}

impl Default for OpponentTracker {
    fn default() -> Self {
        Self::new(100)
    }
}

impl OpponentTracker {
    /// Create a new opponent tracker
    pub fn new(history_size: usize) -> Self {
        Self {
            board: Board::new(),
            attack_history: VecDeque::with_capacity(history_size),
            history_size,
            current_tick: 0,
            cached_features: OpponentFeatures::default(),
            features_dirty: true,
            apm_estimate: 0.0,
            patterns: DetectedPatterns::default(),
        }
    }

    /// Update with observed opponent board
    pub fn update_board(&mut self, board: Board) {
        self.board = board;
        self.features_dirty = true;
    }

    /// Record an attack from opponent
    pub fn record_attack(&mut self, tick: u32, amount: u32) {
        self.current_tick = tick;

        if amount > 0 {
            self.attack_history.push_back(AttackEvent { tick, amount });

            // Trim history
            while self.attack_history.len() > self.history_size {
                self.attack_history.pop_front();
            }

            self.features_dirty = true;
            self.update_patterns();
        }
    }

    /// Advance tick
    pub fn tick(&mut self) {
        self.current_tick += 1;
    }

    /// Get analyzed features
    pub fn features(&mut self) -> &OpponentFeatures {
        if self.features_dirty {
            self.recalculate_features();
            self.features_dirty = false;
        }
        &self.cached_features
    }

    /// Get current patterns
    pub fn patterns(&self) -> &DetectedPatterns {
        &self.patterns
    }

    /// Recalculate features from current state
    fn recalculate_features(&mut self) {
        let mut f = OpponentFeatures::default();

        // Board features
        f.max_height = self.board.max_height() as u32;
        f.holes = self.board.count_holes();

        // Detect 4-wide setup
        f.in_four_wide = self.detect_four_wide();

        // Estimate pressure from attack history
        f.pressure_estimate = self.estimate_pressure();

        // Estimate spike probability
        f.spike_probability = self.estimate_spike_chance();

        // Detect B2B from attack patterns
        f.b2b_active = self.detect_b2b_active();

        self.cached_features = f;
    }

    /// Detect 4-wide setup from board
    fn detect_four_wide(&self) -> bool {
        let heights = self.board.column_heights();

        // Check for 4 empty columns on either side
        let right_4w = heights[6..10].iter().all(|&h| h <= 2)
            && heights[0..6].iter().filter(|&&h| h >= 4).count() >= 4;

        let left_4w = heights[0..4].iter().all(|&h| h <= 2)
            && heights[4..10].iter().filter(|&&h| h >= 4).count() >= 4;

        right_4w || left_4w
    }

    /// Estimate opponent pressure from attack rate
    fn estimate_pressure(&self) -> f32 {
        if self.attack_history.len() < 3 {
            return 0.5; // Unknown
        }

        // Calculate attack rate over recent history
        let recent_window = 60; // About 1 second
        let recent_attacks: u32 = self
            .attack_history
            .iter()
            .filter(|e| e.tick + recent_window >= self.current_tick)
            .map(|e| e.amount)
            .sum();

        // Normalize to 0-1 scale (assumes ~10 attack = max pressure per window)
        (recent_attacks as f32 / 10.0).min(1.0)
    }

    /// Estimate probability of opponent spiking soon
    fn estimate_spike_chance(&self) -> f32 {
        let f = &self.cached_features;

        // High board = likely to send soon (desperation or setup)
        let height_factor = if f.max_height >= 15 {
            0.3
        } else if f.max_height >= 10 {
            0.1
        } else {
            0.0
        };

        // B2B active = likely has big attack ready
        let b2b_factor = if f.b2b_active { 0.3 } else { 0.0 };

        // Recent attack pattern suggests building up
        let buildup_factor = if self.patterns.b2b_farming { 0.3 } else { 0.0 };

        (height_factor + b2b_factor + buildup_factor).min(1.0)
    }

    /// Detect if opponent has B2B active from attack patterns
    fn detect_b2b_active(&self) -> bool {
        if self.attack_history.len() < 2 {
            return false;
        }

        // Check for consecutive strong attacks (4+)
        let recent: Vec<_> = self
            .attack_history
            .iter()
            .rev()
            .take(3)
            .collect();

        recent.iter().filter(|e| e.amount >= 4).count() >= 2
    }

    /// Update detected patterns
    fn update_patterns(&mut self) {
        let mut p = DetectedPatterns::default();

        // 4-wide detection
        if self.detect_four_wide() {
            p.four_wide = true;
            p.four_wide_confidence = self.calculate_four_wide_confidence();
        }

        // B2B farming detection
        p.b2b_farming = self.detect_b2b_farming();
        p.b2b_chain = self.estimate_b2b_chain();

        // Aggression detection
        p.aggressive = self.estimate_pressure() > 0.6;
        p.defensive = self.estimate_pressure() < 0.2 && self.cached_features.max_height < 6;

        // Struggling detection
        p.struggling = self.cached_features.max_height >= 16
            || (self.cached_features.holes >= 5 && self.cached_features.max_height >= 12);

        self.patterns = p;
    }

    /// Calculate confidence in 4-wide detection
    fn calculate_four_wide_confidence(&self) -> f32 {
        // Based on board pattern clarity and attack history
        let heights = self.board.column_heights();

        // Check how clear the 4-wide setup is
        let min_stack_height: u8 = heights[0..6].iter().filter(|&&h| h > 0).copied().min().unwrap_or(0);
        let max_well_height: u8 = *heights[6..10].iter().max().unwrap_or(&0);

        if min_stack_height >= 4 && max_well_height <= 1 {
            0.9
        } else if min_stack_height >= 3 && max_well_height <= 2 {
            0.7
        } else {
            0.4
        }
    }

    /// Detect B2B farming behavior
    fn detect_b2b_farming(&self) -> bool {
        if self.attack_history.len() < 5 {
            return false;
        }

        // Count B2B-qualifying attacks in recent history
        let b2b_count = self
            .attack_history
            .iter()
            .rev()
            .take(10)
            .filter(|e| e.amount >= 4)
            .count();

        b2b_count >= 4
    }

    /// Estimate current B2B chain
    fn estimate_b2b_chain(&self) -> u32 {
        let mut chain = 0u32;

        for event in self.attack_history.iter().rev() {
            if event.amount >= 4 {
                chain += 1;
            } else if event.amount > 0 && event.amount < 4 {
                break; // Chain broken
            }
        }

        chain
    }

    /// Get APM estimate
    pub fn apm_estimate(&self) -> f32 {
        self.apm_estimate
    }

    /// Calculate APM from attack history
    fn calculate_apm(&self) -> f32 {
        if self.attack_history.len() < 2 {
            return 0.0;
        }

        let first = self.attack_history.front().unwrap();
        let last = self.attack_history.back().unwrap();

        let tick_span = last.tick.saturating_sub(first.tick);
        if tick_span == 0 {
            return 0.0;
        }

        let total_attack: u32 = self.attack_history.iter().map(|e| e.amount).sum();

        // Convert ticks to minutes (assuming 60 ticks per second)
        let minutes = tick_span as f32 / (60.0 * 60.0);
        if minutes > 0.0 {
            total_attack as f32 / minutes
        } else {
            0.0
        }
    }

    /// Reset tracker
    pub fn reset(&mut self) {
        self.board = Board::new();
        self.attack_history.clear();
        self.current_tick = 0;
        self.cached_features = OpponentFeatures::default();
        self.features_dirty = true;
        self.apm_estimate = 0.0;
        self.patterns = DetectedPatterns::default();
    }

    /// Get attack history for analysis
    pub fn attack_history(&self) -> &VecDeque<AttackEvent> {
        &self.attack_history
    }
}

/// Opponent model that doesn't have board visibility
#[derive(Clone, Debug, Default)]
pub struct BlindOpponentModel {
    /// Attack history
    attack_history: VecDeque<AttackEvent>,
    /// Current tick
    current_tick: u32,
    /// Inferred features
    inferred: InferredFeatures,
}

/// Features inferred from attacks only
#[derive(Clone, Debug, Default)]
pub struct InferredFeatures {
    /// APM estimate
    pub apm: f32,
    /// B2B probability
    pub b2b_probability: f32,
    /// 4-wide probability (from combo patterns)
    pub four_wide_probability: f32,
    /// Spike probability
    pub spike_probability: f32,
    /// Overall pressure level
    pub pressure: f32,
}

impl BlindOpponentModel {
    /// Create new blind model
    pub fn new() -> Self {
        Self::default()
    }

    /// Record attack
    pub fn record_attack(&mut self, tick: u32, amount: u32) {
        self.current_tick = tick;

        if amount > 0 {
            self.attack_history.push_back(AttackEvent { tick, amount });

            // Limit history
            while self.attack_history.len() > 100 {
                self.attack_history.pop_front();
            }

            self.update_inferences();
        }
    }

    /// Update inferred features
    fn update_inferences(&mut self) {
        let mut f = InferredFeatures::default();

        // APM
        f.apm = self.calculate_apm();

        // B2B probability from attack patterns
        f.b2b_probability = self.infer_b2b();

        // 4-wide from combo patterns (many small consecutive attacks)
        f.four_wide_probability = self.infer_four_wide();

        // Pressure from recent attack rate
        f.pressure = self.calculate_pressure();

        // Spike probability
        f.spike_probability = self.infer_spike();

        self.inferred = f;
    }

    fn calculate_apm(&self) -> f32 {
        if self.attack_history.len() < 2 {
            return 0.0;
        }

        let first = self.attack_history.front().unwrap().tick;
        let last = self.attack_history.back().unwrap().tick;
        let span = last.saturating_sub(first);

        if span == 0 {
            return 0.0;
        }

        let total: u32 = self.attack_history.iter().map(|e| e.amount).sum();
        let minutes = span as f32 / 3600.0; // Assuming 60 ticks/sec

        if minutes > 0.0 {
            total as f32 / minutes
        } else {
            0.0
        }
    }

    fn infer_b2b(&self) -> f32 {
        // High probability if many 4+ attacks
        let strong_attacks = self
            .attack_history
            .iter()
            .rev()
            .take(10)
            .filter(|e| e.amount >= 4)
            .count();

        (strong_attacks as f32 / 5.0).min(1.0)
    }

    fn infer_four_wide(&self) -> f32 {
        // 4-wide produces many small attacks in rapid succession
        if self.attack_history.len() < 5 {
            return 0.0;
        }

        let recent: Vec<_> = self.attack_history.iter().rev().take(10).collect();

        // Check for combo pattern (increasing attacks close together)
        let mut combo_score = 0.0;
        for window in recent.windows(2) {
            if window[0].tick.saturating_sub(window[1].tick) < 5 {
                combo_score += 0.1;
            }
        }

        combo_score.min(1.0)
    }

    fn calculate_pressure(&self) -> f32 {
        let recent: u32 = self
            .attack_history
            .iter()
            .filter(|e| e.tick + 60 >= self.current_tick)
            .map(|e| e.amount)
            .sum();

        (recent as f32 / 10.0).min(1.0)
    }

    fn infer_spike(&self) -> f32 {
        // Spike likely if high B2B and not sending recently
        let recent_attacks = self
            .attack_history
            .iter()
            .filter(|e| e.tick + 30 >= self.current_tick)
            .count();

        if recent_attacks == 0 && self.inferred.b2b_probability > 0.5 {
            0.7
        } else {
            0.2
        }
    }

    /// Get inferred features
    pub fn features(&self) -> &InferredFeatures {
        &self.inferred
    }

    /// Convert to OpponentFeatures for strategy
    pub fn to_opponent_features(&self) -> OpponentFeatures {
        OpponentFeatures {
            max_height: 10, // Unknown, assume middle
            holes: 0,
            incoming_soon: 0,
            pressure_estimate: self.inferred.pressure,
            spike_probability: self.inferred.spike_probability,
            in_four_wide: self.inferred.four_wide_probability > 0.6,
            b2b_active: self.inferred.b2b_probability > 0.5,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_tracker() {
        let tracker = OpponentTracker::new(100);
        assert!(tracker.board.is_empty());
        assert!(tracker.attack_history.is_empty());
    }

    #[test]
    fn test_record_attack() {
        let mut tracker = OpponentTracker::new(100);

        tracker.record_attack(1, 4);
        tracker.record_attack(2, 5);

        assert_eq!(tracker.attack_history.len(), 2);
    }

    #[test]
    fn test_four_wide_detection() {
        let mut tracker = OpponentTracker::new(100);

        // Create 4-wide board
        let mut board = Board::new();
        for x in 0..6 {
            for y in 0..5 {
                board.set(x, y);
            }
        }

        tracker.update_board(board);
        assert!(tracker.detect_four_wide());
    }

    #[test]
    fn test_b2b_detection() {
        let mut tracker = OpponentTracker::new(100);

        // Record B2B pattern
        tracker.record_attack(1, 4);
        tracker.record_attack(2, 5);
        tracker.record_attack(3, 4);

        assert!(tracker.detect_b2b_active());
    }

    #[test]
    fn test_pressure_estimate() {
        let mut tracker = OpponentTracker::new(100);

        // High attack rate
        for i in 0..10 {
            tracker.record_attack(i, 3);
        }

        let pressure = tracker.estimate_pressure();
        assert!(pressure > 0.5);
    }

    #[test]
    fn test_patterns() {
        let mut tracker = OpponentTracker::new(100);

        // Simulate B2B farming pattern
        for i in 0..10 {
            tracker.record_attack(i * 10, 4);
        }

        let patterns = tracker.patterns();
        assert!(patterns.b2b_farming);
    }

    #[test]
    fn test_blind_model() {
        let mut model = BlindOpponentModel::new();

        model.record_attack(0, 4);
        model.record_attack(10, 5);
        model.record_attack(20, 4);

        let features = model.features();
        assert!(features.b2b_probability > 0.0);
    }
}
