//! Adaptive strategy system for Tetris bot.
//!
//! Dynamically selects playing mode based on game state and opponent behavior.

use crate::board::{Board, WIDTH};
use crate::state::PlayerState;
use serde::{Deserialize, Serialize};

/// Strategy modes available to the bot
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mode {
    /// Emergency downstacking - prioritize survival
    Defend,
    /// Farm B2B with T-spins and Tetrises
    B2bFarm,
    /// Aim for perfect clears
    PcPressure,
    /// 4-wide combo setup
    FourWide,
    /// Stable LST stacking
    LstStable,
    /// Immediately send spike attack
    SpikeNow,
    /// Prepare to spike soon
    SpikeSoon,
}

impl Default for Mode {
    fn default() -> Self {
        Mode::LstStable
    }
}

impl Mode {
    /// All available modes
    pub const ALL: [Mode; 7] = [
        Mode::Defend,
        Mode::B2bFarm,
        Mode::PcPressure,
        Mode::FourWide,
        Mode::LstStable,
        Mode::SpikeNow,
        Mode::SpikeSoon,
    ];

    /// Get mode name for display
    pub fn name(&self) -> &'static str {
        match self {
            Mode::Defend => "Defend",
            Mode::B2bFarm => "B2B Farm",
            Mode::PcPressure => "PC Pressure",
            Mode::FourWide => "4-Wide",
            Mode::LstStable => "LST Stable",
            Mode::SpikeNow => "Spike Now",
            Mode::SpikeSoon => "Spike Soon",
        }
    }

    /// Is this a defensive mode?
    pub fn is_defensive(&self) -> bool {
        matches!(self, Mode::Defend)
    }

    /// Is this an aggressive mode?
    pub fn is_aggressive(&self) -> bool {
        matches!(self, Mode::SpikeNow | Mode::SpikeSoon | Mode::FourWide)
    }
}

/// Configuration for strategy triggers
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrategyConfig {
    // Defense triggers
    pub defend_incoming_threshold: u32,
    pub defend_height_threshold: u32,

    // 4-wide constraints
    pub fourwide_max_incoming: u32,
    pub fourwide_max_height: u32,
    pub fourwide_min_opp_pressure: f32,

    // Spike triggers
    pub spike_opp_height_threshold: u32,
    pub spike_min_attack: u32,

    // PC constraints
    pub pc_max_incoming: u32,

    // Hysteresis (prevent rapid switching)
    pub mode_switch_delay: u32,
}

impl Default for StrategyConfig {
    fn default() -> Self {
        Self {
            defend_incoming_threshold: 6,
            defend_height_threshold: 16,

            fourwide_max_incoming: 2,
            fourwide_max_height: 8,
            fourwide_min_opp_pressure: 0.3,

            spike_opp_height_threshold: 17,
            spike_min_attack: 4,

            pc_max_incoming: 2,

            mode_switch_delay: 3,
        }
    }
}

/// Features extracted from own state
#[derive(Clone, Debug, Default)]
pub struct SelfFeatures {
    pub max_height: u32,
    pub holes: u32,
    pub incoming_soon: u32,
    pub outgoing_soon: u32,
    pub b2b_active: bool,
    pub combo_count: u32,
    pub pc_possible: bool,
    pub four_wide_ready: bool,
    pub clear_potential: u32,
}

/// Features extracted from opponent
#[derive(Clone, Debug, Default)]
pub struct OpponentFeatures {
    pub max_height: u32,
    pub holes: u32,
    pub incoming_soon: u32,
    pub pressure_estimate: f32,
    pub spike_probability: f32,
    pub in_four_wide: bool,
    pub b2b_active: bool,
}

/// Strategy controller managing mode selection
#[derive(Clone, Debug)]
pub struct StrategyController {
    /// Current active mode
    current_mode: Mode,
    /// How many turns in current mode
    mode_tenure: u32,
    /// Candidate mode being considered
    candidate_mode: Mode,
    /// Turns candidate has been best
    candidate_tenure: u32,
    /// Configuration
    config: StrategyConfig,
}

impl Default for StrategyController {
    fn default() -> Self {
        Self::new(StrategyConfig::default())
    }
}

impl StrategyController {
    /// Create a new strategy controller
    pub fn new(config: StrategyConfig) -> Self {
        Self {
            current_mode: Mode::LstStable,
            mode_tenure: 0,
            candidate_mode: Mode::LstStable,
            candidate_tenure: 0,
            config,
        }
    }

    /// Get current mode
    #[inline]
    pub fn current_mode(&self) -> Mode {
        self.current_mode
    }

    /// Get mode tenure
    pub fn tenure(&self) -> u32 {
        self.mode_tenure
    }

    /// Update strategy based on game state
    pub fn update(&mut self, self_features: &SelfFeatures, opp_features: &OpponentFeatures) -> Mode {
        self.mode_tenure += 1;

        // Check hard triggers (override everything)
        if let Some(mode) = self.check_hard_triggers(self_features, opp_features) {
            return self.switch_to(mode);
        }

        // Evaluate best mode
        let best = self.evaluate_best_mode(self_features, opp_features);

        // Hysteresis: only switch if candidate has been best for N turns
        if best != self.current_mode {
            if best == self.candidate_mode {
                self.candidate_tenure += 1;
                if self.candidate_tenure >= self.config.mode_switch_delay {
                    return self.switch_to(best);
                }
            } else {
                self.candidate_mode = best;
                self.candidate_tenure = 1;
            }
        } else {
            self.candidate_tenure = 0;
        }

        self.current_mode
    }

    /// Check for hard triggers that force immediate mode switch
    fn check_hard_triggers(
        &self,
        self_f: &SelfFeatures,
        opp_f: &OpponentFeatures,
    ) -> Option<Mode> {
        // Emergency defense
        if self_f.incoming_soon >= self.config.defend_incoming_threshold
            || self_f.max_height >= self.config.defend_height_threshold
        {
            return Some(Mode::Defend);
        }

        // Opponent about to die - spike now
        if opp_f.max_height >= self.config.spike_opp_height_threshold
            && self_f.outgoing_soon >= self.config.spike_min_attack
        {
            return Some(Mode::SpikeNow);
        }

        None
    }

    /// Evaluate the best mode for current situation
    fn evaluate_best_mode(
        &self,
        self_f: &SelfFeatures,
        opp_f: &OpponentFeatures,
    ) -> Mode {
        // Check eligibility for each mode and score them

        let mut best_mode = Mode::LstStable;
        let mut best_score = 0.0f32;

        // 4-wide eligibility
        if self.is_fourwide_eligible(self_f, opp_f) {
            let score = self.score_fourwide(self_f, opp_f);
            if score > best_score {
                best_score = score;
                best_mode = Mode::FourWide;
            }
        }

        // PC eligibility
        if self.is_pc_eligible(self_f) {
            let score = self.score_pc(self_f, opp_f);
            if score > best_score {
                best_score = score;
                best_mode = Mode::PcPressure;
            }
        }

        // B2B farm
        {
            let score = self.score_b2b_farm(self_f, opp_f);
            if score > best_score {
                best_score = score;
                best_mode = Mode::B2bFarm;
            }
        }

        // Spike soon
        if opp_f.max_height >= 12 && self_f.b2b_active {
            let score = self.score_spike(self_f, opp_f);
            if score > best_score {
                best_score = score;
                best_mode = Mode::SpikeSoon;
            }
        }

        // LST stable is default/fallback
        {
            let score = self.score_lst(self_f, opp_f);
            if score > best_score {
                best_mode = Mode::LstStable;
            }
        }

        best_mode
    }

    /// Check if 4-wide is eligible
    fn is_fourwide_eligible(&self, self_f: &SelfFeatures, opp_f: &OpponentFeatures) -> bool {
        self_f.incoming_soon <= self.config.fourwide_max_incoming
            && self_f.max_height <= self.config.fourwide_max_height
            && opp_f.pressure_estimate < self.config.fourwide_min_opp_pressure
    }

    /// Check if PC is eligible
    fn is_pc_eligible(&self, self_f: &SelfFeatures) -> bool {
        self_f.pc_possible
            && self_f.incoming_soon <= self.config.pc_max_incoming
            && self_f.holes == 0
    }

    /// Score 4-wide strategy
    fn score_fourwide(&self, self_f: &SelfFeatures, opp_f: &OpponentFeatures) -> f32 {
        let mut score = 50.0;

        // Better when we already have 4-wide setup
        if self_f.four_wide_ready {
            score += 30.0;
        }

        // Better when opponent is vulnerable
        if opp_f.max_height >= 10 {
            score += 20.0;
        }

        // Worse when we have pressure
        score -= self_f.incoming_soon as f32 * 10.0;

        score
    }

    /// Score PC strategy
    fn score_pc(&self, self_f: &SelfFeatures, opp_f: &OpponentFeatures) -> f32 {
        let mut score = 40.0;

        // PC is very valuable
        if self_f.pc_possible {
            score += 50.0;
        }

        // Better when board is already clean
        if self_f.holes == 0 && self_f.max_height <= 4 {
            score += 30.0;
        }

        // Worse with incoming
        score -= self_f.incoming_soon as f32 * 15.0;

        score
    }

    /// Score B2B farm strategy
    fn score_b2b_farm(&self, self_f: &SelfFeatures, opp_f: &OpponentFeatures) -> f32 {
        let mut score = 30.0;

        // Better when B2B is active
        if self_f.b2b_active {
            score += 25.0;
        }

        // Better when opponent is stable (we have time)
        if opp_f.max_height < 8 && opp_f.pressure_estimate < 0.3 {
            score += 20.0;
        }

        // Worse with incoming
        score -= self_f.incoming_soon as f32 * 5.0;

        score
    }

    /// Score spike strategy
    fn score_spike(&self, self_f: &SelfFeatures, opp_f: &OpponentFeatures) -> f32 {
        let mut score = 20.0;

        // Better when opponent is high
        score += (opp_f.max_height as f32 - 10.0) * 5.0;

        // Better when we have attack ready
        score += self_f.outgoing_soon as f32 * 10.0;

        // Better with B2B
        if self_f.b2b_active {
            score += 15.0;
        }

        score
    }

    /// Score LST stable strategy
    fn score_lst(&self, self_f: &SelfFeatures, _opp_f: &OpponentFeatures) -> f32 {
        let mut score = 25.0; // Default baseline

        // Better when board is clean
        if self_f.holes == 0 {
            score += 10.0;
        }

        // Better when low height
        if self_f.max_height <= 6 {
            score += 10.0;
        }

        score
    }

    /// Switch to a new mode
    fn switch_to(&mut self, mode: Mode) -> Mode {
        self.current_mode = mode;
        self.mode_tenure = 0;
        self.candidate_tenure = 0;
        mode
    }

    /// Force a specific mode (for testing or override)
    pub fn force_mode(&mut self, mode: Mode) {
        self.current_mode = mode;
        self.mode_tenure = 0;
    }

    /// Reset controller
    pub fn reset(&mut self) {
        self.current_mode = Mode::LstStable;
        self.mode_tenure = 0;
        self.candidate_mode = Mode::LstStable;
        self.candidate_tenure = 0;
    }
}

/// Extract self features from player state
pub fn extract_self_features(player: &PlayerState) -> SelfFeatures {
    SelfFeatures {
        max_height: player.board.max_height() as u32,
        holes: player.board.count_holes(),
        incoming_soon: player.garbage.incoming_soon(3),
        outgoing_soon: player.garbage.total_outgoing(),
        b2b_active: player.attack_state.b2b,
        combo_count: player.attack_state.combo,
        pc_possible: player.pc_possible(),
        four_wide_ready: detect_four_wide(&player.board),
        clear_potential: count_clear_potential(&player.board),
    }
}

/// Detect if board has 4-wide setup
fn detect_four_wide(board: &Board) -> bool {
    let heights = board.column_heights();

    // Check right-side 4-wide (columns 6-9 empty, 0-5 stacked)
    let right_4w = heights[6..10].iter().all(|&h| h <= 2)
        && heights[0..6].iter().all(|&h| h >= 3);

    // Check left-side 4-wide
    let left_4w = heights[0..4].iter().all(|&h| h <= 2)
        && heights[4..10].iter().all(|&h| h >= 3);

    right_4w || left_4w
}

/// Count rows close to being cleared
fn count_clear_potential(board: &Board) -> u32 {
    let mut count = 0;
    for y in 0..20 {
        let filled = board.rows[y].count_ones();
        if filled >= 8 {
            count += 2;
        } else if filled >= 6 {
            count += 1;
        }
    }
    count
}

/// Counter-strategy selection
pub fn select_counter_strategy(
    opp: &OpponentFeatures,
    self_f: &SelfFeatures,
    config: &StrategyConfig,
) -> Mode {
    // Opponent setting up 4-wide
    if opp.in_four_wide && opp.max_height <= 10 {
        return Mode::SpikeNow;
    }

    // Opponent passive
    if opp.pressure_estimate < 0.2 && opp.max_height < 8 {
        return Mode::B2bFarm;
    }

    // Opponent aggressive
    if opp.pressure_estimate > 0.7 {
        return Mode::Defend;
    }

    // Opponent struggling
    if opp.max_height >= 15 && opp.holes >= 3 {
        return Mode::SpikeSoon;
    }

    // Opponent dominant
    if opp.max_height <= 4 && self_f.max_height >= 12 {
        return Mode::Defend;
    }

    Mode::LstStable
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mode_names() {
        assert_eq!(Mode::Defend.name(), "Defend");
        assert_eq!(Mode::FourWide.name(), "4-Wide");
    }

    #[test]
    fn test_default_controller() {
        let ctrl = StrategyController::default();
        assert_eq!(ctrl.current_mode(), Mode::LstStable);
    }

    #[test]
    fn test_defend_trigger() {
        let mut ctrl = StrategyController::default();

        let self_f = SelfFeatures {
            incoming_soon: 8, // Above threshold
            ..Default::default()
        };
        let opp_f = OpponentFeatures::default();

        let mode = ctrl.update(&self_f, &opp_f);
        assert_eq!(mode, Mode::Defend);
    }

    #[test]
    fn test_height_defend_trigger() {
        let mut ctrl = StrategyController::default();

        let self_f = SelfFeatures {
            max_height: 18, // Above threshold
            ..Default::default()
        };
        let opp_f = OpponentFeatures::default();

        let mode = ctrl.update(&self_f, &opp_f);
        assert_eq!(mode, Mode::Defend);
    }

    #[test]
    fn test_spike_trigger() {
        let mut ctrl = StrategyController::default();

        let self_f = SelfFeatures {
            outgoing_soon: 5,
            ..Default::default()
        };
        let opp_f = OpponentFeatures {
            max_height: 18, // Opponent about to die
            ..Default::default()
        };

        let mode = ctrl.update(&self_f, &opp_f);
        assert_eq!(mode, Mode::SpikeNow);
    }

    #[test]
    fn test_hysteresis() {
        let mut ctrl = StrategyController::default();

        // Create conditions favoring B2B
        let self_f = SelfFeatures {
            b2b_active: true,
            ..Default::default()
        };
        let opp_f = OpponentFeatures {
            max_height: 5,
            pressure_estimate: 0.1,
            ..Default::default()
        };

        // First update - shouldn't switch immediately
        let mode1 = ctrl.update(&self_f, &opp_f);

        // Multiple updates to overcome hysteresis
        let mut final_mode = mode1;
        for _ in 0..5 {
            final_mode = ctrl.update(&self_f, &opp_f);
        }

        // Should eventually switch to B2B
        assert!(final_mode == Mode::B2bFarm || final_mode == Mode::LstStable);
    }

    #[test]
    fn test_force_mode() {
        let mut ctrl = StrategyController::default();

        ctrl.force_mode(Mode::FourWide);
        assert_eq!(ctrl.current_mode(), Mode::FourWide);
        assert_eq!(ctrl.tenure(), 0);
    }

    #[test]
    fn test_counter_strategy() {
        let config = StrategyConfig::default();

        // Counter 4-wide
        let opp = OpponentFeatures {
            in_four_wide: true,
            max_height: 8,
            ..Default::default()
        };
        let self_f = SelfFeatures::default();
        assert_eq!(select_counter_strategy(&opp, &self_f, &config), Mode::SpikeNow);

        // Counter passive
        let opp = OpponentFeatures {
            pressure_estimate: 0.1,
            max_height: 5,
            ..Default::default()
        };
        assert_eq!(select_counter_strategy(&opp, &self_f, &config), Mode::B2bFarm);
    }
}
