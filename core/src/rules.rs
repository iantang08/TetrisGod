//! Configurable game rules for Tetris variants.
//!
//! This module provides a comprehensive rules configuration that can be
//! adjusted to match different Tetris implementations (TETR.IO, Jstris, etc.)

use serde::{Deserialize, Serialize};

/// Main rules configuration struct
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rules {
    /// Board dimensions
    pub board: BoardRules,
    /// Piece generation rules
    pub randomizer: RandomizerType,
    /// Queue length visible to player/bot
    pub queue_length: usize,
    /// Hold piece enabled
    pub hold_enabled: bool,
    /// Use SRS kick tables
    pub srs_kicks: bool,
    /// Allow 180° rotation
    pub allow_180_rotation: bool,
    /// Attack table configuration
    pub attack_table: AttackTable,
    /// Garbage configuration
    pub garbage: GarbageRules,
    /// Timing configuration
    pub timing: TimingRules,
    /// All-spin detection (not just T-spins)
    pub all_spin: bool,
}

/// Board dimension rules
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoardRules {
    /// Board width (default: 10)
    pub width: usize,
    /// Visible board height (default: 20)
    pub visible_height: usize,
    /// Buffer height above visible area (default: 20)
    pub buffer_height: usize,
}

impl Default for BoardRules {
    fn default() -> Self {
        Self {
            width: 10,
            visible_height: 20,
            buffer_height: 20,
        }
    }
}

/// Randomizer types
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RandomizerType {
    /// Standard 7-bag system (guideline)
    SevenBag,
    /// 14-bag (two complete sets before reshuffling)
    FourteenBag,
    /// Pure random (no bag)
    Random,
    /// TGM randomizer (history-based)
    Tgm,
}

impl Default for RandomizerType {
    fn default() -> Self {
        Self::SevenBag
    }
}

/// Attack table configuration
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttackTable {
    // Base line clear attacks
    pub single: u32,
    pub double: u32,
    pub triple: u32,
    pub quad: u32,

    // T-Spin attacks
    pub tspin_mini: u32,
    pub tspin_mini_single: u32,
    pub tspin_mini_double: u32,
    pub tspin_single: u32,
    pub tspin_double: u32,
    pub tspin_triple: u32,

    // All-spin attacks (if enabled)
    pub allspin_single: u32,
    pub allspin_double: u32,
    pub allspin_triple: u32,

    // Bonuses
    pub b2b_bonus: u32,
    pub combo_table: Vec<u32>,
    pub perfect_clear: u32,

    // Combo minimus (minimum attack to not break combo)
    pub combo_min_lines: u32,
}

impl Default for AttackTable {
    fn default() -> Self {
        Self::tetr_io()
    }
}

impl AttackTable {
    /// TETR.IO attack table
    pub fn tetr_io() -> Self {
        Self {
            single: 0,
            double: 1,
            triple: 2,
            quad: 4,

            tspin_mini: 0,
            tspin_mini_single: 0,
            tspin_mini_double: 1,
            tspin_single: 2,
            tspin_double: 4,
            tspin_triple: 6,

            allspin_single: 2,
            allspin_double: 4,
            allspin_triple: 6,

            b2b_bonus: 1,
            combo_table: vec![
                0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
            ],
            perfect_clear: 10,

            combo_min_lines: 1,
        }
    }

    /// Jstris attack table
    pub fn jstris() -> Self {
        Self {
            single: 0,
            double: 1,
            triple: 2,
            quad: 4,

            tspin_mini: 0,
            tspin_mini_single: 0,
            tspin_mini_double: 1,
            tspin_single: 2,
            tspin_double: 4,
            tspin_triple: 6,

            allspin_single: 0,
            allspin_double: 0,
            allspin_triple: 0,

            b2b_bonus: 1,
            combo_table: vec![
                0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
            ],
            perfect_clear: 10,

            combo_min_lines: 1,
        }
    }

    /// Get combo attack for a given combo count
    #[inline]
    pub fn combo_attack(&self, combo: u32) -> u32 {
        let idx = (combo as usize).min(self.combo_table.len() - 1);
        self.combo_table[idx]
    }
}

/// Garbage rules configuration
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GarbageRules {
    /// Seed for garbage hole RNG (0 for random)
    pub hole_rng_seed: u64,
    /// Ticks before garbage arrives
    pub delay_ticks: u32,
    /// Maximum garbage lines per turn
    pub cap: u32,
    /// Whether outgoing attack cancels incoming garbage
    pub canceling: bool,
    /// Garbage messiness (0.0 = clean, 1.0 = chaotic holes)
    pub messiness: f32,
    /// Whether garbage hole changes per line or stays in column
    pub change_on_attack: bool,
}

impl Default for GarbageRules {
    fn default() -> Self {
        Self {
            hole_rng_seed: 0,
            delay_ticks: 1,
            cap: 8,
            canceling: true,
            messiness: 0.0,
            change_on_attack: false,
        }
    }
}

/// Timing rules (for simulation)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimingRules {
    /// Ticks per piece placement
    pub ticks_per_placement: u32,
    /// Lock delay in ticks
    pub lock_delay: u32,
    /// Line clear delay in ticks
    pub clear_delay: u32,
    /// Gravity (cells per tick, 0 for no gravity)
    pub gravity: f32,
    /// Soft drop multiplier
    pub soft_drop_mult: f32,
}

impl Default for TimingRules {
    fn default() -> Self {
        Self {
            ticks_per_placement: 1,
            lock_delay: 30,
            clear_delay: 0,
            gravity: 0.0,
            soft_drop_mult: 20.0,
        }
    }
}

impl Default for Rules {
    fn default() -> Self {
        Self::tetr_io()
    }
}

impl Rules {
    /// TETR.IO rules preset
    pub fn tetr_io() -> Self {
        Self {
            board: BoardRules::default(),
            randomizer: RandomizerType::SevenBag,
            queue_length: 5,
            hold_enabled: true,
            srs_kicks: true,
            allow_180_rotation: false,
            attack_table: AttackTable::tetr_io(),
            garbage: GarbageRules::default(),
            timing: TimingRules::default(),
            all_spin: false,
        }
    }

    /// Jstris rules preset
    pub fn jstris() -> Self {
        Self {
            board: BoardRules::default(),
            randomizer: RandomizerType::SevenBag,
            queue_length: 5,
            hold_enabled: true,
            srs_kicks: true,
            allow_180_rotation: false,
            attack_table: AttackTable::jstris(),
            garbage: GarbageRules::default(),
            timing: TimingRules::default(),
            all_spin: false,
        }
    }

    /// TETR.IO with all-spin enabled
    pub fn tetr_io_allspin() -> Self {
        let mut rules = Self::tetr_io();
        rules.all_spin = true;
        rules
    }

    /// Total board height
    #[inline]
    pub fn total_height(&self) -> usize {
        self.board.visible_height + self.board.buffer_height
    }
}

/// Spin type detection result
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpinType {
    /// No spin
    None,
    /// Mini T-Spin
    Mini,
    /// Full T-Spin
    Full,
}

impl SpinType {
    /// Check if this is any kind of spin
    #[inline]
    pub fn is_spin(self) -> bool {
        self != SpinType::None
    }

    /// Check if this is a full spin (not mini)
    #[inline]
    pub fn is_full(self) -> bool {
        self == SpinType::Full
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_rules() {
        let rules = Rules::default();
        assert_eq!(rules.board.width, 10);
        assert_eq!(rules.board.visible_height, 20);
        assert_eq!(rules.queue_length, 5);
        assert!(rules.hold_enabled);
        assert!(rules.srs_kicks);
    }

    #[test]
    fn test_combo_table() {
        let table = AttackTable::tetr_io();
        assert_eq!(table.combo_attack(0), 0);
        assert_eq!(table.combo_attack(1), 0);
        assert_eq!(table.combo_attack(2), 1);
        assert_eq!(table.combo_attack(4), 2);
        assert_eq!(table.combo_attack(100), 5); // Should clamp
    }

    #[test]
    fn test_attack_values() {
        let table = AttackTable::tetr_io();
        assert_eq!(table.single, 0);
        assert_eq!(table.double, 1);
        assert_eq!(table.triple, 2);
        assert_eq!(table.quad, 4);
        assert_eq!(table.tspin_double, 4);
        assert_eq!(table.tspin_triple, 6);
        assert_eq!(table.perfect_clear, 10);
    }
}
