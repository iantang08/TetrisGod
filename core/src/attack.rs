//! Attack calculation for versus Tetris.
//!
//! Computes attack values based on line clears, spins, combos, B2B, and perfect clears.

use crate::movegen::PlacementResult;
use crate::rules::{Rules, SpinType};
use serde::{Deserialize, Serialize};

/// Information about a line clear for attack calculation
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ClearInfo {
    /// Number of lines cleared
    pub lines: u32,
    /// Spin type (if any)
    pub spin: SpinType,
    /// Whether this was a perfect clear
    pub is_pc: bool,
}

impl ClearInfo {
    /// Create from a placement result
    pub fn from_result(result: &PlacementResult) -> Self {
        Self {
            lines: result.lines_cleared,
            spin: result.spin,
            is_pc: result.is_perfect_clear,
        }
    }

    /// Check if this clear qualifies for B2B
    #[inline]
    pub fn is_b2b_qualifying(&self) -> bool {
        self.lines == 4 || (self.spin.is_spin() && self.lines > 0)
    }

    /// Check if this clears any lines
    #[inline]
    pub fn clears_lines(&self) -> bool {
        self.lines > 0
    }
}

/// State for tracking B2B and combo
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct AttackState {
    /// Current combo count (0 = no combo active)
    pub combo: u32,
    /// Whether B2B is active
    pub b2b: bool,
    /// B2B chain count (for multiplier in some rulesets)
    pub b2b_count: u32,
}

impl AttackState {
    /// Create new attack state
    pub fn new() -> Self {
        Self::default()
    }

    /// Update state after a clear
    pub fn update(&mut self, clear: &ClearInfo) {
        if clear.clears_lines() {
            // Update combo
            self.combo += 1;

            // Update B2B
            if clear.is_b2b_qualifying() {
                if self.b2b {
                    self.b2b_count += 1;
                } else {
                    self.b2b = true;
                    self.b2b_count = 1;
                }
            } else {
                // Regular clear breaks B2B
                self.b2b = false;
                self.b2b_count = 0;
            }
        } else {
            // No clear - reset combo
            self.combo = 0;
            // B2B persists through non-clearing placements
        }
    }

    /// Reset state
    pub fn reset(&mut self) {
        self.combo = 0;
        self.b2b = false;
        self.b2b_count = 0;
    }
}

/// Full attack calculation result
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct AttackResult {
    /// Base attack from line clear type
    pub base: u32,
    /// B2B bonus
    pub b2b_bonus: u32,
    /// Combo bonus
    pub combo_bonus: u32,
    /// Perfect clear bonus
    pub pc_bonus: u32,
    /// Total attack
    pub total: u32,
    /// New attack state after this clear
    pub new_state: AttackState,
}

impl AttackResult {
    /// Create a zero attack result
    pub fn zero() -> Self {
        Self::default()
    }
}

/// Calculate attack for a clear
pub fn calculate_attack(
    clear: &ClearInfo,
    state: &AttackState,
    rules: &Rules,
) -> AttackResult {
    let table = &rules.attack_table;

    // Base attack from clear type
    let base = calculate_base_attack(clear, rules);

    // B2B bonus
    let b2b_bonus = if state.b2b && clear.is_b2b_qualifying() {
        calculate_b2b_bonus(state.b2b_count, rules)
    } else {
        0
    };

    // Combo bonus (uses new combo count)
    let new_combo = if clear.clears_lines() {
        state.combo + 1
    } else {
        0
    };
    let combo_bonus = if new_combo > 0 {
        table.combo_attack(new_combo)
    } else {
        0
    };

    // Perfect clear bonus
    let pc_bonus = if clear.is_pc { table.perfect_clear } else { 0 };

    // Total
    let total = base + b2b_bonus + combo_bonus + pc_bonus;

    // Calculate new state
    let mut new_state = *state;
    new_state.update(clear);

    AttackResult {
        base,
        b2b_bonus,
        combo_bonus,
        pc_bonus,
        total,
        new_state,
    }
}

/// Calculate base attack (without modifiers)
fn calculate_base_attack(clear: &ClearInfo, rules: &Rules) -> u32 {
    let table = &rules.attack_table;

    if clear.spin.is_spin() {
        // Spin clear
        match (clear.spin, clear.lines) {
            (SpinType::Mini, 0) => table.tspin_mini,
            (SpinType::Mini, 1) => table.tspin_mini_single,
            (SpinType::Mini, 2) => table.tspin_mini_double,
            (SpinType::Full, 0) => 0, // T-spin no lines
            (SpinType::Full, 1) => table.tspin_single,
            (SpinType::Full, 2) => table.tspin_double,
            (SpinType::Full, 3) => table.tspin_triple,
            _ => 0,
        }
    } else {
        // Regular clear
        match clear.lines {
            0 => 0,
            1 => table.single,
            2 => table.double,
            3 => table.triple,
            4 => table.quad,
            _ => table.quad, // Shouldn't happen
        }
    }
}

/// Calculate B2B bonus
fn calculate_b2b_bonus(b2b_count: u32, rules: &Rules) -> u32 {
    // Standard B2B is flat bonus
    // Some rulesets have scaling B2B
    rules.attack_table.b2b_bonus
}

/// Quick attack lookup without creating full result
pub fn quick_attack(
    lines: u32,
    spin: SpinType,
    is_pc: bool,
    b2b_active: bool,
    combo: u32,
    rules: &Rules,
) -> u32 {
    let clear = ClearInfo {
        lines,
        spin,
        is_pc,
    };
    let state = AttackState {
        combo,
        b2b: b2b_active,
        b2b_count: if b2b_active { 1 } else { 0 },
    };

    calculate_attack(&clear, &state, rules).total
}

/// Calculate maximum theoretical attack for a clear type
pub fn max_attack_for_clear(lines: u32, spin: SpinType, rules: &Rules) -> u32 {
    let clear = ClearInfo {
        lines,
        spin,
        is_pc: true, // Assume PC
    };
    let state = AttackState {
        combo: 20, // High combo
        b2b: true,
        b2b_count: 10,
    };

    calculate_attack(&clear, &state, rules).total
}

/// Check if a clear type is "strong" (good for attacking)
pub fn is_strong_clear(clear: &ClearInfo) -> bool {
    clear.lines >= 4 || clear.spin.is_full() || clear.is_pc
}

/// Estimate attack potential from board state features
pub fn estimate_attack_potential(
    t_slots: u32,
    i_dependency: u32,
    clean_rows: u32,
    b2b_active: bool,
    combo: u32,
) -> f32 {
    let mut potential = 0.0;

    // T-slots indicate T-spin potential
    potential += t_slots as f32 * 4.0;

    // Clean rows indicate Tetris potential
    potential += (clean_rows / 4) as f32 * 4.0;

    // B2B bonus potential
    if b2b_active {
        potential += 2.0;
    }

    // Combo potential
    potential += (combo as f32 * 0.5).min(5.0);

    potential
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_rules() -> Rules {
        Rules::tetr_io()
    }

    #[test]
    fn test_single_no_attack() {
        let rules = test_rules();
        let clear = ClearInfo {
            lines: 1,
            spin: SpinType::None,
            is_pc: false,
        };
        let state = AttackState::new();

        let result = calculate_attack(&clear, &state, &rules);
        assert_eq!(result.total, 0); // Singles don't attack in TETR.IO
    }

    #[test]
    fn test_quad_attack() {
        let rules = test_rules();
        let clear = ClearInfo {
            lines: 4,
            spin: SpinType::None,
            is_pc: false,
        };
        let state = AttackState::new();

        let result = calculate_attack(&clear, &state, &rules);
        assert_eq!(result.base, 4);
        assert_eq!(result.total, 4); // No B2B or combo yet
    }

    #[test]
    fn test_b2b_bonus() {
        let rules = test_rules();
        let clear = ClearInfo {
            lines: 4,
            spin: SpinType::None,
            is_pc: false,
        };
        let state = AttackState {
            combo: 0,
            b2b: true,
            b2b_count: 1,
        };

        let result = calculate_attack(&clear, &state, &rules);
        assert_eq!(result.b2b_bonus, 1);
        assert_eq!(result.total, 5); // 4 base + 1 B2B
    }

    #[test]
    fn test_tspin_double() {
        let rules = test_rules();
        let clear = ClearInfo {
            lines: 2,
            spin: SpinType::Full,
            is_pc: false,
        };
        let state = AttackState::new();

        let result = calculate_attack(&clear, &state, &rules);
        assert_eq!(result.base, 4);
    }

    #[test]
    fn test_tspin_triple() {
        let rules = test_rules();
        let clear = ClearInfo {
            lines: 3,
            spin: SpinType::Full,
            is_pc: false,
        };
        let state = AttackState::new();

        let result = calculate_attack(&clear, &state, &rules);
        assert_eq!(result.base, 6);
    }

    #[test]
    fn test_perfect_clear() {
        let rules = test_rules();
        let clear = ClearInfo {
            lines: 4,
            spin: SpinType::None,
            is_pc: true,
        };
        let state = AttackState::new();

        let result = calculate_attack(&clear, &state, &rules);
        assert_eq!(result.pc_bonus, 10);
        assert_eq!(result.total, 14); // 4 base + 10 PC
    }

    #[test]
    fn test_combo() {
        let rules = test_rules();
        let clear = ClearInfo {
            lines: 1,
            spin: SpinType::None,
            is_pc: false,
        };
        let state = AttackState {
            combo: 4, // 5th combo
            b2b: false,
            b2b_count: 0,
        };

        let result = calculate_attack(&clear, &state, &rules);
        // Combo 5 = 2 attack in TETR.IO table
        assert!(result.combo_bonus > 0);
    }

    #[test]
    fn test_state_update() {
        let clear = ClearInfo {
            lines: 4,
            spin: SpinType::None,
            is_pc: false,
        };
        let mut state = AttackState::new();

        state.update(&clear);
        assert_eq!(state.combo, 1);
        assert!(state.b2b);

        // Another quad
        state.update(&clear);
        assert_eq!(state.combo, 2);
        assert!(state.b2b);

        // Single breaks B2B
        let single = ClearInfo {
            lines: 1,
            spin: SpinType::None,
            is_pc: false,
        };
        state.update(&single);
        assert_eq!(state.combo, 3); // Combo continues
        assert!(!state.b2b); // B2B broken
    }

    #[test]
    fn test_no_clear_resets_combo() {
        let mut state = AttackState {
            combo: 5,
            b2b: true,
            b2b_count: 2,
        };

        let no_clear = ClearInfo {
            lines: 0,
            spin: SpinType::None,
            is_pc: false,
        };
        state.update(&no_clear);

        assert_eq!(state.combo, 0); // Combo reset
        assert!(state.b2b); // B2B persists
    }

    #[test]
    fn test_quick_attack() {
        let rules = test_rules();

        // Quad with B2B
        let attack = quick_attack(4, SpinType::None, false, true, 0, &rules);
        assert_eq!(attack, 5);

        // PC quad
        let attack = quick_attack(4, SpinType::None, true, false, 0, &rules);
        assert_eq!(attack, 14);
    }
}
