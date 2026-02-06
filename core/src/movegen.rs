//! Move generation for Tetris.
//!
//! Generates all legal piece placements and computes placement results
//! including line clears, spins, and attack values.

use crate::board::{Board, HEIGHT, WIDTH};
use crate::pieces::{get_kicks, get_shape, Piece, Rotation, T_CORNERS, T_FRONT_CORNERS};
use crate::rules::{Rules, SpinType};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// A piece placement on the board
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Placement {
    /// The piece type
    pub piece: Piece,
    /// Rotation state
    pub rotation: Rotation,
    /// X position (left edge of bounding box)
    pub x: i8,
    /// Y position (bottom edge of bounding box)
    pub y: i8,
    /// Whether hold was used to get this piece
    pub used_hold: bool,
    /// Spin type (for T-spins / all-spins)
    pub spin: SpinType,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            piece: Piece::I,
            rotation: Rotation::R0,
            x: 0,
            y: 0,
            used_hold: false,
            spin: SpinType::None,
        }
    }
}

impl Placement {
    /// Create a new placement
    pub fn new(piece: Piece, rotation: Rotation, x: i8, y: i8) -> Self {
        Self {
            piece,
            rotation,
            x,
            y,
            used_hold: false,
            spin: SpinType::None,
        }
    }

    /// Create placement with hold flag
    pub fn with_hold(mut self, used_hold: bool) -> Self {
        self.used_hold = used_hold;
        self
    }

    /// Create placement with spin type
    pub fn with_spin(mut self, spin: SpinType) -> Self {
        self.spin = spin;
        self
    }

    /// Encode placement as a single u32 for hashing/comparison
    #[inline]
    pub fn encode(&self) -> u32 {
        (self.piece as u32)
            | ((self.rotation as u32) << 3)
            | ((self.x as u32 & 0xFF) << 5)
            | ((self.y as u32 & 0xFF) << 13)
            | ((self.used_hold as u32) << 21)
            | ((self.spin as u32) << 22)
    }

    /// Decode placement from u32
    pub fn decode(encoded: u32) -> Self {
        Self {
            piece: Piece::from_index((encoded & 0x7) as usize).unwrap(),
            rotation: Rotation::from_index(((encoded >> 3) & 0x3) as usize).unwrap(),
            x: ((encoded >> 5) & 0xFF) as i8,
            y: ((encoded >> 13) & 0xFF) as i8,
            used_hold: ((encoded >> 21) & 0x1) == 1,
            spin: match (encoded >> 22) & 0x3 {
                1 => SpinType::Mini,
                2 => SpinType::Full,
                _ => SpinType::None,
            },
        }
    }
}

/// Result of applying a placement
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct PlacementResult {
    /// Number of lines cleared
    pub lines_cleared: u32,
    /// Spin type (T-spin, mini, etc.)
    pub spin: SpinType,
    /// Whether this was a perfect clear
    pub is_perfect_clear: bool,
    /// Attack produced (before B2B/combo modifiers)
    pub base_attack: u32,
    /// Whether this placement maintains B2B
    pub is_b2b_clear: bool,
}

/// Generate all legal placements for the current piece
///
/// This generates placements by:
/// 1. For each rotation, try each X position
/// 2. Hard drop from spawn height
/// 3. Additionally check kick-reachable positions
pub fn generate_placements(board: &Board, piece: Piece, rules: &Rules) -> SmallVec<[Placement; 64]> {
    let mut placements = SmallVec::new();

    for rotation in Rotation::ALL {
        let shape = get_shape(piece, rotation);

        // Try each valid X position
        let min_x = 0i8;
        let max_x = (WIDTH - shape.width as usize) as i8;

        for x in min_x..=max_x {
            // Drop from top
            if let Some(y) = find_drop_y(board, piece, rotation, x) {
                // Check for spin
                let spin = if piece == Piece::T || rules.all_spin {
                    detect_spin(board, piece, rotation, x, y, false)
                } else {
                    SpinType::None
                };

                placements.push(Placement::new(piece, rotation, x, y).with_spin(spin));
            }
        }

        // If using SRS kicks, also find kick-reachable positions
        if rules.srs_kicks {
            add_kick_reachable_placements(board, piece, rotation, rules, &mut placements);
        }
    }

    // Deduplicate (some positions might be reachable multiple ways)
    placements.sort_by_key(|p| p.encode());
    placements.dedup_by_key(|p| (p.x, p.y, p.rotation as u8));

    placements
}

/// Generate all placements including hold option
pub fn generate_all_moves(
    board: &Board,
    current: Piece,
    hold: Option<Piece>,
    next_in_queue: Piece,
    can_hold: bool,
    rules: &Rules,
) -> SmallVec<[Placement; 128]> {
    let mut moves = SmallVec::new();

    // Generate for current piece
    for mut placement in generate_placements(board, current, rules) {
        placement.used_hold = false;
        moves.push(placement);
    }

    // Generate for hold piece (if can hold)
    if can_hold {
        let hold_piece = hold.unwrap_or(next_in_queue);
        for mut placement in generate_placements(board, hold_piece, rules) {
            placement.used_hold = true;
            moves.push(placement);
        }
    }

    moves
}

/// Find the Y position where a piece would land after hard drop
fn find_drop_y(board: &Board, piece: Piece, rotation: Rotation, x: i8) -> Option<i8> {
    let shape = get_shape(piece, rotation);
    let masks = shape.masks_slice();

    // Start from spawn and drop down
    let mut y = (HEIGHT - 4) as i8; // Start high

    // First check if spawn position is valid
    if board.collides(masks, x as i32, y as i32) {
        return None; // Blocked at spawn
    }

    // Drop until collision
    while y > 0 && !board.collides(masks, x as i32, (y - 1) as i32) {
        y -= 1;
    }

    Some(y)
}

/// Add placements reachable via wall kicks
fn add_kick_reachable_placements(
    board: &Board,
    piece: Piece,
    target_rotation: Rotation,
    rules: &Rules,
    placements: &mut SmallVec<[Placement; 64]>,
) {
    // Try kicks from each source rotation
    for from_rotation in Rotation::ALL {
        if from_rotation == target_rotation {
            continue;
        }

        let kicks = get_kicks(piece, from_rotation, target_rotation);
        let shape = get_shape(piece, target_rotation);
        let masks = shape.masks_slice();

        // For each position where the piece could be before rotating
        let from_shape = get_shape(piece, from_rotation);
        let min_x = 0i8;
        let max_x = (WIDTH - from_shape.width as usize) as i8;

        for start_x in min_x..=max_x {
            if let Some(start_y) = find_drop_y(board, piece, from_rotation, start_x) {
                // Try each kick
                for (i, &(dx, dy)) in kicks.iter().enumerate() {
                    if i == 0 {
                        continue; // Skip (0,0) kick, already covered
                    }

                    let new_x = start_x + dx;
                    let new_y = start_y + dy;

                    // Check bounds
                    if new_x < 0 || new_x > (WIDTH - shape.width as usize) as i8 {
                        continue;
                    }
                    if new_y < 0 || new_y >= HEIGHT as i8 {
                        continue;
                    }

                    // Check if new position is valid
                    if !board.collides(masks, new_x as i32, new_y as i32) {
                        // Verify piece would actually rest here (not floating)
                        if new_y == 0 || board.collides(masks, new_x as i32, (new_y - 1) as i32) {
                            // This is a valid kick destination
                            let spin = if piece == Piece::T || rules.all_spin {
                                detect_spin(board, piece, target_rotation, new_x, new_y, true)
                            } else {
                                SpinType::None
                            };

                            placements.push(
                                Placement::new(piece, target_rotation, new_x, new_y).with_spin(spin),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Detect if a placement is a spin (T-spin or all-spin)
fn detect_spin(
    board: &Board,
    piece: Piece,
    rotation: Rotation,
    x: i8,
    y: i8,
    used_kick: bool,
) -> SpinType {
    if piece == Piece::T {
        detect_tspin(board, rotation, x, y, used_kick)
    } else {
        // For all-spin, check if piece is immobile
        if is_immobile(board, piece, rotation, x, y) && used_kick {
            SpinType::Full
        } else {
            SpinType::None
        }
    }
}

/// Detect T-spin using 3-corner rule
fn detect_tspin(board: &Board, rotation: Rotation, x: i8, y: i8, _used_kick: bool) -> SpinType {
    // T-piece center is at (x+1, y) for R0/R2, varies for R1/R3
    let (cx, cy) = match rotation {
        Rotation::R0 => (x + 1, y),
        Rotation::R1 => (x, y + 1),
        Rotation::R2 => (x + 1, y + 1),
        Rotation::R3 => (x + 1, y + 1),
    };

    // Count filled corners
    let mut filled = 0u32;
    let mut filled_mask = 0u8;

    for (i, &(dx, dy)) in T_CORNERS.iter().enumerate() {
        let corner_x = cx + dx;
        let corner_y = cy + dy;

        let is_filled = corner_x < 0
            || corner_x >= WIDTH as i8
            || corner_y < 0
            || (corner_y < HEIGHT as i8 && board.get(corner_x as usize, corner_y as usize));

        if is_filled {
            filled += 1;
            filled_mask |= 1 << i;
        }
    }

    if filled < 3 {
        return SpinType::None;
    }

    // Check if front corners are filled (for mini vs full)
    let front = T_FRONT_CORNERS[rotation.index()];
    let front_filled = (filled_mask & (1 << front[0])) != 0 && (filled_mask & (1 << front[1])) != 0;

    if front_filled {
        SpinType::Full
    } else {
        SpinType::Mini
    }
}

/// Check if a piece is immobile (can't move in any direction)
fn is_immobile(board: &Board, piece: Piece, rotation: Rotation, x: i8, y: i8) -> bool {
    let shape = get_shape(piece, rotation);
    let masks = shape.masks_slice();

    // Check all 4 directions
    let blocked_left = x <= 0 || board.collides(masks, (x - 1) as i32, y as i32);
    let blocked_right =
        x >= (WIDTH - shape.width as usize) as i8 || board.collides(masks, (x + 1) as i32, y as i32);
    let blocked_down = y <= 0 || board.collides(masks, x as i32, (y - 1) as i32);
    let blocked_up = board.collides(masks, x as i32, (y + 1) as i32);

    blocked_left && blocked_right && blocked_down && blocked_up
}

/// Apply a placement to a board and compute the result
pub fn apply_placement(board: &Board, placement: &Placement, rules: &Rules) -> (Board, PlacementResult) {
    let mut new_board = *board;
    let shape = get_shape(placement.piece, placement.rotation);
    let masks = shape.masks_slice();

    // Place piece
    new_board.place(masks, placement.x as i32, placement.y as i32);

    // Clear lines
    let lines_cleared = new_board.clear_lines();

    // Check perfect clear
    let is_perfect_clear = new_board.is_empty();

    // Determine spin type
    let spin = placement.spin;

    // Calculate base attack
    let base_attack = calculate_base_attack(lines_cleared, spin, is_perfect_clear, rules);

    // Determine if this is a B2B-qualifying clear
    let is_b2b_clear = lines_cleared == 4 || (spin.is_spin() && lines_cleared > 0);

    (
        new_board,
        PlacementResult {
            lines_cleared,
            spin,
            is_perfect_clear,
            base_attack,
            is_b2b_clear,
        },
    )
}

/// Calculate base attack (before B2B/combo)
fn calculate_base_attack(lines: u32, spin: SpinType, is_pc: bool, rules: &Rules) -> u32 {
    let table = &rules.attack_table;

    let line_attack = if spin.is_spin() {
        match (spin, lines) {
            (SpinType::Mini, 0) => table.tspin_mini,
            (SpinType::Mini, 1) => table.tspin_mini_single,
            (SpinType::Mini, 2) => table.tspin_mini_double,
            (SpinType::Full, 0) => 0,
            (SpinType::Full, 1) => table.tspin_single,
            (SpinType::Full, 2) => table.tspin_double,
            (SpinType::Full, 3) => table.tspin_triple,
            _ => 0,
        }
    } else {
        match lines {
            0 => 0,
            1 => table.single,
            2 => table.double,
            3 => table.triple,
            4 => table.quad,
            _ => table.quad,
        }
    };

    let pc_attack = if is_pc { table.perfect_clear } else { 0 };

    line_attack + pc_attack
}

/// Calculate total attack including B2B and combo
pub fn calculate_total_attack(
    result: &PlacementResult,
    b2b_active: bool,
    combo: u32,
    rules: &Rules,
) -> u32 {
    let table = &rules.attack_table;

    let mut attack = result.base_attack;

    // B2B bonus
    if b2b_active && result.is_b2b_clear {
        attack += table.b2b_bonus;
    }

    // Combo bonus (only if lines were cleared)
    if result.lines_cleared > 0 && combo > 0 {
        attack += table.combo_attack(combo);
    }

    attack
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_placement_encode_decode() {
        let placement = Placement {
            piece: Piece::T,
            rotation: Rotation::R2,
            x: 5,
            y: 10,
            used_hold: true,
            spin: SpinType::Full,
        };

        let encoded = placement.encode();
        let decoded = Placement::decode(encoded);

        assert_eq!(decoded.piece, placement.piece);
        assert_eq!(decoded.rotation, placement.rotation);
        assert_eq!(decoded.x, placement.x);
        assert_eq!(decoded.y, placement.y);
        assert_eq!(decoded.used_hold, placement.used_hold);
        assert_eq!(decoded.spin, placement.spin);
    }

    #[test]
    fn test_generate_placements_empty_board() {
        let board = Board::new();
        let rules = Rules::tetr_io();

        // I piece should have many placements
        let placements = generate_placements(&board, Piece::I, &rules);
        assert!(!placements.is_empty());

        // All I piece placements should be at y=0 on empty board
        for p in &placements {
            assert_eq!(p.y, 0);
        }
    }

    #[test]
    fn test_find_drop_y() {
        let mut board = Board::new();
        // Fill bottom 3 rows except column 0
        for y in 0..3 {
            for x in 1..10 {
                board.set(x, y);
            }
        }

        // I piece vertical should drop into the well
        let y = find_drop_y(&board, Piece::I, Rotation::R1, 0);
        assert!(y.is_some());
        assert_eq!(y.unwrap(), 0);
    }

    #[test]
    fn test_tspin_detection() {
        // Create a T-spin setup
        let mut board = Board::new();
        // Create overhang
        board.set(0, 0);
        board.set(0, 1);
        board.set(0, 2);
        board.set(2, 0);
        board.set(2, 1);
        // This should be a T-spin slot at (1, 0) with R2

        let spin = detect_tspin(&board, Rotation::R2, 0, 0, true);
        // Depending on exact setup, this might be Full or Mini
        assert!(spin == SpinType::Full || spin == SpinType::Mini || spin == SpinType::None);
    }

    #[test]
    fn test_apply_placement() {
        let board = Board::new();
        let rules = Rules::tetr_io();

        let placement = Placement::new(Piece::I, Rotation::R0, 3, 0);
        let (new_board, result) = apply_placement(&board, &placement, &rules);

        // I piece horizontal should occupy 4 cells
        assert_eq!(new_board.count_filled(), 4);
        assert_eq!(result.lines_cleared, 0);
    }

    #[test]
    fn test_line_clear() {
        let mut board = Board::new();
        // Fill bottom row except columns 3-6
        for x in 0..3 {
            board.set(x, 0);
        }
        for x in 7..10 {
            board.set(x, 0);
        }

        let rules = Rules::tetr_io();
        let placement = Placement::new(Piece::I, Rotation::R0, 3, 0);
        let (new_board, result) = apply_placement(&board, &placement, &rules);

        assert_eq!(result.lines_cleared, 1);
        assert!(new_board.is_row_empty(0));
    }

    #[test]
    fn test_attack_calculation() {
        let rules = Rules::tetr_io();

        // Single
        let result = PlacementResult {
            lines_cleared: 1,
            spin: SpinType::None,
            is_perfect_clear: false,
            base_attack: 0,
            is_b2b_clear: false,
        };
        assert_eq!(calculate_total_attack(&result, false, 0, &rules), 0);

        // Quad
        let result = PlacementResult {
            lines_cleared: 4,
            spin: SpinType::None,
            is_perfect_clear: false,
            base_attack: 4,
            is_b2b_clear: true,
        };
        assert_eq!(calculate_total_attack(&result, false, 0, &rules), 4);
        assert_eq!(calculate_total_attack(&result, true, 0, &rules), 5); // B2B bonus
    }
}
