//! Bitboard representation for Tetris board state.
//!
//! Each row is represented as a u16 where bits 0-9 represent columns.
//! This allows for fast collision detection and line clearing operations.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Board width in cells
pub const WIDTH: usize = 10;

/// Total board height including buffer rows above visible area
pub const HEIGHT: usize = 40;

/// Visible board height
pub const VISIBLE_HEIGHT: usize = 20;

/// Buffer rows above visible area
pub const BUFFER_HEIGHT: usize = 20;

/// Bitmask for a full row (10 bits set)
pub const FULL_ROW: u16 = 0b1111111111;

/// Tetris board using bitboard representation.
///
/// Each row is a u16 where bit i represents column i.
/// Row 0 is the bottom of the board.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Board {
    /// Row data, indexed from bottom (0) to top (HEIGHT-1)
    pub rows: [u16; HEIGHT],
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    /// Create a new empty board
    #[inline]
    pub const fn new() -> Self {
        Self { rows: [0; HEIGHT] }
    }

    /// Check if a cell is occupied
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        debug_assert!(x < WIDTH);
        debug_assert!(y < HEIGHT);
        (self.rows[y] >> x) & 1 == 1
    }

    /// Set a cell as occupied
    #[inline]
    pub fn set(&mut self, x: usize, y: usize) {
        debug_assert!(x < WIDTH);
        debug_assert!(y < HEIGHT);
        self.rows[y] |= 1 << x;
    }

    /// Clear a cell
    #[inline]
    pub fn clear_cell(&mut self, x: usize, y: usize) {
        debug_assert!(x < WIDTH);
        debug_assert!(y < HEIGHT);
        self.rows[y] &= !(1 << x);
    }

    /// Check if a row is completely filled
    #[inline]
    pub fn is_row_full(&self, y: usize) -> bool {
        self.rows[y] == FULL_ROW
    }

    /// Check if a row is completely empty
    #[inline]
    pub fn is_row_empty(&self, y: usize) -> bool {
        self.rows[y] == 0
    }

    /// Check if the board is completely empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.iter().all(|&row| row == 0)
    }

    /// Check collision with piece masks at position (x, y)
    ///
    /// # Arguments
    /// * `masks` - Slice of row masks for the piece (bottom to top)
    /// * `x` - X position (can be negative for pieces extending left)
    /// * `y` - Y position of bottom of piece
    ///
    /// # Returns
    /// true if collision detected
    #[inline]
    pub fn collides(&self, masks: &[u16], x: i32, y: i32) -> bool {
        for (i, &mask) in masks.iter().enumerate() {
            if mask == 0 {
                continue;
            }

            let row_y = y + i as i32;

            // Below floor
            if row_y < 0 {
                return true;
            }

            // Above ceiling - collision only if piece has blocks there
            if row_y >= HEIGHT as i32 {
                return true;
            }

            // Shift mask and check bounds
            let shifted_mask = if x >= 0 {
                // Check if piece extends beyond right edge
                if x > 0 && (mask >> (WIDTH as i32 - x)) != 0 {
                    return true;
                }
                mask << x
            } else {
                // Check if piece extends beyond left edge
                if (mask & ((1 << (-x)) - 1)) != 0 {
                    return true;
                }
                mask >> (-x)
            };

            // Check collision with existing blocks
            if self.rows[row_y as usize] & shifted_mask != 0 {
                return true;
            }
        }
        false
    }

    /// Place piece masks at position, modifying the board
    ///
    /// Assumes no collision (caller should verify first)
    #[inline]
    pub fn place(&mut self, masks: &[u16], x: i32, y: i32) {
        for (i, &mask) in masks.iter().enumerate() {
            if mask == 0 {
                continue;
            }

            let row_y = (y + i as i32) as usize;
            if row_y >= HEIGHT {
                continue;
            }

            let shifted_mask = if x >= 0 {
                mask << x
            } else {
                mask >> (-x)
            };

            self.rows[row_y] |= shifted_mask;
        }
    }

    /// Clear all full lines and compact the board
    ///
    /// Returns the number of lines cleared
    pub fn clear_lines(&mut self) -> u32 {
        let mut cleared = 0u32;
        let mut write_y = 0usize;

        for read_y in 0..HEIGHT {
            if self.is_row_full(read_y) {
                cleared += 1;
            } else {
                if write_y != read_y {
                    self.rows[write_y] = self.rows[read_y];
                }
                write_y += 1;
            }
        }

        // Fill remaining rows with empty
        for y in write_y..HEIGHT {
            self.rows[y] = 0;
        }

        cleared
    }

    /// Add garbage lines from the bottom
    ///
    /// # Arguments
    /// * `lines` - Number of garbage lines to add
    /// * `hole_column` - Column index for the garbage hole (0-9)
    ///
    /// # Returns
    /// true if blocks were pushed above the ceiling (game over)
    pub fn add_garbage(&mut self, lines: u32, hole_column: usize) -> bool {
        debug_assert!(hole_column < WIDTH);

        let garbage_row = FULL_ROW ^ (1 << hole_column);
        let lines = lines as usize;

        // Check if any blocks will be pushed above ceiling
        let topped_out = self.rows[HEIGHT - lines..].iter().any(|&r| r != 0);

        // Shift everything up
        for y in (lines..HEIGHT).rev() {
            self.rows[y] = self.rows[y - lines];
        }

        // Insert garbage at bottom
        for y in 0..lines {
            self.rows[y] = garbage_row;
        }

        topped_out
    }

    /// Check if any blocks exist above the visible area
    #[inline]
    pub fn is_topped_out(&self) -> bool {
        for y in VISIBLE_HEIGHT..HEIGHT {
            if self.rows[y] != 0 {
                return true;
            }
        }
        false
    }

    /// Count total filled cells on the board
    pub fn count_filled(&self) -> u32 {
        self.rows.iter().map(|r| r.count_ones()).sum()
    }

    /// Get the height of each column (0-indexed from bottom)
    pub fn column_heights(&self) -> [u8; WIDTH] {
        let mut heights = [0u8; WIDTH];

        for x in 0..WIDTH {
            for y in (0..HEIGHT).rev() {
                if self.get(x, y) {
                    heights[x] = (y + 1) as u8;
                    break;
                }
            }
        }

        heights
    }

    /// Get the maximum column height
    pub fn max_height(&self) -> u8 {
        *self.column_heights().iter().max().unwrap_or(&0)
    }

    /// Count holes (empty cells with filled cells above)
    pub fn count_holes(&self) -> u32 {
        let mut holes = 0u32;
        let heights = self.column_heights();

        for x in 0..WIDTH {
            let h = heights[x] as usize;
            for y in 0..h {
                if !self.get(x, y) {
                    holes += 1;
                }
            }
        }

        holes
    }

    /// Count covered cells (depth-weighted holes)
    pub fn count_covered_cells(&self) -> u32 {
        let mut covered = 0u32;
        let heights = self.column_heights();

        for x in 0..WIDTH {
            let h = heights[x] as usize;
            let mut depth = 0u32;
            for y in (0..h).rev() {
                if self.get(x, y) {
                    depth = 0;
                } else {
                    depth += 1;
                    covered += depth;
                }
            }
        }

        covered
    }

    /// Calculate bumpiness (sum of absolute height differences between adjacent columns)
    pub fn bumpiness(&self) -> u32 {
        let heights = self.column_heights();
        let mut bump = 0u32;

        for i in 0..(WIDTH - 1) {
            bump += (heights[i] as i32 - heights[i + 1] as i32).unsigned_abs();
        }

        bump
    }

    /// Count row transitions (filled/empty transitions within rows)
    pub fn row_transitions(&self) -> u32 {
        let mut transitions = 0u32;

        for y in 0..VISIBLE_HEIGHT {
            let row = self.rows[y];
            // Count transitions within the row
            // Also count transitions with walls (bit -1 and bit 10 are considered filled)
            let with_walls = row | 0b10000000000 | 0; // Right wall
            let shifted = (row << 1) | 1; // Left wall
            transitions += (with_walls ^ shifted).count_ones();
        }

        transitions
    }

    /// Count column transitions (filled/empty transitions within columns)
    pub fn col_transitions(&self) -> u32 {
        let mut transitions = 0u32;

        for x in 0..WIDTH {
            let mask = 1u16 << x;
            let mut prev_filled = true; // Floor is considered filled

            for y in 0..VISIBLE_HEIGHT {
                let filled = (self.rows[y] & mask) != 0;
                if filled != prev_filled {
                    transitions += 1;
                }
                prev_filled = filled;
            }

            // Transition to ceiling (considered empty)
            if prev_filled {
                transitions += 1;
            }
        }

        transitions
    }

    /// Find wells (single-column gaps) and return total well depth
    pub fn well_depth(&self) -> u32 {
        let heights = self.column_heights();
        let mut total_depth = 0u32;

        for x in 0..WIDTH {
            let left_height = if x == 0 { HEIGHT as u8 } else { heights[x - 1] };
            let right_height = if x == WIDTH - 1 {
                HEIGHT as u8
            } else {
                heights[x + 1]
            };
            let min_neighbor = left_height.min(right_height);

            if heights[x] < min_neighbor {
                total_depth += (min_neighbor - heights[x]) as u32;
            }
        }

        total_depth
    }

    /// Check if there are unreachable cells (for PC detection pruning)
    pub fn has_unreachable_cells(&self) -> bool {
        // A cell is unreachable if it's empty but completely enclosed
        // This is a simplified check - full reachability analysis is more complex
        let heights = self.column_heights();

        for x in 0..WIDTH {
            let h = heights[x] as usize;
            for y in 0..h {
                if !self.get(x, y) {
                    // Check if this hole is completely covered
                    let mut covered = true;
                    for check_y in (y + 1)..h {
                        if !self.get(x, check_y) {
                            covered = false;
                            break;
                        }
                    }
                    // If there's a solid column above an empty cell, it might be unreachable
                    // This is a heuristic - actual reachability depends on piece placement
                    if covered && (h - y) > 4 {
                        return true;
                    }
                }
            }
        }

        false
    }

    /// Get aggregate height (sum of all column heights)
    pub fn aggregate_height(&self) -> u32 {
        self.column_heights().iter().map(|&h| h as u32).sum()
    }

    /// Create board from string representation (for testing)
    ///
    /// Format: Each line is a row (top to bottom), '.' is empty, 'X' is filled
    pub fn from_string(s: &str) -> Self {
        let mut board = Self::new();
        let lines: Vec<&str> = s.lines().filter(|l| !l.is_empty()).collect();

        for (i, line) in lines.iter().rev().enumerate() {
            if i >= HEIGHT {
                break;
            }
            for (j, c) in line.chars().enumerate() {
                if j >= WIDTH {
                    break;
                }
                if c == 'X' || c == '#' || c == '*' {
                    board.set(j, i);
                }
            }
        }

        board
    }
}

impl fmt::Debug for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Board {{")?;
        for y in (0..VISIBLE_HEIGHT).rev() {
            write!(f, "  ")?;
            for x in 0..WIDTH {
                write!(f, "{}", if self.get(x, y) { '#' } else { '.' })?;
            }
            writeln!(f)?;
        }
        write!(f, "}}")
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for y in (0..VISIBLE_HEIGHT).rev() {
            write!(f, "|")?;
            for x in 0..WIDTH {
                write!(f, "{}", if self.get(x, y) { '#' } else { ' ' })?;
            }
            writeln!(f, "|")?;
        }
        writeln!(f, "+----------+")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_board_is_empty() {
        let board = Board::new();
        assert!(board.is_empty());
        assert_eq!(board.count_filled(), 0);
    }

    #[test]
    fn test_set_and_get() {
        let mut board = Board::new();
        board.set(5, 10);
        assert!(board.get(5, 10));
        assert!(!board.get(4, 10));
        assert!(!board.get(5, 9));
    }

    #[test]
    fn test_line_clear() {
        let mut board = Board::new();
        // Fill bottom row completely
        board.rows[0] = FULL_ROW;
        // Add some blocks in row 1
        board.set(0, 1);
        board.set(5, 1);

        let cleared = board.clear_lines();
        assert_eq!(cleared, 1);

        // Row 1 should now be at row 0
        assert!(board.get(0, 0));
        assert!(board.get(5, 0));
        assert!(board.is_row_empty(1));
    }

    #[test]
    fn test_garbage() {
        let mut board = Board::new();
        board.set(5, 0);

        let topped = board.add_garbage(2, 3);
        assert!(!topped);

        // Original block should be shifted up
        assert!(board.get(5, 2));

        // Garbage should have hole at column 3
        assert!(!board.get(3, 0));
        assert!(!board.get(3, 1));

        // Rest of garbage should be filled
        assert!(board.get(0, 0));
        assert!(board.get(9, 0));
    }

    #[test]
    fn test_collision() {
        let mut board = Board::new();
        board.rows[0] = FULL_ROW;

        // I-piece horizontal mask
        let masks = [0b1111u16];

        // Should collide with filled row
        assert!(board.collides(&masks, 0, 0));

        // Should not collide above filled row
        assert!(!board.collides(&masks, 0, 1));

        // Should collide with floor
        assert!(board.collides(&masks, 0, -1));

        // Should collide with right wall
        assert!(board.collides(&masks, 7, 1)); // Would extend to column 10
    }

    #[test]
    fn test_column_heights() {
        let mut board = Board::new();
        board.set(0, 5);
        board.set(5, 10);
        board.set(9, 0);

        let heights = board.column_heights();
        assert_eq!(heights[0], 6);
        assert_eq!(heights[5], 11);
        assert_eq!(heights[9], 1);
        assert_eq!(heights[3], 0);
    }

    #[test]
    fn test_holes() {
        let mut board = Board::new();
        // Create a hole
        board.set(0, 1);
        board.set(0, 2);
        // Cell (0, 0) is now a hole

        assert_eq!(board.count_holes(), 1);
    }

    #[test]
    fn test_from_string() {
        let s = "
..........
..........
XXXX..XXXX
XXXXXXXXXX
";
        let board = Board::from_string(s);
        assert!(board.is_row_full(0));
        assert!(!board.is_row_full(1));
        assert!(!board.get(4, 1));
        assert!(!board.get(5, 1));
    }
}
