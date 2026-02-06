//! Tetromino piece definitions with SRS rotation system.
//!
//! All pieces are defined with their rotation states and wall kick data
//! according to the Super Rotation System (SRS) guideline.

use serde::{Deserialize, Serialize};

/// The seven standard tetromino pieces
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[repr(u8)]
pub enum Piece {
    I = 0,
    O = 1,
    T = 2,
    S = 3,
    Z = 4,
    J = 5,
    L = 6,
}

impl Piece {
    /// All piece types in standard order
    pub const ALL: [Piece; 7] = [
        Piece::I,
        Piece::O,
        Piece::T,
        Piece::S,
        Piece::Z,
        Piece::J,
        Piece::L,
    ];

    /// Get piece from index (0-6)
    #[inline]
    pub fn from_index(idx: usize) -> Option<Piece> {
        match idx {
            0 => Some(Piece::I),
            1 => Some(Piece::O),
            2 => Some(Piece::T),
            3 => Some(Piece::S),
            4 => Some(Piece::Z),
            5 => Some(Piece::J),
            6 => Some(Piece::L),
            _ => None,
        }
    }

    /// Get index from piece (0-6)
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    /// Get the character representation
    pub fn char(self) -> char {
        match self {
            Piece::I => 'I',
            Piece::O => 'O',
            Piece::T => 'T',
            Piece::S => 'S',
            Piece::Z => 'Z',
            Piece::J => 'J',
            Piece::L => 'L',
        }
    }

    /// Parse from character
    pub fn from_char(c: char) -> Option<Piece> {
        match c.to_ascii_uppercase() {
            'I' => Some(Piece::I),
            'O' => Some(Piece::O),
            'T' => Some(Piece::T),
            'S' => Some(Piece::S),
            'Z' => Some(Piece::Z),
            'J' => Some(Piece::J),
            'L' => Some(Piece::L),
            _ => None,
        }
    }
}

/// Rotation states (SRS standard)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum Rotation {
    #[default]
    R0 = 0, // Spawn state
    R1 = 1, // Clockwise from spawn (90° CW)
    R2 = 2, // 180° from spawn
    R3 = 3, // Counter-clockwise from spawn (90° CCW / 270° CW)
}

impl Rotation {
    /// All rotation states
    pub const ALL: [Rotation; 4] = [Rotation::R0, Rotation::R1, Rotation::R2, Rotation::R3];

    /// Rotate clockwise
    #[inline]
    pub fn cw(self) -> Rotation {
        match self {
            Rotation::R0 => Rotation::R1,
            Rotation::R1 => Rotation::R2,
            Rotation::R2 => Rotation::R3,
            Rotation::R3 => Rotation::R0,
        }
    }

    /// Rotate counter-clockwise
    #[inline]
    pub fn ccw(self) -> Rotation {
        match self {
            Rotation::R0 => Rotation::R3,
            Rotation::R1 => Rotation::R0,
            Rotation::R2 => Rotation::R1,
            Rotation::R3 => Rotation::R2,
        }
    }

    /// Rotate 180°
    #[inline]
    pub fn flip(self) -> Rotation {
        match self {
            Rotation::R0 => Rotation::R2,
            Rotation::R1 => Rotation::R3,
            Rotation::R2 => Rotation::R0,
            Rotation::R3 => Rotation::R1,
        }
    }

    /// Get index (0-3)
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    /// From index
    #[inline]
    pub fn from_index(idx: usize) -> Option<Rotation> {
        match idx {
            0 => Some(Rotation::R0),
            1 => Some(Rotation::R1),
            2 => Some(Rotation::R2),
            3 => Some(Rotation::R3),
            _ => None,
        }
    }
}

/// Shape data for a piece in a specific rotation
#[derive(Clone, Copy, Debug)]
pub struct PieceShape {
    /// Row masks from bottom to top (up to 4 rows)
    /// Each mask represents which columns are occupied in that row
    pub masks: [u16; 4],
    /// Number of rows this shape occupies
    pub height: u8,
    /// Width of bounding box
    pub width: u8,
    /// Spawn X offset (to center piece)
    pub spawn_x: i8,
    /// Spawn Y offset
    pub spawn_y: i8,
}

impl PieceShape {
    /// Get the masks as a slice (only occupied rows)
    #[inline]
    pub fn masks_slice(&self) -> &[u16] {
        &self.masks[..self.height as usize]
    }
}

/// Get the shape data for a piece and rotation
#[inline]
pub fn get_shape(piece: Piece, rotation: Rotation) -> &'static PieceShape {
    &PIECE_SHAPES[piece.index()][rotation.index()]
}

/// All piece shapes indexed by [piece][rotation]
pub static PIECE_SHAPES: [[PieceShape; 4]; 7] = [
    // I piece
    [
        // R0: ....
        //     XXXX
        //     ....
        //     ....
        PieceShape {
            masks: [0b1111, 0, 0, 0],
            height: 1,
            width: 4,
            spawn_x: 3,
            spawn_y: 20,
        },
        // R1: ..X.
        //     ..X.
        //     ..X.
        //     ..X.
        PieceShape {
            masks: [0b1, 0b1, 0b1, 0b1],
            height: 4,
            width: 1,
            spawn_x: 5,
            spawn_y: 18,
        },
        // R2: ....
        //     ....
        //     XXXX
        //     ....
        PieceShape {
            masks: [0b1111, 0, 0, 0],
            height: 1,
            width: 4,
            spawn_x: 3,
            spawn_y: 19,
        },
        // R3: .X..
        //     .X..
        //     .X..
        //     .X..
        PieceShape {
            masks: [0b1, 0b1, 0b1, 0b1],
            height: 4,
            width: 1,
            spawn_x: 4,
            spawn_y: 18,
        },
    ],
    // O piece (no actual rotation change)
    [
        // R0: XX
        //     XX
        PieceShape {
            masks: [0b11, 0b11, 0, 0],
            height: 2,
            width: 2,
            spawn_x: 4,
            spawn_y: 20,
        },
        // R1: same
        PieceShape {
            masks: [0b11, 0b11, 0, 0],
            height: 2,
            width: 2,
            spawn_x: 4,
            spawn_y: 20,
        },
        // R2: same
        PieceShape {
            masks: [0b11, 0b11, 0, 0],
            height: 2,
            width: 2,
            spawn_x: 4,
            spawn_y: 20,
        },
        // R3: same
        PieceShape {
            masks: [0b11, 0b11, 0, 0],
            height: 2,
            width: 2,
            spawn_x: 4,
            spawn_y: 20,
        },
    ],
    // T piece
    [
        // R0: .X.
        //     XXX
        PieceShape {
            masks: [0b111, 0b010, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 20,
        },
        // R1: X.
        //     XX
        //     X.
        PieceShape {
            masks: [0b01, 0b11, 0b01, 0],
            height: 3,
            width: 2,
            spawn_x: 4,
            spawn_y: 19,
        },
        // R2: XXX
        //     .X.
        PieceShape {
            masks: [0b010, 0b111, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 19,
        },
        // R3: .X
        //     XX
        //     .X
        PieceShape {
            masks: [0b10, 0b11, 0b10, 0],
            height: 3,
            width: 2,
            spawn_x: 3,
            spawn_y: 19,
        },
    ],
    // S piece
    [
        // R0: .XX
        //     XX.
        PieceShape {
            masks: [0b011, 0b110, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 20,
        },
        // R1: X.
        //     XX
        //     .X
        PieceShape {
            masks: [0b10, 0b11, 0b01, 0],
            height: 3,
            width: 2,
            spawn_x: 4,
            spawn_y: 19,
        },
        // R2: .XX
        //     XX.
        PieceShape {
            masks: [0b011, 0b110, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 19,
        },
        // R3: X.
        //     XX
        //     .X
        PieceShape {
            masks: [0b10, 0b11, 0b01, 0],
            height: 3,
            width: 2,
            spawn_x: 3,
            spawn_y: 19,
        },
    ],
    // Z piece
    [
        // R0: XX.
        //     .XX
        PieceShape {
            masks: [0b110, 0b011, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 20,
        },
        // R1: .X
        //     XX
        //     X.
        PieceShape {
            masks: [0b01, 0b11, 0b10, 0],
            height: 3,
            width: 2,
            spawn_x: 4,
            spawn_y: 19,
        },
        // R2: XX.
        //     .XX
        PieceShape {
            masks: [0b110, 0b011, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 19,
        },
        // R3: .X
        //     XX
        //     X.
        PieceShape {
            masks: [0b01, 0b11, 0b10, 0],
            height: 3,
            width: 2,
            spawn_x: 3,
            spawn_y: 19,
        },
    ],
    // J piece
    [
        // R0: X..
        //     XXX
        PieceShape {
            masks: [0b111, 0b001, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 20,
        },
        // R1: XX
        //     X.
        //     X.
        PieceShape {
            masks: [0b01, 0b01, 0b11, 0],
            height: 3,
            width: 2,
            spawn_x: 4,
            spawn_y: 19,
        },
        // R2: XXX
        //     ..X
        PieceShape {
            masks: [0b100, 0b111, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 19,
        },
        // R3: .X
        //     .X
        //     XX
        PieceShape {
            masks: [0b11, 0b10, 0b10, 0],
            height: 3,
            width: 2,
            spawn_x: 3,
            spawn_y: 19,
        },
    ],
    // L piece
    [
        // R0: ..X
        //     XXX
        PieceShape {
            masks: [0b111, 0b100, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 20,
        },
        // R1: X.
        //     X.
        //     XX
        PieceShape {
            masks: [0b11, 0b01, 0b01, 0],
            height: 3,
            width: 2,
            spawn_x: 4,
            spawn_y: 19,
        },
        // R2: XXX
        //     X..
        PieceShape {
            masks: [0b001, 0b111, 0, 0],
            height: 2,
            width: 3,
            spawn_x: 3,
            spawn_y: 19,
        },
        // R3: XX
        //     .X
        //     .X
        PieceShape {
            masks: [0b10, 0b10, 0b11, 0],
            height: 3,
            width: 2,
            spawn_x: 3,
            spawn_y: 19,
        },
    ],
];

/// SRS wall kick offsets
/// Format: kicks[from_rotation][to_rotation] = array of (dx, dy) offsets to try
pub type KickTable = [[[(i8, i8); 5]; 4]; 4];

/// Wall kick table for J, L, S, T, Z pieces
pub static JLSTZ_KICKS: KickTable = [
    // From R0
    [
        [(0, 0); 5],                                      // R0 -> R0 (no rotation)
        [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],    // R0 -> R1 (CW)
        [(0, 0); 5],                                      // R0 -> R2 (180)
        [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],       // R0 -> R3 (CCW)
    ],
    // From R1
    [
        [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],        // R1 -> R0 (CCW)
        [(0, 0); 5],                                      // R1 -> R1 (no rotation)
        [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],        // R1 -> R2 (CW)
        [(0, 0); 5],                                      // R1 -> R3 (180)
    ],
    // From R2
    [
        [(0, 0); 5],                                      // R2 -> R0 (180)
        [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],    // R2 -> R1 (CCW)
        [(0, 0); 5],                                      // R2 -> R2 (no rotation)
        [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],       // R2 -> R3 (CW)
    ],
    // From R3
    [
        [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],     // R3 -> R0 (CW)
        [(0, 0); 5],                                      // R3 -> R1 (180)
        [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],     // R3 -> R2 (CCW)
        [(0, 0); 5],                                      // R3 -> R3 (no rotation)
    ],
];

/// Wall kick table for I piece (different from other pieces)
pub static I_KICKS: KickTable = [
    // From R0
    [
        [(0, 0); 5],                                      // R0 -> R0
        [(0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)],      // R0 -> R1 (CW)
        [(0, 0); 5],                                      // R0 -> R2
        [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],      // R0 -> R3 (CCW)
    ],
    // From R1
    [
        [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],      // R1 -> R0 (CCW)
        [(0, 0); 5],                                      // R1 -> R1
        [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],      // R1 -> R2 (CW)
        [(0, 0); 5],                                      // R1 -> R3
    ],
    // From R2
    [
        [(0, 0); 5],                                      // R2 -> R0
        [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],      // R2 -> R1 (CCW)
        [(0, 0); 5],                                      // R2 -> R2
        [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],      // R2 -> R3 (CW)
    ],
    // From R3
    [
        [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],      // R3 -> R0 (CW)
        [(0, 0); 5],                                      // R3 -> R1
        [(0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)],      // R3 -> R2 (CCW)
        [(0, 0); 5],                                      // R3 -> R3
    ],
];

/// Get the appropriate kick table for a piece
#[inline]
pub fn get_kick_table(piece: Piece) -> &'static KickTable {
    match piece {
        Piece::I => &I_KICKS,
        Piece::O => &JLSTZ_KICKS, // O piece doesn't really need kicks
        _ => &JLSTZ_KICKS,
    }
}

/// Get kick offsets for a rotation
#[inline]
pub fn get_kicks(piece: Piece, from: Rotation, to: Rotation) -> &'static [(i8, i8); 5] {
    &get_kick_table(piece)[from.index()][to.index()]
}

/// T-Spin corner positions relative to T-piece center
/// Used for detecting T-Spins via the 3-corner rule
pub const T_CORNERS: [(i8, i8); 4] = [
    (-1, 1),  // Top-left
    (1, 1),   // Top-right
    (-1, -1), // Bottom-left
    (1, -1),  // Bottom-right
];

/// T-Spin front corners for each rotation (used for mini vs full detection)
/// Front corners are the two corners in the direction the T is pointing
pub const T_FRONT_CORNERS: [[usize; 2]; 4] = [
    [0, 1], // R0: pointing up -> top corners
    [1, 3], // R1: pointing right -> right corners
    [2, 3], // R2: pointing down -> bottom corners
    [0, 2], // R3: pointing left -> left corners
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_piece_from_index() {
        for (i, piece) in Piece::ALL.iter().enumerate() {
            assert_eq!(Piece::from_index(i), Some(*piece));
            assert_eq!(piece.index(), i);
        }
        assert_eq!(Piece::from_index(7), None);
    }

    #[test]
    fn test_rotation_cw_ccw() {
        assert_eq!(Rotation::R0.cw(), Rotation::R1);
        assert_eq!(Rotation::R1.cw(), Rotation::R2);
        assert_eq!(Rotation::R2.cw(), Rotation::R3);
        assert_eq!(Rotation::R3.cw(), Rotation::R0);

        assert_eq!(Rotation::R0.ccw(), Rotation::R3);
        assert_eq!(Rotation::R1.ccw(), Rotation::R0);
        assert_eq!(Rotation::R2.ccw(), Rotation::R1);
        assert_eq!(Rotation::R3.ccw(), Rotation::R2);
    }

    #[test]
    fn test_rotation_flip() {
        assert_eq!(Rotation::R0.flip(), Rotation::R2);
        assert_eq!(Rotation::R1.flip(), Rotation::R3);
        assert_eq!(Rotation::R2.flip(), Rotation::R0);
        assert_eq!(Rotation::R3.flip(), Rotation::R1);
    }

    #[test]
    fn test_i_piece_shapes() {
        let shape_r0 = get_shape(Piece::I, Rotation::R0);
        assert_eq!(shape_r0.width, 4);
        assert_eq!(shape_r0.height, 1);
        assert_eq!(shape_r0.masks[0], 0b1111);

        let shape_r1 = get_shape(Piece::I, Rotation::R1);
        assert_eq!(shape_r1.width, 1);
        assert_eq!(shape_r1.height, 4);
    }

    #[test]
    fn test_t_piece_shapes() {
        let shape = get_shape(Piece::T, Rotation::R0);
        assert_eq!(shape.width, 3);
        assert_eq!(shape.height, 2);
        assert_eq!(shape.masks[0], 0b111); // Bottom row: XXX
        assert_eq!(shape.masks[1], 0b010); // Top row: .X.
    }

    #[test]
    fn test_piece_char() {
        assert_eq!(Piece::I.char(), 'I');
        assert_eq!(Piece::T.char(), 'T');
        assert_eq!(Piece::from_char('t'), Some(Piece::T));
        assert_eq!(Piece::from_char('x'), None);
    }
}
