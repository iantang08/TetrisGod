//! Piece randomizer implementations.
//!
//! Provides different randomization strategies for piece generation,
//! with 7-bag being the standard guideline randomizer.

use crate::pieces::Piece;
use crate::rules::RandomizerType;
use rand::prelude::*;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

/// Trait for piece randomizers
pub trait Randomizer {
    /// Get the next piece
    fn next(&mut self) -> Piece;

    /// Peek at upcoming pieces without consuming them
    fn peek(&self, count: usize) -> Vec<Piece>;

    /// Reset the randomizer with a new seed
    fn reset(&mut self, seed: u64);
}

/// 7-bag randomizer (standard guideline)
///
/// Generates pieces by shuffling all 7 pieces, then dealing them out.
/// Ensures each piece appears exactly once per 7 pieces.
#[derive(Clone, Debug)]
pub struct SevenBagRandomizer {
    rng: Xoshiro256PlusPlus,
    bag: Vec<Piece>,
    index: usize,
    next_bag: Vec<Piece>,
}

impl SevenBagRandomizer {
    /// Create a new 7-bag randomizer with given seed
    pub fn new(seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let bag = Self::create_shuffled_bag(&mut rng);
        let next_bag = Self::create_shuffled_bag(&mut rng);

        Self {
            rng,
            bag,
            index: 0,
            next_bag,
        }
    }

    /// Create a shuffled bag of all 7 pieces
    fn create_shuffled_bag(rng: &mut Xoshiro256PlusPlus) -> Vec<Piece> {
        let mut bag: Vec<Piece> = Piece::ALL.to_vec();
        bag.shuffle(rng);
        bag
    }

    /// Refill the current bag from next_bag and generate a new next_bag
    fn refill(&mut self) {
        std::mem::swap(&mut self.bag, &mut self.next_bag);
        self.next_bag = Self::create_shuffled_bag(&mut self.rng);
        self.index = 0;
    }
}

impl Randomizer for SevenBagRandomizer {
    fn next(&mut self) -> Piece {
        if self.index >= self.bag.len() {
            self.refill();
        }
        let piece = self.bag[self.index];
        self.index += 1;
        piece
    }

    fn peek(&self, count: usize) -> Vec<Piece> {
        let mut result = Vec::with_capacity(count);
        let mut idx = self.index;

        // First, get from current bag
        while result.len() < count && idx < self.bag.len() {
            result.push(self.bag[idx]);
            idx += 1;
        }

        // Then from next bag if needed
        idx = 0;
        while result.len() < count && idx < self.next_bag.len() {
            result.push(self.next_bag[idx]);
            idx += 1;
        }

        result
    }

    fn reset(&mut self, seed: u64) {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        self.bag = Self::create_shuffled_bag(&mut self.rng);
        self.next_bag = Self::create_shuffled_bag(&mut self.rng);
        self.index = 0;
    }
}

/// 14-bag randomizer (two complete sets)
#[derive(Clone, Debug)]
pub struct FourteenBagRandomizer {
    rng: Xoshiro256PlusPlus,
    bag: Vec<Piece>,
    index: usize,
}

impl FourteenBagRandomizer {
    pub fn new(seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let bag = Self::create_shuffled_bag(&mut rng);

        Self { rng, bag, index: 0 }
    }

    fn create_shuffled_bag(rng: &mut Xoshiro256PlusPlus) -> Vec<Piece> {
        let mut bag: Vec<Piece> = Piece::ALL.iter().chain(Piece::ALL.iter()).copied().collect();
        bag.shuffle(rng);
        bag
    }
}

impl Randomizer for FourteenBagRandomizer {
    fn next(&mut self) -> Piece {
        if self.index >= self.bag.len() {
            self.bag = Self::create_shuffled_bag(&mut self.rng);
            self.index = 0;
        }
        let piece = self.bag[self.index];
        self.index += 1;
        piece
    }

    fn peek(&self, count: usize) -> Vec<Piece> {
        let mut result = Vec::with_capacity(count);

        for i in 0..count {
            let idx = self.index + i;
            if idx < self.bag.len() {
                result.push(self.bag[idx]);
            }
        }

        result
    }

    fn reset(&mut self, seed: u64) {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        self.bag = Self::create_shuffled_bag(&mut self.rng);
        self.index = 0;
    }
}

/// Pure random (no bag system)
#[derive(Clone, Debug)]
pub struct PureRandomizer {
    rng: Xoshiro256PlusPlus,
    lookahead: Vec<Piece>,
}

impl PureRandomizer {
    pub fn new(seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let lookahead: Vec<Piece> = (0..16).map(|_| Self::random_piece(&mut rng)).collect();

        Self { rng, lookahead }
    }

    fn random_piece(rng: &mut Xoshiro256PlusPlus) -> Piece {
        Piece::ALL[rng.gen_range(0..7)]
    }
}

impl Randomizer for PureRandomizer {
    fn next(&mut self) -> Piece {
        let piece = self.lookahead.remove(0);
        self.lookahead.push(Self::random_piece(&mut self.rng));
        piece
    }

    fn peek(&self, count: usize) -> Vec<Piece> {
        self.lookahead[..count.min(self.lookahead.len())].to_vec()
    }

    fn reset(&mut self, seed: u64) {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        self.lookahead = (0..16).map(|_| Self::random_piece(&mut self.rng)).collect();
    }
}

/// Piece queue that wraps a randomizer and provides queue functionality
#[derive(Clone, Debug)]
pub struct PieceQueue {
    /// Internal randomizer
    randomizer_type: RandomizerType,
    /// Generated queue
    queue: Vec<Piece>,
    /// Queue length to maintain
    queue_length: usize,
    /// Current seed
    seed: u64,
    /// Bag state for 7-bag
    bag_state: SevenBagRandomizer,
}

impl PieceQueue {
    /// Create a new piece queue
    pub fn new(randomizer_type: RandomizerType, queue_length: usize, seed: u64) -> Self {
        let mut bag_state = SevenBagRandomizer::new(seed);

        // Pre-fill queue
        let queue: Vec<Piece> = (0..queue_length + 10)
            .map(|_| bag_state.next())
            .collect();

        Self {
            randomizer_type,
            queue,
            queue_length,
            seed,
            bag_state,
        }
    }

    /// Get the next piece and advance the queue
    pub fn pop(&mut self) -> Piece {
        let piece = self.queue.remove(0);
        self.queue.push(self.bag_state.next());
        piece
    }

    /// Peek at the queue without consuming
    pub fn peek(&self, count: usize) -> &[Piece] {
        &self.queue[..count.min(self.queue.len())]
    }

    /// Get current piece (first in queue)
    pub fn current(&self) -> Piece {
        self.queue[0]
    }

    /// Get the full visible queue
    pub fn visible(&self) -> &[Piece] {
        &self.queue[..self.queue_length.min(self.queue.len())]
    }

    /// Get queue length
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Check if queue is empty
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Reset the queue with a new seed
    pub fn reset(&mut self, seed: u64) {
        self.seed = seed;
        self.bag_state.reset(seed);
        self.queue.clear();
        for _ in 0..self.queue_length + 10 {
            self.queue.push(self.bag_state.next());
        }
    }

    /// Clone but with pieces already extracted
    pub fn clone_at_offset(&self, offset: usize) -> Self {
        let mut new_queue = self.clone();
        for _ in 0..offset {
            new_queue.pop();
        }
        new_queue
    }
}

/// Serialize/Deserialize support for piece queue
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PieceQueueState {
    pub randomizer_type: RandomizerType,
    pub queue: Vec<Piece>,
    pub queue_length: usize,
    pub seed: u64,
}

impl From<&PieceQueue> for PieceQueueState {
    fn from(queue: &PieceQueue) -> Self {
        Self {
            randomizer_type: queue.randomizer_type,
            queue: queue.queue.clone(),
            queue_length: queue.queue_length,
            seed: queue.seed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_seven_bag_completeness() {
        let mut rng = SevenBagRandomizer::new(12345);

        // Get 7 pieces and verify all are unique
        let mut pieces: HashSet<Piece> = HashSet::new();
        for _ in 0..7 {
            pieces.insert(rng.next());
        }
        assert_eq!(pieces.len(), 7);

        // Get another 7 and verify
        pieces.clear();
        for _ in 0..7 {
            pieces.insert(rng.next());
        }
        assert_eq!(pieces.len(), 7);
    }

    #[test]
    fn test_seven_bag_deterministic() {
        let mut rng1 = SevenBagRandomizer::new(42);
        let mut rng2 = SevenBagRandomizer::new(42);

        for _ in 0..100 {
            assert_eq!(rng1.next(), rng2.next());
        }
    }

    #[test]
    fn test_peek() {
        let mut rng = SevenBagRandomizer::new(42);

        let peeked = rng.peek(5);
        assert_eq!(peeked.len(), 5);

        // Verify peek matches next
        for &p in &peeked {
            assert_eq!(rng.next(), p);
        }
    }

    #[test]
    fn test_piece_queue() {
        let mut queue = PieceQueue::new(RandomizerType::SevenBag, 5, 42);

        assert!(!queue.is_empty());
        assert!(queue.len() >= 5);

        let first = queue.current();
        let popped = queue.pop();
        assert_eq!(first, popped);

        // Queue should still have pieces
        assert!(!queue.is_empty());
    }

    #[test]
    fn test_reset() {
        let mut queue1 = PieceQueue::new(RandomizerType::SevenBag, 5, 42);
        let mut queue2 = PieceQueue::new(RandomizerType::SevenBag, 5, 42);

        // Pop some pieces from queue1
        for _ in 0..10 {
            queue1.pop();
        }

        // Reset queue1
        queue1.reset(42);

        // Now they should match
        for _ in 0..20 {
            assert_eq!(queue1.pop(), queue2.pop());
        }
    }
}
