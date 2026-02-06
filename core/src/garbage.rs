//! Garbage system for versus Tetris.
//!
//! Handles incoming/outgoing attack, garbage timing, and cancellation.

use crate::board::Board;
use crate::rules::Rules;
use rand_xoshiro::Xoshiro256PlusPlus;
use rand::prelude::*;
use serde::{Deserialize, Serialize};

/// A single garbage line entry
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GarbageLine {
    /// Tick when this garbage arrives
    pub arrival_tick: u32,
    /// Number of lines
    pub amount: u32,
    /// Column for the hole (0-9)
    pub hole_column: u8,
}

/// An outgoing attack packet
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AttackPacket {
    /// Tick when this attack arrives at opponent
    pub arrival_tick: u32,
    /// Amount of attack
    pub amount: u32,
}

/// Garbage pipeline managing incoming and outgoing attacks
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GarbagePipeline {
    /// Incoming garbage queue
    incoming: Vec<GarbageLine>,
    /// Outgoing attack queue
    outgoing: Vec<AttackPacket>,
    /// Current game tick
    current_tick: u32,
    /// RNG seed for hole generation
    hole_seed: u64,
    /// Current hole RNG state
    #[serde(skip)]
    hole_rng: Option<Xoshiro256PlusPlus>,
    /// Last hole column (for messiness calculation)
    last_hole: u8,
    /// Messiness factor (0.0 = same hole, 1.0 = random)
    messiness: f32,
}

impl Default for GarbagePipeline {
    fn default() -> Self {
        Self::new(0, 0.0)
    }
}

impl GarbagePipeline {
    /// Create a new garbage pipeline
    pub fn new(seed: u64, messiness: f32) -> Self {
        Self {
            incoming: Vec::new(),
            outgoing: Vec::new(),
            current_tick: 0,
            hole_seed: seed,
            hole_rng: Some(Xoshiro256PlusPlus::seed_from_u64(seed)),
            last_hole: 0,
            messiness,
        }
    }

    /// Get current tick
    #[inline]
    pub fn current_tick(&self) -> u32 {
        self.current_tick
    }

    /// Advance the tick counter
    pub fn tick(&mut self) {
        self.current_tick += 1;
    }

    /// Advance by multiple ticks
    pub fn advance(&mut self, ticks: u32) {
        self.current_tick += ticks;
    }

    /// Process attack produced by a placement
    ///
    /// Returns the net outgoing attack after cancellation
    pub fn process_attack(&mut self, attack: u32, rules: &Rules) -> u32 {
        if attack == 0 {
            return 0;
        }

        let mut remaining = attack;

        // Cancel incoming garbage if enabled
        if rules.garbage.canceling {
            // Sort incoming by arrival time
            self.incoming.sort_by_key(|g| g.arrival_tick);

            // Cancel from earliest arriving garbage
            while remaining > 0 && !self.incoming.is_empty() {
                let first = &mut self.incoming[0];
                if first.amount <= remaining {
                    remaining -= first.amount;
                    self.incoming.remove(0);
                } else {
                    first.amount -= remaining;
                    remaining = 0;
                }
            }
        }

        // Remaining attack becomes outgoing
        if remaining > 0 {
            self.outgoing.push(AttackPacket {
                arrival_tick: self.current_tick + rules.garbage.delay_ticks,
                amount: remaining,
            });
        }

        remaining
    }

    /// Queue incoming garbage from opponent
    pub fn queue_incoming(&mut self, amount: u32, delay: u32) {
        if amount == 0 {
            return;
        }

        let hole = self.next_hole_column();
        self.incoming.push(GarbageLine {
            arrival_tick: self.current_tick + delay,
            amount,
            hole_column: hole,
        });
    }

    /// Queue multiple garbage lines with potentially different holes
    pub fn queue_incoming_lines(&mut self, lines: u32, delay: u32, change_per_line: bool) {
        if lines == 0 {
            return;
        }

        if change_per_line {
            for i in 0..lines {
                let hole = self.next_hole_column();
                self.incoming.push(GarbageLine {
                    arrival_tick: self.current_tick + delay,
                    amount: 1,
                    hole_column: hole,
                });
            }
        } else {
            let hole = self.next_hole_column();
            self.incoming.push(GarbageLine {
                arrival_tick: self.current_tick + delay,
                amount: lines,
                hole_column: hole,
            });
        }
    }

    /// Receive garbage that's due to arrive
    ///
    /// Returns true if topped out
    pub fn receive_due_garbage(&mut self, board: &mut Board, rules: &Rules) -> bool {
        let due: Vec<GarbageLine> = self
            .incoming
            .iter()
            .filter(|g| g.arrival_tick <= self.current_tick)
            .copied()
            .collect();

        self.incoming
            .retain(|g| g.arrival_tick > self.current_tick);

        let mut topped_out = false;
        let mut total_lines = 0u32;

        for garbage in due {
            let amount = garbage.amount.min(rules.garbage.cap - total_lines);
            if amount > 0 {
                if board.add_garbage(amount, garbage.hole_column as usize) {
                    topped_out = true;
                }
                total_lines += amount;
            }

            if total_lines >= rules.garbage.cap {
                // Re-queue excess garbage
                let excess = garbage.amount.saturating_sub(amount);
                if excess > 0 {
                    self.incoming.push(GarbageLine {
                        arrival_tick: self.current_tick + 1,
                        amount: excess,
                        hole_column: garbage.hole_column,
                    });
                }
                break;
            }
        }

        topped_out
    }

    /// Take outgoing attacks (to send to opponent)
    pub fn take_outgoing(&mut self) -> Vec<AttackPacket> {
        std::mem::take(&mut self.outgoing)
    }

    /// Sum of garbage arriving within next N ticks
    pub fn incoming_soon(&self, ticks: u32) -> u32 {
        self.incoming
            .iter()
            .filter(|g| g.arrival_tick <= self.current_tick + ticks)
            .map(|g| g.amount)
            .sum()
    }

    /// Total pending incoming garbage
    pub fn total_incoming(&self) -> u32 {
        self.incoming.iter().map(|g| g.amount).sum()
    }

    /// Total pending outgoing attack
    pub fn total_outgoing(&self) -> u32 {
        self.outgoing.iter().map(|a| a.amount).sum()
    }

    /// Get incoming garbage entries
    pub fn incoming(&self) -> &[GarbageLine] {
        &self.incoming
    }

    /// Get outgoing attack entries
    pub fn outgoing(&self) -> &[AttackPacket] {
        &self.outgoing
    }

    /// Check if there's incoming garbage
    #[inline]
    pub fn has_incoming(&self) -> bool {
        !self.incoming.is_empty()
    }

    /// Generate next hole column
    fn next_hole_column(&mut self) -> u8 {
        let rng = self.hole_rng.get_or_insert_with(|| {
            Xoshiro256PlusPlus::seed_from_u64(self.hole_seed)
        });

        if self.messiness <= 0.0 {
            // Always same hole
            return self.last_hole;
        }

        if self.messiness >= 1.0 || rng.gen::<f32>() < self.messiness {
            // Random hole
            self.last_hole = rng.gen_range(0..10);
        }
        // else: keep last_hole

        self.last_hole
    }

    /// Reset the pipeline
    pub fn reset(&mut self, seed: u64) {
        self.incoming.clear();
        self.outgoing.clear();
        self.current_tick = 0;
        self.hole_seed = seed;
        self.hole_rng = Some(Xoshiro256PlusPlus::seed_from_u64(seed));
        self.last_hole = 0;
    }

    /// Clone with a specific tick offset
    pub fn clone_at_tick(&self, tick: u32) -> Self {
        let mut clone = self.clone();
        clone.current_tick = tick;
        clone
    }
}

/// Simulate garbage exchange between two players
pub struct GarbageExchange {
    /// Player 0's pipeline
    pub p0: GarbagePipeline,
    /// Player 1's pipeline
    pub p1: GarbagePipeline,
    /// Global tick
    pub tick: u32,
}

impl GarbageExchange {
    /// Create new garbage exchange
    pub fn new(p0_seed: u64, p1_seed: u64, messiness: f32) -> Self {
        Self {
            p0: GarbagePipeline::new(p0_seed, messiness),
            p1: GarbagePipeline::new(p1_seed, messiness),
            tick: 0,
        }
    }

    /// Player 0 produces attack
    pub fn p0_attack(&mut self, amount: u32, rules: &Rules) {
        let outgoing = self.p0.process_attack(amount, rules);
        if outgoing > 0 {
            self.p1.queue_incoming(outgoing, rules.garbage.delay_ticks);
        }
    }

    /// Player 1 produces attack
    pub fn p1_attack(&mut self, amount: u32, rules: &Rules) {
        let outgoing = self.p1.process_attack(amount, rules);
        if outgoing > 0 {
            self.p0.queue_incoming(outgoing, rules.garbage.delay_ticks);
        }
    }

    /// Advance time
    pub fn advance(&mut self) {
        self.tick += 1;
        self.p0.advance(1);
        self.p1.advance(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_rules() -> Rules {
        Rules::tetr_io()
    }

    #[test]
    fn test_new_pipeline() {
        let pipeline = GarbagePipeline::new(42, 0.5);
        assert_eq!(pipeline.current_tick(), 0);
        assert_eq!(pipeline.total_incoming(), 0);
        assert_eq!(pipeline.total_outgoing(), 0);
    }

    #[test]
    fn test_queue_incoming() {
        let mut pipeline = GarbagePipeline::new(42, 0.0);
        pipeline.queue_incoming(4, 1);

        assert_eq!(pipeline.total_incoming(), 4);
        assert_eq!(pipeline.incoming_soon(1), 4);
        assert_eq!(pipeline.incoming_soon(0), 0);
    }

    #[test]
    fn test_cancellation() {
        let mut pipeline = GarbagePipeline::new(42, 0.0);
        let rules = test_rules();

        // Queue incoming
        pipeline.queue_incoming(4, 0);

        // Process attack that partially cancels
        let outgoing = pipeline.process_attack(2, &rules);
        assert_eq!(outgoing, 0); // All used for canceling
        assert_eq!(pipeline.total_incoming(), 2); // 2 remaining

        // Process attack that fully cancels and sends
        let outgoing = pipeline.process_attack(5, &rules);
        assert_eq!(outgoing, 3); // 2 canceled, 3 sent
        assert_eq!(pipeline.total_incoming(), 0);
        assert_eq!(pipeline.total_outgoing(), 3);
    }

    #[test]
    fn test_receive_garbage() {
        let mut pipeline = GarbagePipeline::new(42, 0.0);
        let mut board = Board::new();
        let rules = test_rules();

        // Queue garbage due now
        pipeline.queue_incoming(2, 0);

        // Receive it
        let topped = pipeline.receive_due_garbage(&mut board, &rules);
        assert!(!topped);

        // Board should have 2 rows of garbage
        assert!(!board.is_row_empty(0));
        assert!(!board.is_row_empty(1));
        assert!(board.is_row_empty(2));
    }

    #[test]
    fn test_garbage_cap() {
        let mut pipeline = GarbagePipeline::new(42, 0.0);
        let mut board = Board::new();
        let rules = test_rules(); // cap = 8

        // Queue more than cap
        pipeline.queue_incoming(12, 0);

        // Should only receive cap amount
        pipeline.receive_due_garbage(&mut board, &rules);

        // Excess should be re-queued
        assert!(pipeline.total_incoming() > 0);
    }

    #[test]
    fn test_tick_advance() {
        let mut pipeline = GarbagePipeline::new(42, 0.0);

        pipeline.queue_incoming(4, 2); // Arrives at tick 2

        assert_eq!(pipeline.incoming_soon(1), 0);
        assert_eq!(pipeline.incoming_soon(2), 4);

        pipeline.tick();
        assert_eq!(pipeline.current_tick(), 1);
        assert_eq!(pipeline.incoming_soon(1), 4);
    }

    #[test]
    fn test_garbage_exchange() {
        let rules = test_rules();
        let mut exchange = GarbageExchange::new(1, 2, 0.0);

        // P0 attacks
        exchange.p0_attack(4, &rules);
        assert!(exchange.p1.total_incoming() > 0);

        // P1 counter-attacks
        exchange.p1_attack(6, &rules);
        assert!(exchange.p0.total_incoming() > 0);
    }
}
