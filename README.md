# TetrisGod

An adaptive perfect Tetris bot for versus environments. Built with Rust for performance and Python for training.

## Features

- **Bitboard representation** - Fast collision detection and line clearing
- **Complete SRS** - Full Super Rotation System with wall kicks
- **Beam search** - Configurable lookahead for optimal play
- **Adaptive strategy** - Dynamically switches between modes based on game state
- **Opponent modeling** - Tracks opponent patterns for counter-play
- **Self-play training** - Generate training data for neural network learning
- **ONNX export** - Deploy trained models for inference

## Strategy Modes

| Mode | Description |
|------|-------------|
| Defend | Emergency downstacking when under pressure |
| B2B Farm | Build back-to-back bonus with T-spins/Tetrises |
| PC Pressure | Aim for perfect clears |
| 4-Wide | High-risk combo strategy |
| LST Stable | Consistent, efficient stacking |
| Spike Now/Soon | Aggressive attack timing |

## Building

### Requirements

- Rust 1.70+ (install from https://rustup.rs)
- Python 3.9+ (for training)

### Build

```bash
# Build the core library and binaries
cargo build --release

# Run tests
cargo test

# Run benchmarks
cargo run --release --bin benchmark
```

### Play Matches

```bash
# Play 100 games between adaptive bots
cargo run --release --bin play_match -- --games 100 --output replays/

# Play aggressive vs defensive
cargo run --release --bin play_match -- --bot1 aggressive --bot2 defensive
```

### Generate Training Data

```bash
# Generate self-play data
cargo run --release --bin selfplay_worker -- --games 1000 --output data/selfplay/
```

## Training

### Setup

```bash
cd python
pip install -r ../requirements.txt
```

### Self-Play

```bash
python train/selfplay.py --games 1000 --output data/replays/
```

### Train Value Network

```bash
python train/train_value.py --data data/replays/selfplay_*.json --output data/weights/
```

### Export to ONNX

```bash
python train/export_onnx.py --weights data/weights/final.pt --output data/weights/model.onnx
```

## Usage

```rust
use tetris_core::{Bot, PlayerState, Rules};

// Create game
let rules = Rules::tetr_io();
let mut player = PlayerState::new(rules.clone(), 42);
let mut bot = Bot::new(rules);

// Game loop
while player.alive {
    let best_move = bot.find_best_move(&player);
    player.apply_move(&best_move.placement);
}
```

## Project Structure

```
tetris-bot/
├── core/                 # Rust library
│   └── src/
│       ├── board.rs      # Bitboard representation
│       ├── pieces.rs     # SRS piece definitions
│       ├── movegen.rs    # Move generation
│       ├── eval.rs       # Position evaluation
│       ├── search.rs     # Beam search
│       ├── strategy.rs   # Adaptive strategy
│       ├── opponent.rs   # Opponent modeling
│       └── bot.rs        # Main bot interface
├── python/
│   └── train/
│       ├── model.py      # Neural network
│       ├── dataset.py    # Training data
│       ├── selfplay.py   # Self-play generation
│       └── train_value.py
├── bins/                 # Executables
│   └── src/
│       ├── play_match.rs
│       ├── selfplay_worker.rs
│       └── benchmark.rs
└── data/                 # Training data
```

## Configuration

### Search Settings

```rust
SearchConfig {
    horizon: 10,        // Pieces to look ahead
    beam_width: 200,    // Candidates per level
    per_node_prune: 12, // Moves per node
}
```

### Strategy Triggers

- **Defend**: Incoming >= 6 lines OR height >= 16
- **Spike**: Opponent height >= 17 AND can send >= 4 lines
- **4-Wide**: Only when incoming <= 2 AND height <= 8

## License

MIT
