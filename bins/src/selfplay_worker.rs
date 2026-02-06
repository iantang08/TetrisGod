//! Self-play worker for generating training data.
//!
//! Generates games for neural network training.

use clap::Parser;
use rand::Rng;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use tetris_core::{
    Board, Bot, BotConfig, EvalWeights, Piece, PlayerState, Rules, SearchConfig,
};

/// Self-play worker for training data generation
#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Number of games to generate
    #[arg(short, long, default_value = "100")]
    games: u32,

    /// Output directory for training data
    #[arg(short, long, default_value = "data/selfplay")]
    output: PathBuf,

    /// Maximum pieces per game
    #[arg(long, default_value = "500")]
    max_pieces: u32,

    /// Exploration rate (probability of random move)
    #[arg(long, default_value = "0.1")]
    exploration: f32,

    /// Seed for RNG
    #[arg(long, default_value = "0")]
    seed: u64,

    /// Use fast search settings
    #[arg(long)]
    fast: bool,

    /// Number of parallel workers (single-threaded for now)
    #[arg(long, default_value = "1")]
    workers: u32,
}

#[derive(serde::Serialize)]
struct TrainingSample {
    /// Board state as 2D array (20x10)
    board: Vec<Vec<u8>>,
    /// Scalar features
    scalars: Vec<f32>,
    /// Action taken (encoded)
    action: u32,
    /// Game outcome (-1, 0, 1)
    outcome: f32,
    /// Discounted value target
    value_target: f32,
}

#[derive(serde::Serialize)]
struct GameData {
    samples: Vec<TrainingSample>,
    outcome: i8,
    pieces_placed: u32,
    lines_cleared: u32,
    attack_sent: u32,
}

fn board_to_array(board: &Board) -> Vec<Vec<u8>> {
    (0..20)
        .map(|y| {
            (0..10)
                .map(|x| if board.get(x, y) { 1 } else { 0 })
                .collect()
        })
        .collect()
}

fn extract_scalars(state: &PlayerState) -> Vec<f32> {
    let mut scalars = vec![0.0f32; 64];

    scalars[0] = state.attack_state.combo as f32 / 20.0;
    scalars[1] = if state.attack_state.b2b { 1.0 } else { 0.0 };
    scalars[2] = state.garbage.incoming_soon(3) as f32 / 10.0;
    scalars[3] = state.board.max_height() as f32 / 20.0;
    scalars[4] = state.board.count_holes() as f32 / 10.0;
    scalars[5] = state.board.bumpiness() as f32 / 20.0;

    // Queue encoding
    let queue = state.visible_queue();
    for (i, &piece) in queue.iter().take(5).enumerate() {
        scalars[6 + i * 7 + piece as usize] = 1.0;
    }

    // Hold encoding
    if let Some(hold) = state.hold {
        scalars[41 + hold as usize] = 1.0;
    }

    scalars
}

fn encode_action(piece: Piece, rotation: u8, x: i8, used_hold: bool) -> u32 {
    let hold_offset = if used_hold { 280 } else { 0 };
    hold_offset + (piece as u32) * 40 + (rotation as u32) * 10 + (x as u32)
}

fn play_selfplay_game(
    seed: u64,
    max_pieces: u32,
    exploration: f32,
    config: BotConfig,
    rules: &Rules,
) -> GameData {
    let mut rng = rand::thread_rng();
    let mut state = PlayerState::new(rules.clone(), seed);
    let mut bot = Bot::with_config(rules.clone(), config);

    let mut samples = Vec::new();

    while state.alive && state.pieces_placed < max_pieces {
        // Record state before move
        let board_arr = board_to_array(&state.board);
        let scalars = extract_scalars(&state);

        // Get move (with exploration)
        let placement = if rng.gen::<f32>() < exploration {
            // Random move from legal moves
            let moves = state.generate_moves();
            if moves.is_empty() {
                break;
            }
            moves[rng.gen_range(0..moves.len())]
        } else {
            // Bot move
            let bot_move = bot.find_best_move(&state);
            bot_move.placement
        };

        // Encode action
        let action = encode_action(
            placement.piece,
            placement.rotation as u8,
            placement.x,
            placement.used_hold,
        );

        // Record sample (outcome will be set later)
        samples.push(TrainingSample {
            board: board_arr,
            scalars,
            action,
            outcome: 0.0,
            value_target: 0.0,
        });

        // Apply move
        state.apply_move(&placement);
    }

    // Determine outcome
    let outcome: i8 = if state.alive { 1 } else { -1 };

    // Set outcomes with discount
    let num_samples = samples.len();
    for (i, sample) in samples.iter_mut().enumerate() {
        let discount = 0.99f32.powi((num_samples - i) as i32);
        sample.outcome = outcome as f32;
        sample.value_target = outcome as f32 * discount;
    }

    GameData {
        samples,
        outcome,
        pieces_placed: state.pieces_placed,
        lines_cleared: state.lines_cleared,
        attack_sent: state.attack_sent,
    }
}

fn main() {
    let args = Args::parse();

    // Create output directory
    fs::create_dir_all(&args.output).expect("Failed to create output directory");

    let rules = Rules::tetr_io();

    let config = if args.fast {
        BotConfig::fast()
    } else {
        BotConfig::default()
    };

    let base_seed = if args.seed == 0 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    } else {
        args.seed
    };

    println!("Generating {} self-play games", args.games);
    println!("Max pieces: {}, Exploration: {}", args.max_pieces, args.exploration);
    println!();

    let start = Instant::now();
    let mut total_samples = 0u64;
    let mut total_pieces = 0u64;
    let mut survivals = 0u32;

    let mut all_samples: Vec<TrainingSample> = Vec::new();

    for i in 0..args.games {
        let seed = base_seed + i as u64;

        let game_data = play_selfplay_game(
            seed,
            args.max_pieces,
            args.exploration,
            config.clone(),
            &rules,
        );

        total_samples += game_data.samples.len() as u64;
        total_pieces += game_data.pieces_placed as u64;
        if game_data.outcome > 0 {
            survivals += 1;
        }

        all_samples.extend(game_data.samples);

        if (i + 1) % 10 == 0 || i + 1 == args.games {
            let elapsed = start.elapsed();
            let games_per_sec = (i + 1) as f64 / elapsed.as_secs_f64();
            println!(
                "Games: {:4}/{} | Samples: {:6} | Survival: {:3}/{:3} ({:.1}%) | {:.1} games/s",
                i + 1,
                args.games,
                total_samples,
                survivals,
                i + 1,
                survivals as f64 / (i + 1) as f64 * 100.0,
                games_per_sec,
            );
        }
    }

    // Save all samples
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let output_file = args.output.join(format!("selfplay_{}.json", timestamp));

    let output_data = serde_json::json!({
        "samples": all_samples,
        "metadata": {
            "games": args.games,
            "total_samples": total_samples,
            "avg_pieces": total_pieces as f64 / args.games as f64,
            "survival_rate": survivals as f64 / args.games as f64,
            "exploration": args.exploration,
            "seed": base_seed,
        }
    });

    fs::write(&output_file, serde_json::to_string(&output_data).unwrap())
        .expect("Failed to write output");

    println!();
    println!("=== Summary ===");
    println!("Total games: {}", args.games);
    println!("Total samples: {}", total_samples);
    println!("Average pieces/game: {:.1}", total_pieces as f64 / args.games as f64);
    println!("Survival rate: {:.1}%", survivals as f64 / args.games as f64 * 100.0);
    println!("Output: {}", output_file.display());
}
