//! Play matches between bots headlessly and output replays.
//!
//! Usage:
//!   play_match --games 100 --output replays/

use clap::Parser;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use tetris_core::{Bot, BotConfig, GameState, Mode, Rules};

/// Play Tetris matches between bots
#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Number of games to play
    #[arg(short, long, default_value = "10")]
    games: u32,

    /// Output directory for replays
    #[arg(short, long, default_value = "replays")]
    output: PathBuf,

    /// Maximum pieces per game
    #[arg(long, default_value = "500")]
    max_pieces: u32,

    /// Seed for RNG (0 for random)
    #[arg(long, default_value = "0")]
    seed: u64,

    /// Bot 1 mode (adaptive, aggressive, defensive, or specific mode)
    #[arg(long, default_value = "adaptive")]
    bot1: String,

    /// Bot 2 mode
    #[arg(long, default_value = "adaptive")]
    bot2: String,

    /// Enable verbose output
    #[arg(short, long)]
    verbose: bool,
}

fn parse_bot_mode(mode_str: &str) -> Option<Mode> {
    match mode_str.to_lowercase().as_str() {
        "adaptive" => None, // Use adaptive strategy
        "defend" => Some(Mode::Defend),
        "b2b" | "b2bfarm" => Some(Mode::B2bFarm),
        "pc" | "pcpressure" => Some(Mode::PcPressure),
        "4wide" | "fourwide" => Some(Mode::FourWide),
        "lst" | "lststable" => Some(Mode::LstStable),
        "spike" | "spikenow" => Some(Mode::SpikeNow),
        "aggressive" => Some(Mode::SpikeNow),
        "defensive" => Some(Mode::Defend),
        _ => None,
    }
}

fn create_bot(mode_str: &str, rules: &Rules) -> Bot {
    let config = match mode_str.to_lowercase().as_str() {
        "aggressive" => BotConfig::aggressive(),
        "defensive" => BotConfig::defensive(),
        "fast" => BotConfig::fast(),
        "strong" => BotConfig::strong(),
        _ => BotConfig::default(),
    };

    let mut bot = Bot::with_config(rules.clone(), config);

    if let Some(mode) = parse_bot_mode(mode_str) {
        bot.force_mode(mode);
    }

    bot
}

#[derive(serde::Serialize)]
struct GameReplay {
    seed: [u64; 2],
    winner: Option<usize>,
    moves: Vec<MoveRecord>,
    stats: GameStats,
}

#[derive(serde::Serialize)]
struct MoveRecord {
    player: usize,
    piece: u8,
    rotation: u8,
    x: i8,
    y: i8,
    used_hold: bool,
    lines_cleared: u32,
    attack: u32,
    mode: String,
}

#[derive(serde::Serialize)]
struct GameStats {
    total_moves: u32,
    p0_pieces: u32,
    p1_pieces: u32,
    p0_attack: u32,
    p1_attack: u32,
    p0_lines: u32,
    p1_lines: u32,
    duration_ms: u64,
}

fn play_game(
    seeds: [u64; 2],
    bot1_mode: &str,
    bot2_mode: &str,
    max_pieces: u32,
    rules: &Rules,
    verbose: bool,
) -> GameReplay {
    let mut game = GameState::new(rules.clone(), seeds);
    let mut bot1 = create_bot(bot1_mode, rules);
    let mut bot2 = create_bot(bot2_mode, rules);

    let mut moves = Vec::new();
    let start = Instant::now();

    while !game.is_game_over() {
        let total_pieces = game.players[0].pieces_placed + game.players[1].pieces_placed;
        if total_pieces >= max_pieces {
            break;
        }

        let player_idx = game.current_player;
        let bot = if player_idx == 0 { &mut bot1 } else { &mut bot2 };

        // Update opponent info
        let opp = game.opponent();
        bot.update_opponent_board(opp.board);

        // Get best move
        let bot_move = bot.find_best_move(game.current());
        let placement = bot_move.placement;

        if verbose && moves.len() % 50 == 0 {
            println!(
                "  Move {}: P{} mode={:?} height={}",
                moves.len(),
                player_idx,
                bot_move.mode,
                game.current().board.max_height()
            );
        }

        // Record move
        moves.push(MoveRecord {
            player: player_idx,
            piece: placement.piece as u8,
            rotation: placement.rotation as u8,
            x: placement.x,
            y: placement.y,
            used_hold: placement.used_hold,
            lines_cleared: 0, // Will be updated
            attack: 0,
            mode: format!("{:?}", bot_move.mode),
        });

        // Apply move
        let result = game.apply_move(&placement);

        // Update last move with results
        if let Some(last) = moves.last_mut() {
            last.lines_cleared = result.placement_result.lines_cleared;
            last.attack = result.outgoing_attack;
        }
    }

    let duration = start.elapsed();

    GameReplay {
        seed: seeds,
        winner: game.winner(),
        moves,
        stats: GameStats {
            total_moves: game.tick,
            p0_pieces: game.players[0].pieces_placed,
            p1_pieces: game.players[1].pieces_placed,
            p0_attack: game.players[0].attack_sent,
            p1_attack: game.players[1].attack_sent,
            p0_lines: game.players[0].lines_cleared,
            p1_lines: game.players[1].lines_cleared,
            duration_ms: duration.as_millis() as u64,
        },
    }
}

fn main() {
    let args = Args::parse();

    // Create output directory
    fs::create_dir_all(&args.output).expect("Failed to create output directory");

    let rules = Rules::tetr_io();

    let mut p0_wins = 0u32;
    let mut p1_wins = 0u32;
    let mut draws = 0u32;
    let mut total_time_ms = 0u64;

    println!("Playing {} games: {} vs {}", args.games, args.bot1, args.bot2);
    println!();

    let base_seed = if args.seed == 0 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    } else {
        args.seed
    };

    for i in 0..args.games {
        let seeds = [base_seed + i as u64 * 2, base_seed + i as u64 * 2 + 1];

        if args.verbose {
            println!("Game {} (seeds: {:?})", i + 1, seeds);
        }

        let replay = play_game(
            seeds,
            &args.bot1,
            &args.bot2,
            args.max_pieces,
            &rules,
            args.verbose,
        );

        // Record result
        match replay.winner {
            Some(0) => p0_wins += 1,
            Some(1) => p1_wins += 1,
            None => draws += 1,
        }
        total_time_ms += replay.stats.duration_ms;

        // Save replay
        let replay_path = args.output.join(format!("game_{:04}.json", i));
        let replay_json = serde_json::to_string_pretty(&replay).unwrap();
        fs::write(&replay_path, replay_json).expect("Failed to write replay");

        if !args.verbose {
            let winner_str = match replay.winner {
                Some(0) => "P0",
                Some(1) => "P1",
                None => "Draw",
            };
            println!(
                "Game {:3}: {} | Moves: {:3} | Time: {:4}ms | Score: {}-{}-{}",
                i + 1,
                winner_str,
                replay.stats.total_moves,
                replay.stats.duration_ms,
                p0_wins,
                p1_wins,
                draws
            );
        }
    }

    println!();
    println!("=== Results ===");
    println!("P0 ({}) wins: {} ({:.1}%)", args.bot1, p0_wins, p0_wins as f64 / args.games as f64 * 100.0);
    println!("P1 ({}) wins: {} ({:.1}%)", args.bot2, p1_wins, p1_wins as f64 / args.games as f64 * 100.0);
    println!("Draws: {}", draws);
    println!("Average game time: {:.1}ms", total_time_ms as f64 / args.games as f64);
    println!("Replays saved to: {}", args.output.display());
}
