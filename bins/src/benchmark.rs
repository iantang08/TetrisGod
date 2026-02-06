//! Benchmarking tool for the Tetris bot.

use clap::Parser;
use std::time::{Duration, Instant};

use tetris_core::{
    Board, Bot, BotConfig, EvalWeights, Evaluator, Piece, PlayerState, Rules,
    SearchConfig, BeamSearch, generate_all_moves,
};

/// Benchmark the Tetris bot
#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Number of iterations for each benchmark
    #[arg(short, long, default_value = "1000")]
    iterations: u32,

    /// Run all benchmarks
    #[arg(short, long)]
    all: bool,

    /// Benchmark move generation
    #[arg(long)]
    movegen: bool,

    /// Benchmark evaluation
    #[arg(long)]
    eval: bool,

    /// Benchmark search
    #[arg(long)]
    search: bool,

    /// Benchmark full bot
    #[arg(long)]
    bot: bool,
}

fn bench_movegen(iterations: u32) -> Duration {
    let rules = Rules::tetr_io();
    let board = Board::new();

    let start = Instant::now();

    for _ in 0..iterations {
        for piece in Piece::ALL {
            let _ = generate_all_moves(&board, piece, None, Piece::I, true, &rules);
        }
    }

    start.elapsed()
}

fn bench_eval(iterations: u32) -> Duration {
    let evaluator = Evaluator::default();

    // Create a semi-filled board
    let mut board = Board::new();
    for y in 0..8 {
        for x in 0..9 {
            if (x + y) % 3 != 0 {
                board.set(x, y);
            }
        }
    }

    let start = Instant::now();

    for _ in 0..iterations {
        let _ = evaluator.evaluate_board(&board);
    }

    start.elapsed()
}

fn bench_search(iterations: u32) -> Duration {
    let rules = Rules::tetr_io();
    let config = SearchConfig {
        horizon: 6,
        beam_width: 100,
        per_node_prune: 10,
        use_transposition: false,
        pc_search_depth: 4,
    };
    let search = BeamSearch::new(config, EvalWeights::default(), rules);

    let board = Board::new();
    let queue: Vec<Piece> = vec![
        Piece::T, Piece::I, Piece::O, Piece::S, Piece::Z, Piece::J, Piece::L,
        Piece::T, Piece::I, Piece::O,
    ];
    let attack_state = tetris_core::AttackState::new();

    let start = Instant::now();

    for _ in 0..iterations {
        let _ = search.search(&board, None, &queue, &attack_state);
    }

    start.elapsed()
}

fn bench_bot(iterations: u32) -> Duration {
    let rules = Rules::tetr_io();
    let config = BotConfig::fast();
    let mut bot = Bot::with_config(rules.clone(), config);

    let mut state = PlayerState::new(rules, 42);

    let start = Instant::now();

    for i in 0..iterations {
        let result = bot.find_best_move(&state);
        state.apply_move(&result.placement);

        // Reset if dead
        if !state.alive || state.pieces_placed > 100 {
            state.reset(42 + i as u64);
        }
    }

    start.elapsed()
}

fn report(name: &str, duration: Duration, iterations: u32) {
    let total_ms = duration.as_secs_f64() * 1000.0;
    let per_iter_us = total_ms * 1000.0 / iterations as f64;
    let per_sec = iterations as f64 / duration.as_secs_f64();

    println!(
        "{:15} | {:8.2} ms total | {:8.2} us/iter | {:10.0} /sec",
        name, total_ms, per_iter_us, per_sec
    );
}

fn main() {
    let args = Args::parse();

    let run_all = args.all || (!args.movegen && !args.eval && !args.search && !args.bot);

    println!("TetrisGod Benchmark");
    println!("Iterations: {}", args.iterations);
    println!();
    println!("{:15} | {:>14} | {:>14} | {:>12}", "Benchmark", "Total", "Per Iter", "Throughput");
    println!("{:-<15}-+-{:-<14}-+-{:-<14}-+-{:-<12}", "", "", "", "");

    if run_all || args.movegen {
        let duration = bench_movegen(args.iterations);
        report("MoveGen", duration, args.iterations * 7); // 7 pieces
    }

    if run_all || args.eval {
        let duration = bench_eval(args.iterations);
        report("Evaluation", duration, args.iterations);
    }

    if run_all || args.search {
        // Fewer iterations for search (it's slower)
        let search_iters = args.iterations / 10;
        let duration = bench_search(search_iters);
        report("Search", duration, search_iters);
    }

    if run_all || args.bot {
        // Fewer iterations for full bot
        let bot_iters = args.iterations / 10;
        let duration = bench_bot(bot_iters);
        report("Full Bot", duration, bot_iters);
    }

    println!();
    println!("Done.");
}
