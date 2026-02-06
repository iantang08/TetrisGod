//! Search benchmarks

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use tetris_core::{AttackState, BeamSearch, Board, EvalWeights, Piece, Rules, SearchConfig};

fn bench_search_shallow(c: &mut Criterion) {
    let rules = Rules::tetr_io();
    let config = SearchConfig {
        horizon: 4,
        beam_width: 50,
        per_node_prune: 8,
        use_transposition: false,
        pc_search_depth: 4,
    };
    let search = BeamSearch::new(config, EvalWeights::default(), rules);

    let board = Board::new();
    let queue: Vec<Piece> = vec![
        Piece::T,
        Piece::I,
        Piece::O,
        Piece::S,
        Piece::Z,
        Piece::J,
        Piece::L,
    ];
    let attack_state = AttackState::new();

    c.bench_function("search_shallow", |b| {
        b.iter(|| {
            search.search(
                black_box(&board),
                black_box(None),
                black_box(&queue),
                black_box(&attack_state),
            )
        })
    });
}

fn bench_search_deep(c: &mut Criterion) {
    let rules = Rules::tetr_io();
    let config = SearchConfig {
        horizon: 8,
        beam_width: 100,
        per_node_prune: 10,
        use_transposition: false,
        pc_search_depth: 4,
    };
    let search = BeamSearch::new(config, EvalWeights::default(), rules);

    let board = Board::new();
    let queue: Vec<Piece> = vec![
        Piece::T,
        Piece::I,
        Piece::O,
        Piece::S,
        Piece::Z,
        Piece::J,
        Piece::L,
        Piece::T,
        Piece::I,
        Piece::O,
    ];
    let attack_state = AttackState::new();

    c.bench_function("search_deep", |b| {
        b.iter(|| {
            search.search(
                black_box(&board),
                black_box(None),
                black_box(&queue),
                black_box(&attack_state),
            )
        })
    });
}

criterion_group!(benches, bench_search_shallow, bench_search_deep);
criterion_main!(benches);
