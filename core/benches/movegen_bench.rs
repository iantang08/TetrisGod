//! Move generation benchmarks

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use tetris_core::{generate_all_moves, Board, Piece, Rules};

fn bench_movegen_empty(c: &mut Criterion) {
    let rules = Rules::tetr_io();
    let board = Board::new();

    c.bench_function("movegen_empty_T", |b| {
        b.iter(|| {
            generate_all_moves(
                black_box(&board),
                black_box(Piece::T),
                black_box(None),
                black_box(Piece::I),
                black_box(true),
                black_box(&rules),
            )
        })
    });
}

fn bench_movegen_filled(c: &mut Criterion) {
    let rules = Rules::tetr_io();
    let mut board = Board::new();

    // Fill bottom 8 rows partially
    for y in 0..8 {
        for x in 0..9 {
            if (x + y) % 2 == 0 {
                board.set(x, y);
            }
        }
    }

    c.bench_function("movegen_filled_T", |b| {
        b.iter(|| {
            generate_all_moves(
                black_box(&board),
                black_box(Piece::T),
                black_box(Some(Piece::I)),
                black_box(Piece::O),
                black_box(true),
                black_box(&rules),
            )
        })
    });
}

fn bench_movegen_all_pieces(c: &mut Criterion) {
    let rules = Rules::tetr_io();
    let board = Board::new();

    c.bench_function("movegen_all_pieces", |b| {
        b.iter(|| {
            for piece in Piece::ALL {
                generate_all_moves(
                    black_box(&board),
                    black_box(piece),
                    black_box(None),
                    black_box(Piece::I),
                    black_box(true),
                    black_box(&rules),
                );
            }
        })
    });
}

criterion_group!(
    benches,
    bench_movegen_empty,
    bench_movegen_filled,
    bench_movegen_all_pieces,
);
criterion_main!(benches);
