"""Self-play for generating training data.

Runs games between bot instances to collect training samples.
"""

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import random
from concurrent.futures import ProcessPoolExecutor
import time

from dataset import GameSample, ReplayBuffer


@dataclass
class PieceQueue:
    """Simple 7-bag piece queue."""
    pieces: List[int] = field(default_factory=list)
    bag: List[int] = field(default_factory=list)

    def __post_init__(self):
        self._refill()
        for _ in range(10):
            self._next()

    def _refill(self):
        self.bag = list(range(7))
        random.shuffle(self.bag)

    def _next(self) -> int:
        if not self.bag:
            self._refill()
        piece = self.bag.pop()
        self.pieces.append(piece)
        return piece

    def current(self) -> int:
        return self.pieces[0] if self.pieces else self._next()

    def pop(self) -> int:
        if not self.pieces:
            self._next()
        piece = self.pieces.pop(0)
        self._next()  # Keep queue filled
        return piece

    def peek(self, n: int) -> List[int]:
        while len(self.pieces) < n:
            self._next()
        return self.pieces[:n]


@dataclass
class SimpleBoard:
    """Simple board representation for Python simulation."""
    rows: List[int] = field(default_factory=lambda: [0] * 40)

    def get(self, x: int, y: int) -> bool:
        if 0 <= y < 40 and 0 <= x < 10:
            return (self.rows[y] >> x) & 1 == 1
        return False

    def set(self, x: int, y: int):
        if 0 <= y < 40 and 0 <= x < 10:
            self.rows[y] |= (1 << x)

    def clear_lines(self) -> int:
        cleared = 0
        write_y = 0
        for read_y in range(40):
            if self.rows[read_y] == 0b1111111111:
                cleared += 1
            else:
                self.rows[write_y] = self.rows[read_y]
                write_y += 1
        for y in range(write_y, 40):
            self.rows[y] = 0
        return cleared

    def max_height(self) -> int:
        for y in range(39, -1, -1):
            if self.rows[y] != 0:
                return y + 1
        return 0

    def count_holes(self) -> int:
        holes = 0
        for x in range(10):
            found_block = False
            for y in range(39, -1, -1):
                if self.get(x, y):
                    found_block = True
                elif found_block:
                    holes += 1
        return holes

    def to_array(self) -> List[List[int]]:
        return [[1 if self.get(x, y) else 0 for x in range(10)] for y in range(20)]

    def is_empty(self) -> bool:
        return all(r == 0 for r in self.rows)


# Simple piece shapes (rotation 0 only for simplicity)
PIECE_SHAPES = {
    0: [(0, 0), (1, 0), (2, 0), (3, 0)],  # I
    1: [(0, 0), (1, 0), (0, 1), (1, 1)],  # O
    2: [(1, 0), (0, 1), (1, 1), (2, 1)],  # T
    3: [(1, 0), (2, 0), (0, 1), (1, 1)],  # S
    4: [(0, 0), (1, 0), (1, 1), (2, 1)],  # Z
    5: [(0, 0), (0, 1), (1, 1), (2, 1)],  # J
    6: [(2, 0), (0, 1), (1, 1), (2, 1)],  # L
}


@dataclass
class GameState:
    """Simple game state for self-play."""
    board: SimpleBoard = field(default_factory=SimpleBoard)
    queue: PieceQueue = field(default_factory=PieceQueue)
    hold: Optional[int] = None
    hold_used: bool = False
    combo: int = 0
    b2b: bool = False
    alive: bool = True
    pieces_placed: int = 0
    lines_cleared: int = 0
    attack_sent: int = 0
    incoming: int = 0

    def current_piece(self) -> int:
        return self.queue.current()

    def place_piece(self, piece: int, x: int, y: int) -> Tuple[int, bool]:
        """Place a piece and return (lines_cleared, is_pc)."""
        shape = PIECE_SHAPES[piece]
        for dx, dy in shape:
            self.board.set(x + dx, y + dy)

        lines = self.board.clear_lines()
        is_pc = self.board.is_empty()

        # Update stats
        self.pieces_placed += 1
        self.lines_cleared += lines

        if lines > 0:
            self.combo += 1
            if lines == 4:
                self.attack_sent += 4 + (1 if self.b2b else 0)
                self.b2b = True
            else:
                self.attack_sent += max(0, lines - 1)
                self.b2b = False
        else:
            self.combo = 0

        if is_pc:
            self.attack_sent += 10

        self.hold_used = False
        return lines, is_pc

    def drop_y(self, piece: int, x: int) -> int:
        """Find where piece lands at column x."""
        shape = PIECE_SHAPES[piece]
        for y in range(40):
            for dx, dy in shape:
                if self.board.get(x + dx, y + dy):
                    return y + 1 if y > 0 else 0
        return 0

    def to_sample_dict(self) -> Dict:
        """Convert to dictionary for training sample."""
        return {
            "my_board": self.board.to_array(),
            "combo": self.combo,
            "b2b": self.b2b,
            "incoming": self.incoming,
            "height": self.board.max_height(),
            "holes": self.board.count_holes(),
            "queue": self.queue.peek(5),
            "hold": self.hold,
        }


def simple_eval(state: GameState) -> float:
    """Simple heuristic evaluation."""
    height = state.board.max_height()
    holes = state.board.count_holes()

    score = 0.0
    score -= height * 0.5
    score -= holes * 4.0
    score += state.attack_sent * 0.5
    score += (2.0 if state.b2b else 0.0)

    return score


def get_best_move(state: GameState) -> Tuple[int, int, int]:
    """Find best move using simple evaluation.

    Returns (piece, x, y)
    """
    piece = state.current_piece()
    best_score = float("-inf")
    best_move = (piece, 0, 0)

    for x in range(10 - 3):  # Simplified
        y = state.drop_y(piece, x)

        # Simulate placement
        test_state = GameState(
            board=SimpleBoard(rows=state.board.rows.copy()),
            combo=state.combo,
            b2b=state.b2b,
            attack_sent=state.attack_sent,
        )
        test_state.place_piece(piece, x, y)
        score = simple_eval(test_state)

        if score > best_score:
            best_score = score
            best_move = (piece, x, y)

    return best_move


def play_game(
    max_pieces: int = 500,
    exploration: float = 0.1,
) -> Tuple[List[GameSample], int]:
    """Play a single self-play game.

    Args:
        max_pieces: Maximum pieces before draw
        exploration: Probability of random move

    Returns:
        (samples, outcome) where outcome is 1 for survival, -1 for death
    """
    state = GameState()
    samples = []

    while state.alive and state.pieces_placed < max_pieces:
        # Record state
        state_dict = state.to_sample_dict()
        board = np.zeros((2, 20, 10), dtype=np.float32)
        for y in range(20):
            for x in range(10):
                if state.board.get(x, y):
                    board[0, y, x] = 1.0

        scalars = np.zeros(64, dtype=np.float32)
        scalars[0] = state.combo / 20.0
        scalars[1] = 1.0 if state.b2b else 0.0
        scalars[2] = state.incoming / 10.0
        scalars[3] = state.board.max_height() / 20.0
        scalars[4] = state.board.count_holes() / 10.0

        # Get move
        if random.random() < exploration:
            # Random exploration
            piece = state.current_piece()
            x = random.randint(0, 6)
            y = state.drop_y(piece, x)
        else:
            piece, x, y = get_best_move(state)

        # Make move
        state.queue.pop()
        lines, is_pc = state.place_piece(piece, x, y)

        # Check death
        if state.board.max_height() >= 20:
            state.alive = False

        # Record sample
        samples.append(GameSample(
            board=board,
            scalars=scalars,
            action=piece * 40 + x,  # Simplified action encoding
            outcome=0.0,  # Will be set later
            value_target=0.0,
        ))

    # Set outcomes
    outcome = 1.0 if state.alive else -1.0
    for i, sample in enumerate(samples):
        discount = 0.99 ** (len(samples) - i)
        sample.outcome = outcome
        sample.value_target = outcome * discount

    return samples, int(outcome)


def run_selfplay(
    num_games: int = 100,
    max_pieces: int = 500,
    exploration: float = 0.1,
    num_workers: int = 4,
) -> ReplayBuffer:
    """Run multiple self-play games.

    Args:
        num_games: Number of games to play
        max_pieces: Max pieces per game
        exploration: Random move probability
        num_workers: Parallel workers

    Returns:
        ReplayBuffer with all samples
    """
    buffer = ReplayBuffer()

    print(f"Running {num_games} self-play games...")
    start = time.time()

    wins = 0
    total_pieces = 0

    for i in range(num_games):
        samples, outcome = play_game(max_pieces, exploration)
        buffer.add_game(samples)

        if outcome > 0:
            wins += 1
        total_pieces += len(samples)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - start
            print(f"  Games: {i + 1}/{num_games}, "
                  f"Samples: {len(buffer)}, "
                  f"Wins: {wins}/{i + 1}, "
                  f"Avg pieces: {total_pieces / (i + 1):.1f}, "
                  f"Time: {elapsed:.1f}s")

    print(f"Finished {num_games} games with {len(buffer)} samples")
    return buffer


def save_games(buffer: ReplayBuffer, output_dir: Path, prefix: str = "selfplay"):
    """Save replay buffer to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time())
    path = output_dir / f"{prefix}_{timestamp}.json"
    buffer.save(path)
    print(f"Saved {len(buffer)} samples to {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--max-pieces", type=int, default=500)
    parser.add_argument("--exploration", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("data/replays"))
    args = parser.parse_args()

    buffer = run_selfplay(
        num_games=args.games,
        max_pieces=args.max_pieces,
        exploration=args.exploration,
    )

    save_games(buffer, args.output)
