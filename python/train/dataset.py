"""Dataset classes for training Tetris bot neural networks."""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class GameSample:
    """A single training sample from a game."""
    board: np.ndarray  # (2, 20, 10)
    scalars: np.ndarray  # (64,)
    action: Optional[int]  # Policy target
    outcome: float  # -1 to 1 (loss to win)
    value_target: float  # For value training


class TetrisDataset(Dataset):
    """Dataset for Tetris training samples."""

    def __init__(self, samples: List[GameSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        return {
            "board": torch.FloatTensor(sample.board),
            "scalars": torch.FloatTensor(sample.scalars),
            "action": torch.LongTensor([sample.action]) if sample.action is not None else torch.LongTensor([-1]),
            "outcome": torch.FloatTensor([sample.outcome]),
            "value_target": torch.FloatTensor([sample.value_target]),
        }

    @staticmethod
    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate batch of samples."""
        return {
            "board": torch.stack([b["board"] for b in batch]),
            "scalars": torch.stack([b["scalars"] for b in batch]),
            "action": torch.stack([b["action"] for b in batch]).squeeze(1),
            "outcome": torch.stack([b["outcome"] for b in batch]).squeeze(1),
            "value_target": torch.stack([b["value_target"] for b in batch]).squeeze(1),
        }


class ReplayBuffer:
    """Buffer for storing and sampling training data."""

    def __init__(self, capacity: int = 1_000_000):
        self.capacity = capacity
        self.samples: List[GameSample] = []
        self.position = 0

    def add(self, sample: GameSample):
        """Add a sample to the buffer."""
        if len(self.samples) < self.capacity:
            self.samples.append(sample)
        else:
            self.samples[self.position] = sample
        self.position = (self.position + 1) % self.capacity

    def add_game(self, game_samples: List[GameSample]):
        """Add all samples from a game."""
        for sample in game_samples:
            self.add(sample)

    def sample(self, batch_size: int) -> List[GameSample]:
        """Sample a batch of samples."""
        indices = np.random.choice(len(self.samples), size=min(batch_size, len(self.samples)), replace=False)
        return [self.samples[i] for i in indices]

    def get_dataset(self, size: Optional[int] = None) -> TetrisDataset:
        """Get a dataset from buffer contents."""
        if size is None:
            return TetrisDataset(self.samples.copy())
        samples = self.sample(size)
        return TetrisDataset(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def save(self, path: Path):
        """Save buffer to file."""
        data = {
            "samples": [
                {
                    "board": s.board.tolist(),
                    "scalars": s.scalars.tolist(),
                    "action": s.action,
                    "outcome": s.outcome,
                    "value_target": s.value_target,
                }
                for s in self.samples
            ]
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: Path):
        """Load buffer from file."""
        with open(path) as f:
            data = json.load(f)

        self.samples = []
        for s in data["samples"]:
            self.samples.append(GameSample(
                board=np.array(s["board"]),
                scalars=np.array(s["scalars"]),
                action=s["action"],
                outcome=s["outcome"],
                value_target=s["value_target"],
            ))
        self.position = len(self.samples) % self.capacity


def parse_replay_file(path: Path) -> List[GameSample]:
    """Parse a replay file into training samples.

    Expected format: JSON with game states and outcomes.
    """
    with open(path) as f:
        replay = json.load(f)

    samples = []
    outcome = replay.get("outcome", 0)  # 1 for win, -1 for loss, 0 for draw

    for state in replay.get("states", []):
        # Parse board
        board = np.zeros((2, 20, 10), dtype=np.float32)
        if "my_board" in state:
            for y, row in enumerate(state["my_board"][:20]):
                for x, cell in enumerate(row[:10]):
                    board[0, y, x] = 1.0 if cell else 0.0
        if "opp_board" in state:
            for y, row in enumerate(state["opp_board"][:20]):
                for x, cell in enumerate(row[:10]):
                    board[1, y, x] = 1.0 if cell else 0.0

        # Parse scalars
        scalars = np.zeros(64, dtype=np.float32)
        scalars[0] = state.get("combo", 0) / 20.0
        scalars[1] = 1.0 if state.get("b2b", False) else 0.0
        scalars[2] = state.get("incoming", 0) / 10.0
        scalars[3] = state.get("height", 0) / 20.0
        scalars[4] = state.get("holes", 0) / 10.0

        # Action
        action = state.get("action")

        # Calculate value target (outcome with discount)
        move_num = state.get("move_num", 0)
        total_moves = len(replay.get("states", []))
        discount = 0.99 ** (total_moves - move_num)
        value_target = outcome * discount

        samples.append(GameSample(
            board=board,
            scalars=scalars,
            action=action,
            outcome=outcome,
            value_target=value_target,
        ))

    return samples


def load_replays(replay_dir: Path, max_files: Optional[int] = None) -> ReplayBuffer:
    """Load replays from a directory into a buffer."""
    buffer = ReplayBuffer()

    files = list(replay_dir.glob("*.json"))
    if max_files:
        files = files[:max_files]

    for file_path in files:
        try:
            samples = parse_replay_file(file_path)
            buffer.add_game(samples)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    return buffer


def create_dataloader(
    dataset: TetrisDataset,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 4,
) -> DataLoader:
    """Create a DataLoader for training."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=TetrisDataset.collate,
        pin_memory=True,
    )


if __name__ == "__main__":
    # Test dataset creation
    print("Testing dataset...")

    # Create dummy samples
    samples = []
    for i in range(100):
        samples.append(GameSample(
            board=np.random.rand(2, 20, 10).astype(np.float32),
            scalars=np.random.rand(64).astype(np.float32),
            action=np.random.randint(0, 560),
            outcome=np.random.choice([-1, 0, 1]),
            value_target=np.random.uniform(-1, 1),
        ))

    dataset = TetrisDataset(samples)
    print(f"Dataset size: {len(dataset)}")

    loader = create_dataloader(dataset, batch_size=16)
    batch = next(iter(loader))
    print(f"Batch board shape: {batch['board'].shape}")
    print(f"Batch scalars shape: {batch['scalars'].shape}")
    print(f"Batch outcome shape: {batch['outcome'].shape}")

    # Test buffer
    print("\nTesting buffer...")
    buffer = ReplayBuffer(capacity=1000)
    for sample in samples:
        buffer.add(sample)
    print(f"Buffer size: {len(buffer)}")

    sampled = buffer.sample(10)
    print(f"Sampled {len(sampled)} items")

    print("\nAll tests passed!")
