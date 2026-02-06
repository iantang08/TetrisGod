"""Value network training script."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import argparse
import time
from typing import Optional

from model import TetrisNet, SmallTetrisNet
from dataset import TetrisDataset, ReplayBuffer, create_dataloader


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch.

    Returns average loss.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        board = batch["board"].to(device)
        scalars = batch["scalars"].to(device)
        target = batch["value_target"].to(device)

        optimizer.zero_grad()

        # Forward
        if isinstance(model, TetrisNet):
            value, _ = model(board, scalars)
        else:
            value = model(board, scalars)

        value = value.squeeze(1)

        # Loss
        loss = nn.MSELoss()(value, target)

        # Backward
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Evaluate model on validation set.

    Returns average loss.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in loader:
            board = batch["board"].to(device)
            scalars = batch["scalars"].to(device)
            target = batch["value_target"].to(device)

            if isinstance(model, TetrisNet):
                value, _ = model(board, scalars)
            else:
                value = model(board, scalars)

            value = value.squeeze(1)
            loss = nn.MSELoss()(value, target)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def train(
    model: nn.Module,
    train_buffer: ReplayBuffer,
    val_buffer: Optional[ReplayBuffer] = None,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-4,
    device: Optional[torch.device] = None,
    save_dir: Optional[Path] = None,
    save_every: int = 10,
):
    """Train value network.

    Args:
        model: Network to train
        train_buffer: Training replay buffer
        val_buffer: Validation buffer (optional)
        epochs: Number of epochs
        batch_size: Batch size
        lr: Learning rate
        device: Device to train on
        save_dir: Directory to save checkpoints
        save_every: Save checkpoint every N epochs
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    # Create dataloaders
    train_dataset = train_buffer.get_dataset()
    train_loader = create_dataloader(train_dataset, batch_size=batch_size)

    val_loader = None
    if val_buffer is not None:
        val_dataset = val_buffer.get_dataset()
        val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False)

    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training on {len(train_dataset)} samples")
    print(f"Device: {device}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {lr}")
    print()

    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device)
        scheduler.step()

        # Validate
        val_loss = None
        if val_loader:
            val_loss = evaluate(model, val_loader, device)

        # Log
        elapsed = time.time() - start_time
        if val_loss is not None:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Time: {elapsed:.1f}s")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if save_dir:
                    torch.save(model.state_dict(), save_dir / "best.pt")
        else:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Time: {elapsed:.1f}s")

        # Save checkpoint
        if save_dir and epoch % save_every == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
            }, save_dir / f"checkpoint_{epoch}.pt")

    # Save final model
    if save_dir:
        torch.save(model.state_dict(), save_dir / "final.pt")
        print(f"\nSaved final model to {save_dir / 'final.pt'}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Train value network")
    parser.add_argument("--data", type=Path, required=True, help="Training data file")
    parser.add_argument("--val-data", type=Path, help="Validation data file")
    parser.add_argument("--output", type=Path, default=Path("data/weights"), help="Output directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--small", action="store_true", help="Use small network")
    parser.add_argument("--resume", type=Path, help="Resume from checkpoint")
    args = parser.parse_args()

    # Create model
    if args.small:
        model = SmallTetrisNet()
    else:
        model = TetrisNet()

    # Resume if specified
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Resumed from {args.resume}")

    # Load data
    print(f"Loading training data from {args.data}...")
    train_buffer = ReplayBuffer()
    train_buffer.load(args.data)
    print(f"Loaded {len(train_buffer)} samples")

    val_buffer = None
    if args.val_data:
        print(f"Loading validation data from {args.val_data}...")
        val_buffer = ReplayBuffer()
        val_buffer.load(args.val_data)
        print(f"Loaded {len(val_buffer)} validation samples")

    # Train
    train(
        model=model,
        train_buffer=train_buffer,
        val_buffer=val_buffer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.output,
    )


if __name__ == "__main__":
    main()
