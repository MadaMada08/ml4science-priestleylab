"""Train the final model on every labelled session and export it.

python train_final.py final-aug-hrnet
python train_final.py final-test --epochs 2
"""

import argparse

from src.experiments import CONDITIONS, EPOCHS, NET_TYPES, train_final


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the final model on all sessions (no held-out session)."
    )
    parser.add_argument("name", help="results/<name>/final.json and dlc/<name>-*/")
    parser.add_argument(
        "condition", nargs="?", choices=list(CONDITIONS), default="augmented"
    )
    parser.add_argument("--net", choices=NET_TYPES, default="hrnet_w32")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--lr", type=float, help="starting learning rate (default: DLC's)"
    )
    parser.add_argument("--batch-size", type=int, help="batch size (default: DLC's, 8)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train_final(
        args.name,
        args.condition,
        net_type=args.net,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=args.device,
    )


# Needed on Windows: DLC's data loaders start worker processes that re-import this file.
if __name__ == "__main__":
    main()
