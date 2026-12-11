"""Run one experiment from the terminal.

python run.py baseline-v1 no-aug
python run.py aug-v1 augmented --epochs 100
python run.py quick-test no-aug --epochs 5 --held-out 110535
python run.py aug-hrnet-v1 augmented --net hrnet_w32
python run.py aug-lr-v1 augmented --lr 0.0001 --batch-size 16
"""

import argparse

from src import splits
from src.experiments import CONDITIONS, EPOCHS, NET_TYPE, NET_TYPES, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one experiment over the LOSO folds."
    )
    parser.add_argument(
        "name", help="experiment name: results/<name>/ and dlc/<name>-*/"
    )
    parser.add_argument("condition", choices=list(CONDITIONS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--net", choices=NET_TYPES, default=NET_TYPE)
    parser.add_argument(
        "--lr", type=float, help="starting learning rate (default: DLC's)"
    )
    parser.add_argument("--batch-size", type=int, help="batch size (default: DLC's, 8)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--held-out",
        nargs="+",
        default=list(splits.HELD_OUT_SESSIONS),
        help="held-out sessions to run (default: all four)",
    )
    args = parser.parse_args()
    run_experiment(
        args.name,
        args.condition,
        held_out_sessions=args.held_out,
        epochs=args.epochs,
        net_type=args.net,
        lr=args.lr,
        batch_size=args.batch_size,
        device=args.device,
    )


# Needed on Windows: DLC's data loaders start worker processes that re-import this file.
if __name__ == "__main__":
    main()
