"""Replay controls shared by the local DPG and Q-network runners."""

from argparse import ArgumentParser, Namespace

from replay_memory.replay_factory import make_replay_buffer


def add_replay_args(parser: ArgumentParser, *, buffer_size: int) -> None:
    parser.add_argument("--buffer_size", type=float, default=buffer_size, help="buffer_size")
    parser.add_argument(
        "--memory_backend",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="replay storage device; auto follows environment observations",
    )
    parser.add_argument(
        "--offline_data",
        type=str,
        default=None,
        help="path to offline transition .npz file or directory for RLPD symmetric mixing",
    )
    parser.add_argument(
        "--offline_ratio",
        type=float,
        default=0.5,
        help="fraction of each minibatch sampled from --offline_data (RLPD default: 0.5)",
    )


def replay_kwargs(args: Namespace) -> dict:
    return {
        "buffer_size": int(args.buffer_size),
        "memory_backend": args.memory_backend,
        "offline_data": args.offline_data,
        "offline_ratio": args.offline_ratio,
        "replay_factory": make_replay_buffer,
    }
