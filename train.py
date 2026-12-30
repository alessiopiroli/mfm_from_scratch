import argparse

from mfm.trainer.trainer import Trainer
from mfm.utils.misc import load_config


def main(args):
    cfg = load_config(args.cfg)
    trainer = Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "cfg",
        type=str,
        nargs="?",
        default="mfm/config/mfm_config.yaml",
        help="cfg path",
    )
    args = parser.parse_args()
    main(args)
