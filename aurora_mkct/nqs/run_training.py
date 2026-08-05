from aurora_mkct.nqs._base import get_parser, run_from_parser


def run_training(*args, **kwargs):
    kwargs.setdefault("post_training_summary", False)
    parser = get_parser(*args, **kwargs)
    run_from_parser(parser)


run_training()
