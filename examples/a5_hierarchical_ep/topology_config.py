"""Rank-local IO die configuration; die numbers are not global fabric IDs."""


def add_die_arguments(parser):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--die", type=int, choices=(0, 1),
                        help="uniform local IO die (default: 0); use --dies for mixed topology")
    choice.add_argument("--dies", help="comma-separated local IO dies in rank order; no repetition or truncation")


def normalize_dies(dies, size):
    values = [0]*size if dies is None else list(dies)
    if len(values) != size or any(type(d) is not int or d not in (0, 1) for d in values):
        raise ValueError(f"dies must contain exactly {size} entries, each 0 or 1, in rank order")
    return values


def resolve_dies(die, dies, size):
    values = [0 if die is None else die]*size if dies is None else [int(x.strip()) for x in dies.split(",")]
    return normalize_dies(values, size)
