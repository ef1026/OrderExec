"""E3 attempts one lot only when it beats waiting, with independent E3 values."""
from development.execution.common.im_values import ValueIOC


class Executor(ValueIOC):
    cap = 1
