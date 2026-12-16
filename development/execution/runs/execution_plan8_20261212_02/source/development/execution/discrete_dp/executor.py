"""E4 can choose any supported IM increment up to remaining inventory."""
from development.execution.common.im_values import ValueIOC


class Executor(ValueIOC):
    cap = 5
