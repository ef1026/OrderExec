from torch import nn
from ..gru.plan6_model import GRU


class LSTM(GRU):
    recurrent_class = nn.LSTM
