
import os
import tempfile
import numpy as np
import tvm
from tvm import IRModule, relax
from tvm.relax.frontend import nn

class RelaxModel(nn.Module):
    def __init__(self, dtype):
        super(RelaxModel, self).__init__()
        self.fc1 = nn.Linear(2560, 19456, bias=False, dtype=dtype) # input k, output n
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(9728, 2560, bias=False, dtype=dtype)

    def forward(self, x):
        concat_x1_x2 = self.fc1(x)
        x1, x2 = nn.split(concat_x1_x2, 2, axis=-1)
        x = self.fc2(self.act(x1) * x2)
        return x
    
class RelaxModel2(nn.Module):
    def __init__(self, dtype):
        super(RelaxModel2, self).__init__()
        self.fc1 = nn.Linear(2560, 19456, bias=False, dtype=dtype) # input k, output n
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(9728, 2560, bias=False, dtype=dtype)

    def forward(self, x):
        concat_x1_x2 = self.fc1(x)
        x1, x2 = nn.split(concat_x1_x2, 2, axis=-1)
        x = self.act(x1)
        x = self.fc2(x)
        return x