import torch.nn as nn

class AbstractModel(nn.Module):
    def __init__(self):
        super(AbstractModel, self).__init__()
        
    def calculate_loss(self, x, t, y, w):
        raise NotImplementedError
        
    def predict(self, x, t):
        raise NotImplementedError
