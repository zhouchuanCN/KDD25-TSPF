import torch
import torch.nn as nn

def get_linear_layers(in_features, hidden_sizes, bn=False, activation=nn.ReLU):
    layers = []
    prev_dim = in_features
    for size in hidden_sizes:
        layers.append(nn.Linear(prev_dim, size))
        if bn:
            layers.append(nn.BatchNorm1d(size))
        layers.append(activation())
        prev_dim = size
    return layers

class MMDDistance(nn.Module):
    def __init__(self):
        super(MMDDistance, self).__init__()

    def forward(self, x, t, w=None):
        mask_t = (t == 1).squeeze(-1) if t.dim() > 1 else (t == 1)
        mask_c = (t == 0).squeeze(-1) if t.dim() > 1 else (t == 0)
        
        x_t = x[mask_t]
        x_c = x[mask_c]
        
        if x_t.size(0) == 0 or x_c.size(0) == 0:
            return torch.tensor(0.0, device=x.device, requires_grad=True)
            
        # Use mean matching as simple MMD
        diff = x_t.mean(dim=0) - x_c.mean(dim=0)
        return torch.sum(diff * diff)

def cal_wass(x, y):
    return torch.tensor(0.0)
