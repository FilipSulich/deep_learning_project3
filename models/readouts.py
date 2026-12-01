"""Readout heads: map molecule embeddings [batch, in_dim] to predictions [batch, n_targets].

To add a head, write a class taking (in_dim, n_targets, **options), register it in
READOUTS and add conf/readout/<name>.yaml. Use it with e.g. readout=<name>."""
from torch import nn
import torch


class CustomReadout(nn.Module):
    
    """
        The idea with this readout architecture is to reduce the capacity of the MLP readout, which was motivated by the observed overfitting with the 
        default 3-layer MLP head. 
        
        In CustomReadout, the targets share only one hidden layer, which is followed by a seperate linear layer per target, outputting [batch_size, n_targets].

        The hypothesis here is that by reducing the capacity of the MLPReadout model, 
        but making it more complex than a simple LinearReadout, we are able to reduce the overfitting and increase generalzabilty at the given dataset size.
    """
    def __init__(self, in_dim, n_targets, hidden_dim=512, dropout=0.1, num_layers=0):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features=in_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout)
        )
        
        self.heads = nn.ModuleList(
                nn.Linear(in_features=hidden_dim, out_features=1) for _ in range(n_targets)          
        )
        
        
    def forward(self, x):
        # First we pass the inputs through the "shared backbone", with output of size [batch_size, hidden_size].
        # Secondly, we initialize n_targets seperate linear layers, each accepting the output of the shared backbone.
        # Finally, each layer outputs the final output value, which are then concatenanted into [batch_size, n_targets]
        
        output_back = self.backbone(x)
        
        return torch.cat([head(output_back) for head in self.heads], dim=-1)


class LinearReadout(nn.Module):
    def __init__(self, in_dim, n_targets, dropout=0.0, hidden_dim=0, num_layers=0):
        #TODO the last three params were added for compatability reasons - will be removed later !
        super().__init__()
        self.linear = nn.Linear(in_dim, n_targets)

    def forward(self, x):
        return self.linear(x)


class MLPReadout(nn.Module):
    """num_layers Linear layers (including the output layer) with ReLU and dropout."""

    def __init__(self, in_dim, n_targets, hidden_dim=512, num_layers=3, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], n_targets))

    def forward(self, x):
        return self.mlp(x)


READOUTS = {'linear': LinearReadout, 'mlp': MLPReadout, 'custom' : CustomReadout}


def build_readout(cfg, in_dim, n_targets):
    options = {k: v for k, v in cfg.items() if k != 'type'}
    return READOUTS[cfg.type](in_dim, n_targets, **options)
