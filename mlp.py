import torch
import torch.nn as nn

class MLP(nn.Module):
    """Perceptron multicouche : n_in -> [n_hidden x n_layers] -> n_out, activation tanh."""
    def __init__(self, n_in=2, n_out=1, n_hidden=32, n_layers=4):
        super().__init__()
        layers = [nn.Linear(n_in, n_hidden), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(n_hidden, n_hidden), nn.Tanh()]
        layers += [nn.Linear(n_hidden, n_out)]
        self.net = nn.Sequential(*layers)

        # Initialisation Xavier : adaptee a tanh, standard en PINN
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, *coords):
        # coords: tenseurs colonnes (N,1) -> concatenes en (N, n_in)
        return self.net(torch.cat(coords, dim=1))