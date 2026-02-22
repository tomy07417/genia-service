import torch
import torch.nn as nn
from typing import Optional, List

class CreditScoringModel(nn.Module):
    """
    - Input layer: num_features (depends on preprocessing)
    - Hidden layers: Dynamic
    - Output layer: Linear (-> 1) para producir logits.
    """
    
    def __init__(self, num_features: int, hidden_layers: List[int], dropout_rate: float = 0.1, use_batch_norm: bool = True, activation_fn: str = 'ReLU'):
        super(CreditScoringModel, self).__init__()
        
        self.num_features = num_features
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.activation_fn = activation_fn

        layers = []
        input_size = num_features

        for i, layer_size in enumerate(hidden_layers):

            # linear layer
            layers.append(nn.Linear(input_size, layer_size))

            # batch normalization
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(layer_size))

            # activation function
            if activation_fn == 'ReLU':
                layers.append(nn.ReLU())
            elif activation_fn == 'LeakyReLU':
                layers.append(nn.LeakyReLU())
            elif activation_fn == 'GELU':
                layers.append(nn.GELU())
            
            # dropout
            layers.append(nn.Dropout(dropout_rate))

            # ouput_size for next layer
            input_size = layer_size

        # output layer
        layers.append(nn.Linear(input_size, 1))  # logits
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        forward pass through the network
        args:
            x: input tensor of shape (batch_size, num_features)

        returns:
            output tensor of shape (batch_size, 1) with probabilities
        """
        return self.network(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        get prediction probabilities

        args:
            x: input tensor

        returns:
            probabilities for both cases (good=1, bad=0)
        """
        with torch.no_grad():
            logits = self.forward(x)
            prob_good = torch.sigmoid(logits)
            prob_bad = 1 - prob_good

            return torch.cat([prob_bad, prob_good], dim=1)
        
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        get class predictions
        args:
            x: input tensor
            threshold: threshold for binary classification (default 0.5)

        returns:
            class predictions (0 or 1)
        """

        with torch.no_grad():
            logits = self.forward(x)
            prob = torch.sigmoid(logits)

            return (prob > threshold).int()
        
    def get_model_info(self) -> dict:
        """
        get model architecture information
        """

        return {
            "model_type": "CreditScoringModel",
            "num_features": self.num_features,
            "dropout_rate": self.dropout_rate,
            "use_batch_norm": self.use_batch_norm,
            "activation_fn": self.activation_fn,
            "architecture": {
                "input_layer": self.num_features,
                "hidden_layers": self.hidden_layers,
                "output_layer": 1
            },
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)
        }