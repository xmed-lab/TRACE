# Implementation of AdaLN (Adaptive Layer Normalization) for PyTorch.
# Alpha and beta are learnt through a conditioning network.

from __future__ import annotations

import torch
import torch.nn as nn

class AdaLN(nn.Module):

    """
    AdaLN (Adaptive Layer Normalization) module that applies layer
    normalization to the input and then scales and shifts the normalized
    output using alpha and beta parameters generated from a conditioning
    vector. 
    """

    def __init__(self, num_features: int, conditioning_dim: int):

        """
        Args:
            num_features (int): The number of features in the input tensor.
            conditioning_dim (int): The dimensionality of the conditioning vector
                used to generate alpha and beta parameters.
        """

        super(AdaLN, self).__init__()

        # Store the number of features and conditioning dimension
        self.num_features = num_features
        self.conditioning_dim = conditioning_dim
        
        # Linear layers to generate alpha and beta from the conditioning vector
        self.alpha_fc = nn.Linear(conditioning_dim, num_features)
        self.beta_fc = nn.Linear(conditioning_dim, num_features)
        
        # Layer normalization without learnable parameters
        self.layer_norm = nn.LayerNorm(num_features, elementwise_affine = False)

    def forward(self, 
                x: torch.Tensor, 
                conditioning_vector: torch.Tensor) -> torch.Tensor:
        
        # Generate alpha and beta from the conditioning vector
        alpha = self.alpha_fc.forward(conditioning_vector).unsqueeze(1)  # Shape: (batch_size, 1, num_features)
        beta = self.beta_fc.forward(conditioning_vector).unsqueeze(1)    # Shape: (batch_size, 1, num_features)
        
        # Apply layer normalization to the input
        normalized_x = self.layer_norm.forward(x)
        
        # Scale and shift the normalized output using alpha and beta
        out = alpha * normalized_x + beta
        
        return out
