import torch
import numpy as np
from typing import List

def systematic_resampling(weights: np.ndarray, M: int) -> np.ndarray:
    """
    Systematic resampling for particle filtering.
    
    Args:
        weights: Normalized weights of particles, shape [N].
        M: Number of particles to resample (output will have M indices).
    
    Returns:
        Resampled particle indices, shape [M].
    """
    cumulative_sum = np.cumsum(weights)
    positions = (np.arange(M) + np.random.uniform(0, 1)) / M
    indices = np.searchsorted(cumulative_sum, positions)
    return indices

def resample_latents(
    latents: torch.Tensor,      # shape: [N, C, H, W] (N particles)
    rewards: List[float],       # rewards for each particle, length N
    ess_threshold: float = 0.5 # ESS threshold (resample if ESS < ess_threshold * N)
) -> torch.Tensor:
    """
    Resample latents based on rewards using systematic resampling.
    
    Args:
        latents: Input latents, shape [N, C, H, W].
        rewards: Rewards for each particle, length N.
        ess_threshold: Resample if ESS < (ess_threshold * N).
    
    Returns:
        Resampled latents, shape [N, C, H, W].
    """
    N = latents.shape[0]
    device = latents.device

    rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
    log_weights = torch.log_softmax(rewards_tensor, dim=-1)  
    normalized_weights = torch.exp(log_weights)             

    ess = 1.0 / torch.sum(normalized_weights ** 2)

    if ess < ess_threshold * N:
        weights_np = normalized_weights.cpu().numpy()
        indices = systematic_resampling(weights_np, M=N)
        
        indices = torch.from_numpy(indices).to(device)
        resampled_latents = latents[indices]
    else:
        resampled_latents = latents 

    return resampled_latents