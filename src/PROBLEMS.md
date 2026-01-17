### PB1
After writing the first prototype (*U-net DDPM* with 2 depth + temporal sinusoidal embedding at the bottleneck), it seems that all sampling gives similar images (same colors but different structures)

**Causes:**

1. The model does not use enough the temporal embedding.
2. Not normalized dataset
3. The model predict too often ε ≈ 0 
4. Too small U-net model

**Solutions:**

1. Inject temporal embedding in encoder & decoder, not only in bottleneck
2. Normalize data: ensure they are in range [-1; 1]
3. Increase model parameters (deeper model and/or bigger bottleneck)
4. Check variance during sampling
