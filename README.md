# Under-Construction

## BatchReNorm
Three factors—progress, running_mean, running_std—are random values for the example.

![batchrenorm](images/batchrenorm.png)

1. Both BatchNorm and LayerNorm normalize toward mean 0 and std 1, with BatchNorm normalizing across the batch dimension and LayerNorm normalizing across the feature dimension for each sample independently. The reason CrossQ uses BatchNorm instead of LayerNorm is to match their scales when concatenating current and next inputs, because current_action comes from the replay buffer while next_action is newly sampled, resulting in different distributions.
