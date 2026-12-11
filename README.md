# Under-Construction

## BatchRenorm
Three factors—progress, running_mean, running_std—are random values for the example.

![batchrenorm](images/batchrenorm.png)

1. Both BatchNorm and LayerNorm normalize toward mean 0 and std 1, with BatchNorm normalizing across the batch dimension and LayerNorm normalizing across the feature dimension for each sample independently. The reason CrossQ uses BatchNorm instead of LayerNorm is to match their scales when concatenating current and next inputs, because current_action comes from the replay buffer while next_action is newly sampled, resulting in different distributions.

2. The reason CrossQ uses BatchRenorm instead of BatchNorm is to apply the running trend and avoid being heavily affected by spike values. The BatchNorm-normalized value is normalized once more with `ratio` and `differ`. During eval, because it is common to receive only one sample in a batch, the unnormalized value is normalized directly using the stored running values.

3. `ratio_max` and `differ_max` are used to prevent extreme values, while warmup_steps gradually expands the allowed range as training progresses because running values are not accurate early on. Computing `ratio` and `differ` uses division and subtraction between batch and running values to apply the running trend.
