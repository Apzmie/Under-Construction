## Introduction
Target network has been taken for granted as an essential component for the critic in reinforcement learning methods that reuse past data because the critic's update target includes its own predicted value. However, CrossQ shows that it enables faster learning than SAC even without a target network by applying two factors: BatchRenorm and `(current, next)` concatenation as the critic input. Adding BatchRenorm makes middle values of the network small, reducing the final output magnitude and preventing divergence without a target network. To normalize the current and next batches uniformly, they are concatenated before being passed to the critic. While activation functions like sigmoid or tanh can also make middle values small, values become similar as their magnitude grows, causing vanishing gradients. However, BatchRenorm preserves relative scale differences, avoiding vanishing gradients. Therefore, without such a slowly updated target network, CrossQ—which crosses current and next inputs to compute Q-values—can learn faster.

CrossQ also shows that increasing critic width enables faster learning because BatchRenorm prevents overfitting while a wider critic can capture a broader range of situations. Moreover, CrossQ shows that increasing updates-per-step with WeightNorm enables faster learning because higher updates-per-step without WeightNorm allows weights to grow and overfit even with BatchRenorm, whereas pairing BatchRenorm with WeightNorm cancels out WeightNorm's magnitude component.

CrossQ — [*CROSSQ: BATCH NORMALIZATION IN DEEP REINFORCEMENT LEARNING FOR GREATER SAMPLE EFFICIENCY AND SIMPLICITY*](https://arxiv.org/pdf/1902.05605)<br>
CrossQ+WeightNorm — [*Scaling Off-Policy Reinforcement Learning with Batch and Weight Normalization*](https://arxiv.org/pdf/2502.07523)

<img src="images/twoarm.png" alt="twoarm" width="300">

## BatchRenorm
Three factors—progress, running_mean, running_std—are random values for the example.

![batchrenorm](images/batchrenorm.png)

1. Both BatchNorm and LayerNorm normalize toward mean 0 and std 1, with BatchNorm normalizing across the batch dimension and LayerNorm normalizing across the feature dimension for each sample independently. The reason CrossQ uses BatchNorm instead of LayerNorm is to match their scales when concatenating current and next inputs, because current_action comes from the replay buffer while next_action is newly sampled, resulting in different distributions.

2. The reason CrossQ uses BatchRenorm instead of BatchNorm is to apply the running trend and avoid being heavily affected by spike values. The BatchNorm-normalized value is normalized once more with `ratio` and `differ`. During eval, because it is common to receive only one sample in a batch, the unnormalized value is normalized directly using the stored running values.

3. `ratio_max` and `differ_max` are used to prevent extreme values, while warmup_steps gradually expands the allowed range as training progresses because running values are not accurate early on. Computing `ratio` and `differ` uses division and subtraction between batch and running values to apply the running trend.

## Experiments
Ran on HalfCheetah-v5 for a maximum of 100,000 steps.
### train() vs eval() in Environment Interaction
It is important to set `train()` and `eval()` properly because BatchRenorm's running values are updated whenever it runs in training mode, even outside of gradient update steps. So while it seems natural to use `eval()` outside actual update steps, not setting `eval()` during environment interaction resulted in higher scores. With a batch size of 1, `batch_var` and `x - batch_mean` become 0, making `x_norm` 0 as well, which should distort action sampling. Despite this point, I think the reason it resulted in higher scores is that it might have acted like exploration in the early stages, though it remains unclear and needs more testing and research across several seeds.

### BatchRenorm & Activation Order
It is also important to set BatchRenorm order properly, and there are two choices: applying it before or after the activation. Both worked, but doing so after activation achieved a higher score. I think this is because `BatchRenorm->activation` let the zero-centered mean rise again, whereas `activation->BatchRenorm` enforces zero mean at the end, helping better prevent value growth in CrossQ, where there is no target network and the critic uses its own predictions as targets.

### Policy Delay 1 vs 3 
I compared both, and delay 1 got higher scores than delay 3 in max 100,000 steps. I think this is because delay 1 updates the actor more often, so it makes sense that it gets higher scores in the early to mid stages, whereas if training runs longer into later stages, having more critic updates gives a more accurate critic for the actor to learn from, making delay 3 more advantageous. In particular, if the critic width is increased, there are more parameters to adjust, making this effect even stronger.

### Critic Width 256 vs 512
In the paper, it uses critic width 2048, but it took too long to experiment with, so I compared 256 and 512 instead. Width 256 reached over 6,000 points and performed similarly to TQC (automatic adjustment that I previously implemented), whereas increasing it to 512 reached 7,000 points, outperforming both SAC and TQC. I think this is because without a slowly moving target network, learning can happen faster, and BatchRenorm keeps value ranges consistent, helping prevent explosion and overfitting even when increasing the critic width, so making the critic wider allows learning more expressive representations. However, increasing the actor width would slow down inference and make exploration harder due to overfitting, so keeping it smaller makes more sense.

### CrossQ + TQC?
I wondered if combining CrossQ with TQC to mitigate Q-value over- and underestimation would improve performance, so I tried it. Both TQC (fixed) and TQC (automatic adjustment) showed no performance improvement. I think this is because CrossQ already prevents Q-value overestimation through BatchRenorm, so trying to suppress it further does not make much difference, and it would be better to look at other areas to improve performance further.

### WeightNorm
<img src="images/weightnorm.png" alt="weightnorm" width="200">
The follow-up paper shows that adding WeightNorm allows CrossQ to work well at higher updates-per-step. In my experiments with width 256, the score at updates-per-step 1 was similar to without WeightNorm, but it reached 7,000 points at updates-per-step 2, which is higher. WeightNorm is a method that separates weight magnitude and direction to learn them independently. Putting WeightNorm before BatchRenorm makes the weight magnitude cancel out with BatchRenorm's std due to division, so only the direction affects the output, removing any reason for weights to grow. This solves the prior problem of large weight norms diminishing update effectiveness with high updates-per-step, and larger width and higher updates-per-step with WeightNorm might reach an even higher score.

## Training Progress
![plot](images/plot.png)
This was conducted with critic width 512 and updates-per-step 2 on a Unity task where TwoArm keeps a ball moving without falling. The monitored components are the same as in SAC, and the test reward increased without any problems.

I think the critic loss fluctuated slightly early on because I set `next_state` to 0 at termination and the ball fell a lot at first, making `next_state` 0 in `cat([state, next_state])`, which made batch normalization inaccurate for the actual situation. Nevertheless, I think training progressed well due to `warmup_steps` in BatchRenorm preventing outlier values, and even without it, training might have progressed well because appropriate gradient signals still remained, so it would have just caused a slight misunderstanding and not been a problem.

## Conclusion
PPO is also an algorithm without a target network that uses its own predicted values to compute the critic target, but it does not use past data and uses only current data that is time-continuous, making a target network unnecessary. However, in methods that use past data, data sampled from replay buffer are not time-continuous, so even a more experienced critic can predict inaccurate next-state values for early data due to forgetting, making a target network necessary. Despite this, CrossQ—which reuses past data—shows better performance without a target network and even enables scalability, making it a novel approach.

By the way, my original plan was OneArm pick-and-place in Unity, but I encountered a problem: gripping the object tightly with two fingers causes overlapping, and gripping it lightly can lift it, but moving the arm sends it flying due to inertia. I think this is because Unity's physics calculations are not precise enough to manipulate objects, as its primary focus is game development. Although there are probably ways to make it work, I did not feel the need to spend time finding and trying them in Unity, so I just skipped it. 
