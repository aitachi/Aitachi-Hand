## 4  Experimental design and sequential development

The primary training tasks are short paid-velocity variants using the transition equations of Pendulum and CartPole. The motor is fixed. Each 16-stage episode starts near upright. Pendulum torque is −6 times angle minus twice delivered angular velocity, clipped to ±2. CartPole applies the sign of angle plus feedback from cart position and delivered velocities. A missing velocity contributes zero. After failure CartPole charges unit loss per remaining stage. A one-stage delay means the motor receives the previous sample. The request is charged immediately. These tasks differ from standard Gymnasium scoreboards.

### Learning and validation

Each candidate gets 147 batches of 256 trajectories, counting both forced branches and padded slots, or 602,112 slots. Allocate eight pairs per stage per batch. Train on independent uniform quotes from .01 to .20. The smoothed quantile uses weight 1/min(batch,10). The threshold grid runs from 0 to .60 at .005 spacing. Each method selects between two settings using mean plus half lower-decile return on 2,000 new nominal paths. Window options are 8 and 24. Fine search compares 16 time cutoffs by 16 price caps with 147 starts per schedule. Its two objectives are mean and mean plus half lower-decile return.

The main endpoints average three profile-specific means or worst-decile means on 2,000 fresh matched starts each. Profiles use nominal quotes [.01,.10], doubled quotes, or 1.6 times initial velocities. The two primary price ranges are inside training support. Triple prices remain diagnostic. Within each round we adjust two-sided paired t intervals across the prespecified contrasts using Bonferroni at family level .05. The independent units are training draws, not trajectories. Test streams and option selection vary with each draw. There is no correction across the adaptive research program.

### Development results

A170.3 used time and price only. Relative to averaging projected roots, smoothing gains first improved the worst decile by .00425 and .03213 across 30 draws per task. The Pendulum mean difference was unresolved. A170.4 added free absolute angle. The three bins use cut points .06/.16 radians on Pendulum and .02/.04 on CartPole. Add two pooled pseudo-pairs per eight pairs to every bin before smoothing. Relative to time only, tail gains were .00680 and .02798. Neither mean passed. An initial A170.4 run reused training seeds across batches. All its results were excluded before reseeding. The replacement checks 147 distinct collection summaries per block.

---

## 5  Does the tail improvement survive replication?

A170.5 retrained from scratch at known delays of zero and one on each task. Two blocks of 30 fresh draws per cell compare the same angle-aware curve update with four references. Both the grid and the learned policies are calibrated at the target delay. All comparisons include fees.

![Matched latency contrasts with simultaneous intervals](replication.png)

The angle-aware policy improved the lower decile in all 16 contrasts after adjustment. The four mean and four tail differences against the fine grid were positive. Their mean gains ranged from .02378 to .05786, with additional charges of .01232 to .03554. It bought better outcomes at a higher fee. Against equal-access averaging of noisy roots, the two Pendulum mean estimates were small and negative, with intervals spanning zero.

With delayed CartPole, risk weighting relative to the same angle method at λ = 0 cost .00604 mean return [−.00839, −.00370] for a tail improvement of .04139 [.03147, .05131]. These data contradict simultaneous superiority. Training for immediate delivery then transferring to delayed CartPole gave −.55548 compared with −.50046 when fitted to the lag. This last comparison is descriptive across independent training blocks. It cannot identify the effect of an unobserved lag change.
