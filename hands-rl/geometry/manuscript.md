# Contact geometry and feedback in three-finger in-hand rotation

Draft manuscript • Aitachi-Hand research project • Simulation study • Author details pending

## Abstract

Should a robot use a friction estimate to select an initial grasp or to adjust a learned controller during manipulation? We study this question on a fixed-wrist ORCA hand that lifts an unsupported cap, advances it through one revolution by alternating three fingertips, and holds it still. We screen 26 mount translations and alternate discrete pose selection with residual proximal policy optimization (PPO). An additional lookup rule selects a pose before each trial using only training-object probes. We then independently replace the true friction pair with a nominal value at the selector and the online controller, keeping physical friction unchanged. With the same ten policies and 105 matched scenes, informing the selector alone yields 71.6% strict success versus 44.3% when only the online controller is informed. The paired difference is 27.3 percentage points (descriptive 95% crossed bootstrap interval 21.5 to 32.6). Under correct friction information a matched controller without a learned residual reaches 74.3%, compared with 72.4% for PPO. With continuous calibration and noisy material probes, PPO reaches 86.6% versus 87.4% for feedback. Across five profiles, updating orientation gains 11.43 points over a frozen profile. PPO passes 64.95% in MuJoCo and 16.86% in retimed Bullet replay. Sharp hexagons fail throughout. Added stroke recovers 26/140 rounded hexagons but raises overloads. Articulated Bullet feedback yields zero strict passes. With a fixed mount, early versus late hints gain 1.71 points on new starts. In a selected 28 mm replication, an early constant prior passes 223/360 versus 224 with precise readings. Before delayed sensing, replacing nominal input with the prior gains 9.44 and 8.89 points on two new local panels. Excluding 28 mm reduces the waiting gain to 0.91 points [−1.17, 2.99].

![Friction allocation](friction.png)

Figure 1. The physical environment is identical in all four arms. A missing input is replaced by sliding friction 1.2 and rolling parameter 2 mm. Each bar reuses the same 105 scenes across ten seeds. The online branch includes learned and deterministic corrections.

> Keywords    dexterous manipulation / finger gaiting / residual control / friction / reproducibility

---

# 1. Motivation and prior work

## What distinguishes a good initial grasp from a good controller?

A fingertip must release the object to return to the beginning of its stroke. The other contacts then have to carry the load. Initial placement determines which regions of the finger meshes carry that load, while subsequent control changes force and travel within the available reach. A policy trained at a single placement may receive information that it cannot exploit within its action bounds. This motivates comparing where an identical physical parameter enters the system.

Our starting implementation achieved 297 successes in 300 trials with one cylindrical object, one friction pair and three training seeds [9]. This is a narrow benchmark. In the present study we change the objects, perturbations, policy inputs, residual ranges and test distributions. Differences from that historical number cannot be attributed to a single intervention. We therefore construct new, paired controls throughout.

## Relationship to existing methods

Fan et al. [1] studied finger gait planning and robust manipulation with uncertain shape and dynamics. Johannink et al. [2] combined conventional control with residual learning. Qi et al. [3] demonstrated real-world in-hand rotation across diverse objects, with adaptation learned in simulation. Huang et al. [4] applied residual experts to dexterous grasping. These studies establish substantial prior art for each of our controller components.

Closely related work also connects grasp selection to later manipulation. GARL [5] incorporates grasp and hand properties into reinforcement learning for rotation. HANDFUL [6] selects initial grasps according to their suitability for subsequent tasks. We do not claim priority for grasp-conditioned policies, alternating fingers or residual RL. Our narrower contribution is a paired intervention on friction information at two decision points, accompanied by a no-actor control, phase-specific checks and cross-platform replays.

## Research questions

Q1. Does a single mid-training update of the mount improve success over sequential planning? Q2. Does a condition-specific selection rule generalize to new dimensions? Q3. Does the learned residual add value beyond a matched feedback law, and how much does each stage depend on friction information? Q4. How stable are the individual pass decisions across runtime environments?

The first panel was used for exploration. We developed follow-up tests after seeing its failures. The friction allocation analysis is exploratory and the pairwise comparisons were not preregistered. An independent hardware study remains necessary.

---

# 2. Physical model and empirical feasibility

## Objects, contacts and initial uncertainty

We use MuJoCo 3.17.0 with 2 ms steps, gravity, a free cap joint and original distal meshes. There are no extra pads, object actuators or post-lift fixtures. The hand base and wrist remain fixed throughout each episode. The thumb, index and middle finger use ten joint targets. The cap is a 12 mm high solid collision cylinder on a 9 mm radius stand. Inertia follows a scaled version of the prior model. This benchmark studies diameter-mass pairs within one shape family.

| Diameter (mm) | 25 | 26 | 27 | 28 | 29 | 30 | 31 |
|---|---|---|---|---|---|---|---|
| Mass (g) | 1.9 | 2.2 | 3.2 | 2.5 | 2.3 | 3.0 | 3.6 |
| Role | test | train | test | train | test | train | test |

Test offsets are uniform within ±0.65 mm per axis with an additional constant measurement bias within ±0.18 mm. Yaw is uniform over a full turn. Rotation symmetry limits the diversity introduced by yaw. We keep torsional friction at 0.0002 m. We vary dimensionless sliding friction and the rolling parameter, which has units of length. Both values are simulator settings without physical calibration.

## A planar reference and its failure

For two ideal planar contacts with inward radial normals separated by angle θ, equal opposed contact forces along the chord require a deviation (π − θ)/2 from each inward normal. The corresponding Coulomb bound is μ ≥ tan((π − θ)/2). We sample the two closest planned contacts at steps 30, 90 and 150 of a 180-step cycle, retain the largest required coefficient and compare it with the assigned sliding coefficient. This is a surrogate for an unloaded planar grasp. It ignores gravity, rolling moments, tracking error and loss of contact.

The required coefficients range from 0.649 to 0.964. All 312 development probes satisfy this bound, yet only 154 satisfy our dynamic support screen and 46 meet the full task criteria. As a continuous ranking statistic, the pooled friction margin has an empirical area under the ROC curve of 0.524 for strict success. We count ties as half. These probes share geometry and serve for design only.

## Empirical feasible set

A probe counts as supported if it completes 4,060 steps, never returns to the stand after lift, has two loaded fingertips after separation, stays below 6 N per finger and avoids foreign contacts. A candidate needs at least six supported probes out of twelve and over 0.02 rad minimum joint-limit slack across nominal pregrasp and cycle targets. This finite screen provides no proof of force closure or safety.

---

# 3. Geometry search and policy updates

The design variables are fixed mount translations relative to the stock-tip reference. We enumerate the Cartesian product of X = {1.5, 2.5, 3.5, 4.5}, Y = {−3, −1, 1} and Z = {−0.5, 1} mm, plus the origin and the previous (+3, −1.7, +0.5) mm position. The planner recomputes contact points and joint trajectories for each diameter. Diameter is known at deployment. The search does not optimize all six degrees of freedom.

![Support screen](screen.png)

Figure 2. Number of supported probes out of 12 for each of the 24 grid points. The origin and historical reference, omitted here, support 1 and 8 probes. Fourteen of all 26 candidates pass the empirical screen. The plotted vertical offsets are relative to the prior reference frame.

## Alternating optimization

Each candidate receives one placement for each of three training diameters and four friction pairs. Define S as strict success, H as supported completion and ψ as the final net yaw in degrees. The probe score is

> Q = S + 0.25 H max(0, 1 − |ψ − 365| / 20).

Sum Q over development probes and rank eligible poses. We retain the best three (14, 15 and 9) and append historical pose 1. Starting at pose 14, we optimize PPO for 1,280 decisions. We evaluate its deterministic exported actor at all four poses on nine new training-domain scenes. We choose the pose maximizing summed Q, reset the episode, retain the optimizer and train another 1,280 decisions. Seven seeds retained pose 14 and three switched to pose 1. The sequential control computes the same scores but keeps pose 14.

This is one alternating update over a finite set. We claim neither convergence nor continuous joint optimality. The pose search and the 36 intermediate evaluations incur costs beyond the reported policy decision budget.

---

# 4. Residual learning and phase constraints

## Control law

The hand closes with 0.8 mm descent, recenters while lifting and begins rotation at 0.60 s. Three fingers follow a 360 ms cycle offset by 120 ms. A returning finger unloads while the other two receive an opposing Jacobian-transpose correction. The base pinch command is 6.5 and vertical travel includes a phase-dependent 0.15 mm term. We use a 64 ms transition to the hold target followed by 256 ms of holding.

The 16 inputs include progress, scaled height and angular error, two biased horizontal positions, two tilt features, three normal forces, diameter, both friction parameters and three pose coordinates. The three normalized actions adjust vertical travel through a 0.10 mm trajectory difference, pinch by up to 0.35 command units and tangential travel through the difference between 0.320 and 0.330 rad reference arcs. We give the policy simulated state and design metadata. This is privileged observation.

Let b be the smallest second-largest normal force over the last 180 samples. We multiply height and arc actions by clip(b/0.35, 0.25, 1), then subtract 0.35 times clipped height error and 0.65 times clipped angular error, respectively. These corrections also operate when the actor is zero. We bound the first cycle by ±0.35 and the final two by ±0.50. When ahead of the angular schedule we disallow extra positive travel in the last two cycles. Low height prohibits downward correction. Low support reserve prohibits reducing pinch. The common final action box is ±1.

## Training and reward

At each cycle we score 1 minus 0.55 times absolute normalized height error, 0.48 times absolute normalized yaw error and 0.08 times squared scaled tilt norm. A failed cycle incurs 8 additional units of loss, while strict completion earns 8. Terminal costs include capped angular error and the smaller of 3 and the sum of normalized peak angular and linear speeds. A cycle with fewer than two loaded fingers or a force at least 6 N incurs an additional unit loss in the full controller. Removing the terminal speed term leaves all acceptance criteria unchanged.

PPO uses two 32-unit hidden layers, discount 0.96, learning rate 0.0005, 128 steps per update, batches of 32 and six epochs. Training draws the first three friction pairs in Figure 3 with probabilities 0.50, 0.25 and 0.25. Sliding 1.0 and rolling 3 mm are excluded from policy training but present in the geometry screen. They are not unseen by the overall system.

---

# 5. Experimental design and strict endpoints

## Paired tests and follow-up panels

Each panel crosses seven object configurations with five friction pairs and three independent placement seeds per cell. The same 105 scenes are shared within a panel. We train ten PPO policies using seeds 11 through 110 in increments of 11. Most training ablations use the first five. Actor-free controllers run once per scene. We retain all early failures. The 17,745 archived evaluation rows include repeated policies, platform replays and controls. They are not independent samples.

Panel A tests the first design and an exploratory lookup rule. Panel B repeats lookup on fresh placements and adds a tracking correction. Panel C changes the placement seeds again and crosses the friction hints at selection and online control. The panels share object definitions. Diameters 25 and 31 mm extend outside the training range. Diameters 27 and 29 mm interpolate in size with different masses. Held-out geometry plans use known dimensions but their outcomes are excluded from the selector's training table.

## Success and safety

We require net rotation in [360°, 370°] after lift, under 1° maximum reversal, positive progress in every 100 ms rotation window and at least 19 ordered returns per finger. Each return requires unloading for 20 ms, at least 0.10 rad backward motion of a tracked fingertip point and sustained support by the two other fingers. Each digit must contribute more than 0.05 mJ of estimated positive yaw work. The cap center must remain over 2 mm above its starting reference after the lift and the upward axis component must exceed 0.97.

The support requirements in Section 2 also apply. Loaded means above 1 mN. During the last 200 ms the maximum angular and linear rates must stay below 0.1 rad/s and 3 mm/s. A separate 2 ms fail-stop monitor on panel B, seed 11, halted 20 trials for insufficient support and six for hold speed. Of 79 that reached the end, 76 passed. A detected violation is a failure. No guarantee of safe recovery follows from stopping a simulator.

## Statistical unit

We pair policies by scene and training seed, averaging over the fixed friction and placement cells. We independently resample seed and diameter indices with replacement, cross their sampled values and compute 50,000 mean paired differences. The reported intervals are descriptive percentile intervals, conditional on this grid. Seven diameters and three placements per cell limit precision. We make no multiplicity-adjusted or population-level significance claim [7].

---

# 6. What did joint training add?

| Panel A method | Seeds | All scenes | Held-out sizes | All (%) |
|---|---|---|---|---|
| Nominal command replay | 1 | 24/105 | 15/60 | 22.9 |
| IK at historical pose | 1 | 27/105 | 17/60 | 25.7 |
| IK at screened pose | 1 | 30/105 | 17/60 | 28.6 |
| Feedback, zero actor | 1 | 42/105 | 22/60 | 40.0 |
| Alternating PPO | 10 | 405/1050 | 218/600 | 38.6 |
| Sequential PPO | 5 | 201/525 | 104/300 | 38.3 |
| Alternating PPO, first five | 5 | 204/525 | 111/300 | 38.9 |
| Unprojected PPO, retrained | 5 | 140/525 | 79/300 | 26.7 |
| No peak-speed cost, retrained | 5 | 203/525 | 105/300 | 38.7 |
| SAC | 5 | 193/525 | 100/300 | 36.8 |
| CEM | 5 | 197/525 | 103/300 | 37.5 |

Table 1. Matched scenes across methods. IK denotes inverse kinematics with support compensation. Replay records nominal commands separately for each known diameter. SAC uses the same decision budget. CEM fits a linear tanh policy with 16 candidates per generation for eight generations, keeping four elites. Its episode budget is not directly equivalent to gradient updates.

## Small differences between optimizers

On the five matched seeds, alternating PPO gained 38 successes and lost 35 against sequential PPO. The net change was +0.57 percentage points (interval −2.86 to +5.14). Supplying the final policies with the initially screened mount at evaluation yielded 195/525. The speed penalty changed 63 failures to successes but 62 successes to failures. These contrasts provide little support for a specific benefit of either the single pose update or the extra penalty.

## Feedback is a strong control

The full system exceeded retrained unprojected PPO by 12.19 points (5.14 to 19.43). That contrast changes multiple mechanisms, including deterministic correction, action constraints and a penalty. At inference, retaining dynamic corrections but dropping phase restrictions yielded 207/525, while retaining phase restrictions and dropping dynamic corrections yielded 129/525. Neither is a retrained ablation. Servo feedback alone passed 42/105. Thus the observed advantage over unprojected PPO cannot be assigned to the learned component alone.

---

# 7. Conditional pose selection and tracking

## A training-only lookup table

For each eligible pose and training diameter, use the probe corresponding to the requested friction pair. Define V = Q + 0.6 H + 0.2 clip(ψ / 360, 0, 1). For sliding friction 1.1, use 0.6 times V at 1.0 plus 0.4 times Q at 1.2, both at 2 mm rolling parameter. This heuristic was chosen during development. For query diameter d in mm, maximize the following score over eligible poses before grasping.

> R(p,d) = 0.04 Σ Q(p) + Σ exp[−0.6(d − r)²] V(p,r),    r in {26, 28, 30}.

The first sum is over the twelve screening probes for p. This lookup changes the physical starting configuration and can select poses outside the policy shortlist. It does not move the wrist during execution. A deployment would need a repeatable fixture or an equivalent pre-positioning operation.

![Success by object and friction](transfer.png)

Figure 3. Strict success percentages in panel B. Each cell contains 30 paired trials from ten policies and three placements. Rows give sliding coefficient and rolling parameter in mm. The heatmaps use the same scale, with darker cells indicating more successes.

The first panel improved from 405 to 705 successes in 1,050 trials. On panel B, lookup improved from 407 to 720. It recovered 337 trials and regressed on 24. The paired gain was 29.81 points (22.19 to 38.76). Held-out sizes improved from 214/600 to 387/600. Neither result implies success on other shape families.

An extra arc correction combined 0.30 times the policy command, −0.80 times normalized yaw error and 0.43 times scaled rolling offset before projection. Success reached 766/1,050, a further +4.38 points (approximately 0 to 9.52). A tighter residual box changed no binary outcomes in 525 matched runs. At sliding friction 1.0 the tracked controller still passed just 58/210.

---

# 8. Separating geometry from online adaptation

Panel C keeps physical friction unchanged while replacing the reported pair at either input with the nominal values (1.2, 2 mm). A selector receiving true friction can reposition before lift. An informed online controller receives the pair in both the actor and deterministic tracking correction. Diameter and the chosen pose remain visible to the policy. Consequently this is a test of information channels in a specific system. The pose itself may convey friction information.

| Selector input | Online input | All | Held-out diameters | Success |
|---|---|---|---|---|
| True | True | 760/1050 | 407/600 | 72.4% |
| True | Nominal | 752/1050 | 412/600 | 71.6% |
| Nominal | True | 465/1050 | 219/600 | 44.3% |
| Nominal | Nominal | 430/1050 | 207/600 | 41.0% |
| True | True, no actor | 78/105 | 42/60 | 74.3% |
| Nominal | Nominal, no actor | 45/105 | 20/60 | 42.9% |

Table 2. One fifth of the grid already uses the nominal pair. Those cells remain in all denominators. The actor-free control keeps the deterministic yaw, height and contact corrections.

![Paired uncertainty](effects.png)

Figure 4. Paired percentage-point contrasts with 95% descriptive intervals. From top to bottom, the panels are C, B, B, C, A, A and A. The first contrast compares the two single-informed-stage policies.

Providing the true pair only to selection won 310 and lost 23 against informing only online control. The online branch has restricted residual authority, so the contrast does not rule out a stronger adaptive policy. Relative to the matched actor-free control, PPO changed performance by −1.90 points (−5.52 to +2.19). The experiment supports conditioning the pose. It does not establish that PPO is necessary.

---

# 9. Continuous geometry and friction estimation

## Study II • A calibration budget for each cap

We let v = (x, y, z, a, g) specify the fixed mounting translation in mm, a stroke correction and pinch gain. For each trial the hand mount is set before lift. The inverse kinematics path is recomputed at the new mount. During cyclic motion we use q(v) = q₀ + a (q₀.₃₃ − q₀.₃₂), where the two reference paths differ in angular travel. Bounds are [0.6, 6.8], [−3.5, 3], [−2, 2.5], [−2, 3] and [5, 7.8]. This parameterizes a continuous search over commands. Contact switching still makes the objective discontinuous.

For each of 35 cells we score 12 candidates over three generations with two shared placements per generation. The next center averages the top three. Proposal standard deviations shrink by 0.62 per generation. We maximize strict success plus proximity to 365° under the support gate, minimum contact count and clearance bonuses, penalizing angular error and joint slack below 0.01 rad. Scores across generations use different offsets. This creates a selection risk. We independently rescore the top four distinct candidates on six further offsets per cell.

## Inferring a friction class from a material sample

A simulated block slides at 2 m/s while a 15 mm radius sphere rolls at 1 m/s on a matching surface. We measure terminal speeds after 100 ms, adding independent Gaussian errors with standard deviations 0.013 and 0.003 m/s. This requires separate material access. It cannot identify an arbitrary cap through fingertip observations alone.

Four GPU fits each used 1,024 uniform friction samples and 2,048 stochastic linear regressors per output. Mean absolute errors on 512 new samples ranged from 0.0223 to 0.0226 for sliding and 0.085 to 0.086 mm for rolling. We froze the three available fits before the fourth completed. On the first panel, linear inference assigned 40 of 42 lowest-friction cases to the next class. Its mean sliding estimate there was 1.070.

For the next panel we average four noisy probe pairs and choose the nearest of five reference responses in units of sensor noise. This removes the linearity assumption. The cost is four observations and a reference library for the same simulator. We evaluate intermediate materials separately.

> Study II adds 17,610 scored rows. Candidate searches, training, rendering and secondary-engine replays are excluded. Repeated policy runs share physical initial conditions.

---

# 10. When does a learned residual help?

## A matched control law

Every 360 ms the controller corrects height and angular error and adds a rolling-dependent feedforward term. PPO adds bounded corrections to height, pinch and travel. The gain falls with low second-finger force and is reduced at launch and during the final two cycles. Training uses 26, 28 and 30 mm caps, all five friction pairs and 0, 20, 60 or 100 ms observation lag. Each of five seeds trains for 4,096 decisions. The reward adds a strict terminal bonus and penalizes action energy. Grip geometry stays fixed within a trial. The actor-free arm zeros the residual.

![Crossed estimates](paired_ppo.png)

Figure 5. Differences in strict success with descriptive 95% percentile intervals from 20,000 paired resamples of diameters and policy seeds, keeping friction strata and offsets fixed. Only four diameter clusters support the last three comparisons. No correction for exploratory comparisons.

| Design | Matched feedback | With PPO | Difference |
|---|---|---|---|
| Linear estimate | 168/210 | 874/1,050 | +3.24 pp |
| Response matching and reselection | 306/350 | 1,532/1,750 | +0.11 pp |
| Selected brake, fresh offsets | 306/350 | 1,516/1,750 | −0.80 pp |
| Uncalibrated sizes | 151/200 | 804/1,000 | +4.90 pp |
| Independent placement repeat | 153/200 | 772/1,000 | +0.70 pp |
| Pooled affine rule | 154/200 | 740/1,000 | −3.00 pp |

For odd diameters we interpolate or extrapolate from neighboring even sizes, reserving per-size tuning for the calibrated rows. The repeat interval spans −3.3 to +5.0 points. A pooled affine fit on successful training candidates reverses the sign. The apparent advantage is sensitive to geometry and placement.

---

# 11. Which interventions survived testing?

## Distinguishing estimation, tracking and stopping

On the same 350 placements with 20 ms lag, replacing the linear estimate by four-probe matching raised actor-free success from 291 to 312. Reselecting fixtures reduced this to 306, equal to oracle friction. The original grid with feedback passed 257 and fixed cyclic commands on reselected fixtures passed 215. The grid comparison includes changes in pinch and stroke as well as translation.

With 100 ms observation lag, a delayed pose compared against the current target makes progress appear slow. Adding the expected missing rotation of 18.25° × lag / 360 ms to the observed phase after launch raised success from 257 to 306. The paired gain was 14.0 points [6.86, 21.71]. Only the outer observation window is delayed. Joint dynamics, low-level compensation and terminal scoring use the simulator clock.

![Final calibrated panel](locked.png)

Figure 6. Strict success after selecting the brake. Each cell has 10 initial conditions and five policies. Both large caps fail throughout the lowest sliding-friction row.

We selected among five terminal commands on three new calibration placements per cell, using the original continuous designs. The 320 ms stopping phase and final 200 ms speed gates were unchanged. On fresh placements, feedback moved from 304 to 306 passes out of 350. PPO seed 11 moved from 310 to 311. Neither paired interval excludes zero. The full five-seed result is 86.63%. Excluding the lowest sliding setting yields 1,308/1,400 (93.43%), a post hoc subset.

With known friction and zero lag on the historical 105 placements, the new rule passed 441/525 with PPO versus 90/105 with feedback. Prior PPO reached 760/1,050. These placements were already studied and the controller, seed count and training budget changed together.

---

# 12. Transfer limits and physical readiness

## Material and shape shifts

Five additional friction pairs between or outside the five reference combinations gave 147/175 with feedback and 151/175 with PPO seed 11. This uses known diameters and a separate material probe. In a collision-shape stress test we kept mass, inertia and the circular planner fixed. Diameters were 25, 27, 29 and 31 mm. We varied the initial yaw and used three offsets per cell. Mesh extents are checked at model creation.

| Collision profile | Feedback | PPO seed 11 |
|---|---|---|
| Regular 64-gon | 52/60 | 52/60 |
| Oval, minor/major = 0.99 | 29/60 | 30/60 |
| Oval, minor/major = 0.96 | 0/60 | 0/60 |
| Regular hexagon | 0/60 | 0/60 |

The 64-gon control limits the extent to which the failures can be attributed to switching from a primitive to a mesh. A 4% radial reduction at 28 mm amounts to 0.56 mm, exceeding the 0.23 mm nominal indentation. A phase-dependent radial target is a testable next intervention. Changing only circular release and pressure settings did not resolve low-friction failures for the two largest cylinders.

## Secondary dynamics and deployment boundary

We replayed measured distal-link transforms at 2 ms in PyBullet 3.2.7 with convex finger meshes, a fixed stand and a freely simulated cylinder. Position and angular velocity were prescribed for the fingers only. On the first sample of each odd diameter and friction pair, MuJoCo passed 16/20. At both 10 and 100 micrometre mesh margins, 0/20 sustained clearance. We therefore cannot claim engine transfer. Solver parameters and friction conventions are unmatched, and replay omits joint compliance and feedback. This test cannot isolate a solver effect.

The repository includes a 17-axis calibration record. We could not confirm an attached hand, calibrated force sensors, synchronized pose tracking or measured bus latencies. No actuator commands were issued. A hardware trial needs verified axis mapping, force and travel limits, a catch fixture and an independently tested stop. AnyRotate [10] reports real tactile transfer. The current evidence supports a simulation study of information allocation and failure modes.

[10] M. Yang et al. [AnyRotate: Gravity-Invariant In-Hand Object Rotation with Sim-to-Real Touch](https://proceedings.mlr.press/v270/yang25c.html). PMLR 270, 4727–4747, 2025.

---

# 13. Can contour tracking recover rotation?

## Study III • Matched shape and friction strata

Study II left a specific ambiguity. Does failure on a noncircular cap reflect limited finger authority or the use of a circular reference? We held the hand, object mass and inertia rules, controller clock and strict endpoint fixed. The new panel crossed seven diameters, five friction pairs and five profiles, with two offsets per cell. Strategies shared the same 350 starts. Shape, size and initial yaw were known. Friction was inferred with the four-probe library. The mount used the original calibrated continuous design. Study III includes the previously unsuccessful profiles in the denominator.

## A pose-dependent radial correction

For a unit circumradius polygon with vertices v, we fit the support deficit h(a) = max over v of v · (cos a, sin a) − 1. A constant and eight cosine terms encode the symmetry of the profile. Three independent GPU runs used 2,048 sampled angles per profile, each averaging 1,024 stochastic fits. At a radius of 14 mm the hexagon had a root mean square approximation error near 0.012 mm. A support function describes a contact plane. It does not determine which corner of a mesh will touch a curved fingertip.

For each reference sample, J stacks the three contact Jacobians and B inserts one planar radial direction per finger. We add G u to the reference joint angles, where G = transpose(J) inverse(J transpose(J) + 1e-7 I) B. Each component of u is the cap radius times h evaluated at the difference between fingertip bearing and predicted cap yaw. The yaw prediction advances 18.25° per 360 ms cycle, correcting the 20 ms outer observation lag after launch. No generalized force is applied to the cap.

From the second cycle onward we take the 65th percentile of each fingertip load over the lagged cycle. Above-average load moves a finger outward, by 0.04 mm per newton with differences clipped to ±0.45 N. The maximum correction is only 0.018 mm. A matched arm removes this term.

## Scope of policy learning

We trained residual PPO independently for 2,048 and 4,096 decisions per seed (11, 22 and 33). The policy observed the same 16 features as in Study II. The planner had profile information. The actor received no explicit profile identifier. All five shapes occurred during training. This evaluates control with a supplied contour, not category discovery. Three training diameters and seven calibrated fixture sizes preclude a claim of zero-shot hardware transfer.

---

# 14. Effects of geometry and control authority

![Contour ablation](outline.png)

Figure 7. The four bars use the same 70 scenes per shape. PPO averages three seeds. The initial-profile arm freezes the orientation at pickup. The circular plan omits the pressure term. Separate paired ablations below isolate both changes.

| MuJoCo arm | Passes | Rate | 4% oval |
|---|---|---|---|
| Circular reference | 147/350 | 42.00% | 0/70 |
| Frozen orientation + pressure | 188/350 | 53.71% | 10/70 |
| Dynamic contour alone | 227/350 | 64.86% | 49/70 |
| Dynamic contour + pressure | 228/350 | 65.14% | 46/70 |
| Same + PPO, 2,048 steps | 682/1,050 | 64.95% | 144/210 |
| Same + PPO, 4,096 steps | 681/1,050 | 64.86% | 141/210 |

Updating orientation at matched pressure gained 11.43 points [9.14, 14.00]. Pressure redistribution recovered six cases and lost five. At equal geometry, PPO recovered 18 and lost 20 relative to feedback, a difference of −0.19 points [−1.33, 0.86]. Doubling the training budget gave no aggregate gain. Intervals resample seven diameters and, where applicable, three seeds independently while holding the friction and shape strata fixed. These are exploratory comparisons with few clusters.

At sliding friction 1.0, feedback passed 37/70. A targeted search found three 30 mm candidates with a successful initial trial. Each was replayed on the same 40 new starts and passed 3, 1 and 10 times respectively. None of the corresponding 31 mm circular candidates passed screening. We kept these searches separate from the main panel.

---

# 15. What transfers to a second engine?

## Dynamic fingertip proxies and a free cap

We tracked measured ORCA distal mesh transforms with three 15 g dynamic proxies in PyBullet. At each step we reset their velocities toward the next target. Only the fingertips and stand interact with the free cap. We shifted targets inward by 0.08 mm, using a 0.01 mm finger margin and contact stiffness and damping settings of 5,000 and 4. These are surrogate settings. The replay cannot demonstrate articulated torque control. Work uses contact-force moments in Bullet and omits intrinsic contact torques unavailable in that trace.

On a single development start, none of 168 stiffness and stroke-offset candidates, 120 dynamic proxy settings or 160 tangential scaling candidates passed. Repeating an interior gait cycle while keeping the 8.12 s window fixed yielded two passes in 216 tests. We locked the passing setting nearest 365°. We also tested a clock that adjusted progression from lagged Bullet yaw, bounding the phase increment between 0.85 and 1.35 samples per step. On 40 fresh 28 mm round starts, rigid and unretimed controls passed zero, fixed 22-cycle replay passed one and feedback timing passed two.

![Timing and friction](timing.png)

Figure 8. Each stratum contains all five shapes. The feedback clock changes progression along the recorded trajectory. PPO labels identify the policy producing that trajectory. The policy does not execute inside Bullet.

On all 350 starts, feedback trajectories passed 46 cases with fixed timing and 64 with retiming. PPO trajectories improved from 134 to 177 out of 1,050 (+4.10 points [1.62, 6.29]). Requiring success in both engines retained 59/350 for feedback and 163/1,050 for PPO. Neither trajectory source met the target.

---

# 16. Failure analysis and replication

## A persistent failure at corners

The regular hexagon failed every main-panel test. With a radius of 14 mm its support changes by about 1.88 mm between a vertex and a face normal. The maximum pressure correction is under 1% of this excursion. Even an accurate scalar profile cannot guarantee that the two loaded fingers provide opposing contact normals during regrasp.

We tested an alternative lookup of per-finger displacements from exact mesh distances at 2° yaw intervals, applying two inverse-kinematics corrections at each grid point. Four scale factors across three diameters and 20 starts each gave 0/240. In a separate 28 mm panel, we varied static indentation, force integral gain and readout delay. None of 288 runs passed. Maximum net turn was 64.47°. These interventions reused placements within panels. They are diagnostic trials, not independent draws from a population of objects.

## Generalization and robustness

At four outer-loop observation delays (0, 20, 60 and 100 ms), feedback passed 114, 114, 113 and 116 of the same 175 fresh scenes. Policy seed 11 passed 115, 113, 115 and 113. These marginal counts do not measure sensitivity to real actuator delays. Within the main panel, sliding friction 1.0 yielded 109/210 with PPO. Across the full matrix PPO passed 184/210 on cylinders and 0/210 on hexagons.

A useful next test is an explicit contact schedule that chooses face pairs before crossing a vertex and rejects proposals with inadequate force closure. It should be tested on unseen corner radii with measured fingertip compliance. Current results cannot distinguish all effects of contact geometry, object pose estimation, unmodeled elasticity and numerical contact resolution. We did not move physical hardware.

## Reproducibility and reporting units

[Study III scripts and measurements](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/profile) retain scores, trial keys, training logs, final actor parameters, search failures and the four rendered trajectories. The main MuJoCo comparison contains 3,500 scored rows. The two replay clocks add 2,800 paired outcomes. We do not pool engine results as independent cases. Truncated reference runs retain their failure labels. The new homepage GIF selects four successful 4% oval examples at sliding coefficient 1.0. The featured actor passed 7/14 in that subset.

> The robust effect in Study III is updating contact geometry during motion. Neither the extra pressure term nor the longer PPO budget established a consistent advantage. The 90% all-condition objective remains unmet.

---

# 17. Study IV • Does feedback protect the handoff?

We froze the success criteria and tested 560 additional scenes. Seven diameters, five friction pairs, eight profiles and two starts per cell were crossed. The new profiles were hexagons rounded with arc radii of 90%, 65% and 30% of the outer radius. Training used 95%, 80% and 50% instead. Diameter, geometry and initial yaw remained available.

## Controllers and estimands

All controllers include contour tracking and cycle-level compensation for vertical drift and lost travel. On the three most angular profiles we approximate the radial pregrasp boundary and predict mesh gaps at six-step intervals. A leaky force integral modulates each fingertip. If either supporting finger carries less than 0.16 N early in a handoff, the releasing finger receives an inward correction. This local reflex uses the preceding 2 ms physics step. Cycle feedback has a 20 ms delay.

Each learning method used four seeds and 8,192 decisions per seed. We trained with the original contour controller and introduced the intervention at evaluation. Seeds 11, 22 and 33 used Linux and seed 44 used Windows, confounding training platform with seed. All test simulations ran on Linux. Every policy reused the same 560 initial conditions.

| Controller | Hits | Trials | Rate | Change (pp) | 95% interval |
|---|---|---|---|---|---|
| Original feedback | 306 | 560 | 54.64% | 0.00 | |
| Modified feedback | 306 | 560 | 54.64% | reference | |
| PPO | 1236 | 2240 | 55.18% | +0.54 | -0.40 to 1.61 |
| SAC | 1241 | 2240 | 55.40% | +0.76 | 0.18 to 1.47 |
| TD3 | 1224 | 2240 | 54.64% | 0.00 | -1.29 to 1.21 |
| TRPO | 1227 | 2240 | 54.78% | +0.13 | -0.58 to 0.94 |

We independently resampled diameter and training seed blocks 100,000 times per method. CPU recomputation matched every GPU sum. The percentile intervals are exploratory and omit multiplicity correction. SAC recovered 47 trials and lost 30 relative to modified feedback. Its small advantage does not establish broad superiority. Every method failed on all sharp hexagons.

---

# 18. A successful lift can precede a failed handoff

The number of sharp hexagons raised by more than 2 mm at 0.6 s increased from 12 to 70 out of 70. The number reaching 6 N increased from zero to 28. A low-force failure can look safer when the object never leaves the stand.

## Interlock and stroke ablations

On 210 new placements, freezing the releasing joints during low support using a three-sample check at 0.2 N, with extra relief above 2.8 N, increased sustained support from 8 to 33 trials. Overloads fell from 74 to 40. None passed. The combination does not isolate each component.

On another 210 placements we increased stroke in units of the stored trajectory increment. For the 65% fillet, zero, three, six and nine units yielded 0, 0, 13 and 4 passes out of 70. We fixed six units and drew four fresh placements per diameter and friction pair.

| 65% fillet confirmation | No extra stroke | Six units |
|---|---|---|
| Strict passes | 0 / 140 | 26 / 140 |
| Final angle in range | 0 / 140 | 44 / 140 |
| Sustained support | 69 / 140 | 66 / 140 |
| Peak at least 6 N | 26 / 140 | 40 / 140 |
| Median net angle | 304.82 deg | 350.13 deg |

The comparison supports a profile-specific improvement with a force penalty. We selected this gain after the primary experiment and exclude it from the main success rates.

## Offline search

We separately explored 56, 28 and 40 starts with increasingly flexible searches. The last compared 28 simulated candidates per cycle using privileged state copies, vertical and angular adjustments and terminal velocity costs. Two selected trajectories reached 364.94 and 364.40 degrees and settled without returning to the stand. Both temporarily lost all fingertip support. The first reached 8.99 N, reversed by 9.98 degrees and completed only 10, 8 and 14 valid exchanges. Neither qualifies as continuous supported rotation. Such search cannot estimate online performance.

---

# 19. Articulated closed-loop transfer

A fixed-carpus, 16-joint Bullet model replaced fingertip trajectory replay. The controller reads Bullet contacts, poses and joint velocities. MuJoCo supplies bias, forward kinematics and local trajectory queries but never advances the object in these trials. We test a common model-based controller under two dynamics solvers.

## Contact and actuator limits

We used joint gains fitted on earlier free-space excitation. Two controllers and two Bullet contact settings shared 100 new scenes. Each pass requires continuous two-finger support after lift-off, peak force below 6 N, and the full rotation, exchange, clearance and stopping checks.

| Controller and engine | Pass | Support | Overload | No return |
|---|---|---|---|---|
| Gap guard, MuJoCo | 46 | 46 | 17 | 52 |
| Gap guard, Bullet default | 0 | 67 | 97 | 84 |
| Gap guard, Bullet 3000 N/m | 0 | 90 | 100 | 72 |
| Force integral, MuJoCo | 46 | 50 | 13 | 69 |
| Force integral, Bullet default | 0 | 67 | 94 | 85 |
| Force integral, Bullet 3000 N/m | 0 | 95 | 100 | 80 |

On 36 additional paired scenes reducing the motor limit from 1 to 0.08 Nm reduced overloads from 35 to zero, but sustained support declined from 26 to five. A force-responsive limit capped at 0.16 Nm produced zero overloads and eight sustained-support episodes. All failed.

## Interpretation

Force and work depend on solver reporting. Bullet work uses contact forces and their moment arms. Explicit torsional moments were unavailable in that calculation. Free-space agreement is insufficient evidence for loaded calibration. Neither the magnitude of this transfer gap nor the method ranking should be extrapolated to hardware. Scripts and results are available in hands-rl/hx_*.py and hands-rl/handoff.

---

# 20. Information timing with a fixed action set

## What can be identified?

Selecting a grasp can change reachable states. The earlier 27.3-point difference compares two intervention packages. To isolate a narrower question we fix the mount chosen with nominal coefficients and vary only two friction inputs to the same residual and deterministic correction. We reuse ten frozen PPO policies on 105 fresh placements spanning seven diameters and five material settings. Kinematics and contact history remain observable. The initial pose cannot encode the assigned friction label, although the physical trajectory can reveal friction.

Every episode reserves one simulated parameter reading. We reveal it on calls 1–10, 11–20, both or neither. Sham readings are independent material draws shared by the two timing controls. In the nominal material stratum the first four arms agree exactly. All episodes enter the denominator. Only 732 of 1,050 nominal runs reached call 11. Timing includes this opportunity effect. Conditioning on survival after treatment would change the comparison.

|Input schedule|Pass / 1,050|Success|
|---|---|---|
|Nominal throughout|443|42.19%|
|True early|467|44.48%|
|True late|449|42.76%|
|True throughout|477|45.43%|
|Sham early|449|42.76%|
|Sham late|452|43.05%|

## Sensitivity to the unit of inference

Early minus late is +1.71 points. A two-sided seed sign-flip test gives an unadjusted p of 0.031 under sign symmetry with scenes fixed. Resampling seeds and scene IDs independently 20,000 times gives a descriptive percentile interval of −0.76 to +4.57. Both windows versus nominal gain 3.24 points [0.48, 6.86]. Multiple exploratory comparisons and few physical configurations limit inference. No real sensor cost was measured.

## Cost and decision rights

Let V(w) be expected binary success under schedule w and c(w) its acquisition cost in success units. Net advantage is V(E) − V(L) − c(E) + c(L). Equal prepaid costs cancel algebraically. A surcharge above 0.0171 would reverse the point estimate. This sensitivity bound grants no evidence that physical sensing is affordable. Nor does a fixed mount identify how timing would matter if the hand could regrasp freely.

---

# 21. From material hints to actuator disturbances

## A second intervention family

In five vectorized simulators we inject independent signed disturbances of magnitude 0.18 per actuator for 16 steps. The policy has no direct disturbance channel. A downstream controller cancels the current disturbance during either the first or second eight steps. Matched sham corrections use independent signs. Early and late reserve the same eight readings. Future shocks are independent of past state and rewards. This is an oracle cancellation test, distinct from estimating a persistent material parameter.

Scaling the command to 0.64 leaves room for both disturbance and sham without clipping. Identical initialization, paired random draws and per-cycle object spawning couple nine arms. Cancellation throughout must reproduce the scaled clean trajectory in success, outcome and duration. All 450 evaluations passed this check on 64 starts each. Shared starts and alignment branches are dependent.

![Timing and scale](../cross_task/stages/stage.png)

Figure. Left, the ORCA difference by diameter. Right, the actuator reserve changes PPO success even without disturbances. Hopper falls from 95.00% to 37.19%. Perfect cancellation therefore restores a different controller from the original.

## Generalization test

We screened 19 algorithm settings plus six continuation branches in all five tasks with three seeds. These short runs reveal sensitivity and floor effects. We then trained PPO, adaptive PPO and TRPO at the reference budgets with five seeds. Choosing the better window from four other tasks on seeds 101–303 and applying it on seeds 404 and 505 gave 67.03%, 78.75% and 80.63%, respectively. With no cancellation under disturbance the corresponding means were 71.09%, 79.22% and 84.22%. This retrospective transfer rule does not establish a reusable gain.

Unlike active measurement policies [10,11], the schedules are fixed. The contribution under study is a controlled diagnostic of when a signal helps. We do not claim priority for cost-aware observation or a new policy optimizer.

---

# 22. Local priors and the precision of a reading

## Follow the concentration of the effect

Of the 18 net additional successes with early versus late information, 17 occur at 28 mm. A separate marginal partition assigns all 18 to rolling parameter 3 mm. We selected a local replication panel after this inspection. We crossed three diameters (27, 28 and 29 mm), three rolling values and eight fresh placements per diameter with the same ten policies. Sliding friction was 1.2. Positions were paired across materials. All 480 policy–scene pairs at 27 and 29 mm failed under every schedule.

|28 mm cap|Nominal|Early|Late|Both|Sham early|Sham late|
|---|---|---|---|---|---|---|
|2.75 mm|80|80|80|79|80|80|
|3.00 mm|19|61|22|61|61|20|
|3.25 mm|0|0|0|0|0|0|

Table. Each cell counts strict passes out of 80. The sham uses a draw from the three high rolling values, independent of the actual material. Coincidental matches are possible. Equal totals do not imply identical individual decisions.

Across the 720 pairs, early minus late was +5.42 points [1.39, 10.00]. Early true minus early sham was 0.00 [−1.53, 1.39]. The crossed bootstrap resamples the ten training seeds and 24 placement IDs, keeping all three materials together within each placement. The effect concentrates between failure and saturation. Both the target population and the sham distribution differ from the broad panel.

## Does a fixed correction suffice?

A third panel used 12 new placements of the 28 mm cap, paired across all three rolling parameters and ten existing policies. Only the first ten calls received a non-nominal hint. True readings passed 224/360 versus 152/360 nominal. Constant hints of 2.75, 3.00 and 3.25 mm passed 207, 223 and 221. True versus fixed 3 mm gained one success and lost none, a difference of +0.28 points [0.00, 1.67]. At 3 mm both passed 104/120. At 3.25 mm all failed. This panel cannot establish equivalence or justify a universal prior. In this narrow range the selected constant explains almost all of the nominal contrast without acquiring a reading.

## Interpretation

A plausible mechanism is the explicit rolling-dependent correction in the third action, which shifts the command by 0.43 per millimetre of rolling parameter before projection. An early change can preserve access to later actions. The same input also enters the policy network. Isolating the deterministic path from the learned path requires a further factorial intervention. A timing effect alone does not establish the value of measuring the precise parameter.

---

# 23. Optimizer transfer and loaded contacts

## B. Change one update rule

After an update we measure the mean Gaussian KL on the collected states. The next Adam learning rate is multiplied by the square root of 0.02 divided by KL, limited to [0.7, 1.3], then bounded to [0.000075, 0.0009]. The five-task mean native success moves from 90.13% to 90.50%. This small increase reverses the direction of previous cohorts. It does not justify default adaptation.

A further five seeds per locomotion task reused the full training budget and replaced the 0.64 reserve with hard saturation at the actuator limits. The clean arm retains the original action in both cohorts. Combining only those clean arms gives ten paired training seeds per task. The two-sided seed sign-flip p values are 0.656 and 0.680.

|Task|Native PPO|Native adaptive|Change in points|Seed range of change|
|---|---|---|---|---|
|Hopper|96.72%|94.06%|−2.66|−31.25 to +25.00|
|Walker|87.34%|91.41%|+4.06|−67.19 to +35.94|

With saturation, PPO early versus late was 97.19% versus 94.69% on Hopper and 84.69% versus 85.94% on Walker. Seeds differ between reserve protocols. A separate nine-run GPU check yielded short-budget native Hopper SAC success of 81.25% locally and 98.96% remotely. Legacy SAC-TR matched SAC totals within each runtime (see Section 39). Library versions, hardware and random draws were not isolated. We retain both records and do not pool them.

## C. Paired closed-loop transfer

We paired 72 starts across three diameters, two materials, three profiles and four placements. Both Bullet conditions had a 0.16 Nm ceiling. The adaptive limit used previous fingertip forces.

|Simulation|Strict pass|Peak at least 6 N|Sustained support|
|---|---|---|---|
|MuJoCo|36|13|38|
|Bullet fixed|0|4|12|
|Bullet adaptive|0|0|11|

MuJoCo passed 17/24 round, 19/24 rounded and 0/24 sharp caps. Eliminating overloads did not restore two-finger support or strict rotation in Bullet. The next calibration target is loaded force and slip during release, with controller gains frozen before validation. No physical hand trial was conducted.

---

# 24. A fixed prior is a competing decision rule

## Target and cost model

Let Y be strict success under a frozen controller. For each episode compare an explicit reading R with a fixed prior P. The gross difference is Pr(YR=1, YP=0) minus Pr(YR=0, YP=1). A reading improves net expected success only when this difference exceeds the incremental cost per episode in success units. Near-zero differences can arise from a useful prior, cancellation of opposite changes, failure of both policies or ceiling effects. We retain both disagreement counts. This accounting identity does not establish statistical equivalence.

A preselected high prior uses sliding friction 1.2 and rolling parameter 3 mm on calls 1–10. The reference uses 1.2 and 2 mm throughout. A single simulated measurement either supplies the true parameters or adds independent Gaussian errors with standard deviations 0.05 and 0.25 mm. A four-call delay consumes the first four opportunities. Calls after 10 revert to the reference. We charge a fixed acquisition cost even if control terminates before delivery. This is a cost sensitivity analysis. No sensor, cost or latency model was fitted to hardware.

## Physical panels and paired design

Panel A uses 27–29 mm caps, four profiles, six materials, two starts per diameter and three trained policies. Panel B tests a selected 28 mm round cap, six fresh starts, three high rolling values and ten policies. Panel C uses 26 and 30 mm caps, three profiles, three fresh starts per diameter and three other policies. The mount is selected by diameter using nominal material. Cases reuse initial positions and sensor errors across comparable conditions. We pair policies and resample policy seeds and starting positions independently 100,000 times, preserving the materials and profiles within position. Every interval is descriptive. Each panel has only six position clusters.

|Panel|Pairs|Nominal|Prior|Exact|Noisy|Late|Both|
|---|---|---|---|---|---|---|---|
|A|432|50|52|53|54|49|51|
|B|180|78|114|114|108|98|95|
|C|324|44|47|44|45|44|42|

Table. Pass counts for each information schedule. Noise plus delay retains a single noisy reading. Costs of 0 to 5 percentage points are tabulated in cost.csv. Previous exploratory data informed the choice of prior and target region. None of these panels represents a blind sample of a real deployment population.

---

# 25. Through which path does information act?

## Residual policy and deterministic feedback

We cross two switches with exact readings. The neural branch supplies the three learned commands, with a gain of 0.3 on the third. The explicit branch adds a correction of −0.8 times the third observation plus 0.43 times the rolling offset in millimetres. Removing both leaves the base trajectory and the same contact and braking safeguards. The contrast therefore estimates the added corrections given a common safety layer. The interaction is the joint success rate minus each single-branch success rate plus the base rate.

|Panel|Base|Network|Explicit|Joint|Prior to net|Prior to explicit|
|---|---|---|---|---|---|---|
|A|42|45|51|53|51|51|
|B|30|36|110|114|113|114|
|C|42|41|45|44|44|44|

An additional intervention keeps both branches enabled but sends the prior to just one path during the first ten calls. The remaining path still receives the true reading. This isolates the information routing decision from the availability of an action correction.

In panel B removing explicit feedback costs 78 successes. Removing the network costs four. This contrast is conditional on the target region. In panel A every oval and sharp hexagon fails. In panel C every high rolling value fails. Similar aggregate rates cannot certify substitutability under these floors.

## General control benchmark

The second experiment uses a fixed, known positive actuator-bias prior of 0.12. Each actuator draws a constant offset uniformly between 0.06 and 0.18 for the first 16 steps. Exact cancellation, noisy sensing (standard deviation 0.06), four-step delay, their combination and sign reversal are evaluated on matched starts. A wrong-sign prior compounds the disturbance. Actions saturate at the native limits. Exact cancellation must recover native success, outcome and duration for every episode.

This protocol gives the prior the generating mean by design. It measures robustness to residual uncertainty and misspecification. Unlike online system identification [12], it does not train an estimator. The matrix targets 19 configurations and six shared-initialization branches across five tasks and three seeds. We report only finished cells. A common budget in transitions does not imply equal computation or sample independence.

All 300 jobs finished. After the Section 39 exclusion, 24 configurations qualify (207,360 episodes). The prior improved 8 configuration means, reduced 13 and left 3 unchanged. Under sign reversal 22 declined. Shared tasks and branches preclude treating this as independent replication. All 15 legacy SAC-TR runs are excluded. PPO mean success rose from 83.44% without cancellation to 85.94% with the prior. Exact cancellation scored 84.90%. Reversing the bias lowered success from 78.02% without correction to 66.35% with the same prior. This counterexample rules out unconditional deployment.

---

# 26. Operational tests for the other two studies

## B. Replay versus retraining

Previous short Hopper SAC retraining produced differing endpoint rates across machines. To hold training and initial conditions constant we fitted three 16,384-transition SAC policies on Linux CPU, saved the actor tensors and 128 initial joint positions and velocities per seed, and replayed the same numerical fixtures on four runtimes. Seeds 101, 202 and 303 passed 128, 53 and 128 episodes respectively on every runtime. We count first-episode outcomes. These are only three policies.

|Runtime|Pass / 384|Changed labels|Changed duration|Max initial action gap|
|---|---|---|---|---|
|Linux CPU reference|309|0|0|0|
|Windows CPU|309|0|76|4.18e−7|
|Windows GPU|309|0|83|4.18e−7|
|Linux GPU|309|0|78|2.99e−7|

Table. Absolute first-action differences are upper bounds rounded upward. Agreement on this endpoint coexists with timing differences. The replay cannot identify the source of retraining differences. We next need matched replay buffers, update minibatches, training randomness and intermediate checkpoints. Version and device effects remain confounded.

## C. Support without angular transport

Two new panels each pair 36 starts across three profiles, three diameters and two materials. The Bullet adaptive torque ceiling stays at 0.16 Nm. Support requires at least two contacts and all 4,060 steps. At nondefault stiffness, joint contact damping is set to 4.0. This is a joint change in stiffness and damping.

|Panel and contact setting|Strict pass|Full support|Median spin (deg)|
|---|---|---|---|
|1 / MuJoCo|17|19|363.91|
|1 / Bullet default|0|4|10.53|
|1 / Bullet 1000 N/m|0|20|2.04|
|1 / Bullet 3000 N/m|0|20|4.26|
|2 / Bullet 1000 N/m|0|18|2.12|
|2 / 1000 N/m, no rolling resistance|0|25|3.68|

Table. Removing rolling resistance is a diagnostic outside benchmark conditions. The same support trend appears on new starts, but sustained contact is insufficient for useful rotation. A follow-up needs object-relative tangential velocity, torque around the cap axis and slip synchronized to the release of each finger. No hardware inference is justified.

---

# 27. An operational alternative to waiting

## Change the action taken before delivery

A delayed controller must act before it receives a reading. We compared two defaults for those first four calls. From call five through ten both controllers use the same exact measurement. On six new placements of the targeted 28 mm round cap with three rolling values and ten policies, the nominal wait passed 91/180. The prior wait passed 108/180, gaining 24 cases and losing seven. The paired difference is +9.44 points [0.56, 18.33]. Immediate exact readings also passed 108. No evidence of a benefit from adding noise follows from the observed increase of four successes with noisy delivery.

![Prior fallback](../cross_task/priors/prior.png)

## Remove the exact match from the material grid

We excluded 3 mm and tested six nearby rolling values on another six fresh positions. The prior wait passed 214/360 and the nominal wait 182/360. The difference was +8.89 points [4.44, 13.61]. Against immediate exact sensing (200 passes), the prior wait gained 3.89 points [−0.83, 8.33]. The fixed prior alone passed 204. The extra ten passes with delayed sensing correspond to a break-even incremental cost of 2.78 points before accounting for uncertainty.

At 3.05 mm, prior wait versus nominal wait was 29 versus 8 out of 60. All failed at 3.20 mm. The two follow-ups share policies and were designed after inspecting earlier data. They support a local fallback effect. A matched test on independently trained controllers, different objects and real sensor delays remains necessary.

---

# 28. Does the waiting advantage survive a change of object?

## External diameter test

We removed 28 mm entirely. Four frozen policies (77, 88, 99 and 110) encountered 26, 27, 29 and 30 mm caps with round, mildly elliptical or rounded hexagonal profiles. The sliding coefficient was 1.2. Rolling values were 2.05, 2.45, 2.95 and 3.05 mm. Each diameter used four fresh positions shared across materials, profiles and policies. The two waiting arms received the same reading on call five. All initial conditions, including early failures, enter the comparison.

|Diameter|Pairs|Fixed prior|Immediate exact|Nominal wait|Prior wait|
|---|---|---|---|---|---|
|26 mm|192|47|61|59|57|
|27 mm|192|49|48|49|47|
|29 mm|192|65|62|63|63|
|30 mm|192|42|39|36|47|
|Total|768|203|210|207|214|

Prior wait gained 18 episodes and lost 11. Its advantage shrank to +0.91 points [−1.17, 2.99]. We resampled policy seeds and positions within diameter 100,000 times, keeping the four diameters fixed. Excluding 30 mm reverses the sign (−4/576). Both high rolling levels failed throughout, accounting for 384 pairs. This outcome limits the previous finding to a selected operating region. These are new placements and a change of target distribution. Policies were reused from earlier studies.

## Identification from physical history

A ridge regression with penalty 10 predicts the rolling parameter from four ten-dimensional physical observations. The intercept is unpenalized. Standardization uses 93 eligible prefixes from 96 calibration episodes. Predictions are clipped to 2–3.2 mm. Neither assigned material nor explicit friction channels enter the predictor. All test arms use the prior before call five. Training uses diameter 28, policies 11–33 and four materials. Evaluation changes the policies, materials and placements, retaining 28 alongside 26 and 30 mm. This is a small linear identification control. Delayed-policy imitation [13] and online identification [12] remain stronger comparisons.

Of 216 test episodes, 195 reached call five. On these, absolute error fell from 0.425 mm for a constant 3 mm and 0.379 mm for the calibration mean to 0.248 mm. Success remained 83/216 with either regression or the prior. Delayed exact readings passed 87. More accurate identification alone did not improve binary success.

---

# 29. Measurement selection and robustness checks

## Buying a reading only after predicted mismatch

A retrospective rule requests a reading when the prediction differs from the prior by more than 0.25 mm. All actions up to the decision match exactly across the stored arms. The rule has no access to the outcome or true friction at selection. We assume immediate availability after the request on call five. This favors the gate if sensing takes time. The 96 calibration trials are reported separately and excluded from the marginal-cost calculation.

|Schedule|Reads|Success count|Net at 1 point|Net at 5 points|
|---|---|---|---|---|
|Prior only|0|83|38.43%|38.43%|
|Estimated value|0|83|38.43%|38.43%|
|Read whenever eligible|195|87|39.38%|35.76%|
|Mismatch rule|121|85|38.79%|36.55%|

Table. Net utility is the number of successes less the stated cost per reading in success units, divided by 216. A uniform random choice of 121 of the 195 eligible cases yields 85.48 expected successes. This rule provides no demonstrated selection benefit. The measurement decision should be tested against predicted action value, including uncertainty and delay.

## B. Fixed-policy CPU replay under pitch offsets

We perturbed the saved Hopper initial pitch by signed offsets of 0.1, 0.2 and 0.3 radians, using the same sign per start across levels. Among 1,152 paired episodes on Linux and Windows CPUs, 218 durations and one success label differed. At 0.3 rad, seed 202, zero-based index 127, Linux terminated after 50 steps with failure and Windows after 51 with success. The runtimes differ on multiple dimensions. The mismatch repeated on a second replay with identical signed offsets. This does not attribute the difference to the operating system alone.

## C. Separate contact stiffness and damping

A new 36-start panel crossed stiffness of 1,000 and 3,000 N/m with damping settings of 1 and 4. Sustained two-finger support over 4,060 steps occurred in 21, 21, 23 and 22 trials, respectively. Median rotation was 0.22°, 2.54°, 2.72° and 3.94°. No Bullet condition exceeded the force threshold or passed. MuJoCo passed 17/36. Improving support in isolation still fails to generate adequate rotation. The next calibration should measure signed tangential impulse and object-relative slip at matched release events.

---

# 30. Does predicting the value of a reading help?

## Paired supervision and held-out decisions

We compared four actions after a common prefix of four calls using the 3 mm prior. The controller can retain the prior, receive an exact reading on call five, receive it on call seven or receive a noisy reading on call seven. The last condition adds one Gaussian rolling error with standard deviation 0.25 mm. The controller reverts to nominal after call ten. Requests are charged at call five even if the trial ends before delivery. All simulated arms must agree on their physical prefixes.

For 288 calibration episodes we recorded each intervention and its paired change in strict success relative to retaining the prior. For 262 eligible prefixes we fitted independent linear ridge regressions to each change and to the rolling parameter, using only the standardized physical history. We use penalty 10 and an unpenalized intercept. The value rule requests a reading when predicted gain exceeds 0.01. The mismatch rule requests one for a predicted deviation above 0.25 mm. Both are evaluated by selecting among paired outcomes. This design tests one decision and assumes no effect of measurement before delivery.

Calibration used diameters 26, 28 and 30 mm, round and mildly elliptical caps, and policies 11, 22 and 33. Testing changed all policy seeds, diameters, materials and placements. The test also included rounded hexagons. Of 384 held-out episodes, 324 reached the decision. The remaining 60 enter every denominator. This control addresses a narrower question than learning a sensing policy [11] or modeling adverse effects of observation [14].

|Delivery|Always read|Value rule|Reads|Matched random|Net gain, points|
|---|---|---|---|---|---|
|Immediate|96|104|91|106.07|−1.80|
|Two calls late|97|104|133|104.66|−1.91|
|Late with noise|97|106|100|105.99|−1.30|

Table. Counts out of 384. Matched random is the expected count for uniform selection among eligible cases at the same read budget. The reference without measurement passed 110. The final column charges one success point per read. For immediate readings the crossed interval for net gain is [−4.15, 0.57] points, conditional on the fitted model.

## Failure analysis

Immediate exact readings rescued five cases but lost 19. The mismatch rule passed 98 with 164 reads. Better selection than a weak comparator does not establish positive utility. The exact reading overrides the default in a fixed controller. This experiment cannot show that having more information harms an optimal decision maker who may ignore it.

---

# 31. Separating numerical and mechanical effects

## B. One unstable decision under three replay protocols

The previous pitch test identified a label change at seed 202, index 127 and a perturbation of magnitude 0.3 radians. We repeated the first 60 steps from the same 128 initial states. In each protocol the environment still advances a full batch. Only the action computation changes. We report the targeted case, which terminated within the recorded horizon in every setting.

|Action protocol|Linux CPU|Windows CPU|
|---|---|---|
|Batch of 128|Failure at step 50|Success at step 51|
|Saved Linux actions|Failure at step 50|Failure at step 50|
|One policy input at a time|Success at step 51|Success at step 50|

At step zero the observations agree and the maximum absolute batch-action difference is 1.19 × 10⁻⁷. With the saved Linux actions the entire recorded target observation sequence agrees. Changing only the inference batch size on Linux changes this label. This localizes a sensitivity to policy evaluation and closed-loop amplification in a selected trajectory. It does not isolate a specific instruction, backend or operating system. Other cases remain active at step 60 and must not be counted as failures.

## C. A common definition of angular impulse

We paired 36 new starts across five simulator settings. For samples 460 through 639 at 2 ms per step we integrated the signed vertical moment of each fingertip contact force about the cap center. We excluded direct contact couples from the measurement on both sides, retaining the original dynamics. A second MuJoCo pass with instrumentation reproduced every original final angle and success label.

|Condition|Positive impulse|Median signed impulse|Full support|Pass|
|---|---|---|---|---|
|MuJoCo|35|1253|19|19|
|Bullet 1000 / 1|14|−322|19|0|
|Bullet 1000 / 4|10|−558|20|0|
|Bullet 3000 / 1|8|−913|21|0|
|Bullet 3000 / 4|11|−597|22|0|

Table. Counts out of 36. Impulses in micro N m s. Bullet rows give stiffness and damping settings. All five median sums of absolute per-finger impulses were between 6,400 and 7,700 in the same units. Similar load magnitude can accompany opposite directions. This quantity excludes direct couples and support reactions. It is not the total angular momentum change. A fixed window also need not represent identical contact phases across solvers.

---

# 32. Should an accurate measurement replace the prior?

## Partial updates under matched access

We retained the 3 mm rolling prior for four calls. On calls five through ten, the update either used the entire measured offset from 3 mm, applied half, clipped its magnitude at 0.25 mm or rejected offsets above 0.25 mm. All arms revert to 2 mm after call ten. A distinct control never updates the prior during the first ten calls. Noisy arms share a Gaussian error with standard deviation 0.25 mm. All decisions before delivery agree across the nine arms.

The panel crosses four policies, diameters 27 to 29 mm, three profiles, three positions per diameter and four rolling values from 2.1 to 3.1 mm. Of 432 starts, 377 reached the fifth call. We include early failures and report gross success before measurement costs. Descriptive intervals resample policies and positions within diameter 50,000 times, holding the diameter, profile and material grid fixed.

|Update|Exact passes|Noisy passes|Exact minus hold, points|
|---|---|---|---|
|Hold|146|146|Reference|
|Full|160|153|+3.24 [0.00, 7.41]|
|Half|150|145|+0.93 [−2.08, 3.47]|
|Clip|153|152|+1.62 [−1.39, 4.63]|
|Reject|149|148|+0.69 [−0.46, 2.08]|

## Replication on shared positions

The sign of the full update differed from Section 30. Ten of the 14 additional successes arose at 28 mm. We therefore repeated hold and full update on new starts with only 27 and 29 mm objects, six positions per diameter, and all seven policies from the union of both cohorts.

Holding the prior passed 276/1,008 and updating passed 266/1,008. There were 17 gains and 27 losses. The difference was −0.99 points [−3.08, 1.19]. The two overlapping policy subsets gave −1.04 and −0.87 points on the same positions. This weakens the explanation that the choice of policy seeds alone produced the original reversal. The subsets share seed 77 and are not independent replications.

A two-point equivalence margin would be too narrow for this descriptive interval. That margin is illustrative and was not registered in advance. The data do not establish equivalence or justify dropping the sensor.

---

# 33. Stress tests beyond the selected failure

## B. Policy batch size on fresh perturbations

We kept the environment batch at 128 and evaluated policy batches of 128, eight and one on both CPUs. The same three SAC actors each received 128 new initial pitch offsets sampled uniformly within ±0.36 radians. The archived offsets agree across machines. We recorded every first episode to termination with a single CPU thread per run.

|Policy batch|Linux passes|Windows passes|Different durations across systems|
|---|---|---|---|
|128|308|308|89|
|8|308|308|90|
|1|308|308|90|

Changing from 128 to one input changed 93 durations on Linux and 88 on Windows. All six label vectors agreed. This panel reproduces sensitivity of duration but gives no new example of the selected binary label change in Section 31. Batched and sliced computations may use different numerical paths [15]. The experiment does not assign the discrepancy to a specific kernel.

## C. Align to a supported release

A fixed time window might compare different phases. On 36 new paired starts we searched from sample 300 for a finger carrying more than 0.001 N for five samples, then less than 0.000001 N for five samples while the other two fingers remained loaded. We retained the first qualifying release with 40 post-event samples and paired only events involving the same finger. Signed impulses use force moments only, as in Section 31. This event does not require the backward sweep used for strict task scoring.

|Bullet setting|Events|Same finger|MuJoCo median|Bullet median|MuJoCo larger|
|---|---|---|---|---|---|
|1000 / 1|30|22|393|−27|22|
|1000 / 4|28|20|402|−96|20|
|3000 / 1|27|27|422|−85|27|
|3000 / 4|30|28|409|−20|27|

Table. Signed impulses over the first 80 ms after release, in micro N m s. Each row uses its own matched subset. The opposing median directions persist. Conditioning on release removes some failures and cannot establish causality. Across all starts, MuJoCo passed 18/36 and each Bullet setting passed zero. The next test should separate normal and tangential moments and check cap-relative contact locations at release.

---

# 34. What should the controller assume while waiting?

## A. Delay, acquisition and shape

We fixed sliding friction at 1.2 and varied rolling length over 2.1, 2.5, 2.9 and 3.1 mm. Across three profiles, diameters 27–29 mm, four placements per diameter and four frozen policies, 576 matched cases each received 11 simulations. Until delivery, both the policy and feedback used a nominal 2 mm or a high 3 mm value. From call 11 both used 2 mm. No arm changes the action bounds. An immediate reading passed 190 cases. Without delivery, nominal passed 180 and high passed 184.

|Calls before delivery|Nominal passes|High passes|High wins / losses|Net vs holding high (pp)|
|---|---|---|---|---|
|2|193|186|9 / 16|−0.65|
|4|187|186|20 / 21|−0.65|
|6|188|190|27 / 25|+0.04|
|8|188|181|27 / 34|−1.52|

Net gain charges one percentage point per scheduled reading even on early termination. Equal weighting of these delays gives high minus nominal −0.56 points (95% crossed bootstrap −2.91 to +1.74). By diameter the estimates were +1.69, +0.39 and −3.78. By profile they were −5.08 for fillet90, −0.39 for mild and +3.78 for round.

## A rule selected on the first panel

We chose high only for round caps using known labels. We then changed policy seeds and starts and tested 26–30 mm. Across 720 cases and four delays, nominal, high and the rule passed 728, 799 and 749 of 2,880 respectively. High gained 2.47 points over nominal [0.97, 3.89]. Even at 27–29 mm it gained 3.47 points. On fillet90 within these diameters, the estimate reversed to +6.08. Policy and placement changes remain confounded.

The rule lost 1.74 points to always high [−3.13, −0.35]. Against assigning high randomly with probability one third, its advantage was −0.09 [−0.67, 0.52] using the exact expected comparator. Even free shape information did not establish better targeting.

Waiting contrasts use 50,000 draws of policies and placements within fixed diameters, preserving repeated delays and materials. Four policies provide limited resolution. [Lee and Jamieson (2026)](https://arxiv.org/abs/2603.03480) study regret under delayed observations. Here only a material reading is delayed, the policy is frozen and success is terminal. Their bounds do not establish the value of this waiting rule.

---

# 35. Optimizer transfer and contact mechanics

## B. Does learning-rate feedback transfer at full budget?

We trained fixed PPO and a KL controller on seeds 1411–1413, pairing both arms on one CPU host per task and seed. They share the first update. The controller rescales the next rate by the square root of target KL (0.02) over observed KL, clipped to 0.7–1.3, with rate limits 0.000075 and 0.0009. These 30 runs are separate from the main matrix. Each uses 64 starts per condition. Differences below are percentage points.

|Test|Fixed %|Adaptive %|Walker difference|Other four mean|
|---|---|---|---|---|
|Native|89.90|86.04|−19.79|+0.13|
|Reversed bias with prior|74.27|65.52|−53.65|+2.47|

On Walker under reversal with correction, adaptive minus fixed was −26.56, −76.56 and −57.81 points. Subtracting the corresponding difference without correction gives −26.56, −71.88 and +1.56. Thus the large performance deficit replicates in direction, but a specific interaction with the prior is uncertain. Three paired seeds allow a minimum two-sided sign-test p of 0.25. Task exclusion is exploratory.

## C. Does normal force explain the release gap?

We reproduced the preceding release panel and added 36 starts. Across all settings, 15 new starts shared the releasing finger. Mean signed yaw impulses in the next 80 ms are in micro N m s. Each row uses exactly those starts.

|Setting|Normal|Tangential|Strict passes on all 36|
|---|---|---|---|
|MuJoCo|−68.5|494.9|17|
|Bullet 1000 / 1|20.2|−110.1|0|
|Bullet 1000 / 4|76.9|−51.0|0|
|Bullet 3000 / 1|100.3|−169.1|0|
|Bullet 3000 / 4|32.2|−225.4|0|

Normal contributions oppose the observed gap. Eight sliding-sphere tests check Bullet force signs. Event selection and differing states prevent causal attribution. Force moments omit contact couples. Articulated transfer and hardware safety remain open.

---

# 36. Does the sign follow the policy or the starts?

## A. Crossing the two cohorts

On fillet90 at 27–29 mm, both the policy seeds and the reset seeds changed between the two panels in Section 34. We completed the two missing cells with 2,688 simulations. Each difference compares a 3 mm with a 2 mm input while awaiting the same exact reading. We average over four materials and four delays. Reset draws include jitter and positioning error.

|Policy seeds|Starts per diameter|2 mm passes|3 mm passes|Difference (pp)|
|---|---|---|---|---|
|11, 33, 66, 99|First four|182 / 768|143 / 768|−5.08|
|22, 44, 77, 110|First four|181 / 768|146 / 768|−4.56|
|11, 33, 66, 99|Next three|69 / 576|95 / 576|+4.51|
|22, 44, 77, 110|Next three|62 / 576|97 / 576|+6.08|

All eight policies reversed direction between reset panels. Changing resets shifted the waiting contrast by +10.11 points (95% interval +2.45 to +17.73). Changing policies shifted it by +1.04 (−2.08 to +4.38). The interaction was +1.04 (−4.91 to +7.03). We resampled policies within cohorts and resets within diameter and panel 50,000 times. The same weights apply across matched cells.

Permuting the three-versus-four labels within diameter gives 1,567 of 42,875 assignments at least as extreme in absolute value. The resulting p of 0.0365 assumes exchangeability and ignores our earlier selection of this contour. It is exploratory. The contrast does not identify which physical error matters.

## Independent reset panel

We evaluated two remaining policies (55 and 88) at 16 new starts per diameter. Both inputs passed 359 of 1,536 cases. Holding the two policies fixed, the reset bootstrap interval for the difference was −2.93 to +2.93 points. At 17 starts the higher input helped on average, at 15 it hurt and at 16 the mean tied. This null average does not establish equivalence or justify selecting a prior from simulator reset identifiers.

![Reset effects and learning rates](../cross_task/priors/crossover.png)

Figure. Left, 95% bootstrap intervals. Right, the Walker schedule for seed 1511 in Section 37.

---

# 37. Two ways a calibration can mislead

## B. Does the KL controller actually vary the schedule?

On Walker we ran 32 CPU trainings at 606,208 steps, pairing four schedules on seeds 1511–1518. Alongside Section 35's controls, we used a fixed ramp from 0.0003 multiplied by 1.3 per update up to 0.0009, and a constant at its arithmetic mean (0.0008517). The ramp uses no observations of policy change.

|Schedule|Native %|Reversed %|Reversed with prior %|
|---|---|---|---|
|Fixed 0.0003|88.09|67.58|51.76|
|KL feedback|80.47|67.58|40.23|
|Open-loop ramp|80.47|67.58|40.23|
|Constant mean|96.68|89.06|58.59|

Feedback spent 32 of 37 updates at the ceiling in every run. Rates differed from the ramp by at most 1.09e−19. All recorded KL values and evaluation outputs agreed exactly. Under reversal with the prior, feedback lost 11.52 points against fixed PPO, with mixed signs (paired sign-flip p = 0.367). The earlier large deficit weakened. The matched-mean result is exploratory.

The [RSL-RL PPO implementation](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py) also adapts rates using KL. Its rule and timing differ. Our result concerns the bounded controller in Section 35. In earlier traces only Walker and Hopper matched the ramp across all three seeds within 1e−12.

## Independent transfer check

We trained both schedules on five tasks, seeds 1611 and 1612, on two CPU hosts (40 runs). Within each host the schedules again gave identical evaluation outputs on Walker and Hopper. On navigation, grasp and sequential grasp they changed 134, 20 and 12 of 2,304 binary labels per task. Each denominator includes repeated conditions. The two hosts used different PyTorch builds. Under feedback alone, 171 of 1,152 Walker labels differed between hosts. A reproducible within-host contrast can coexist with poor agreement on individual outcomes. Two hosts do not double the seed count.

## C. Tangential fit versus load accuracy

We imposed slip on a 20 g sphere at 2 ms intervals and measured opposing drag divided by normal force. Four speeds, eight headings, two loads and two friction values gave 640 probes across five settings. Minimizing mean absolute ratio error against Bullet at 0.2 N selected the MuJoCo elliptic cone with a 4 ms time constant. At 0.8 N error fell from 0.2704 (20 ms) to 0.0234. However, 8 of 64 low-load probes at 4 ms missed normal load by over 5%, with worst error 14.49%. This calibration fails the joint criterion. Neither engine establishes physical truth.

---

# 38. Which reset effect survives a new panel?

## A. Factorial controls and a failed replication

The earlier reset comparison bundled yaw, displacement and localization error. We independently enabled uniform yaw, planar displacement up to 0.65 mm per axis and localization error up to 0.18 mm per axis. Disabled draws were consumed before zeroing to preserve the other factors. The design crosses eight masks with four sensing protocols, 12 reset seeds per diameter, three diameters, four materials and two policies. Of 9,216 runs, 576 reproduced the previous four-call waiting comparison, including durations and guard counts. Removing all variation creates repeated deterministic starts.

With displacement and error enabled, randomizing yaw shifted the high-minus-low waiting contrast by +5.90 points (95% interval +0.69 to +11.11). With policies 33 and 77 and 24 fresh resets per diameter the shift was only +0.35 (−3.13 to +3.82). Thus the selected effect did not replicate. On this second panel with all factors on, immediate exact information passed 128/576 versus 161/576 for the high prior without acquisition, a difference of −5.73 points (−9.38 to −1.91).

## A. Separating the policy input from the deterministic correction

A third panel crossed three contours and diameters 27–29 mm with policies 44 and 99, four rolling lengths and ten fresh resets per diameter. A fixed input of 3 mm passed 237/720. For the first ten calls we independently substituted the true value into the network or the deterministic correction. The other path retained 3 mm. All arms subsequently used 2 mm.

|Input intervention|Passes|Change vs 3 mm (pp)|95% interval|
|---|---|---|---|
|Exact in network only|243|+0.83|−0.14 to +1.81|
|Exact in feedback only|223|−1.94|−4.31 to +0.56|
|Exact in both|222|−2.08|−4.44 to +0.28|
|Noise SD 0.25 mm in both|229|−1.11|−3.47 to +1.25|

The interaction was −0.97 points (−2.78 to +0.69). Charging one point per acquisition makes even the network-only point estimate negative. Intervals resample reset blocks within diameter, conditioning on policies. None identifies a universal substitute for sensing.

---

# 39. Auditing constraints before comparing methods

## B. A trust region that did not measure the intended KL

The historical matrix now contains all 300 jobs. For every SAC and SAC-TR pair, all archived success, outcome and duration arrays agreed across 15 task-by-seed cells. The legacy diagonal Gaussian KL subtracted two instead of one inside each half-scaled dimension term. It therefore reported minus half the action dimension even for identical distributions. The error could suppress backtracking. Identical outputs alone cannot show why the runs agreed.

We excluded the 15 SAC-TR cells from the main comparison. The [corrected implementation](https://github.com/aitachi/Reinforcement-Learning-Policy/commit/a4c9d3c8ed2b784c6dc992ba3330f48c22fed5a8) checks the proposed actor, tries up to six halvings and restores the saved actor weights on failure. Adam moments persist. Tests compare KL against an independent distribution implementation. The budget concerns the batch mean before tanh.

|KL threshold|Actor proposals|Backtracked|Rejected|
|---|---|---|---|
|0.01|5,280|0|0|
|0.001|5,280|50|0|

Each threshold used 8,192 training steps per task and one seed. The tighter limit activated on four tasks. This is a mechanism check. We started a separate full-budget CPU comparison against matched SAC and withhold efficacy claims until all pairs pass validation.

## C. Does joint calibration transfer?

Following the [MuJoCo impedance documentation](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-impratio), we crossed six time constants with seven frictional-to-normal impedance ratios. We minimized drag-ratio error subject to at most 5% normal-load error on all 32 calibration probes. The selected 4 ms setting with ratio 2 reached 0.0202 mean absolute drag-ratio error and 4.01% worst load error.

Across 144 new combinations of load, friction, speed and direction, drag-ratio error was 0.0220, but 24 trials exceeded the normal-load tolerance. Maximum error was 14.62%. Extending the same trials to six successive 80 ms windows gave a worst window mean error of 44.51%. Discarding the initial transient does not rescue this setting. The sphere test cannot establish hand safety or articulated transfer.

---

# 40. When does a friction reading arrive in time?

## A. Frozen mismatch detection

The controller uses 3 mm for the first ten calls, then 2 mm. At call five a frozen ridge model estimates rolling length using the first four ten-component physical observations. It requests the exact rolling length only when the estimate is below 2.5 mm. No simulator material label enters the detector. A read changes both the policy hint and the deterministic correction through call ten. The sliding hint stays at 1.2 even when the actual coefficient changes.

Unlike [Act-Then-Measure](https://arxiv.org/abs/2303.08271), this is a fixed rule with one opportunity to measure. We test whether the timing and allocation of readings matter for a frozen controller. On a first 576-case panel, 251 cases reached call five. Their mean absolute estimation error fell from 0.546 mm for a constant 3 mm to 0.197 mm, yet replacing the prior with the estimate reduced successes from 99 to 96.

A second panel tested 216 paired cases per sliding coefficient. None succeeded at 0.85, 0.95, 1.00 or 1.05 even with immediate rolling information. Only 30 of those 864 cases reached call five under the prior. This limits what a delayed intervention can repair.

![Measurement eligibility and window sensitivity](../cross_task/priors/time121.png)

Figure. Left, denominators include all starts. Right, maximum load error on the new grid in Section 41.

## Testing the gate on fresh starts

We repeated at sliding coefficients 1.1 and 1.2 with four different policies and 30 fresh resets. Among 1,440 cases, the gate bought 586 readings instead of 966 and passed 302 instead of 306. Its benefit over uniform acquisition at the same expected volume was +0.11 points (95% interval −0.67 to +0.89). Each of 50,000 draws resampled policies and resets within diameter and recomputed the matching rate. All 720 cases at 3.15 mm failed under every arm.

On 864 additional cases at 2.05, 2.35, 2.65 and 2.95 mm, all four materials admitted successes. The gate passed 376 versus 381 for the prior and 380 with uniform delayed sensing. Its difference from matched random acquisition was −0.50 points (−1.74 to +0.67).

---

# 41. Short windows change the interpretation

## B. Backtracking during ongoing training

The earlier activation check covered 1,056 proposals per task. A separate paired CPU run uses seeds 1911–1913 and equal transition budgets for thresholds 0.01 and 0.001. The following cumulative counters come from the first seed only. They count actor proposals, not environment steps.

|Task|Default at 4,096|Tight at 4,096|Default at 8,192|Tight at 8,192|
|---|---|---|---|---|
|Navigation|0|0|0|2|
|Grasp|0|15|0|18|
|Sequential grasp|0|17|0|17|
|Hopper|0|624|121|4,383|
|Walker|0|1,880|67|5,944|

A short run can miss activation even at the default threshold. We cannot infer final performance, safety or between-seed variation from these interim counts. The same-host comparison to ordinary SAC remains separate.

## C. Integration step and command period

We checked vertical impulse over six 80 ms windows. Every window must stay within 5% of imposed load. For the selected 4 ms time constant and impedance ratio 2, at a 0.5 ms integration step, resetting velocity every integration step failed on 8/36 cases. Holding the command period at 2 ms failed on 3/36. The numerical step and command rate must be varied independently.

On a second grid we changed friction, load, speed and heading. All commands were issued every 2 ms. Errors below are the largest absolute relative deviations across conditions. The peak is the maximum step force divided by the imposed load.

|Step (ms)|Any window failed|Worst 80 ms|Worst 480 ms|Peak ratio|
|---|---|---|---|---|
|2|19 / 36|100%|4.94%|32.92|
|0.5|7 / 36|16.49%|1.78%|22.85|
|0.25|3 / 36|8.66%|0.75%|20.48|

At 2 ms one entire window lost normal support. We retained the failure and excluded that window only from ratios requiring a positive denominator. Long averages hide short violations. This velocity-driven sphere diagnostic does not certify a hand controller.

---

# 42. Can we learn when a reading helps?

A mismatch need not imply a useful intervention. We fit the signed difference between read and hold success on 791 eligible historical pairs (65 discordant). Ridge regression uses four physical observations, a frozen rolling estimate and squared terms. It buys at predicted gain above 0.01. Outcome-based choice follows [Qian and Murphy (2011)](https://doi.org/10.1214/10-AOS864). Our simulator provides both outcomes. We claim no new estimator or performance guarantee.

Both arms start with a 3 mm hint. Only calls 5–10 can use the exact rolling length instead, in both network and feedback. The sliding hint stays fixed. We checked identical prefixes for 3,024 pairs. Selectors replay those branches without seeing material labels or future outcomes. The final column retrospectively chooses a winning branch whenever possible.

|Panel|Pairs|Hold|Read if live|Mismatch|Learned|Best of two|
|---|---|---|---|---|---|---|
|Reference profiles|1,728|403|416|412|411|441|
|Contour shift|1,296|202|202|202|201|205|

Table. Strict successes including early termination. Six materials, three diameters and eight starts per diameter. Four policies then three, with two shared. Only the second panel excludes all calibration and value-fit policies.

On reference profiles, learned selection used 378 instead of 1,179 readings, losing five successes. At a hypothetical cost of 0.01 per reading, net gain over hold was 0.24 percentage points (95% interval −0.48 to 1.04). Against uniform eligible purchases at matched volume, gain was 0.22 (−0.56 to 1.00), then −0.08 (−0.40 to 0.19) under shift. We resampled policies and starts within diameter 50,000 times, keeping materials and contours fixed. Few policies limit precision.

## Where a better predictor cannot help

Only 24 of 432 oval and zero of 432 fillet65 trials reached call five. Neither branch solved any. On these resets, even perfect choice within this action set cannot rescue the two profiles. Earlier intervention needs a separate test. Neither sensor equivalence nor general targeting benefit follows.

---

# 43. When monitoring hides the mechanism

## B / A short pilot misses late backtracking

![Backtracking by interval](../cross_task/priors/activation125.png)

Figure. Fraction of actor proposals requiring at least one step halving per disjoint block of 4,096. Ten CPU runs at seed 1911, truncated at a common 57,344 proposals. These are interventions, not rejections or independent replicates.

At limit 0.01, no first-block proposal needed backtracking. Over the final four blocks shown, rates rose to 74.36% in navigation, 99.39% in grasp, 65.13% in grasp cycle, 82.59% in Hopper and 100% in Walker. At 0.001 every proposal required it in those four blocks across all tasks. The paths can diverge. These counts cannot establish a return advantage or distinguish optimizer state from step-size effects.

## C / Force monitoring on articulated hands

We logged fingertip normal force every 2 ms for 36 matched resets per engine across three profiles, three diameters and two friction settings. All lifted. We flag any peak at least 6 N or second-highest load at most 1 mN after lift (peaks include approach). Moving means with a one-sample stride are diagnostic only.

MuJoCo flagged 18 trajectories at native resolution, seven at 80 ms and three at 480 ms. Bullet flagged two, then zero at both longer windows. Strict successes were 18/36 and 0/36 respectively. Even among 24 full-length Bullet runs, 22 passed both native force checks yet maximum spin across all 24 was only 9.51 degrees. Load retention cannot certify torque transfer. Two starts per cell and early termination limit inference. No hardware was tested.

---

# 44. Did the opportunity expire before control?

The first residual call follows a 300-step approach. We replayed 360 distinct approach conditions at the selected mount and two fixed alternatives. Failure to launch within this prefix, renewed table contact, other forbidden contact, overload or loss of paired support after launch already excludes strict success. We verified zero downstream successes for every flagged selected prefix.

![Prefix and paired contrasts](../cross_task/priors/early127.png)

Figure. Left counts each selected prefix once. Right crosses four policies with those prefixes, resampling policies and five starts per diameter 25,000 times. Materials and profiles are fixed. Each arm has 1,440 cases. Intervals are exploratory and pointwise.

For oval and fillet65, 128/180 prefixes failed irreversibly, including 105 that failed at all three mounts. A single last-frame support test would miss 32 of 135 failures across profiles. At sliding friction 1.0, only 74/180 prefixes failed early but none of the 720 policy cases succeeded in any arm. The approach alone cannot explain low-friction failure.

## Changing the first four hints

With a fixed sliding hint, we replaced the 3 mm rolling hint on calls 1–4 or 5–8. Early exact sensing scored 158 versus 159 fixed, a difference of −0.07 points (−2.71 to 2.71). Network-only and feedback-only substitutions each scored 158 but changed 13 and 23 outcomes respectively. On round and fillet90 at friction 1.2 the early contrast widened to −0.28 (−10.83 to 10.83). Pooled near-zero effects cannot establish interchangeability.

[Act-Then-Measure](https://arxiv.org/abs/2303.08271) studies joint control and measurement choices. Here we freeze control weights and intervene on hint timing. This isolates a restricted decision opportunity without learning an optimal sensing policy.

---

# 45. Two checks on temporal resolution

## B / Independent seed, matched proposal counts

We checked seed 1912 against archived seed 1911 at the same proposal counts. The first active block is the first interval of 4,096 proposals with any step halving. This brackets activation without identifying the exact first update.

|Task|KL limit|Cutoff|First block end 1911 / 1912|Cumulative counts|
|---|---|---|---|---|
|Navigation|0.01|32,768|16,384 / 20,480|8,378 / 9,025|
|Navigation|0.001|32,768|8,192 / 8,192|19,954 / 20,600|
|Grasp|0.01|12,288|Neither by cutoff|0 / 0|
|Grasp|0.001|12,288|4,096 / 4,096|477 / 508|

Table. Counts are proposals requiring one or more halvings. Task-specific interim cutoffs reflect available matched logs. They do not support comparisons of final performance.

The shorter diagnostic misses default-threshold activation on navigation in both seeds. This replicates a monitoring issue. Return, transfer and device sensitivity remain open. Neither partial CPU panel is combined with the historical GPU results.

## C / Integration step versus command hold

We varied the Bullet integration step and the interval between motor commands independently. The outer controller ran every 2 ms. Each cell reused eight 28 mm cases crossing round and hexagonal profiles with two friction settings and two starts. Force checks used all substeps from the detected lift sample for support and the entire trace for peaks.

|Step / command (ms)|Full length|Force violations|Maximum spin|Peak load|
|---|---|---|---|---|
|2 / 2|6/8|1|10.96 deg|4.60 N|
|2 / 4|5/8|0|21.01 deg|4.71 N|
|1 / 2|6/8|1|17.37 deg|5.72 N|
|1 / 4|7/8|1|12.21 deg|5.53 N|

All 32 lifted and none succeeded. At 1 ms, retaining only controller samples understated seven of sixteen peaks by up to 0.58 N without changing a binary violation flag. The tested timing changes alone did not rescue rotation. Fixed numerical servo gains need not match physical impedance across steps. No hardware inference is warranted.

---

# 46. A tie can reverse the value of sensing

We tested three pre-contact mounts per condition, holding the residual controller and its nominal hints fixed. From Section 44 we retained only approach feasibility labels for five starts per material. Blind selection pools six materials within each diameter and profile. Informed selection conditions on the exact sliding and rolling bins. Both choose a mount with the highest historical approach pass rate.

![Six shared priority orders](../cross_task/priors/mount128.png)

Figure. Each row gives both selectors the same priority among tied candidates. Codes 0, 1 and 2 denote the original diameter-specific mount and fixed poses 0 and 1. Intervals resample policies and starts within diameter 30,000 times. Orderings are sensitivity checks on the same trajectories.

Of 576 new conditions, 384 yielded ties for blind selection and 440 for informed selection. Original-first priority 0-1-2 gave 272 versus 247 strict successes over four policies. All 25 net gains came from 26 mm. The original fixed-by-diameter prescription already achieved 272. Exact sensing changed 128 mount choices versus that prescription without changing a single binary outcome.

Across all six shared orderings, the apparent sensing effect ranged from −6.90 to +2.30 points. Uniform selection among maximizers gave −1.44 points in expectation. The [grasp quality review](https://doi.org/10.1007/s10514-014-9402-3) motivates distinguishing task metrics. Here the same feasibility objective admits different choices whose downstream effects disagree. Conditioning also reduces the number of calibration samples per cell. This is a property of a fitted decision rule, not a negative value of information for an optimal agent.

---

# 47. Replication and diagnostic corrections

## A / New starts and four different policies

We calibrated mount choice on final success from Section 46 and evaluated new starts and disjoint policies on round and fillet90 profiles. This subset was selected after the first analysis. Both selectors know the sliding bin. One pools rolling lengths, the other conditions on them. Ties are averaged uniformly.

At sliding friction 1.2 the informed rule achieved 385.5 expected successes versus 351 of 576, a gain of 5.99 points (95% interval 3.13 to 9.55). Gaussian reading error of 0.25 and 0.50 mm reduced this to +1.91 and −3.35 points. At friction 1.0 both rules achieved 36/576 versus zero for the original mount. All 36 used fillet90 at 2 mm rolling length. Intervals condition on one calibration table. Different calibration budgets prevent attributing the change solely to the objective.

## B / Activation at common checkpoints

For seeds 1911 and 1912, default-limit backtracking first appeared by proposal 8,192 in both Hopper and Walker. Navigation and grasp first showed it at the 16,384 and 20,480 checkpoints respectively by seed. At 32,768 all four tasks had activated in both seeds. Grasp cycle had only 4,096 matched proposals at extraction, with zero default and 17 tight-limit interventions in each seed. These interim counters cannot rank policies.

## C / A completed trajectory can lack a single triplet

At 1 ms integration and 2 ms commands, we halved Bullet position gains on the eight archived cases. Full trajectories rose from six to eight. Maximum signed spin fell from 17.37 to 14.08 degrees. Each arm had one load violation and zero successes. Positive work on all fingers did not imply a complete sequence of releases.

The old alternation flag tested every consecutive triple. With fewer than three events the empty test passed. Eight of sixteen archived flags were true in this comparison, yet no run contained a complete three-finger sequence. We now require a triplet before testing order. Strict success already required minimum release counts per finger, so this correction changes the diagnostic alone. No hardware was tested.

---

# 48. Testing a fixed sensing budget off the grid

Using identical historical trajectories for approach and endpoint calibration, we ranked six diameter and profile groups by the predicted gain from observing rolling length before mount choice. The three highest-ranked groups buy a reading. A uniform random half-budget has the same cost in expectation and can be implemented by sampling exactly half the cases. The test grid at sliding friction 1.2 uses 2.2, 2.4, 2.6 and 2.8 mm, all absent from the calibration grid.

![Read budgets and calibration sensitivity](../cross_task/priors/transfer131.png)

Figure. Green points condition on one fitted table and resample starts and policy seeds 30,000 times. Orange shows median and central 95% across 2,000 calibration refits on fixed test outcomes. Neither interval resamples physical profiles.

For nearest-bin choice, targeting gained 1.97 and 1.79 points versus random half-budget purchases. Against no purchase the gains were 1.82 and 1.04 points, with the second interval crossing zero. The repeat used new starts and shared one policy. Refitting on even versus odd calibration starts reversed the repeat contrast against no purchase from −2.89 to +2.78. Deployment claims need independent calibration batches.

A failure of linear interpolation was concentrated at 28 mm on the mild ellipse at 2.4 mm. Switching mounts lost all 24 paired trials in panel 131. The resulting degenerate interval reflects the fixed material and shape grid. It does not imply population certainty. Decision-aware objectives are established in [predict-then-optimize research](https://proceedings.mlr.press/v119/elmachtoub20a.html). The open question here is whether the purchase rule survives recalibration and geometry shift.

---

# 49. Activation and release bottlenecks

## B / The second seed reaches the common cutoff

Across all five tasks we now compare seeds 1911 and 1912 through 57,344 actor proposals. In the final 16,384 proposals at limit 0.001, nine of ten traces backtracked every time. Navigation at seed 1912 had seven exceptions. With limit 0.01, grasp cycle first triggered by the 24,576 checkpoint in both seeds but its late rate changed from 65.13% to 88.15%. Similar onset does not imply similar intervention frequency. These counters cannot rank returns.

## C / Which fingers fail to release?

We recorded native 2 ms fingertip load, azimuth, torque and lid yaw in 12 matched cases per engine. The closed-loop simulation used a 28 mm cap, three profiles, two friction levels and two starts. Each counted event needs a bounded unload of at least 20 ms, a backward sweep above 0.10 rad and two supporting fingers throughout.

|Engine|Thumb|Index|Middle|Strict success|
|---|---|---|---|---|
|MuJoCo|164|166|169|7/12|
|Bullet|0|0|87|0/12|

Table. Events accumulate within trajectories of different duration. Unwrapping azimuth changed no event count. Only four Bullet thumb releases and no index releases reached the duration threshold. None of the four passed the sweep test.

The original radial force override only runs on selected shapes, here the hexagon. We enabled it for all three shapes in both follow-up arms. Requesting an extra 1.2 mm thumb or index clearance when both other fingers carried more than 0.16 N failed to restore those releases. Support losses increased from one to six trajectories. Neither arm succeeded. The command is subject to rate limits and does not establish achieved displacement. This exploratory intervention reused the same cases. No hardware was tested.

---

# 50. Replicating the calibration experiment

We froze the nearest-bin half-budget selector and simulated three new calibration batches. Each used eight new starts per diameter and the same four frozen calibration policies, for 5,184 new trajectories. The two evaluation panels from Section 48 were reused unchanged. This isolates replacement of the calibration starts. It does not supply new test policies.

|Test panel|Half vs random|Half vs blind|All vs blind|
|---|---|---|---|
|131|+1.56 [0.84, 2.32]|+1.22 [−0.14, 2.66]|−0.68 [−2.01, 0.74]|
|132|+1.41 [0.09, 2.64]|+0.73 [−1.43, 2.82]|−1.36 [−3.30, 0.69]|

Table. Success differences in percentage points. We resampled three whole new calibration batches, test starts within diameter and test policy seeds 30,000 times. Materials, profiles and calibration policies remain fixed. Random purchase averages all 20 ways to select three of six groups.

Targeting beat equal-cost random purchase on both reused panels. Its advantage over never buying remains uncertain. At the observed point estimates, a cost of 0.015 success units per reading would erase the gain on panel 132. Repeated test panels and only three calibration batches limit inference.

## C / Distance at matched articulated states

On twelve new paired cases, both engines scored zero with the force correction enabled for every profile. We projected commanded and measured joints into the same MuJoCo hand model at the recorded cap pose. During scheduled release, mean index fingertip planar tracking error was 0.42 mm in MuJoCo and 1.38 mm in Bullet.

A replay queried Bullet closest distances every 10 ms. Fitting one additive correction on two round cases gave a 0.963 mm difference between the common projection and Bullet. Subtracting this offset on ten held-out runs reduced mean absolute disagreement from 0.975 to 0.034 mm. Distance-sign agreement rose from 17.96% to 99.42%. This is a geometry diagnostic. We have neither identified the underlying solver parameter nor demonstrated a closed-loop or hardware improvement.

---

# 51. Corrected CPU comparison at full budget

We completed all 30 runs on one CPU host, pairing SAC and corrected SAC-TR at seeds 1201–1203 on each task. Native evaluation used 64 resets per run. The flawed historical GPU implementation remains excluded. The training seed is the replication unit, consistent with the few-run concerns of [Agarwal et al. (2021)](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf).

![CPU paired differences and backtracking](../cross_task/priors/cpu133.png)

Figure. Each point is a seed. Of 2,160,144 actor proposals, 1,679,869 required at least one halving. No proposal was fully rejected. Identical binary scores on locomotion tasks reflect ceiling performance.

|Native success (%)|SAC|SAC-TR|Difference (pp)|
|---|---|---|---|
|Navigation|82.81|82.29|−0.52|
|Grasp|73.44|64.58|−8.85|
|Grasp cycle|18.23|48.96|+30.73|
|Hopper and Walker, each|100|100|0|
|Five-task macro|74.90|79.17|+4.27|

The three seed-level macro differences were −8.75, −7.50 and +29.06 points. Omitting seed 1203 reverses the aggregate to −8.13. Grasp cycle spans −40.63 to +100 points across seeds. We cannot infer a reliable algorithm ranking. A separate paired experiment halves only the actor learning rate, leaving the critic and temperature optimizers unchanged. Its outcomes are pending.

---

# 52. When the material grid changes

We locked the three calibration tables from Section 50 before testing 2.1, 2.3, 2.7 and 2.9 mm rolling lengths. At each of two sliding coefficients we replayed the same initial conditions and four frozen policies. The 480 conditions each used three actual mount trials per policy, giving 5,760 new simulations. The policy saw unchanged nominal friction hints. The purchasing decision depended only on known diameter and profile group.

![Matched friction and sensor-error contrasts](../cross_task/priors/paired136.png)

Figure. Each point compares targeted purchase on half the conditions against a specified baseline. Error bars resample whole calibration batches, policy seeds and starts within diameter. The profiles and material grid stay fixed.

With exact readings at sliding friction 1.2, targeted purchasing gained 1.25 points over random and 2.06 over no purchase. At 1.1 the contrasts were −0.45 and +0.63. The paired difference between friction settings was 1.70 points (95% interval 0.33 to 3.05) against random and 1.44 (−1.09 to 4.03) against no purchase. At 1.2 with 0.50 mm noise the contrast against no purchase fell to −1.06 (−1.95 to −0.27). These are pointwise intervals on a fixed grid.

Reading errors are modeled by integrating Gaussian probability mass over the three nearest-bin regions. In the late condition, one in four purchases independently misses the mount deadline and uses the blind choice. This is an expected decision cost under a specified error model. No additional physical trajectories or hardware latency measurements are implied.

---

# 53. Does the correction reach the controller?

## C / Held-out diameters in closed loop

We froze the 0.9634 mm offset from Section 50 and tested 26 and 30 mm caps in Bullet. Sixteen new cases crossed diameter, round or hexagonal profile, friction and start. At 10 ms intervals the uncorrected baseline projection differed from native distance by 0.974 mm on average. Subtracting the offset reduced this to 0.038 mm, improving all sixteen cases.

We then used the previous measured joint and object state to project the gap. During scheduled thumb or index release we requested up to 0.8 mm of outward correction, conditional on both supporting fingers exceeding 0.16 N. Commands passed through the same rate limiter. The two feedback arms differed only in the distance offset.

|Feedback|Nonzero requests|Lost support|Thumb / index / middle|Success|
|---|---|---|---|---|
|None added|0|1/16|8 / 0 / 63|0/16|
|Raw projection|1,409|1/16|8 / 0 / 47|0/16|
|Corrected|11,477|2/16|10 / 0 / 47|0/16|

Table. Counts are accumulated releases. Support and the 6 N peak limit were checked every 2 ms. No peak violation occurred. No index release passed the full criterion. Better distance agreement changed the commands substantially but did not restore rotation. The extra loss is one paired case in a small sample. Hardware transfer remains untested.

## B / Saturation in the third training seed

We matched all five tasks and three seeds at 90,112 proposals. In the last 16,384 proposals every tight-limit run required at least one halving on every proposal. Three of fifteen default-limit runs did so, all Walker. The counters do not separate a single halving from repeated halvings or establish better returns. Following the implementation concerns raised for policy gradients in [this study](https://openreview.net/pdf?id=r1etN1rtPB), we keep the actor learning-rate control separate from the threshold comparison.

---

# 54. Where does a rolling measurement help?

A sensor can provide the correct value and still reduce task success. To locate this effect we crossed three switches. The first selected a conditional pregrasp instead of a pooled pose. The other two independently replaced a fixed 3 mm hint with the measured rolling coefficient in the policy input and the deterministic correction. Both hints reverted to 2 mm after ten residual calls. The sliding hint stayed at 1.2. Every controller retained the same actions and network.

We froze the pose tables on panels 133 to 135 at sliding friction 1.2. Four other policies shared five new starts per diameter across two profiles and four rolling coefficients. Identical commands within a case shared a rollout. The eight combinations required 4,560 simulations for 7,680 outcomes.

![Paired contrasts](../cross_task/priors/factor137.png)

At sliding friction 1.1, routing the reading to feedback alone rescued four trials but lost twenty. Routing to all channels changed success from 107 to 101 of 480. At 1.2 the corresponding totals were 264 and 274. The difference between these paired effects was 3.33 percentage points (95% interval −0.42 to 7.71).

We averaged marginal changes over all six switch orders. Unlike attribution of individual predictions (Heskes et al., NeurIPS 2020), these contrasts use simulated controller interventions. Feedback accounted for 3.30 points of the between-material change. Its simultaneous interval across three channels included zero (−0.35 to 6.94). We used the maximum absolute centered deviation across 30,000 paired resamples of policies and starts within diameter, holding profiles and materials fixed. Four policies limit precision. These ideal readings leave acquisition delay and noise unresolved.

---

# 55. Update constraints and joint release

## An independent CPU comparison

We matched SAC-TR training seeds 1911 to 1913 across two KL limits on one host. Each final policy faced 64 resets. Training budgets ranged from 400,000 navigation steps to 800,000 grasp cycle steps. The table reports native policy success in percent. Each task has equal weight in the macro average.

| Task | KL 0.01 | KL 0.001 | Change (pp) |
|---|---|---|---|
| Navigation | 78.13 | 83.33 | +5.21 |
| Grasp | 22.92 | 57.81 | +34.90 |
| Grasp cycle | 32.81 | 44.27 | +11.46 |
| Hopper | 100.00 | 97.92 | −2.08 |
| Walker | 100.00 | 100.00 | 0.00 |
| Macro | 66.77 | 76.67 | +9.90 |

The tighter limit rejected 9,425 of 2,160,144 proposals outright. Walker seed 1912 alone contributed 9,273. Grasp gains ranged from −4.69 to +59.38 points. Macro gains were positive for all three seeds, but the exact two-sided sign-flip test gave p = 0.25, its minimum at this sample size.

During collection we specified an independent check on seeds 2011 through 2016. After all 60 runs finish, we will test the native macro difference across six seed blocks using all 64 sign patterns at two-sided alpha 0.05. We expect a positive difference. The learning rate experiment is separate.

## Does faster joint correction restore handoff?

Across 16 matched Bullet cases we doubled the correction limit from 0.0045 to 0.009 rad per 2 ms before pinch and bias. Mean clipping fell from 47.39% to 10.53%. Nine trajectories per arm reached the horizon. Neither arm exceeded 6 N or sustained index release for 20 ms. Peak signed rotation was 13.69 versus 12.79 degrees. Neither arm completed a turn. A targeted unloading test requires verified support from the other fingers. No hardware was tested.

---

# 56. Does feedback value follow the reset sample?

Section 54 found that exact rolling feedback alone lost 16 successes at sliding friction 1.1. A fresh panel changed both starts and policies, and the sign reversed. To separate these factors we filled both missing cells. All six frozen policies now face the same two panels. Pose selection, neural hints and action bounds stay fixed. Only the deterministic correction uses the rolling reading during calls one to ten.

| Reset panel | Policies | Gain at 1.1 | Gain at 1.2 | Difference |
|---|---|---|---|---|
| 137 | 33, 55, 77, 99 | −3.33 | +1.25 | +4.58 |
| 137 | 88, 110 | −1.67 | 0.00 | +1.67 |
| 138 | 33, 55, 77, 99 | +2.50 | −0.83 | −3.33 |
| 138 | 88, 110 | +2.50 | −2.92 | −5.42 |

Entries are paired success changes in percentage points against a 3 mm prior. Both policy groups reversed direction across reset panels. The pooled interaction was −0.21 points (95% interval −2.64 to 2.29). We resampled starts within diameter and panel 30,000 times, retaining all policy and material pairings. Excluding identical commands at 3 mm left gains of −0.19 and −0.46 points. These conditional estimates cannot establish equivalence for new policies.

For policies 88 and 110 on panel 138, we compared the first five calls with the next five. Earlier measurement use gained 1.67 and 2.92 points respectively across friction levels. Both differences fell inside the simultaneous error margin of 4.58 points across 21 contrasts. Against a constant 2.625 mm hint, ten calls of exact feedback changed only one net success in either direction per 240 cases. The apparent value of measurement depends on which constant it replaces.

---

# 57. Support before and after a release command

A safety gate checks the past. Does it also protect the next part of a contact transition? We kept the original joint slew limit and compared two Bullet controllers with the same gap correction. One added up to 2 mm of nominal index clearance along the planned release profile. Both other fingers had to exceed 0.16 N in the preceding frame. We verified every active gate from the logged forces. Commanded clearance is not measured displacement.

We crossed two diameters (26 and 30 mm), two profiles (round and hexagonal), two sliding coefficients (1.0 and 1.2) and two new starts per cell. Each pair shared the initial 300 frames.

| Outcome | Baseline | Extra clearance |
|---|---|---|
| Full horizon | 8/16 | 2/16 |
| Any loss of two contacts | 0/16 | 16/16 |
| Total loss duration | 0 ms | 392 ms |
| Bounded index unloads | 0 | 89 |
| At least 20 ms | 0 | 2 |
| Valid index returns | 0 | 0 |
| Strict success | 0/16 | 0/16 |

Loss began 8 to 372 ms after the first gate opening. Of 196 deficient frames, only 23 coincided with an active gate. Neither long unload met the return threshold of 0.1 rad. Peak force stayed below 6 N. A force ceiling and a previous-frame support check therefore failed to secure sustained contact in this test. Early termination limits exposure comparisons. A predictive support test needs a separate evaluation before use. No hardware was operated.

## Independent learning checks

Thirteen of thirty reduced learning rate records passed archive checks. Twelve of sixty holdout jobs had logged updates. We found no counter discontinuities in the inspected segment. Neither panel qualifies for outcome analysis yet.

---

# 58. Does a mismatch identify useful measurements?

We froze the ridge estimator and its 2.5 mm threshold from Section 40. Two previously trained policies (88 and 99) faced 576 cases with fresh starts. All arms shared the first four residual calls. Of 402 cases reaching call five, the detector ordered 263 readings. We simulated five branches per case and reconstructed the one-time decision from their identical prefixes. The policy received no sliding coefficient label.

For each policy, diameter and profile, we allocated exactly the same number of readings uniformly without replacement among eligible cases. We convolved the distributions of rescued, lost and unchanged outcomes across these twelve blocks. This integrates random allocation on a fixed panel. It does not estimate uncertainty across policies.

![Matched allocation](../cross_task/priors/gate139.png)

The detector selected all 14 possible rescues and 16 of 21 losses. It achieved 157 successes, compared with 159 for the prior, 152 for universal measurement and 154.77 expected for random allocation. Random allocation matched or exceeded the detector 24.78% of the time.

The advantage over random was 0.39 percentage points (95% interval −0.75 to 1.21). Delaying the reading by three calls reduced the estimate to 0.23 points. Symmetric errors of 0.2 mm gave 0.05 points. We resampled starts within diameter 20,000 times and recomputed budgets in each draw. These conditional results motivate predicting net benefit rather than thresholding a material estimate. Active measurement with observation costs already appears in Active Measure Reinforcement Learning for Observation Cost Minimization (arXiv 2005.12697).

---

# 59. Forecasting support before releasing the index

We tested six commands on the same 16 fresh Bullet cases. The static gate checked thumb and middle finger loads one frame before release. Its extension required four consecutive frames above threshold and a linear extrapolation above threshold for each finger. The slope used the endpoints of the preceding 6 ms. We retained all 2 ms losses after launch.

An initial implementation reused the parent controller's material prediction flag. Reset overwrote the experimental switch and the paired traces were identical. We discarded that batch, isolated the switch and reran every arm. The audit now checks for actual intervention differences and reconstructs the load condition for every enabled frame.

| Clearance and gate | Cases losing support | Total loss | Full horizon |
|---|---|---|---|
| No extra clearance | 1/16 | 4 ms | 9/16 |
| 2 mm static, 0.16 N | 15/16 | 418 ms | 1/16 |
| 0.75 mm static, 0.16 N | 13/16 | 72 ms | 6/16 |
| With 6 ms forecast | 4/16 | 26 ms | 6/16 |
| 0.75 mm static, 0.60 N | 8/16 | 32 ms | 7/16 |
| With 24 ms forecast | 3/16 | 22 ms | 8/16 |

The two paired comparisons avoided nine and five losses without introducing new ones (exploratory exact two-sided p values 0.0039 and 0.0625). History and prediction changed together. Neither comparison isolates forecasting alone. No arm completed a turn or exceeded 6 N. The baseline still lost support least often. Early termination changes exposure time. These data support a safety ablation, not deployment.

## Training integrity

The monitoring parser now accepts integral backtrack counts printed with a trailing decimal zero. Four completed holdout records matched their logs. The learning rate panel reached 20 of 30 records. Outcome comparisons remain deferred.

---

# 60. Learning the benefit of a reading

We trained a ridge model on 402 eligible prefixes from Section 58. Its target was the paired change in success after measurement. We standardized 40 physical observations on training data alone and used unit regularization on mean squared error. We purchased when predicted gain exceeded 0.01. This is a cost-sensitive choice related to learning to defer (Mozannar and Sontag, ICML 2020). Here a reading changes subsequent dynamics.

We switched from policies 88 and 99 to 33 and 77, changed diameters to 26 and 30 mm and tested round and mildly elliptical objects. Only 362 of 512 cases reached the purchase decision. We kept early failures in every denominator. The chart uses 30,000 paired resamples of starts within diameter, conditional on the two policies.

![Gain and support](../cross_task/priors/panel140.png)

The gain rule ordered 81 measurements versus 242 for mismatch detection. Immediate use produced 90 successes, matching the fixed prior. Net gain after cost was −0.16 percentage points (95% interval −0.74 to 0.40). Three calls of delay gave 91 successes and +0.04 points (−0.24 to 0.43). Neither contrast with matched random allocation excluded zero.

An additional test supplied the true rolling coefficient from the first call. It rescued none of the 150 cases that had terminated before call five under the prior. All 256 cases at 2.8 and 3.1 mm failed under every timing. This floor prevents a claim of equivalence. Geometry and feasible actuation need separate tests before further optimization of the purchase rule.

---

# 61. Which support check changes the outcome?

We separated a four-frame load history check from a 6 ms linear forecast on 16 new Bullet cases. Every active intervention required both supporting fingers to exceed 0.16 N in the preceding frame. We logged candidate frames before either extra check and reconstructed each decision offline. Nominal extra index clearance was capped at 0.75 mm.

| Condition | Loss cases | Loss duration | Full horizon |
|---|---|---|---|
| No extra clearance | 1 | 6 ms | 10 |
| Static | 10 | 84 ms | 7 |
| History only | 10 | 106 ms | 8 |
| Forecast only | 5 | 34 ms | 6 |
| Both | 4 | 34 ms | 7 |

Both checks together prevented six losses relative to static control with no new losses (exact paired p = 0.03125). History alone prevented two and introduced two. None of five exploratory contrasts survived Holm adjustment at 0.05.

We also randomly retained static commands with probability 4003/4706 from the previous panel. Three random streams enabled 3,830, 3,794 and 4,095 frames versus 3,832 with both checks. Loss affected eight, eleven and ten cases. The same starts were reused. Matching frame counts approximately leaves command magnitude and exposure time uncontrolled.

Across 128 trajectories, peak force stayed below 6 N. No bounded index release lasted 20 ms and no turn succeeded. The no-extra-clearance baseline remained safest on this endpoint. No hardware was used.

## Independent training panels

We verified 28 of 30 reduced learning rate records and 10 of 60 threshold holdout records. A new analysis checks the learning rate interaction by differencing across algorithms and rates in both orders. It withholds results until both learning rate panels are complete.

---

# 62. When geometry changes the value of sensing

We revisited the 256 high rolling resistance failures from Section 60. Three alternative initial offsets yielded 16, 52 and 35 successes with the fixed hint. The first offset worked only at 26 mm and the other two only at 30 mm. We selected the first for 26 mm and the second for 30 mm. On new starts and policies 55 and 110 this rule rescued 65 high resistance cases but lost 22 net successes at lower resistance.

![Geometry and acquisition](../cross_task/priors/panel141.png)

We next fixed the 30 mm offset and bought one binary material reading only at 26 mm. On policies 22 and 44 this yielded 158 successes versus 142 without measurement. A retrospective shape rule achieved 165 without a material reading. We therefore froze this stronger comparator for another panel.

At 26 mm with policies 66 and 88, using shape alone yielded 74 successes out of 256. Material alone yielded 73. Buying a reading only for round objects and retaining the shape prior for mild ellipses yielded 90. All 16 additional successes came from round objects at sliding coefficient 1.2 and rolling coefficient 3.1 mm. This concentration replicated across starts but provides no evidence of transfer to nearby materials.

We assumed known shape and integrated symmetric sensor errors over paired simulated outcomes. Earlier access also allowed a change of initial offset that later feedback could not make. Timing and action authority remain confounded.

---

# 63. Learning rates and physical time resolution

## A change of rank under a smaller actor step

The completed CPU panel paired SAC and corrected SAC-TR across five tasks and three seeds. Halving only the actor learning rate from 0.00030 to 0.00015 raised native SAC success from 74.90% to 76.46% and reduced SAC-TR success from 79.17% to 75.31%. The interaction was −5.42 points (two-sided sign-flip p = 0.50). Seed sensitivity is well established (Eimer et al., ICML 2023).

The largest task interaction occurred in grasp cycles (−36.98 points). We selected this task after inspection and launched a separate six-seed check at 800,000 steps per model. After all 24 records arrive we will test the native interaction using all 64 seed sign patterns at two-sided alpha 0.05. We expect a negative difference. The independent KL threshold panel has 14 of 60 records.

## Command refresh and integration

We ran 16 matched Bullet cases per setting, holding controller computation at 2 ms. The table counts trajectories losing support at any physics step from the detected lift sample. Combined protection checks both recent loads and their linear forecast.

| Integration | Command refresh | Static | Combined |
|---|---|---|---|
| 2 ms | 2 ms | 8 | 3 |
| 2 ms | 4 ms | 12 | 6 |
| 1 ms | 2 ms | 13 | 4 |
| 1 ms | 4 ms | 15 | 14 |

At 1 ms integration and 2 ms refresh, controller samples missed two cases per arm violating either force or support constraints. Six trajectories reached the force ceiling across the 1 ms conditions. None of the 128 turns succeeded. Actuator response must be matched before interpreting the timing effect as a property of the controller. No hardware was used.

---

# 64. A change of sign across collision models

On a finer grid of 26 mm objects, the binary pregrasp rule achieved 69 successes in 432 cases versus 24 for shape alone and 51 for fixed pose 0. Of 45 rescues, 44 occurred at sliding coefficient 1.2. A reading after four calls could change feedback but could no longer change the mount. We therefore tested the same two initial poses under different collision representations.

![Collision and timing](../cross_task/priors/panel142.png)

Policies 22 and 77 shared six fresh starts across four sliding and four rolling coefficients. The material rule selected pose 14 below 2.6 mm and pose 0 otherwise. On the native cylinder, the rule beat pose 0 by 25.00 points (109 versus 61 of 192). On circular meshes with 32, 64 and 128 sides it lost 15.63, 23.96 and 12.50 points respectively. The entire difference occurred at 2.4 mm, the only stratum where the chosen poses differed.

The simultaneous margin was 6.25 points for the four effects and three cylinder versus mesh contrasts. We used the maximum absolute centered deviation across 30,000 shared-start resamples. This exploratory interval conditions on two policies and the material grid. The meshes change local contact geometry. Varying mesh orientation and checking initialization and trajectory caches are necessary before attributing the reversal to any particular numerical mechanism.

---

# 65. Repeatability and command timing

## Matched short training runs

Two CPU hosts used identical Python source files within each panel but different PyTorch builds. We repeated each task and training seed twice per host with 8,192 steps of corrected SAC-TR. The 32 runs reproduced the recorded metrics exactly within each host.

Navigation and grasp cycle matched across hosts at KL limit 0.01, with no backtracking. At 0.001 both Hopper and Walker had differences in continuous outcomes. For Walker seed 2211 the two hosts recorded 11 and 20 backtracks. Success differed on 14 of 64 native resets, with totals of 41 and 49. Task and threshold changed together. These probes do not isolate the cause or establish full-budget performance. The independent threshold panel has 20 of 60 completed records.

## Identical warmup before changing command cadence

We held integration at 1 ms and controller computation at 2 ms. All six arms per case shared the first 600 ms of commands and identical force traces over that interval. We then changed the command interval to 4 ms on either even or odd controller frames, or kept it at 2 ms.

| Refresh | Static losses | Combined losses | Combined loss time |
|---|---|---|---|
| 2 ms | 12/16 | 2/16 | 15 ms |
| 4 ms even | 16/16 | 12/16 | 108 ms |
| 4 ms odd | 15/16 | 11/16 | 89 ms |

Under combined protection, slower refresh introduced ten and nine new support failures with no reverse changes (paired exact p values 0.00195 and 0.00391). Truncating all six runs to the earliest termination per case gave two, twelve and ten failures. None of the 96 turns succeeded. These findings concern simulated support only. No hardware was tested.

---

# 66. Does mesh orientation explain the reversal?

We forced a trajectory cache reload before each of 2,016 MuJoCo simulations. All representations shared identical hashes of the initial generalized state, stage position, localization error, object inertia and planned arrays for each start and pose. Policies 33 and 55 faced six fresh starts, three sliding coefficients and rolling coefficients of 2.3, 2.4, 2.5 and 3.1 mm. Both poses used fixed feedback hints.

![Matched geometry and servo tests](../cross_task/priors/panel143.png)

The rule chose pose 14 below 2.6 mm and pose 0 otherwise. It gained 69.44 percentage points over pose 0 on the cylinder but lost 33.33 to 62.50 points across three mesh resolutions at two angular offsets. All half-facet shifts were smaller than the simultaneous 95% margin of 13.19 points across thirteen contrasts. We resampled the six shared starts 30,000 times, conditional on policies and materials.

The new panel oversampled low resistance. Within the common 2.4 mm stratum alone, the cylinder gained 35 of 36 cases while each mesh lost at least twelve. On the cylinder the advantage over the better fixed pose was only 24 of 144.

A retrospective calibration on Section 64 data selected pose 0 in both material bins for every mesh. The reversal concerns transfer of a decision rule. A controller allowed to ignore the measurement can avoid that penalty. Mesh contact geometry remains a potential explanation.

---

# 67. Crossing hosts and varying position gain

## Training versus evaluation

We trained sixteen short Walker policies on two CPU hosts, crossing four seeds with two KL limits and 8,192 steps per run. We exchanged numeric actor weights and evaluated every policy on both hosts. Local replay reproduced the saved results.

With the same actor, all 1,024 paired native success labels agreed across evaluation hosts. Changing the training host while holding evaluation fixed changed 39 of 512 labels on each host. At seed 2211 and KL limit 0.001 the two actors succeeded 41 and 49 times, differing on fourteen resets in either evaluation environment. At 0.01 the ordering reversed (49 versus 43).

Continuous outcomes still differed and three of 7,168 paired labels changed across the seven additional perturbation arms. These shared resets do not constitute independent training seeds. Hardware and software versions remain confounded. The two independent long training panels have 24 of 60 and 3 of 24 records.

## Position gain under sustained load

We varied position gain after an identical 600 ms warmup. Physics advanced every millisecond and the controller computed every two milliseconds. Each cell counts cases losing support out of sixteen.

| Gain multiplier | 2 ms | 4 ms even | 4 ms odd |
|---|---|---|---|
| 0.75 | 5 | 7 | 10 |
| 1.00 | 5 | 10 | 9 |
| 1.25 | 6 | 13 | 12 |

All six slower conditions had more losses than the corresponding fast condition. No paired comparison survived Holm correction at 0.05. Varying position gain alone did not match loaded actuator dynamics. All 144 trajectories stayed below 6 N and none completed a turn. No hardware was operated.

---

# 68. Where does disagreement begin?

## Calibration and deployment mix

We reweighted Section 66 by the prevalence of the lower rolling band. We calibrated on one actor and one to five starts and tested the other actor on the remaining starts. Both rules knew the deployment mixture. The fixed rule chose one pose. The conditional rule chose by band and skipped sensing when both choices agreed.

| Low band | Fixed cylinder | Conditional | Gain (pp) |
| 10% | 60.00% | 69.26% | 9.26 |
| 25% | 50.00% | 73.15% | 23.15 |
| 50% | 46.30% | 79.63% | 33.33 |
| 75% | 69.44% | 86.11% | 16.67 |
| 90% | 83.33% | 90.00% | 6.67 |

The means agreed at 24 and 120 calibration trials. All six meshes skipped sensing. A charge of 0.10 success units per reading would erase the cylinder benefit at both extremes. The 62 overlapping splits reuse six starts and cannot establish minimum sample size.

## Walker before the first optimizer step

We traced twelve short CPU runs at KL limit 0.001 using three seeds, two hosts and two runtime settings. Both hosts already reported AVX2. Explicit AVX2 settings reproduced all 544 local digests per run. Across hosts the first 192 observations, actions and terminal flags agreed. Rewards differed in 159 entries by at most 0.00000167. Next observations also differed. Independent batch captures matched the original replay hashes.

Actor, critic and CPU random state digests agreed through 4,032 transitions before optimization. The first critic gradient and updated weights differed before actor backtracking. Prior work on [deterministic deep Q-learning](https://arxiv.org/abs/1809.05676) isolates sources separately. We still need identical replay inputs to isolate optimizer arithmetic. Host and software remain confounded.

## Monitoring loss of support

Of 144 archived trajectories, 77 lost support at 1 ms resolution. Sampling every 2 ms missed all events in 1 or 15 of these trajectories depending on phase. At 4 ms the range was 14 to 24. This offline audit changes neither control nor exposure within a trajectory. No complete rotation was recovered.

---

# 69. Reproducibility and interpretation

## Aggregate similarity can hide trial-level disagreement

We exported the PPO networks and compared the NumPy implementation to each learned model on 50 random observations before evaluation. The principal inference runs use those arrays. Two Linux machines reproduced all 1,050 panel A joint-policy outcome records exactly, including measured metrics. Windows and Linux used MuJoCo 3.17.0 with NumPy 2.5.4 and 2.2.6 respectively. Both platforms used the same screening results but compiled the local model and computed local trajectories.

| Four matched seeds | Linux | Windows | Changed labels | Net gap |
|---|---|---|---|---|
| Global pose, panel A | 167/420 | 172/420 | 33/420 | +1.19 pp |
| Lookup and tracking, B | 309/420 | 307/420 | 48/420 | −0.48 pp |

Table 3. The net gap subtracts Linux from Windows. In panel B, Windows won 23 and lost 25. Changes in individual decisions exceed the difference between the aggregate rates.

Contact dynamics can magnify small numerical differences [8]. Earlier diagnostics on the single-cap implementation [9] found different compiled mesh polygons and sensitivity after first contact. The present multi-size comparison changes multiple runtime components together and cannot assign every changed outcome to one cause. We recommend reporting matched disagreement as well as mean success.

## Limitations and next tests

The Study I lookup table assumes friction metadata without charging for its measurement. The dominant intervention is a mount change made before a trial. A fixed production fixture might preclude the improvement. Unknown diameter, texture, thread geometry, noisy force sensing, actuator delays and deformable caps were not evaluated. The initial posture is set by simulation, and the task does not unscrew a threaded cap. These results describe unsupported rotation of a freely moving rigid cylinder.

Only three diameters contribute to the Study I selector. The nearest-neighbor component and its constants merit comparison with continuous pose optimization and a learned selector under matched calibration costs. The policy receives true simulated quantities. Study IV tests a shared controller across engines. Hardware testing remains open. A future blinded experiment should vary mounting error, measure the friction estimation cost and hold out entire materials and shape families.

## Conclusion

A condition-specific pregrasp decision accounts for the clearest gain in this experiment. The actor-free comparator and reward ablations constrain the interpretation. The main result is a testable claim about where to use friction information under bounded control authority. Updating the contour during motion recovered many oval trials. Replaying the fingertip paths with timing feedback improved transfer, yet fewer than one in five trials passed. We found no consistent advantage of PPO over matched feedback.

---

# 70. Reproduction record and references

## Availability and declarations

Data availability. [Code and archived measurements](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/geometry) include models, evaluation rows, paired counts, programs for trajectory generation and the selected replays. The README gives the file map. Screening, intermediate ranking, training episodes and the 105 monitor replays are excluded from the 17,745 evaluation rows. [Study II archive](https://github.com/aitachi/Aitachi-Hand/tree/main/hands-rl/transfer) includes the additional panels. The Study II GIF shows calibrated cases for seed 11 at nominal friction.

Draft status. This document is an exploratory simulation manuscript. The experiment uses no human participants or animals. Author list, contributions, funding, competing interests and any required AI-use declaration must be verified by the submitting researchers. The literature comparison is targeted and cannot establish priority.

## References

[1] Y. Fan, T. Tang, H.-C. Lin, Y. Zhao and M. Tomizuka. [Real-Time Robust Finger Gaits Planning under Object Shape and Dynamics Uncertainties](https://arxiv.org/abs/1710.10350). IEEE/RSJ IROS, 2017.

[2] T. Johannink et al. [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201). IEEE ICRA, 2019.

[3] H. Qi, A. Kumar, R. Calandra, Y. Ma and J. Malik. [In-Hand Object Rotation via Rapid Motor Adaptation](https://haozhi.io/hora/). Conference on Robot Learning, 2022.

[4] Z. Huang, H. Yuan, Y. Fu and Z. Lu. [Efficient Residual Learning with Mixture-of-Experts for Universal Dexterous Grasping](https://proceedings.iclr.cc/paper_files/paper/2025/file/da31f4275972a58406b95c277ce7bc8d-Paper-Conference.pdf). ICLR, 2025.

[5] G. Thomas, J. Rabarisoa, D. Filliat, Q.-C. Pham and M. Grossard. [GARL: Grasp-Aware Reinforcement Learning for Robust and Dexterous in-Hand Rotation](https://doi.org/10.5220/0015359700004979). SCITEPRESS, 2026.

[6] E. Foong et al. [HANDFUL: Sequential Grasp-Conditioned Dexterous Manipulation with Resource Awareness](https://arxiv.org/abs/2604.25126). arXiv:2604.25126, 2026.

[7] R. Agarwal et al. [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). NeurIPS, 2021.

[8] MuJoCo project. [Computation: simulation pipeline and reproducibility](https://mujoco.readthedocs.io/en/latest/computation/). Online technical documentation.

[9] Aitachi-Hand. [Single-cap 2 mm rolling-parameter experiments and historical controls](https://github.com/aitachi/Aitachi-Hand/tree/81ec474169a6b2f49106cc93f304d89db1672344/hands-rl/roll2). Version 81ec474.

[10] [Active Measure Reinforcement Learning for Observation Cost Minimization](https://arxiv.org/abs/2005.12697). arXiv:2005.12697.

[11] [Act-Then-Measure](https://arxiv.org/abs/2303.08271). arXiv:2303.08271.

[12] W. Yu, J. Tan, C. K. Liu and G. Turk. [Preparing for the Unknown: Learning a Universal Policy with Online System Identification](https://arxiv.org/abs/1702.02453). arXiv:1702.02453.

[13] P. Liotet, D. Maran, L. Bisi and M. Restelli. [Delayed Reinforcement Learning by Imitation](https://arxiv.org/abs/2205.05569). arXiv:2205.05569.

[14] D. Gao et al. [Active Measuring in Reinforcement Learning With Delayed Negative Effects](https://arxiv.org/abs/2510.14315). arXiv:2510.14315.

[15] PyTorch. [Numerical accuracy and batched computations](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html). Technical documentation.
