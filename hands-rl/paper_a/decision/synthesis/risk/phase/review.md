## Phase correction under one-step delay

For each frozen controller and latency, maximize mean plus bottom-decile mean on 100 nominal episodes per offset. Compare the chosen offset with the original and a uniformly random offset on 400 new paths at each of two prices (nominal and doubled). Average regime-specific endpoints. Each dot represents a controller and diamonds show three-controller averages.

![Selected versus original under delay](phase.png)

Both point estimates improved in nine of nine cells against random timing but only six against the original schedule. Hopper SAC and Ant PPO lost on both against the original. Ant SAC lost .0271 mean while gaining .2290 in the tail. All three Ant TD3 controllers selected offset 15, equivalent to advancing one step with wraparound. Mean contrasts were −.0572, +.1950 and +.4965. One controller also lost .2069 in the tail.

No lower bound among 18 simultaneous paired t intervals exceeded zero (family .05, df=2). Selection uses extra validation simulations. Across 216,000 validation and test trajectories, paired counts agreed exactly and bills differed by at most 4.77e−7. A separate queue replay matched both nominal latency conditions. This is a timing diagnostic on reused controllers. It does not establish an improvement in the learning algorithms.
