## 18  Which calibration risks reach deployment?

Suppose a laboratory draws a calibration sample P, chooses a sensing rule and uses it for 200 starts. Let B(P) count calibration orders, N count online orders, and U denote physical return. A randomly selected deployment episode has score Y = U − cZ with Z = N + B(P)/200. Conditional risk answers a question about a particular calibration. A user assigned a system before calibration faces the mixture.

### Two orders of aggregation

For a fixed motor, write hₚ(q) = q − 10 E[(q−Y)₊ | P=p]. The best q is a conditional lower decile. Let q* be a lower decile of the mixture. The gap between averaging the conditional tails and taking the tail after mixing is

```
E[max hₚ(q)] − max E[hₚ(q)] = E[max hₚ(q) − hₚ(q*)] ≥ 0.
```

Equality requires a shared maximizing threshold almost surely. Two equally likely calibrations giving constant returns 0 and 2 have average conditional tail 1 and mixture tail 0. This elementary identity distinguishes the estimands. We use the same test starts for each panel so that random resets alone cannot create a gap for a constant policy and invoice.

### A two-stage test

Three archived PPO motors trained for 600,064 steps each were absent from Section 17. They are fragile in standard Ant (Study A169.11). We freeze both the motors and the A171.3 observer and score. For each motor and delay, draw 24 clean panels. At stages 0, 4, 8 and 12, simulate four orders separately on ten starts. These 40 labels suffice to compare refusal, four static times and four first-crossing rules on this grid. Nominate the rule with the largest smaller gain in mean and lower tenth against refusal. Retain a nonzero nominee only if both gains are strictly positive on 20 fresh starts. Bill all actual confirmation orders, including failures.

One comparator spends 60 readings on 15 starts at all four times. Another uses the same two-stage rule with static times only. Both allow refusal. We also compare never measuring. A pilot tail uses only one observation, which can make both nomination and confirmation unstable.
