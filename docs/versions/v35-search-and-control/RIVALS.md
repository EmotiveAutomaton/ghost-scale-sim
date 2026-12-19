This is a demonstration in a made world, not evidence about people.

# V35 · Comparing the full set of fitted rivals

## Does hard routing gain more in the harder world?

No clear difference appeared. In seven of eight tests hard routing had higher average cost than the competitor chosen on development data. In the eighth, E on the new BioRegime topology, the gain was small and its interval included zero.

Each message carried 0.99999961 empirical bits per step. The models shared 31 stored coefficients, a batch rank transformation, the actuator inverse, a training budget and an activation schedule. The four output rules pick one command, mix all commands, mix the top two or use an ordinary continuous neural layer. E retains state. Neither the four units nor the measured rate identifies a procedure count. The rate does not condition on past messages. No inference-time savings are claimed.

The first four numeric columns are mean eight-step costs. The last is the cost of the development-selected rival minus hard cost. Higher values favor hard routing. Intervals are descriptive 95% crossed bootstraps from 2,000 draws of eight training seeds and eight blocks of 25 worlds. Twelve layouts are averaged inside each block.

| Family | World | Test | Hard | Smooth | Top two | Neural | Hard gain |
|---|---|---|---:|---:|---:|---:|---|
| D | World-Iso | topology | 6.3827 | 6.2194 | 6.2379 | 6.2624 | -0.180334 [-0.355139, 0.005610] |
| D | World-Iso | roles | 6.0986 | 5.9782 | 6.0028 | 5.9946 | -0.128664 [-0.202255, -0.067871] |
| D | World-BioRegime | topology | 9.2032 | 8.8476 | 9.0545 | 9.8145 | -0.303534 [-0.471220, -0.088671] |
| D | World-BioRegime | roles | 9.0381 | 8.7003 | 8.8876 | 9.7964 | -0.272910 [-0.417805, -0.060664] |
| E | World-Iso | topology | 6.3104 | 6.2325 | 6.1897 | 6.5611 | -0.056482 [-0.186588, 0.068585] |
| E | World-Iso | roles | 6.0662 | 5.9737 | 5.9969 | 6.2962 | -0.082779 [-0.120093, -0.040082] |
| E | World-BioRegime | topology | 9.0517 | 9.0311 | 9.0742 | 9.8789 | 0.008239 [-0.169973, 0.220464] |
| E | World-BioRegime | roles | 8.9353 | 8.8266 | 8.8385 | 9.7479 | -0.113663 [-0.209547, -0.010524] |

Subtracting the Iso gain from the BioRegime gain tests the proposed difference. All four intervals include a tie.

| Family | Test | Additional gain in BioRegime |
|---|---|---|
| D | topology | -0.123200 [-0.421892, 0.190125] |
| D | roles | -0.144245 [-0.290686, 0.060195] |
| E | topology | 0.064720 [-0.189907, 0.370947] |
| E | roles | -0.030884 [-0.147932, 0.091361] |

## Did the excess reversal error repeat?

The [first transfer test](CONTINUATION.md) gave 0.070 excess errors per choice at high persistence and perfect copying. With 16 new fits and 16 blocks of 25 new worlds, the estimate was 0.010000 [-0.060000, 0.082500]. Both intervals included a tie. This limits any inference that a habitual response caused the lag. The two estimates remain separate.

## Does it matter whether help changes a future payment?

In the supplied incentive model, all fitted private-return actors helped an effective responsive partner and none helped when the same marginal payment was replayed independently. Adding a direct benefit for the partner sustained help in both cases. Adding a responsibility bonus could elicit a costly act even without leverage. In this model a future with action-independent payments and no future have the same action contrast. The difference follows from the assigned rewards. It does not identify real motives.

## What does the actor learn about consequences?

Entries give the reduction in expected regret when a quadratic rule replaces a linear one. Probabilities and magnitudes are provided separately, so the product terms give a known representational advantage. The policy is estimated on noisy outcomes.

| External benefit weight | Held probabilities | Regret reduction |
|---:|---|---|
| 0.0 | ordinary | 0.004936 [0.002670, 0.007008] |
| 0.0 | shift | 0.008649 [0.004408, 0.013543] |
| 0.5 | ordinary | 0.003013 [0.000876, 0.005396] |
| 0.5 | shift | 0.003369 [0.001592, 0.005204] |

## Frozen evidence

All four checks excluded their pilots and reproduced the primary outputs byte for byte. The [discovery lock](DISCOVERY_LOCK.json) binds the simulated policies, profiles and evidence before interpretive tests. The matched rivals and partner comparison inform ToMpathy’s resource and action choices. The reversal contrast informs Sounding Line’s source checks. No downstream use is inferred.

- [benchmark plan](BENCHMARK_PLAN.md) · [cells](../../../results/v35/continuation/benchmark_CELLS.json) · [verification](../../../results/v35/continuation/benchmark_VALIDITY.json)
- [precision plan](PRECISION_PLAN.md) · [cells](../../../results/v35/continuation/precision_CELLS.json) · [verification](../../../results/v35/continuation/precision_VALIDITY.json)
- [reciprocity plan](RECIPROCITY_PLAN.md) · [cells](../../../results/v35/continuation/reciprocity_CELLS.json) · [verification](../../../results/v35/continuation/reciprocity_VALIDITY.json)
- [readiness plan](READINESS_PLAN.md) · [cells](../../../results/v35/continuation/readiness_CELLS.json) · [verification](../../../results/v35/continuation/readiness_VALIDITY.json)
