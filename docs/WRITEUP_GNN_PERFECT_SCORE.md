# My GNN scored 1.0000. A one-line rule scored the same.

A graph neural network that detects fraud rings scored a perfect 1.0000 ROC-AUC on held-out data.
It was the best number in the project. It was also meaningless, and what exposed it was a one-line rule.

## What I built

Cerberus has two ring detectors. One is Louvain community detection over an entity-link graph:
accounts are nodes, and an edge means two accounts shared a device, card or IP. The other is a
two-layer GraphSAGE model trained to label accounts as ring members, split by each account's first
transaction time so the held-out accounts come later in time than the training ones.

On the original synthetic data the GNN got ROC-AUC 1.0000 and PR-AUC 1.0000. It recovered all 25
injected rings. It flagged 1.3% of innocent households, against Louvain's 9.3%. Learned model beats
the classical baseline on both axes. That looks like a result.

## The control

A perfect score on a held-out set is a reason to look for the leak, not to celebrate. The 1.0000 had
already been written into an earlier version of the model card when I added the dumbest detector I
could think of: flag every account that shares an identifier with at least one other account
(`degree >= 2`).

| Detector | Ring recovery | Household false positives |
|---|---|---|
| Louvain | 100% | 9.3% |
| GraphSAGE | 100% | 1.3% |
| **`degree >= 2`** | **100%** | **1.3%** |

The one-line rule matched the GNN exactly. Message passing had contributed nothing.

The reason was in my own generator. Injected rings were dense cliques, so every member had a degree of
5 to 11. Innocent households were single links, so every member had a degree of 1. One integer
comparison separated the two classes perfectly. The graph was too easy for any model to be tested on it,
learned or not. The number described my data, not my model.

## What changed

I did not tune the GNN. I fixed the data. Rings now come in four shapes (clique, star, chain and
partial overlap) and form gradually instead of all at once. Households became groups of two to five
people. The control stayed in the pipeline and runs on every invocation, with its output written into
the same report as the score so the two can never be quoted apart.

The harder data made everything look worse, and more believable:

| | Before | After |
|---|---|---|
| GNN ROC-AUC | 1.0000 | 0.8782 |
| Louvain, structure alone: household false positives | 9.3% | **94.1%** |
| Louvain with a behavioural coordination filter | n/a | 18.8% false positives, 69.1% mean ring recovery |

The 94.1% is the more instructive row. A four-person family sharing a device and a four-person fraud
ring are the same graph. Structure alone cannot tell them apart, so Louvain now flags a community only if
its members also behave like a ring: a burst inside a few hours, amounts clustered just under a
threshold, most members active at once. That filter is what turned 94% into 19%.

## What is still unresolved

On the harder data the GNN's mean ring recovery is 44.9%. The matching degree control (`degree >= 5`)
recovers 40.0%. That is a margin of 4.9 points on 83 held-out nodes, and I have not computed an
interval for it. I would not claim the GNN beats the control. The GNN does have a clear advantage on
false positives (0.0% against Louvain's 18.8%), and Louvain wins on recovery (69.1%). Neither dominates,
so both run, and the GNN is a second opinion that never overrides Louvain.

## What I would repeat

1. **Ship the baseline next to the score.** The control is a single comparison. It is the reason the
   1.0000 was caught and withdrawn from the model card instead of staying there.
2. **Treat a perfect metric as a bug report.** Ask what makes the problem that easy before asking how
   good the model is.
3. **When a result is too good, fix the data, not the model.** Tuning the GNN would have produced a
   more impressive wrong answer.
4. **Prefer the version of the project where the numbers got worse.** A 18.8% false-positive rate I can
   explain is worth more than a 1.3% I cannot defend.

The same habit caught a second problem. Adding graph features to the fraud model raised its ROC-AUC to
the highest of any configuration I tried, and made it collapse under one attack, because the model had
learned to lean on structure that the attack dissolves. An aggregate metric called that a clean win.
Only the adversarial harness caught it.

Code: `src/cerberus/detection/gnn_ring.py`, `scripts/train_gnn_rings.py`. Numbers:
`reports/gnn_ring_metrics.json`. Full experiment log: `docs/EXPERIMENT_ADVANCED_TRAINING.md`.
