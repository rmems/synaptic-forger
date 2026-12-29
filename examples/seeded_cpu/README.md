# Seeded CPU experiment

From an instantiated Julia 1.12 project, run this command at the repository root.

```sh
julia --startup-file=no --threads=1 --project=. examples/seeded_cpu/run.jl examples/seeded_cpu/config.toml
```

The command prints the baseline, final scores and Float32 readout weights.
It replaces `results/metrics.tsv` after a successful run. The data and output
paths resolve relative to the configuration file. Change `output_dir` to keep
multiple runs.

## Version 1

[config.toml](config.toml) selects the local [pulses](pulses.toml) file,
training and held-out splits, model, e-prop learning rate and trace decay,
seed, reset policy, update budget and evaluation interval. The seed initializes
the weights with a private Xoshiro generator. Training visits windows in file
order and cycles the training split until the budget is exhausted.

Each window contains two channels of three binary ticks. The readout projects
the two firing rates onto one logit. A nonnegative logit emits a spike. The
task is to fire when channel 1 is more active. Squared error uses targets
+1 for firing and −1 for silence. The four training windows come from two
sessions. The two test windows form a third session.

- `session` carries the e-prop trace within a session and clears it on every
  session start, including wraparound. `batch` clears it before every window.
  The readout itself is stateless apart from its weights.
- Each row reports completed updates, mean held-out loss, fraction of correctly
  predicted output bits, and total predicted spikes across the held-out windows.
  Updates 0, 5, 10 and 12 include the final partial interval.
- `SynapticDistill.run_experiment` accepts the data loader, seeded initializer,
  pure model step and differentiable loss shown in [run.jl](run.jl). It checks
  input, target, logit and scalar loss shapes on both splits before the first
  update. Each training window also goes through `train_step!` at the initial
  weights with an observer optimizer. The step must support Zygote, and the
  loss must accept e-prop's reconstructed named tuple and depend on its logits.
  `score_frozen` calls only the forward step and loss on a private model copy.
- Pass `on_checkpoint = snapshot -> ...` to `run_fixture` or `run_experiment` to
  inspect a detached snapshot after each post-update score. Snapshot fields
  are `updates`, `model`, `state` and `scores`. Persistence and resume belong to #51.

The regression tests require exact repeatability of scores and final weights
in the same Julia environment. This tiny synthetic task checks the runner
and its callbacks. Larger datasets, learning quality and cross-runtime
reproducibility require separate evaluation.
