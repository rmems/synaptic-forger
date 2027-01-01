# Seeded CPU experiment

From an instantiated Julia 1.12 project, run this command at the repository root.

```sh
julia --startup-file=no --threads=1 --project=. examples/seeded_cpu/run.jl examples/seeded_cpu/config.toml
```

The command prints the baseline, final scores and Float32 readout weights.
A fresh run replaces `results/checkpoint.toml` and publishes `results/metrics.tsv` on success. The data and output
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
  are `updates`, `model`, `state` and `scores`.

## Stop, inspect and resume

Keep the configured budget at 12. The following commands start a fresh run,
stop after update 5, display the checkpoint, and continue through update 12.

```sh
julia --startup-file=no --threads=1 --project=. examples/seeded_cpu/run.jl examples/seeded_cpu/config.toml --stop-after 5
julia --startup-file=no --project=. -e 'using TOML; TOML.print(TOML.parsefile("examples/seeded_cpu/results/checkpoint.toml"))'
julia --startup-file=no --threads=1 --project=. examples/seeded_cpu/run.jl examples/seeded_cpu/config.toml --resume
```

The TOML file is both the checkpoint and the readable run manifest. Inspect
`updates`, `next_window` and the one-based `manifest.cycle`. After update 5
the next window is the second in session `left`, with `reset = false`. Its
starting trace is `[1.25, 0.0]`. The weights and eligibility gradient use
Julia column-major order and the dimensions in `manifest.shape`. Plain SGD
has only the configured learning rate. The runner rebuilds the private
Xoshiro from the seed and checks its post-initialization state. No more
random numbers are drawn during training.

The runner writes a temporary file beside the checkpoint and renames it
after closing it. This happens after each scheduled score, before the
snapshot callback, and at the requested stop even between evaluations.
An off-schedule stop adds no score. Resume validates the checksum, format,
resolved configuration (including paths), source revision, environment,
callback identity, initial weights and data hashes before restoring state.
The manifest pins the active Julia environment's resolved manifest bytes and
each BLAS library's build, interface and operation routing. Use the same
instantiated environment for both commands. Even a formatting change to
the dependency manifest invalidates the checkpoint. Earlier checkpoints
without these fields require a fresh run.

Checkpointing rejects local path dependencies in the active manifest except
the running SynapticDistill checkout. Resume checks its Git revision and a
digest of relative paths and file bytes for every Julia file under `src/`.
It also checks Julia's CPU name and the set of reported CPU model names.
These checks detect source edits and host differences without guaranteeing
identical behavior across machines. Restart Julia after editing source.
The manifest stores the effective Float32 learning rate and trace decay
widened exactly to Float64 for TOML comparison.
Use a registered release or a pinned Git revision for other packages.
Checkpointing hashes the file for each loaded BLAS library. On macOS, a
system library available only in the dyld shared cache is identified by its
loader path and the active cache UUID. A cache rebuild can invalidate a
checkpoint even when the library itself did not change. If the system cannot
confirm cache membership and supply the UUID, checkpointing requires a
readable library file.

Resume starts at the next update and regenerates the TSV from checkpoint history.
Resuming a completed run adds no updates or scores. Use a separate output
directory for each writer. The checksum detects accidental damage only.

For custom `run_experiment` calls, opt in with a versioned `checkpoint_id`
for the loader, initializer, step and loss. Bump it whenever their behavior
changes. Version 1 assumes a stateless readout apart from its weights,
fixed session order and no hidden callback state. Use the same clean Git
checkout and Julia environment. Outside a checkout the revision is recorded
as `unknown`. The fixture requires exact equality (`atol = rtol = 0`) of
weights and scores and identical batch order and counters. This test covers
tiny CPU training only. It provides no inference export, model release,
hardware validation or cross-runtime guarantee.
