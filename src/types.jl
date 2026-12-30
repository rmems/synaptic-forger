# SPDX-License-Identifier: MIT OR Apache-2.0

"""
    SpikeBatch(spikes, times, targets)

Training input distinct from the corpus-ipc transport type. The constructor
stores `spikes` and `targets` as supplied. Timestamps must be `nothing` or
convertible to `Vector{Float32}`. Targets may also be `nothing`.

`train_step!` passes the original batch to the model step. The following
normalization applies only to the e-prop and OTTT trace computation.

`_spikes_as_matrix` accepts a dense or sparse
`AbstractMatrix`, or a nonempty vector of equal-length vectors. Each inner
vector becomes one column. With `n_pre = size(model.weights, 2)`, `_spike_matrix`
keeps an `n_pre × T` matrix and transposes a `T × n_pre` matrix.

For two input channels and three ticks, `[[1, 0], [0, 1], [1, 0]]` becomes
`[1 0 1; 0 1 0]`. A 3 × 2 matrix is transposed for this model. An ambiguous
`n_pre × n_pre` input raises `ArgumentError` when `n_pre > 1`. A 1 × 1 input
is valid only for `n_pre == 1`.
"""
struct SpikeBatch
    spikes::Any
    times::Union{Nothing, Vector{Float32}}
    targets::Any
end

"""
    TraceBatch(traces)

Training state carried between steps, separate from the corpus-ipc payload.
The wrapper treats `traces` as opaque. The surrogate path passes it through.

`update_eprop!` returns `(gradients, trace_batch)`. The `TraceBatch` wrapper
holds a named tuple in `trace_batch.traces` with `pre` (the final unscaled
presynaptic trace), `eligibility` (the gradient matrix) and `rule = :eprop`.
Only `pre` seeds the next filter. To continue a sequence with `train_step!`,
pass the wrapper as `traces=state.traces`. Omitting it or passing the bare
named tuple starts the e-prop filter from zeros.
"""
struct TraceBatch
    traces::Any
end

# Holds the state of the training process for a single step or epoch.
mutable struct TrainingState
    # The current loss value.
    loss::Float32
    # Metrics to log, e.g., accuracy, firing rates.
    metrics::Dict{Symbol, Any}
    # Eligibility traces if applicable.
    traces::Union{Nothing, TraceBatch}
    # Gradient-like updates to be applied to the model.
    gradients::Any

    function TrainingState(; loss=0.0f0, metrics=Dict(), traces=nothing, gradients=nothing)
        new(loss, metrics, traces, gradients)
    end
end
