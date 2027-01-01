# SPDX-License-Identifier: MIT OR Apache-2.0

function _experiment_config(path)
    cfg = TOML.parsefile(path)
    fields = ("version", "data", "train_split", "heldout_split", "model", "rule",
              "learning_rate", "trace_lambda", "seed", "reset_policy", "updates",
              "eval_interval", "output_dir")
    for key in fields
        haskey(cfg, key) || throw(ArgumentError("missing experiment field $key"))
    end
    for key in keys(cfg)
        key in fields || throw(ArgumentError("unknown experiment field $key"))
    end
    cfg["version"] === 1 || throw(ArgumentError("expected experiment version 1"))
    cfg["rule"] == "eprop" || throw(ArgumentError("version 1 requires rule eprop"))
    cfg["reset_policy"] in ("session", "batch") ||
        throw(ArgumentError("reset_policy must be session or batch"))
    for key in ("data", "model", "train_split", "heldout_split", "output_dir")
        cfg[key] isa String && !isempty(strip(cfg[key])) ||
            throw(ArgumentError("$key must be a nonempty string"))
    end
    cfg["train_split"] != cfg["heldout_split"] ||
        throw(ArgumentError("training and held-out splits must differ"))
    for key in ("seed", "updates", "eval_interval")
        cfg[key] isa Int && cfg[key] >= (key == "seed" ? 0 : 1) ||
            throw(ArgumentError("invalid $key"))
    end
    for key in ("learning_rate", "trace_lambda")
        cfg[key] isa Union{Int,Float64} || throw(ArgumentError("$key must be numeric"))
        cfg[key] = Float32(cfg[key])
    end
    isfinite(cfg["learning_rate"]) && cfg["learning_rate"] > 0 ||
        throw(ArgumentError("learning_rate must be positive and finite"))
    0 <= cfg["trace_lambda"] < 1 || throw(ArgumentError("trace_lambda must be in [0, 1)"))

    for key in ("data", "output_dir")
        cfg[key] = abspath(dirname(path), cfg[key])
    end
    isfile(cfg["data"]) || throw(ArgumentError("experiment data file is missing: $(cfg["data"])"))
    scores = joinpath(cfg["output_dir"], "metrics.tsv")
    if ispath(scores) && (!isfile(scores) || samefile(scores, path) || samefile(scores, cfg["data"]))
        throw(ArgumentError("invalid metrics destination: $scores"))
    end
    return cfg
end

# Keep SubArray dispatch for callbacks, with only the visible window as backing storage.
function _detached_window(source::AbstractArray, data = copy(source))
    return source isa SubArray ? view(data, axes(data)...) : data
end

function _snapshot_batch(batch::SpikeBatch)
    spikes = batch.spikes
    if spikes isa AbstractMatrix
        spikes = _detached_window(spikes)
    elseif spikes isa AbstractVector
        # Preserve nested columns for model callbacks, including Vector{Any} inputs.
        columns = [v isa AbstractVector ? _detached_window(v) : v for v in spikes]
        # A comprehension can narrow Any or an abstract element type. A detached
        # view may also have a new concrete type that the original cannot hold.
        T = eltype(spikes)
        if eltype(columns) !== T && all(v -> v isa T, columns)
            columns = Vector{T}(columns)
        end
        spikes = _detached_window(spikes, columns)
    end
    times = isnothing(batch.times) ? nothing : copy(batch.times)
    targets = batch.targets isa AbstractVector ? _detached_window(batch.targets) : batch.targets
    return SpikeBatch(spikes, times, targets)
end

function _experiment_batches(sessions, cfg)
    train = Tuple{SpikeBatch,Bool}[]
    heldout = SpikeBatch[]
    seen = Set{String}()
    for session in sessions
        session.split in (cfg["train_split"], cfg["heldout_split"]) || continue
        isempty(strip(session.id)) && throw(ArgumentError("empty session id"))
        session.id in seen && throw(ArgumentError("repeated session $(session.id)"))
        push!(seen, session.id)
        isempty(session.batches) && throw(ArgumentError("empty session $(session.id)"))
        for (i, batch) in enumerate(session.batches)
            if session.split == cfg["train_split"]
                push!(train, (batch, i == 1 || cfg["reset_policy"] == "batch"))
            else
                push!(heldout, batch)
            end
        end
    end
    isempty(train) && throw(ArgumentError("empty training split"))
    isempty(heldout) && throw(ArgumentError("empty held-out split"))
    return train, heldout
end

"""
    score_frozen(model, batches, model_step, loss_fn)

Score a nonempty collection of binary-target spike batches on a private copy
of the readout. A nonnegative logit denotes a spike. The result contains
mean loss per batch, accuracy over output bits and the total number of
predicted spikes.
"""
function score_frozen(model, batches, model_step, loss_fn)
    frozen = deepcopy(model)
    n_out, n_pre = size(_weights(frozen))
    n_out > 0 && n_pre > 0 || throw(ArgumentError("expected a nonempty readout"))
    total_loss = 0.0
    correct = spikes = count_batches = 0
    for batch in batches
        inputs = _spike_matrix(batch, n_pre)
        size(inputs, 2) > 0 && all(x -> x == 0 || x == 1, inputs) ||
            throw(ArgumentError("expected nonempty binary spike trains"))
        target = batch.targets
        target isa AbstractVector && length(target) == n_out ||
            throw(DimensionMismatch("expected $n_out targets"))
        all(x -> x == 0 || x == 1, target) || throw(ArgumentError("expected binary targets"))
        output = model_step(frozen, batch)
        hasproperty(output, :logits) && output.logits isa AbstractVector &&
            length(output.logits) == n_out || throw(DimensionMismatch("expected $n_out logits"))
        all(isfinite, output.logits) || throw(ArgumentError("nonfinite logits"))
        loss = loss_fn(output, target)
        loss isa Real && isfinite(Float32(loss)) || throw(ArgumentError("expected finite scalar loss"))
        total_loss += Float64(loss)
        fired = output.logits .>= 0
        correct += count(fired .== target)
        spikes += count(fired)
        count_batches += 1
    end
    count_batches > 0 || throw(ArgumentError("empty evaluation split"))
    return (loss = total_loss / count_batches, accuracy = correct / (n_out * count_batches), spikes = spikes)
end

function _write_scores(dir, history)
    mktemp(dir) do path, io
        println(io, "updates\tloss\taccuracy\tspikes")
        for row in history
            println(io, row.updates, '\t', row.loss, '\t', row.accuracy, '\t', row.spikes)
        end
        close(io)
        Base.rename(path, joinpath(dir, "metrics.tsv"))
    end
end

"""
    run_experiment(path; load_data, init_model, model_step, loss_fn, on_checkpoint=nothing,
                   checkpoint_id=nothing, stop_after=nothing, resume=false)

Run a version-1 TOML experiment on CPU. `load_data(path)` supplies sessions
with unique string IDs (`id`), a `split` and ordered `batches` of SpikeBatch.
Each yielded batch is copied before advancing the producer, so a loader may
reuse its spike, timestamp and target buffers between windows. Spike and
target views remain views over detached, window-sized storage. Their parent
and index types may differ from those of the original views.
`init_model(name, rng)` returns a readout with Float32 matrix weights.
Use pure callbacks `model_step(model, batch)` and `loss_fn(output, targets)`.
The step must support Zygote differentiation and return a vector of logits.
The loss must also accept the named tuple e-prop builds from the output
properties and have a derivative with respect to those logits. The sole
temporal training state is the e-prop trace.

Cycle the training sessions in order. At each evaluation interval and at the
last update, call `on_checkpoint(snapshot)` if supplied, with detached copies
of the model and TrainingState plus the update count and frozen scores.
Return the trained model, last state and score history including update zero.

For a readout whose only mutable parameters are its weights, set
`checkpoint_id` to a versioned identity for the callbacks. Change this ID
when their semantics change. This enables atomic checkpoints at evaluations
and at an optional absolute `stop_after` update. Pass `resume=true` with the
same configuration to continue from the last committed update.
"""
function run_experiment(path::AbstractString; load_data, init_model, model_step, loss_fn,
                        on_checkpoint = nothing, checkpoint_id = nothing,
                        stop_after = nothing, resume::Bool = false)
    cfg = _experiment_config(path)
    limit = something(stop_after, cfg["updates"])
    limit isa Int && 1 <= limit <= cfg["updates"] || throw(ArgumentError("invalid stop_after"))
    checkpoint = joinpath(cfg["output_dir"], "checkpoint.toml")
    if checkpoint_id !== nothing
        checkpoint_id isa String && !isempty(strip(checkpoint_id)) ||
            throw(ArgumentError("expected a versioned checkpoint_id"))
        if ispath(checkpoint) && (!isfile(checkpoint) || samefile(checkpoint, path) ||
                                   samefile(checkpoint, cfg["data"]))
            throw(ArgumentError("invalid checkpoint destination: $checkpoint"))
        end
    elseif resume || stop_after !== nothing
        throw(ArgumentError("resume and stop_after require a checkpoint_id"))
    end
    sessions = [(; s.id, s.split, batches = [_snapshot_batch(batch) for batch in s.batches])
                for s in load_data(cfg["data"]) if s.split in (cfg["train_split"], cfg["heldout_split"])]
    train, heldout = _experiment_batches(sessions, cfg)
    rng = Xoshiro(cfg["seed"])
    model = init_model(cfg["model"], rng)
    weights = _weights(model)
    weights isa Matrix{Float32} && !isempty(weights) && all(isfinite, weights) ||
        throw(ArgumentError("expected a finite, nonempty Float32 weight matrix"))

    function step(readout, item, previous, optimizer)
        batch, reset = item
        traces = reset ? nothing : previous.traces
        _, next = train_step!(readout, batch, out -> loss_fn(out, batch.targets), model_step;
                              rule = :eprop, trace_lambda = cfg["trace_lambda"], traces, optimizer)
        return next
    end

    # A finite forward loss alone does not guarantee an e-prop learning signal.
    # Exercise the same differentiation path at the initial weights for every
    # training window, including those beyond the update budget.
    score_frozen(model, first.(train), model_step, loss_fn)
    baseline = score_frozen(model, heldout, model_step, loss_fn)
    probe = deepcopy(model)
    probe_state = nothing
    function check_gradient(_, gradient)
        all(isfinite, gradient) || throw(ArgumentError("nonfinite initial gradient"))
    end
    for item in train
        probe_state = step(probe, item, probe_state, check_gradient)
    end

    history = [(; updates = 0, baseline...)]
    mkpath(cfg["output_dir"])
    # An existing directory can pass mkpath even when new files are forbidden.
    mktemp((_, _) -> nothing, cfg["output_dir"])

    # Commit an SGD update only if every new weight is representable.
    learning_rate = cfg["learning_rate"]
    function optimizer(w, gradient)
        candidate = w .- learning_rate .* gradient
        all(isfinite, candidate) || throw(ArgumentError("nonfinite weight update"))
        copyto!(w, candidate)
    end
    state = nothing
    completed = 0
    manifest = checkpoint_id === nothing ? nothing :
        _run_manifest(cfg, sessions, weights, rng, checkpoint_id)
    if resume
        completed, state, history = _restore_checkpoint!(
            checkpoint, manifest, weights, first(history), length(heldout) * size(weights, 1), limit)
    end
    for updates in (completed + 1):limit
        state = step(model, train[mod1(updates, length(train))], state, optimizer)
        evaluate = updates % cfg["eval_interval"] == 0 || updates == cfg["updates"]
        if evaluate
            scores = score_frozen(model, heldout, model_step, loss_fn)
            push!(history, (; updates, scores...))
        end
        if manifest !== nothing && (evaluate || updates == limit)
            _save_checkpoint(checkpoint, manifest, updates, weights, state, history)
        end
        if evaluate && on_checkpoint !== nothing
            on_checkpoint(deepcopy((; updates, model, state, scores)))
        end
    end
    _write_scores(cfg["output_dir"], history)
    return (; model, state, history)
end
