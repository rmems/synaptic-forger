# SPDX-License-Identifier: MIT OR Apache-2.0

module SeededCPU

using Random
using Statistics
using SynapticDistill
using TOML

function load_pulses(path)
    map(TOML.parsefile(path)["session"]) do session
        windows, targets = session["windows"], session["targets"]
        length(windows) == length(targets) || throw(DimensionMismatch("one target per window"))
        batches = map(windows, targets) do channels, target
            spikes = stack(channels; dims = 1)
            size(spikes) == (2, 3) || throw(DimensionMismatch("expected a 2 × 3 window"))
            SpikeBatch(Float32.(spikes), nothing, [target])
        end
        (id = session["id"], split = session["split"], batches = batches)
    end
end

function init_readout(name, rng)
    name == "pulse-readout" || throw(ArgumentError("unknown model $name"))
    return (weights = 0.1f0 .* randn(rng, Float32, 1, 2),)
end

function rate_step(model, batch)
    rates = vec(mean(batch.spikes; dims = 2))
    return (logits = model.weights * rates,)
end

# Signed targets put the spike threshold at zero.
loss(output, targets) = sum(abs2, output.logits .- (2f0 .* targets .- 1f0))

function run_fixture(path; on_checkpoint = nothing)
    run_experiment(path; load_data = load_pulses, init_model = init_readout,
                   model_step = rate_step, loss_fn = loss, on_checkpoint)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    result = SeededCPU.run_fixture(only(ARGS))
    println("Baseline ", first(result.history))
    println("Final    ", last(result.history))
    println("Weights  ", result.model.weights)
end
