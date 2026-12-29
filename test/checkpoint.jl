# SPDX-License-Identifier: MIT OR Apache-2.0

using SHA: sha256

function check_resume(config, dir)
    path = config()
    checkpoint = joinpath(dir, "results", "checkpoint.toml")
    metrics = joinpath(dir, "results", "metrics.tsv")

    @testset "exact CPU continuation across a session and wraparound" begin
        # Record the actual training calls, excluding the probe and frozen copies.
        sessions = SeededCPU.load_pulses(joinpath(dir, "pulses.toml"))
        batches = vcat(sessions[1].batches, sessions[2].batches)
        visited = Int[]
        weights = zeros(Float32, 1, 2)
        function initialize(name, rng)
            copyto!(weights, SeededCPU.init_readout(name, rng).weights)
            return (; weights)
        end
        function observe(model, batch)
            Zygote.ignore_derivatives() do
                if model.weights === weights
                    push!(visited, findfirst(b -> b === batch, batches))
                end
            end
            return SeededCPU.rate_step(model, batch)
        end
        run(; kwargs...) = run_experiment(path; load_data = _ -> sessions,
            init_model = initialize, model_step = observe, loss_fn = SeededCPU.loss,
            checkpoint_id = "pulse-readout-v1", kwargs...)

        full = deepcopy(run())
        full_metrics = read(metrics)
        order = copy(visited)
        @test order == repeat(1:4, 3)
        empty!(visited)
        stopped = run(; stop_after = 5)
        @test visited == order[1:5]
        @test stopped.history == full.history[1:2]
        saved = TOML.parsefile(checkpoint)
        @test saved["updates"] == 5
        @test saved["pre"] == [1.25, 0.0]
        @test saved["manifest"]["cycle"][saved["next_window"]] ==
            Dict("session" => "left", "window" => 2, "reset" => false)

        # The checkpoint alone must be sufficient after interrupted TSV publication.
        write(metrics, "partial")
        resumed = run(; resume = true)
        @test visited == order
        @test resumed.history == full.history
        @test resumed.model.weights == full.model.weights
        @test resumed.state.traces.traces == full.state.traces.traces
        @test resumed.state.loss == full.state.loss
        @test read(metrics) == full_metrics
        @test TOML.parsefile(checkpoint)["updates"] == 12
        @test run(; resume = true).history == full.history
        @test visited == order
        @test read(metrics) == full_metrics

        # A stop between evaluations must not invent a new score.
        partial = SeededCPU.main([path, "--stop-after", "7"])
        @test partial.history == full.history[1:2]
        @test SeededCPU.main([path, "--resume"]).model.weights == full.model.weights
        @test read(metrics) == full_metrics
        @test_throws ArgumentError SeededCPU.run_fixture(path; stop_after = 13)
    end

    @testset "reject damaged or incompatible checkpoints before an update" begin
        SeededCPU.run_fixture(path; stop_after = 5)
        original = read(checkpoint, String)
        rows = read(metrics)
        for bad in (first(original, 40), replace(original, "1.25" => "1.75"))
            write(checkpoint, bad)
            @test_throws ArgumentError SeededCPU.run_fixture(path; resume = true)
            @test read(checkpoint, String) == bad
        end
        # Also exercise schema checks with a valid digest.
        for change in (d -> d["version"] = 2, d -> delete!(d, "pre"),
                       d -> d["next_window"] = 1, d -> d["weights"] = [Inf, 0.0],
                       d -> pop!(d["history"]), d -> d["manifest"]["shape"] = [2, 1])
            doc = TOML.parse(original)
            change(doc)
            payload = sprint(io -> TOML.print(io, doc))
            write(checkpoint, "# sha256 ", bytes2hex(sha256(payload)), "\n", payload)
            @test_throws ArgumentError SeededCPU.run_fixture(path; resume = true)
        end
        write(checkpoint, original)
        for mismatch in ("seed" => 0, "reset_policy" => "batch", "trace_lambda" => 0.1,
                         "learning_rate" => 0.5, "updates" => 13, "eval_interval" => 4)
            @test_throws ArgumentError SeededCPU.run_fixture(config(mismatch); resume = true)
        end
        config()
        data_path = joinpath(dir, "pulses.toml")
        data = read(data_path)
        sessions = SeededCPU.load_pulses(data_path)
        weights = copy(SeededCPU.init_readout("pulse-readout", Xoshiro(2954)).weights)
        before = copy(weights)
        function attempt(input; id = "pulse-readout-v1")
            run_experiment(path; load_data = _ -> input, init_model = (name, rng) -> begin
                SeededCPU.init_readout(name, rng)
                (; weights)
            end, model_step = SeededCPU.rate_step, loss_fn = SeededCPU.loss,
            checkpoint_id = id, resume = true)
        end
        @test_throws ArgumentError attempt(sessions; id = "changed-model")
        @test_throws ArgumentError attempt(sessions[[2, 1, 3]])
        @test_throws ArgumentError attempt([sessions[1], sessions[2], merge(sessions[3], (id="other",))])
        write(data_path, data, "# changed bytes")
        @test_throws ArgumentError attempt(sessions)
        write(data_path, data)
        @test weights == before
        @test read(checkpoint, String) == original
        @test read(metrics) == rows
    end
end
