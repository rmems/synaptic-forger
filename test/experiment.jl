# SPDX-License-Identifier: MIT OR Apache-2.0

using TOML
include(joinpath(@__DIR__, "..", "examples", "seeded_cpu", "run.jl"))

include("checkpoint.jl")

@testset "Seeded CPU experiment" begin
    fixture = joinpath(@__DIR__, "..", "examples", "seeded_cpu")
    mktempdir() do dir
        cp(joinpath(fixture, "pulses.toml"), joinpath(dir, "pulses.toml"))
        defaults = TOML.parsefile(joinpath(fixture, "config.toml"))
        function config(overrides...)
            path = joinpath(dir, "run.toml")
            open(path, "w") do io
                TOML.print(io, merge(defaults, Dict(overrides)))
            end
            return path
        end

        @testset "repeatability and frozen evaluation" begin
            path = config()
            a = SeededCPU.run_fixture(path)
            metrics = joinpath(dir, "results", "metrics.tsv")
            rows = readlines(metrics)
            b = SeededCPU.run_fixture(path)
            @test rows == readlines(metrics)
            @test first(rows) == "updates\tloss\taccuracy\tspikes"
            @test length(rows) == 5
            @test a.history == b.history
            @test a.model.weights == b.model.weights
            @test [r.updates for r in a.history] == [0, 5, 10, 12]
            @test last(a.history).loss < first(a.history).loss
            @test last(a.history).accuracy == 1
            @test last(a.history).spikes == 1

            heldout = last(SeededCPU.load_pulses(joinpath(dir, "pulses.toml"))).batches
            before = deepcopy(a)
            scores = score_frozen(a.model, heldout, SeededCPU.rate_step, SeededCPU.loss)
            @test last(a.history) == (; updates = 12, scores...)
            @test a.model.weights == before.model.weights
            @test a.state.traces.traces == before.state.traces.traces
            @test a.state.gradients == before.state.gradients
            @test a.state.loss == before.state.loss
            @test a.state.metrics == before.state.metrics

            # Changing only evaluation cadence cannot change the training trajectory.
            sparse = SeededCPU.run_fixture(config("eval_interval" => 20))
            @test sparse.history == a.history[[1, end]]
            @test sparse.model.weights == a.model.weights
            @test sparse.state.traces.traces == a.state.traces.traces
            other = SeededCPU.run_fixture(config("seed" => 2955))
            @test first(other.history).loss != first(a.history).loss
        end

        @testset "trace boundaries and detached checkpoints" begin
            snapshots = []
            function inspect(snapshot)
                push!(snapshots, (snapshot.updates, copy(snapshot.state.traces.traces.pre)))
                fill!(snapshot.model.weights, NaN32)
                fill!(snapshot.state.traces.traces.pre, NaN32)
            end
            path = config("eval_interval" => 1, "updates" => 5)
            run = SeededCPU.run_fixture(path; on_checkpoint = inspect)
            @test run.model.weights == SeededCPU.run_fixture(path).model.weights
            # y[t] = 0.5 y[t-1] + x[t]. Carry within a session, reset at the
            # next session (update 3) and when the dataset wraps (update 5).
            @test first.(snapshots) == collect(1:5)
            @test snapshots[1][2] == Float32[1.25, 0]
            @test snapshots[2][2] == Float32[1.90625, 0.5]
            @test snapshots[3][2] == Float32[0, 1.25]
            @test run.state.traces.traces.pre == Float32[1.25, 0]
            reset = SeededCPU.run_fixture(config("updates" => 2, "reset_policy" => "batch"))
            @test reset.state.traces.traces.pre == Float32[1.75, 0.5]
        end

        check_resume(config, dir)

        @testset "one hand-computed e-prop update" begin
            model = (weights = zeros(Float32, 1, 2),)
            result = run_experiment(config("updates" => 1); load_data = SeededCPU.load_pulses,
                                    init_model = (_, _) -> model, model_step = SeededCPU.rate_step,
                                    loss_fn = SeededCPU.loss)
            # Channel 1 raw traces are 1, 0.5, 1.25. Its gradient uses the
            # mean times (1 - lambda) times the initial loss derivative -2.
            @test result.state.gradients ≈ Float32[-2.75/3 0]
            @test result.model.weights ≈ Float32[0.25 * 2.75/3 0]
        end

        @testset "reject invalid inputs before updates" begin
            for bad in ("version" => 2, "data" => "missing.toml", "rule" => "unknown",
                        "reset_policy" => "carry", "updates" => 0, "eval_interval" => false,
                        "learning_rate" => Inf, "trace_lambda" => 1, "seed" => -1,
                        "model" => "unknown", "heldout_split" => "train",
                        "train_split" => "absent", "extra" => 1)
                @test_throws ArgumentError SeededCPU.run_fixture(config(bad))
            end

            path = config("updates" => 1)
            sessions = SeededCPU.load_pulses(joinpath(dir, "pulses.toml"))
            weights = zeros(Float32, 1, 2)
            function attempt(data; step = SeededCPU.rate_step)
                run_experiment(path; load_data = _ -> data, init_model = (_, _) -> (; weights),
                               model_step = step, loss_fn = SeededCPU.loss)
            end
            # Even an invalid batch beyond the budget must prevent the first update.
            late = deepcopy(sessions)
            late[2].batches[2] = SpikeBatch(ones(Float32, 4, 3), nothing, [1])
            @test_throws ArgumentError attempt(late)
            @test all(iszero, weights)
            wrong_target = deepcopy(sessions)
            wrong_target[end].batches[2] = SpikeBatch(ones(Float32, 2, 3), nothing, [1, 0])
            @test_throws DimensionMismatch attempt(wrong_target)
            @test_throws DimensionMismatch attempt(sessions; step = (_, _) -> (; logits = Float32[0, 0]))
            overlap = copy(sessions)
            overlap[end] = merge(last(sessions), (id = first(sessions).id,))
            @test_throws ArgumentError attempt(overlap)
            @test all(iszero, weights)

            empty_output = (weights = zeros(Float32, 0, 2),)
            batch = SpikeBatch(ones(Float32, 2, 3), nothing, Float32[])
            @test_throws ArgumentError score_frozen(empty_output, [batch], SeededCPU.rate_step,
                                                    SeededCPU.loss)

            # An unusable metrics destination must fail before weights change.
            mkpath(joinpath(dir, "blocked", "metrics.tsv"))
            @test_throws ArgumentError run_experiment(config("output_dir" => "blocked");
                load_data = SeededCPU.load_pulses, init_model = (_, _) -> (; weights),
                model_step = SeededCPU.rate_step, loss_fn = SeededCPU.loss)
            @test all(iszero, weights)

            # A directory can exist and pass mkpath but reject mktemp. Unix mode
            # bits enforce this case for unprivileged users on the Linux CI host.
            if Sys.isunix() && Base.Libc.getuid() != 0
                readonly = mkdir(joinpath(dir, "readonly"))
                try
                    chmod(readonly, 0o555)
                    @test_throws SystemError run_experiment(config("output_dir" => "readonly");
                        load_data = SeededCPU.load_pulses, init_model = (_, _) -> (; weights),
                        model_step = SeededCPU.rate_step, loss_fn = SeededCPU.loss)
                    @test all(iszero, weights)
                finally
                    chmod(readonly, 0o755)
                end
            end

            # The first two training targets are 1. Only the third window loses
            # its gradient, even though every forward loss is a finite scalar.
            disconnected(out, y) = only(y) == 0 ? 0f0 : SeededCPU.loss(out, y)
            @test_throws ArgumentError run_experiment(config("updates" => 3);
                load_data = SeededCPU.load_pulses, init_model = (_, _) -> (; weights),
                model_step = SeededCPU.rate_step, loss_fn = disconnected)
            @test all(iszero, weights)
        end
    end
end
