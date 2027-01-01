# SPDX-License-Identifier: MIT OR Apache-2.0

using SHA: sha256
import LibGit2
using Libdl: dlpath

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
                    # The four fixture windows have distinct spike matrices.
                    push!(visited, findfirst(b -> b.spikes == batch.spikes, batches))
                end
            end
            return SeededCPU.rate_step(model, batch)
        end
        run(; kwargs...) = run_experiment(path; load_data = _ -> sessions,
            init_model = initialize, model_step = observe, loss_fn = SeededCPU.loss,
            checkpoint_id = "pulse-readout-v1", kwargs...)

        full = deepcopy(run())
        full_checkpoint = read(checkpoint)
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
        pending = TOML.parsefile(checkpoint)
        @test pending["updates"] == 7
        @test [row["updates"] for row in pending["history"]] == [0, 5]
        @test_throws "invalid checkpoint cursor" run(; resume = true, stop_after = 6)
        replayed = SeededCPU.main([path, "--resume"])
        @test replayed.model.weights == full.model.weights
        @test replayed.history == full.history
        @test read(checkpoint) == full_checkpoint
        @test read(metrics) == full_metrics
        @test_throws ArgumentError SeededCPU.run_fixture(path; stop_after = 13)
    end

    @testset "scheduled checkpoint precedes callback interruption" begin
        full = SeededCPU.run_fixture(path)
        expected = read(checkpoint)
        full_metrics = read(metrics)
        rm(checkpoint)
        rm(metrics)
        function interrupt(s)
            saved = TOML.parsefile(checkpoint)
            @test saved["updates"] == s.updates
            @test saved["weights"] == vec(s.model.weights)
            error("interrupted at update $(s.updates)")
        end
        @test_throws "interrupted at update 5" SeededCPU.run_fixture(path; on_checkpoint = interrupt)
        @test TOML.parsefile(checkpoint)["updates"] == 5
        @test !isfile(metrics)
        resumed = SeededCPU.run_fixture(path; resume = true)
        @test resumed.history == full.history
        @test resumed.model.weights == full.model.weights
        @test read(checkpoint) == expected
        @test read(metrics) == full_metrics
    end

    @testset "fixed callbacks and ordered single-pass batches" begin
        @test_throws MethodError SeededCPU.run_fixture(path; model_step = SeededCPU.rate_step)
        @test_throws MethodError SeededCPU.run_fixture(path; loss_fn = SeededCPU.loss)
        @test_throws MethodError SeededCPU.run_fixture(path; checkpoint_id = "other")
        full = SeededCPU.run_fixture(path)
        expected = read(checkpoint)
        function stream(p)
            # The filter has no length. The underlying stream can only be consumed once.
            [(; s.id, s.split, batches = Iterators.filter(_ -> true, Iterators.Stateful(s.batches)))
             for s in SeededCPU.load_pulses(p)]
        end
        streamed(; kwargs...) = run_experiment(path; load_data = stream,
            init_model = SeededCPU.init_readout, model_step = SeededCPU.rate_step,
            loss_fn = SeededCPU.loss, checkpoint_id = "pulse-readout-v1", kwargs...)
        streamed(; stop_after = 5)
        @test streamed(; resume = true).history == full.history
        @test read(checkpoint) == expected
    end

    @testset "shared recording retains only visible windows" begin
        recording = Float32[1 0 1 1 1 0 0 1 0; 0 0 0 0 1 0 1 0 1]
        labels = [1, 1, 0]
        window(i) = SpikeBatch(view(recording, :, (3i-2):3i), nothing, view(labels, i:i))
        sessions = [(id = "a", split = "train", batches = [window(1), window(2)]),
                    (id = "b", split = "test", batches = [window(3)])]
        seen = SpikeBatch[]
        # View-only methods must dispatch during frozen evaluation and training.
        view_step(model, spikes::SubArray{Float32,2}) =
            (logits = model.weights * vec(mean(spikes; dims = 2)),)
        view_loss(output, targets::SubArray{Int,1}) = SeededCPU.loss(output, targets)
        function observe_window(model, batch)
            Zygote.ignore_derivatives() do
                push!(seen, batch)
            end
            return view_step(model, batch.spikes)
        end
        run_experiment(path; load_data = _ -> sessions, init_model = SeededCPU.init_readout,
                       model_step = observe_window, loss_fn = view_loss)
        # The initial frozen passes visit training and held-out windows in order.
        saved = seen[1:3]
        @test sum(b -> length(parent(b.spikes)), saved) == length(recording)
        @test sum(b -> length(parent(b.targets)), saved) == length(labels)
        expected = copy(recording)
        fill!(recording, 0)
        fill!(labels, 0)
        @test hcat((b.spikes for b in saved)...) == expected
        @test [only(b.targets) for b in saved] == [1, 1, 0]
        @test all(b -> isnothing(b.times), saved)
    end

    @testset "nested spike columns detach independently" begin
        recording = Float32[1 0 1 0; 0 1 0 1]
        columns = Any[view(recording, :, i) for i in 1:3]
        batch = SynapticDistill._snapshot_batch(SpikeBatch(view(columns, :), nothing, [1]))
        fill!(recording, 0)
        @test batch.spikes isa SubArray{Any,1}
        @test batch.spikes == [[1, 0], [0, 1], [1, 0]]
        @test all(v -> v isa SubArray, batch.spikes)
        @test all(v -> length(parent(v)) == 2, batch.spikes)
        @test SynapticDistill._spike_matrix(batch, 2) == Float32[1 0 1; 0 1 0]

        # A comprehension would infer Vector{Vector{Float32}} and break dispatch.
        plain = Any[Float32[1, 0], Float32[0, 1]]
        snapshot = SynapticDistill._snapshot_batch(SpikeBatch(plain, nothing, [1]))
        read_columns(x::Vector{Any}) = hcat(x...)
        fill!(plain[1], 0)
        @test read_columns(snapshot.spikes) == Float32[1 0; 0 1]
    end

    @testset "producer reuses spike, timestamp and target buffers" begin
        function timed(p)
            tick = 0
            map(SeededCPU.load_pulses(p)) do s
                batches = map(s.batches) do b
                    times = Float32[tick, tick + 1, tick + 2]
                    tick += 3
                    SpikeBatch(b.spikes, times, b.targets)
                end
                return (; s.id, s.split, batches)
            end
        end
        function recycled(p)
            buffer = SpikeBatch(zeros(Float32, 2, 3), zeros(Float32, 3), [0])
            function refill(batch)
                copyto!(buffer.spikes, batch.spikes)
                copyto!(buffer.times, batch.times)
                copyto!(buffer.targets, batch.targets)
                return buffer
            end
            return [(; s.id, s.split, batches = Iterators.map(refill, s.batches)) for s in timed(p)]
        end
        replay(; load_data = recycled, kwargs...) = run_experiment(path; load_data,
            init_model = SeededCPU.init_readout, model_step = SeededCPU.rate_step,
            loss_fn = SeededCPU.loss, kwargs...)
        full = replay(; load_data = timed, checkpoint_id = "pulse-readout-v1")
        reference = TOML.parsefile(checkpoint)["manifest"]
        expected = read(checkpoint)
        full_metrics = read(metrics)
        plain = replay()
        @test plain.history == full.history
        @test plain.model.weights == full.model.weights
        replay(; checkpoint_id = "pulse-readout-v1", stop_after = 5)
        # The split digests include timestamps even though rate_step ignores them.
        actual = TOML.parsefile(checkpoint)["manifest"]
        @test actual["train_sha256"] == reference["train_sha256"]
        @test actual["heldout_sha256"] == reference["heldout_sha256"]
        resumed = replay(; checkpoint_id = "pulse-readout-v1", resume = true)
        @test resumed.history == full.history
        @test resumed.model.weights == full.model.weights
        @test read(checkpoint) == expected
        @test read(metrics) == full_metrics
    end

    @testset "decimal Float32 settings survive TOML resume" begin
        config("learning_rate" => 0.1, "trace_lambda" => 0.95, "eval_interval" => 1)
        full = SeededCPU.run_fixture(path)
        scores = Any[]
        SeededCPU.run_fixture(path; stop_after = 5, on_checkpoint = x -> push!(scores, x.scores))
        @test length(scores) == 5
        saved = TOML.parsefile(checkpoint)["manifest"]["config"]
        @test saved["learning_rate"] === Float64(0.1f0)
        @test saved["trace_lambda"] === Float64(0.95f0)
        resumed = SeededCPU.run_fixture(path; resume = true)
        @test resumed.history == full.history
        @test resumed.model.weights == full.model.weights
        config()
    end

    @testset "source revision through a linked Git directory" begin
        root = pkgdir(SynapticDistill)
        checkout = mkdir(joinpath(dir, "checkout with spaces"))
        @test SynapticDistill._source_revision(checkout) == "unknown"
        rule = joinpath(mkpath(joinpath(checkout, "src", "rules")), "eprop.jl")
        write(rule, "step() = 1")
        digest = SynapticDistill._source_digest(checkout)
        write(rule, "step() = 2")
        @test SynapticDistill._source_digest(checkout) != digest
        write(rule, "step() = 1")
        @test SynapticDistill._source_digest(checkout) == digest
        if ispath(joinpath(root, ".git"))
            LibGit2.with(LibGit2.GitRepo(root)) do repo
                write(joinpath(checkout, ".git"), "gitdir: ", LibGit2.gitdir(repo), "\n")
                @test SynapticDistill._source_revision(checkout) == string(LibGit2.head_oid(repo))
            end
        end
    end

    @testset "active numerical environment" begin
        SeededCPU.run_fixture(path; stop_after = 5)
        manifest = TOML.parsefile(checkpoint)["manifest"]
        @test manifest["source_sha256"] == SynapticDistill._source_digest()
        @test manifest["cpu_name"] == Sys.CPU_NAME
        @test manifest["cpu_models"] == sort!(unique([strip(c.model) for c in Sys.cpu_info()]))
        @test !isempty(manifest["blas"])
        libraries = BLAS.get_config().loaded_libs
        @test length(manifest["blas"]) == length(libraries)
        for (record, lib) in zip(manifest["blas"], libraries)
            @test record["library"] == basename(lib.libname)
            image = dlpath(lib.handle)
            if Sys.isapple() && !isfile(image)
                @test record["build_sha256"] == SynapticDistill._dyld_cache_digest(image)
            else
                @test record["build_sha256"] == bytes2hex(sha256(read(image)))
            end
        end
        # Simulate a loader-reported library name without a readable on-disk image.
        @test_throws "readable BLAS library file for TestBLAS" SynapticDistill._blas_build_digest(
            "TestBLAS", joinpath(dir, "absent-library"))
        project = Base.active_project()
        resolved = Base.project_file_manifest_path(project)
        @test manifest["manifest_sha256"] == bytes2hex(open(sha256, resolved))
        mktempdir() do env
            other = joinpath(env, "Project.toml")
            cp(project, other)
            # Preserve the package location when relocating a relative manifest.
            alternate = joinpath(env, "Manifest.toml")
            contents = TOML.parsefile(resolved)
            for entry in contents["deps"]["SynapticDistill"]
                haskey(entry, "path") && (entry["path"] = pkgdir(SynapticDistill))
            end
            open(alternate, "w") do io
                println(io, "# alternate environment")
                TOML.print(io, contents)
            end
            before = read(checkpoint)
            try
                Base.set_active_project(other)
                @test_throws "incompatible run manifest" SeededCPU.run_fixture(path; resume = true)

                # An editable dependency can change without a manifest change.
                source = joinpath(mkpath(joinpath(env, "ToyRule", "src")), "ToyRule.jl")
                write(source, "module ToyRule; factor() = 1; end")
                open(alternate, "a") do io
                    println(io, "\n[[deps.ToyRule]]")
                    println(io, "path = 'ToyRule'")
                    println(io, "uuid = '9cd81b03-dd70-4b3c-84eb-84616ec0d20e'")
                end
                @test_throws "local path dependency ToyRule" SeededCPU.run_fixture(path; stop_after = 1)
                write(source, "module ToyRule; factor() = 2; end")
                @test_throws "local path dependency ToyRule" SeededCPU.run_fixture(path; resume = true)
                @test read(checkpoint) == before
            finally
                Base.set_active_project(project)
            end
        end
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
                       d -> d["history"][2]["accuracy"] = 0.25, d -> d["pre"][1] = -1.25,
                       d -> d["manifest"]["source_sha256"] = repeat("0", 64),
                       d -> d["manifest"]["cpu_name"] = "different-cpu",
                       d -> d["manifest"]["cpu_models"] = ["different-model"],
                       d -> d["manifest"]["blas"][1]["build_sha256"] = repeat("0", 64),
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
