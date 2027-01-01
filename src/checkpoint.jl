# SPDX-License-Identifier: MIT OR Apache-2.0

# Version 1 is specific to a stateless Float32 readout, plain SGD and e-prop.
# The TOML manifest and the mutable state share one atomic commit point.
_digest(data) = bytes2hex(sha256(data))
_file_digest(path) = open(_digest, path)

function _source_revision(root = dirname(@__DIR__))
    ispath(joinpath(root, ".git")) || return "unknown"
    return LibGit2.with(LibGit2.GitRepo(root)) do repo
        string(LibGit2.head_oid(repo))
    end
end

# HEAD alone misses uncommitted edits and is unavailable in source archives.
function _source_digest(root = pkgdir(@__MODULE__))
    src = joinpath(root, "src")
    files = String[]
    for (dir, dirs, names) in walkdir(src)
        any(d -> islink(joinpath(dir, d)), dirs) &&
            throw(ArgumentError("checkpointing cannot pin linked source directories"))
        for name in names
            endswith(name, ".jl") && push!(files, relpath(joinpath(dir, name), src))
        end
    end
    isempty(files) && throw(ArgumentError("checkpointing requires package sources"))
    io = IOBuffer()
    for file in sort!(files)
        # NUL cannot occur in a path. Each file digest has a fixed width.
        print(io, file, '\0', _file_digest(joinpath(src, file)))
    end
    return _digest(take!(io))
end

function _split_digest(sessions, split)
    io = IOBuffer()
    for session in sessions
        session.split == split || continue
        for (i, batch) in enumerate(session.batches)
            show(io, (session.id, i, batch.spikes, batch.times, batch.targets))
            println(io)
        end
    end
    return _digest(take!(io))
end

# Cache-only system images have no file to hash. A path identifies one image
# within a specific dyld shared cache. Never accept a path alone as a build ID.
function _dyld_cache_digest(path)
    Sys.isapple() && isabspath(path) || return nothing
    return dlopen("/usr/lib/libSystem.B.dylib") do system
        contains_path = dlsym(system, :_dyld_shared_cache_contains_path; throw_error = false)
        cache_uuid = dlsym(system, :_dyld_get_shared_cache_uuid; throw_error = false)
        # The UUID SPI may be absent on a different system release.
        (isnothing(contains_path) || isnothing(cache_uuid)) && return nothing
        ccall(contains_path, Bool, (Cstring,), path) || return nothing
        uuid = zeros(UInt8, 16)
        ccall(cache_uuid, Bool, (Ptr{UInt8},), uuid) || return nothing
        return _digest("dyld-cache-v1\0" * bytes2hex(uuid) * "\0" * path)
    end
end

function _blas_build_digest(library, path)
    if Sys.isapple() && !isfile(path)
        digest = _dyld_cache_digest(path)
        isnothing(digest) || return digest
    end
    try
        return _file_digest(path)
    catch err
        err isa SystemError || err isa Base.IOError || rethrow()
        throw(ArgumentError("checkpointing requires a readable BLAS library file for $library at $path"))
    end
end

function _blas_identity()
    # libblastrampoline may route different operations to different builds.
    return [Dict("library" => basename(lib.libname), "interface" => string(lib.interface),
                 "build_sha256" => _blas_build_digest(lib.libname, dlpath(lib.handle)),
                 "forwards_sha256" => _digest(lib.active_forwards))
            for lib in BLAS.get_config().loaded_libs]
end

function _dependency_digest()
    project = Base.active_project()
    manifest = isnothing(project) ? nothing : Base.project_file_manifest_path(project)
    isnothing(manifest) && throw(ArgumentError("checkpointing requires a resolved Julia environment"))
    # An external path identifies a directory whose contents may change without
    # changing the manifest. Only this checkout has a separate revision record.
    contents = read(manifest, String)
    parsed = TOML.parse(contents)
    packages = get(parsed, "deps", parsed)  # v1 uses top-level package tables
    self = Base.PkgId(@__MODULE__)
    for (name, entries) in packages
        entries isa AbstractVector || continue
        for entry in entries
            haskey(entry, "path") || continue
            if name == self.name && get(entry, "uuid", nothing) == string(self.uuid) &&
               samefile(joinpath(dirname(manifest), entry["path"]), pkgdir(@__MODULE__))
                continue
            end
            throw(ArgumentError("checkpointing cannot pin local path dependency $name. " *
                                "Use a registered release or a pinned Git revision."))
        end
    end
    return _digest(contents)
end

function _run_manifest(cfg, sessions, weights, rng, checkpoint_id)
    cycle = [Dict("session" => s.id, "window" => i,
                  "reset" => i == 1 || cfg["reset_policy"] == "batch")
             for s in sessions if s.split == cfg["train_split"]
             for i in 1:length(s.batches)]
    # Store the exact effective Float32 values in TOML's parsed float type.
    config = merge(cfg, Dict(k => Float64(cfg[k]) for k in ("learning_rate", "trace_lambda")))
    return Dict{String,Any}(
        "config" => config, "callbacks" => checkpoint_id,
        "julia" => string(VERSION), "platform" => Sys.MACHINE, "threads" => Threads.nthreads(),
        "cpu_name" => Sys.CPU_NAME, "cpu_models" => sort!(unique([strip(c.model) for c in Sys.cpu_info()])),
        "source_revision" => _source_revision(), "source_sha256" => _source_digest(),
        "zygote" => string(pkgversion(Zygote)),
        "blas_threads" => BLAS.get_num_threads(), "blas" => _blas_identity(),
        "manifest_sha256" => _dependency_digest(),
        "dataset_sha256" => _file_digest(cfg["data"]),
        "train_sha256" => _split_digest(sessions, cfg["train_split"]),
        "heldout_sha256" => _split_digest(sessions, cfg["heldout_split"]),
        "shape" => collect(size(weights)), "initial_weights_sha256" => _digest(reinterpret(UInt8, vec(weights))),
        "optimizer" => "sgd-v1", "rule" => "eprop-v1", "cycle" => cycle,
        # Initialization is the only RNG consumer. Recreating it on resume
        # must reproduce all five words before we accept the saved weights.
        "xoshiro_after_init" => string.(collect(getstate(rng))))
end

function _save_checkpoint(path, manifest, updates, weights, state, history)
    isfinite(state.loss) || throw(ArgumentError("nonfinite checkpoint loss"))
    doc = Dict{String,Any}(
        "version" => 1, "manifest" => manifest, "updates" => updates,
        "next_window" => mod(updates, length(manifest["cycle"])) + 1,
        "weights" => vec(weights), "loss" => state.loss,
        "pre" => state.traces.traces.pre, "eligibility" => vec(state.gradients),
        "history" => [Dict(string(k) => v for (k, v) in pairs(row)) for row in history])
    payload = sprint(io -> TOML.print(io, doc; sorted = true))
    mktemp(dirname(path)) do temp, io
        println(io, "# sha256 ", _digest(payload))
        write(io, payload)
        close(io)
        Base.rename(temp, path)
    end
end

function _checkpoint_vector(doc, key, n)
    data = get(doc, key, nothing)
    data isa Vector{Float64} && length(data) == n && all(x -> isfinite(Float32(x)), data) ||
        throw(ArgumentError("invalid checkpoint $key"))
    return Float32.(data)
end

function _checkpoint_history(rows, cfg, completed, baseline, max_spikes)
    rows isa Vector || throw(ArgumentError("missing checkpoint history"))
    interval = cfg["eval_interval"]
    expected = 0:interval:completed
    final_partial = completed == cfg["updates"] && last(expected) != completed
    length(rows) == length(expected) + final_partial ||
        throw(ArgumentError("incomplete checkpoint history"))
    history = typeof(baseline)[]
    for (i, row) in enumerate(rows)
        step = i <= length(expected) ? expected[i] : completed
        row isa AbstractDict && get(row, "updates", nothing) === step &&
            get(row, "loss", nothing) isa Float64 && isfinite(row["loss"]) &&
            get(row, "accuracy", nothing) isa Float64 && 0 <= row["accuracy"] <= 1 &&
            get(row, "spikes", nothing) isa Int && 0 <= row["spikes"] <= max_spikes ||
            throw(ArgumentError("invalid checkpoint score at update $step"))
        # score_frozen divides an integer count of correct bits by the bit count.
        accuracy = row["accuracy"]
        round(accuracy * max_spikes) / max_spikes == accuracy ||
            throw(ArgumentError("impossible checkpoint accuracy at update $step"))
        push!(history, (; updates=step, loss=row["loss"], accuracy, spikes=row["spikes"]))
    end
    first(history) == baseline || throw(ArgumentError("incompatible checkpoint baseline"))
    return history
end

function _restore_checkpoint!(path, manifest, weights, baseline, max_spikes, limit)
    isfile(path) || throw(ArgumentError("missing checkpoint: $path"))
    header, payload = open(path) do io
        readline(io), read(io, String)
    end
    header == "# sha256 " * _digest(payload) || throw(ArgumentError("checkpoint checksum mismatch"))
    doc = TOML.tryparse(payload)
    doc isa AbstractDict || throw(ArgumentError("invalid checkpoint TOML"))
    get(doc, "version", nothing) === 1 || throw(ArgumentError("unsupported checkpoint version"))
    get(doc, "manifest", nothing) == manifest || throw(ArgumentError("incompatible run manifest"))
    completed = get(doc, "updates", nothing)
    completed isa Int && 1 <= completed <= limit &&
        get(doc, "next_window", nothing) === mod(completed, length(manifest["cycle"])) + 1 ||
        throw(ArgumentError("invalid checkpoint cursor"))
    restored = _checkpoint_vector(doc, "weights", length(weights))
    pre = _checkpoint_vector(doc, "pre", size(weights, 2))
    all(>=(0), doc["pre"]) || throw(ArgumentError("negative checkpoint presynaptic trace"))
    gradients = reshape(_checkpoint_vector(doc, "eligibility", length(weights)), size(weights))
    loss = get(doc, "loss", nothing)
    loss isa Float64 && isfinite(Float32(loss)) || throw(ArgumentError("invalid checkpoint loss"))
    traces = TraceBatch((; pre, eligibility=gradients, rule=:eprop))
    state = TrainingState(; traces, gradients, loss=Float32(loss))
    history = _checkpoint_history(get(doc, "history", nothing), manifest["config"], completed,
                                  baseline, max_spikes)
    copyto!(weights, restored)
    return completed, state, history
end
