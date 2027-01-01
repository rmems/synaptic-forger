# SPDX-License-Identifier: MIT OR Apache-2.0

# Standalone stdlib-only check. Keep the change to BLAS routing in this process.
using Libdl, LinearAlgebra, SHA, Test
include(joinpath(@__DIR__, "..", "src", "checkpoint.jl"))

@testset "Accelerate shared-cache build identity" begin
    framework = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    BLAS.lbt_forward(framework; clear = false)
    libs = BLAS.get_config().loaded_libs
    i = findfirst(lib -> basename(lib.libname) == "Accelerate", libs)
    @test !isnothing(i)
    image = dlpath(libs[i].handle)
    @test !isfile(image)
    @test _dyld_cache_digest(joinpath(tempdir(), "absent-library")) === nothing

    # Independently check that the manifest binds both the cache and the image.
    uuid = zeros(UInt8, 16)
    @test ccall(:_dyld_get_shared_cache_uuid, Bool, (Ptr{UInt8},), uuid)
    expected = bytes2hex(sha256("dyld-cache-v1\0" * bytes2hex(uuid) * "\0" * image))
    @test _blas_identity()[i]["build_sha256"] == expected
end
