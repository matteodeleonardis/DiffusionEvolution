#=
    dump_optimization_trace.jl <root>.checkpoint.jld2 [out_root]

Write the objective per L-BFGS iteration of a fit that is still *running* as
`<out_root>.trace.tsv` (same columns as the `.trace.tsv` a finished fit writes:
restart, iteration, objective, g_norm, gamma, seconds). `out_root` defaults to the
checkpoint path without `.checkpoint.jld2`, so the table lands next to the checkpoint.

The trace in the checkpoint is as recent as the last checkpoint write (by default every
10 minutes). Only fits started after trace recording was added have one.
=#

using DiffusionEvolution, JLD2
const DE = DiffusionEvolution

file = ARGS[1]
out_root = length(ARGS) >= 2 ? ARGS[2] : replace(file, r"\.checkpoint\.jld2$" => "")

ck = JLD2.load(file)
trace = collect(NamedTuple, get(ck, "trace", NamedTuple[]))
isempty(trace) && error("$(file) holds no trace (the fit was started before trace " *
                        "recording was added, or has not written a checkpoint yet).")

println("iterations in the checkpoint: ", length(trace),
    ", current_iter = ", get(ck, "current_iter", "?"))
println("written: ", DE.write_optimization_trace(out_root, trace))
