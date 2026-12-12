# usage: julia checkpoint_converged.jl <checkpoint.jld2> <g_abstol>
#
# Tell whether the Optim fit saved in a checkpoint (see `save_checkpoint` in
# src/learn_gamma.jl) has already converged, so that `run_revision.sh --resume` can skip it.
# The fit counts as converged when
#   - every restart completed in the previous run finished with `converged = true`, and
#   - the running restart (if any) is at a point whose max|gradient| (the `g_norm` of the
#     trace entry at the checkpointed iteration) is <= g_abstol, the gradient criterion of
#     Optim's stopping rule.
# The step criteria (x_abstol, x_reltol) need two consecutive iterates, which the checkpoint
# does not keep, so they are not checked.
#
# Exit status: 0 converged, 1 not converged, 2 checkpoint unreadable / without the needed
# information. Prints a one-line reason on stdout.
using JLD2

length(ARGS) == 2 || (println(stderr, "usage: julia checkpoint_converged.jl <checkpoint.jld2> <g_abstol>"); exit(2))
path = ARGS[1]
g_abstol = parse(Float64, ARGS[2])

ck = try
    JLD2.load(path)
catch e
    println("cannot read checkpoint: ", sprint(showerror, e))
    exit(2)
end

n_restarts = get(ck["key"], :n_restarts, 1)
done_r = collect(ck["done_r"])
cur_x = ck["current_x"]
cur_it = ck["current_iter"]
trace = collect(get(ck, "trace", NamedTuple[]))

not_conv = [k for (k, r) in enumerate(done_r) if !r.converged]
if !isempty(not_conv)
    println("restart(s) $(not_conv) stopped without converging")
    exit(1)
end

if isnothing(cur_x)
    # between restarts: all of them done -> the fit is complete
    if length(done_r) >= n_restarts
        println("all $(n_restarts) restart(s) converged")
        exit(0)
    end
    println("$(length(done_r))/$(n_restarts) restarts done")
    exit(1)
end

# running restart: gradient at the checkpointed iterate
k = length(done_r) + 1
entries = [t for t in trace if get(t, :restart, 1) == k && t.iteration == cur_it]
if isempty(entries)
    println("no trace entry at the checkpointed iteration $(cur_it) of restart $k")
    exit(2)
end
g = last(entries).g_norm
if g <= g_abstol && k == n_restarts
    println("restart $k/$(n_restarts) at iteration $(cur_it): max|g| = $(g) <= $(g_abstol)")
    exit(0)
end
println("restart $k/$(n_restarts) at iteration $(cur_it): max|g| = $(g) > $(g_abstol)" *
        (g <= g_abstol ? " (but restarts remain)" : ""))
exit(1)
