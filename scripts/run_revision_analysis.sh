#!/usr/bin/env bash
#
# Analysis of the revision models trained by scripts/run_revision.sh: re-runs every
# analysis on them and draws the figures.
#
#   full models    results/<mdhfr|pse1>/<run-dir>/          (every round)
#   lastout models results/<mdhfr|pse1>/<run-dir>_lastout/  (last round held out)
#
# Steps (each can be selected with --steps):
#   equilibrium   OU Gaussian at each round and stationary Gaussian vs data and vs the
#                 random controls (full and lastout models), and the empirical vs model
#                 covariance at the last round / at equilibrium (full models)
#   low_rank_mf   plmDCA scores, then the low-rank Gaussian (mean-field) contacts vs OU
#                 and plmDCA, with the comparison figures
#   evcouplings   plmDCA scores, then the combined-MSA (EVCouplings) contacts vs OU and
#                 plmDCA, with the comparison figures
#   rand_seq      random-sequence analysis for every random control (full and lastout
#                 models) and the significance maps of the trajectory-reconstruction
#                 p-values
#   phmm_gauss    OU vs profile HMM vs Gaussian baselines (fitted on the training rounds,
#                 and on the held-out round itself): p-values, AUCs and diagnostics, drawn
#                 from the saved random-sequence analysis
#   anisotropic   re-scores the last round with an anisotropic diffusion matrix D in place
#                 of the isotropic one the model was fitted with, keeping its mean, J and
#                 gamma: D = 2*gamma*I (the model as it stands), D from the site mutation
#                 model, and D fitted in closed form on the training rounds
#
# Every computation runs first, then every figure. Figures go to
#   results/<mdhfr|pse1>/<run-dir>/figures/
#
#   bash scripts/run_revision_analysis.sh            # everything
#   bash scripts/run_revision_analysis.sh --help     # options

set -euo pipefail

RUN_DIR="run_revision"
DATASETS="dhfr pse1"
STEPS_ALL="equilibrium low_rank_mf evcouplings rand_seq phmm_gauss anisotropic"
STEPS="$STEPS_ALL"
CONTROLS="uniform profile site_mut"
VARIANTS="full lastout"
GAMMA="yes"
DIMS=""
JOBS=1
THREADS=""
DO_COMPUTE=1
DO_FIGURES=1
SKIP_EXISTING=0
SETUP=1
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: bash scripts/run_revision_analysis.sh [options]

Re-runs the analyses of the revision models and draws their figures:
  equilibrium   OU per-round / stationary distributions vs data and random controls,
                empirical vs model covariance
  low_rank_mf   plmdca + low-rank mean-field contact analysis and figures
  evcouplings   plmdca + comparison with the combined-MSA EVCouplings contacts
  rand_seq      random_seq_analysis per control + p-value significance maps
  phmm_gauss    OU vs pHMM vs Gaussian baselines figures (from the rand_seq output)
  anisotropic   isotropic vs mutational vs fitted diffusion D (from the rand_seq output)

Options:
  --run-dir NAME       run under results/<mdhfr|pse1>/ (default: run_revision; the
                       lastout models are read from <run-dir>_lastout)
  --datasets "dhfr pse1"     data sets (default: both)
  --steps "a b ..."    subset of: equilibrium low_rank_mf evcouplings rand_seq phmm_gauss
                       anisotropic (default: all)
  --variants "full lastout"  model variants for equilibrium, rand_seq, phmm_gauss and
                       anisotropic
                       (default: both; low_rank_mf and evcouplings use full only)
  --controls "uniform profile site_mut"   random controls (default: all three)
  --dims "10 100 ..."  draw the per-model figures only for these d (default: all models;
                       the analyses always use every model)
  --gamma yes|no       whether gamma was learned, for the plmdca summary (default: yes)
  --figures-only       skip the computations, only redraw the figures from saved results
  --compute-only       run the computations, draw no figure
  --skip-existing      resume: skip every task whose output is already on disk (the
                       analyses and the figures alike), so an interrupted run can be
                       restarted without redoing what finished. The test is for the
                       presence of the output, not its completeness, so first delete
                       the output of the task that was killed - the run log names it.
                       Per-model figures are never skipped when --dims is given, since
                       they then cover only those dimensions
  --jobs N             1 (default) or 2: run the dhfr and pse1 chains in parallel. Within
                       a data set the tasks always run one at a time, since they share
                       caches (plmdca, pHMM, low_rank_mf)
  --threads N          BLAS / Julia threads per task (default: cores / jobs)
  --no-setup           do not instantiate the Julia environments first
  --dry-run            print the tasks and exit
  -h, --help           this message

Environment:
  JULIA_CMD   julia executable (and flags), e.g. JULIA_CMD="julia +1.11". Default: julia

Logs of every task: results/<mdhfr|pse1>/<run-dir>/logs/analysis/<task>.{stdout,stderr}.log
Run log:            results/<run-dir>_analysis.log
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --run-dir)       RUN_DIR="$2"; shift 2 ;;
        --datasets)      DATASETS="$2"; shift 2 ;;
        --steps)         STEPS="$2"; shift 2 ;;
        --variants)      VARIANTS="$2"; shift 2 ;;
        --controls)      CONTROLS="$2"; shift 2 ;;
        --dims)          DIMS="$2"; shift 2 ;;
        --gamma)         GAMMA="$2"; shift 2 ;;
        --figures-only)  DO_COMPUTE=0; shift ;;
        --compute-only)  DO_FIGURES=0; shift ;;
        --skip-existing) SKIP_EXISTING=1; shift ;;
        --jobs)          JOBS="$2"; shift 2 ;;
        --threads)       THREADS="$2"; shift 2 ;;
        --no-setup)      SETUP=0; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

for s in $STEPS; do
    case " $STEPS_ALL " in *" $s "*) ;; *) echo "Unknown step: $s" >&2; exit 2 ;; esac
done
for ds in $DATASETS; do
    case "$ds" in dhfr|pse1) ;; *) echo "Unknown dataset: $ds" >&2; exit 2 ;; esac
done
for v in $VARIANTS; do
    case "$v" in full|lastout) ;; *) echo "--variants must be full and/or lastout" >&2; exit 2 ;; esac
done
for c in $CONTROLS; do
    case "$c" in uniform|profile|site_mut) ;; *) echo "Unknown control: $c" >&2; exit 2 ;; esac
done
case "$GAMMA" in yes|no) ;; *) echo "--gamma must be yes or no" >&2; exit 2 ;; esac
case "$JOBS" in 1|2) ;; *) echo "--jobs must be 1 or 2" >&2; exit 2 ;; esac
if [ "$DO_COMPUTE" = "0" ] && [ "$DO_FIGURES" = "0" ]; then
    echo "--figures-only and --compute-only together leave nothing to do" >&2; exit 2
fi

# ---------------------------------------------------------------------------
# repository, julia, threads
# ---------------------------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
FIG_SCRIPTS="$REPO_ROOT/scripts/figures"

JULIA_CMD="${JULIA_CMD:-julia}"
# shellcheck disable=SC2206
JULIA_ARR=($JULIA_CMD)
JULIA_BIN="$(command -v "${JULIA_ARR[0]}" || true)"
if [ -z "$JULIA_BIN" ]; then
    echo "ERROR: julia not found on PATH (JULIA_CMD=\"$JULIA_CMD\")." >&2
    exit 1
fi
JULIA_EXTRA_ARGS=("${JULIA_ARR[@]:1}")
julia_run() { "$JULIA_BIN" ${JULIA_EXTRA_ARGS+"${JULIA_EXTRA_ARGS[@]}"} "$@"; }

CORES="$( (command -v nproc >/dev/null && nproc) || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
if [ -z "$THREADS" ]; then
    THREADS=$(( CORES / JOBS ))
    [ "$THREADS" -lt 1 ] && THREADS=1
fi
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
       VECLIB_MAXIMUM_THREADS="$THREADS" JULIA_NUM_THREADS="$THREADS"
export MPLBACKEND="${MPLBACKEND:-Agg}"

# bin/cli.jl starts `julia` subprocesses: make them use the same interpreter and flags
SHIM_DIR="$(mktemp -d "${TMPDIR:-/tmp}/de_julia_shim.XXXXXX")"
STATUS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/de_analysis_status.XXXXXX")"
cleanup() { rm -rf "$SHIM_DIR" "$STATUS_DIR"; }
trap cleanup EXIT
{
    echo '#!/bin/sh'
    printf 'exec %q' "$JULIA_BIN"
    for a in ${JULIA_EXTRA_ARGS+"${JULIA_EXTRA_ARGS[@]}"}; do printf ' %q' "$a"; done
    echo ' "$@"'
} > "$SHIM_DIR/julia"
chmod +x "$SHIM_DIR/julia"
export PATH="$SHIM_DIR:$PATH"

results_subdir() { [ "$1" = "dhfr" ] && echo "mdhfr" || echo "$1"; }
variant_dir()    { [ "$1" = "lastout" ] && echo "${RUN_DIR}_lastout" || echo "$RUN_DIR"; }
has_step()       { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
has_variant()    { case " $VARIANTS " in *" $1 "*) return 0 ;; esac; return 1; }
csv()            { echo "$1" | tr -s ' ' ',' | sed 's/^,//; s/,$//'; }

RUN_LOG="$REPO_ROOT/results/${RUN_DIR}_analysis.log"

# ---------------------------------------------------------------------------
# task runner: task <dataset> <name> <command...>
#   runs the command with its output in the dataset's log folder, records the outcome
#   and never aborts the chain: failures are listed in the summary
# ---------------------------------------------------------------------------
task() {
    local ds="$1" name="$2"; shift 2
    local sub logdir start rc
    sub="$(results_subdir "$ds")"
    logdir="$REPO_ROOT/results/$sub/$RUN_DIR/logs/analysis"
    if [ "$DRY_RUN" = "1" ]; then
        printf '  [%s] %-40s %s\n' "$ds" "$name" "$*"
        return 0
    fi
    mkdir -p "$logdir"
    echo "[start] $ds $name ($(date +%H:%M:%S))"
    start=$(date +%s)
    set +e
    "$@" > "$logdir/$name.stdout.log" 2> "$logdir/$name.stderr.log"
    rc=$?
    set -e
    local secs=$(( $(date +%s) - start ))
    if [ "$rc" -eq 0 ]; then
        echo "OK $ds:$name $secs" > "$STATUS_DIR/${ds}_$name"
        echo "[done ] $ds $name (${secs}s)"
    else
        echo "FAILED $ds:$name $secs" > "$STATUS_DIR/${ds}_$name"
        echo "[FAIL ] $ds $name (exit $rc, ${secs}s; see $logdir/$name.stderr.log)" >&2
    fi
    return 0
}
# whether a task's result is there for the tasks that depend on it: it either ran, or it
# was skipped because its output was already on disk
task_ok() { [ "$DRY_RUN" = "1" ] || grep -qE '^(OK|SKIPPED)' "$STATUS_DIR/${1}_$2" 2>/dev/null; }
skip()    { echo "SKIPPED $1:$2 0" > "$STATUS_DIR/${1}_$2"; echo "[skip ] $1 $2: $3"; }

# true when at least one of the given patterns matches something on disk
have_output() {
    local g m
    for g in "$@"; do
        for m in $g; do [ -e "$m" ] && return 0; done
    done
    return 1
}
# task_once <dataset> <name> <output pattern(s)> <command...>
#   as task, but with --skip-existing the task is skipped when its output is already
#   there. An empty pattern means "always run" (see figpat).
task_once() {
    local ds="$1" name="$2" pat="$3"; shift 3
    # shellcheck disable=SC2086
    if [ "$SKIP_EXISTING" = "1" ] && [ -n "$pat" ] && have_output $pat; then
        skip "$ds" "$name" "output exists"
        return 0
    fi
    task "$ds" "$name" "$@"
}
# --dims restricts the per-model figures to those dimensions, so their output folder is
# incomplete by design and must not be read as a finished task
figpat() { [ -n "$DIMS" ] && echo "" || echo "$1"; }

cli() { julia_run --project="$REPO_ROOT" "$REPO_ROOT/bin/cli.jl" "$@"; }
# run a figure script from a given working directory, with the run selected by env vars
in_dir() { local dir="$1"; shift; mkdir -p "$dir"; (cd "$dir" && "$@"); }

# ---------------------------------------------------------------------------
# one data set: computations, then figures
# ---------------------------------------------------------------------------
run_dataset() {
    local ds="$1"
    local sub rd fig
    sub="$(results_subdir "$ds")"
    rd="$REPO_ROOT/results/$sub/$RUN_DIR"
    fig="$rd/figures"

    # ---- computations ------------------------------------------------------
    if [ "$DO_COMPUTE" = "1" ]; then
        if has_step low_rank_mf || has_step evcouplings; then
            # the .score.jld2 of these analyses is a link to the shared cache and is put
            # in place before they run, so their figures are what marks them as finished
            task_once "$ds" plmdca "$rd/plmdca.*.svg" \
                cli --run plmdca --data "$ds" --dir "$RUN_DIR" --gamma "$GAMMA"
            if has_step low_rank_mf; then
                if task_ok "$ds" plmdca; then
                    task_once "$ds" low_rank_mf "$rd/low_rank_mf.*.svg" \
                        cli --run low_rank_mf --data "$ds" --dir "$RUN_DIR"
                else skip "$ds" low_rank_mf "plmdca failed"; fi
            fi
            if has_step evcouplings; then
                if task_ok "$ds" plmdca; then
                    task_once "$ds" evcouplings "$rd/ev_couplings.*.svg" \
                        cli --run evcouplings --data "$ds" --dir "$RUN_DIR"
                else skip "$ds" evcouplings "plmdca failed"; fi
            fi
        fi
        # phmm_gauss reads the output of random_seq_analysis: it is computed there
        if has_step rand_seq || has_step phmm_gauss; then
            for v in $VARIANTS; do
                local vdir; vdir="$(variant_dir "$v")"
                for c in $CONTROLS; do
                    if [ "$SKIP_EXISTING" = "1" ] && [ -f "$REPO_ROOT/results/$sub/$vdir/rand_seq_analysis_$c.jld2" ]; then
                        skip "$ds" "random_seq_analysis_${v}_$c" "results/$sub/$vdir/rand_seq_analysis_$c.jld2 exists"
                        continue
                    fi
                    task "$ds" "random_seq_analysis_${v}_$c" \
                        cli --run random_seq_analysis --data "$ds" --dir "$vdir" --random_seq "$c"
                done
            done
        fi
    fi

    [ "$DO_FIGURES" = "1" ] || return 0

    # ---- figures -----------------------------------------------------------
    local dims_args=()
    # shellcheck disable=SC2206
    [ -n "$DIMS" ] && dims_args=($DIMS)

    if has_step equilibrium; then
        for v in $VARIANTS; do
            task_once "$ds" "fig_equilibrium_$v" "$(figpat "$fig/equilibrium/$v/*.rounds.png")" \
                julia_run "$FIG_SCRIPTS/ou_distributions_run.jl" \
                "$ds" "$(variant_dir "$v")" "$v" "$fig/equilibrium/$v" ${dims_args+"${dims_args[@]}"}
        done
        if has_variant full; then
            task_once "$ds" fig_covariance "$fig/equilibrium/*_cov_empirical_vs_model.png" \
                in_dir "$fig/equilibrium" \
                env DE_RUN_DIR="$RUN_DIR" DE_FIG_OUTDIR="$fig/equilibrium" \
                "$JULIA_BIN" ${JULIA_EXTRA_ARGS+"${JULIA_EXTRA_ARGS[@]}"} \
                "$FIG_SCRIPTS/${ds}_figures/${ds}_cov_empirical_vs_model.jl"
        fi
    fi

    if has_step low_rank_mf; then
        task_once "$ds" fig_low_rank_mf "$fig/low_rank_mf/*.svg" in_dir "$fig/low_rank_mf" \
            env DE_RUN_DIR="$RUN_DIR" DE_FIG_OUTDIR="$fig/low_rank_mf" \
            "$JULIA_BIN" ${JULIA_EXTRA_ARGS+"${JULIA_EXTRA_ARGS[@]}"} \
            "$FIG_SCRIPTS/${ds}_figures/${ds}_low_rank.jl"
    fi

    if has_step evcouplings; then
        task_once "$ds" fig_evcouplings "$fig/evcouplings/*.svg" in_dir "$fig/evcouplings" \
            env DE_RUN_DIR="$RUN_DIR" DE_FIG_OUTDIR="$fig/evcouplings" \
            "$JULIA_BIN" ${JULIA_EXTRA_ARGS+"${JULIA_EXTRA_ARGS[@]}"} \
            "$FIG_SCRIPTS/${ds}_figures/${ds}_evcouplings.jl"
    fi

    if has_step rand_seq; then
        for v in $VARIANTS; do
            local vdir; vdir="$(variant_dir "$v")"
            for c in $CONTROLS; do
                local ptxt="$REPO_ROOT/results/$sub/$vdir/trajectory_reconstruction_pvalue_$c.txt"
                if [ "$SKIP_EXISTING" = "1" ] && \
                        have_output "$fig/pvalues/$v/"*"_pvalue_${c}_significance_map.svg"; then
                    skip "$ds" "fig_pvalue_${v}_$c" "figure exists"; continue
                fi
                if [ "$DRY_RUN" = "0" ] && [ ! -f "$ptxt" ]; then
                    skip "$ds" "fig_pvalue_${v}_$c" "missing ${ptxt#"$REPO_ROOT/"}"; continue
                fi
                task "$ds" "fig_pvalue_${v}_$c" julia_run \
                    "$FIG_SCRIPTS/${ds}_figures/${ds}_ancestor_pvalue.jl" "$ptxt" "$fig/pvalues/$v"
            done
        done
    fi

    if has_step phmm_gauss; then
        local models_args=()
        [ -n "$DIMS" ] && models_args=(--models "$(csv "$DIMS")")
        for v in $VARIANTS; do
            local vdir; vdir="$(variant_dir "$v")"
            for c in $CONTROLS; do
                local jld="$REPO_ROOT/results/$sub/$vdir/rand_seq_analysis_$c.jld2"
                local out="$fig/phmm_gauss/$v/$c"
                if [ "$SKIP_EXISTING" = "1" ] && [ -z "$DIMS" ] && have_output "$out/"d_*; then
                    skip "$ds" "fig_phmm_gauss_${v}_$c" "figures exist"; continue
                fi
                if [ "$DRY_RUN" = "0" ] && [ ! -f "$jld" ]; then
                    skip "$ds" "fig_phmm_gauss_${v}_$c" "missing ${jld#"$REPO_ROOT/"}"; continue
                fi
                task "$ds" "fig_phmm_gauss_${v}_$c" julia_run "$FIG_SCRIPTS/rand_seq_analysis_plots.jl" \
                    "$jld" --outdir "$out" ${models_args+"${models_args[@]}"}
                # p-values / AUCs of OU, Gaussian baselines and pHMM, next to the figures
                local tsv="$REPO_ROOT/results/$sub/$vdir/rand_seq_summary_$c.tsv"
                [ "$DRY_RUN" = "0" ] && [ -f "$tsv" ] && mkdir -p "$out" && cp "$tsv" "$out/"
            done
        done
    fi

    if has_step anisotropic; then
        # every control the rand_seq step left in the run directory goes into one figure,
        # so this step does not take --controls
        local adims=()
        [ -n "$DIMS" ] && read -r -a adims <<< "$DIMS"
        for v in $VARIANTS; do
            local vdir; vdir="$(variant_dir "$v")"
            local out="$fig/anisotropic/$v"
            if [ "$SKIP_EXISTING" = "1" ] && [ -z "$DIMS" ] && have_output "$out/anisotropic_diffusion.svg"; then
                skip "$ds" "fig_anisotropic_$v" "figures exist"; continue
            fi
            if [ "$DRY_RUN" = "0" ] && ! have_output "$REPO_ROOT/results/$sub/$vdir/rand_seq_analysis_*.jld2"; then
                skip "$ds" "fig_anisotropic_$v" "no rand_seq_analysis_*.jld2 in results/$sub/$vdir"; continue
            fi
            task "$ds" "fig_anisotropic_$v" julia_run "$FIG_SCRIPTS/anisotropic_run.jl" \
                "$ds" "$vdir" "$v" "$out" ${adims+"${adims[@]}"}
        done
    fi
    return 0
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
echo "DiffusionEvolution revision analysis"
echo "  repository : $REPO_ROOT"
echo "  julia      : $JULIA_BIN ${JULIA_EXTRA_ARGS[*]:-}"
echo "  run dir    : $RUN_DIR (lastout: ${RUN_DIR}_lastout)"
echo "  data sets  : $DATASETS"
echo "  steps      : $STEPS"
echo "  variants   : $VARIANTS"
echo "  controls   : $CONTROLS"
echo "  dims       : ${DIMS:-all models}"
echo "  compute    : $([ "$DO_COMPUTE" = 1 ] && echo yes || echo no)   figures: $([ "$DO_FIGURES" = 1 ] && echo yes || echo no)"
echo "  parallel   : $JOBS data set(s) at a time x $THREADS threads"
echo

# the trained models must be there
missing=0
for ds in $DATASETS; do
    sub="$(results_subdir "$ds")"
    for v in full lastout; do
        if [ "$v" = "lastout" ] && ! has_variant lastout; then continue; fi
        d="$REPO_ROOT/results/$sub/$(variant_dir "$v")"
        if ! ls "$d"/*_analysis_d_*/*.pars.jld2 >/dev/null 2>&1; then
            echo "ERROR: no trained models in ${d#"$REPO_ROOT/"} (run scripts/run_revision.sh first)" >&2
            missing=1
        fi
    done
done
[ "$missing" = "0" ] || exit 1

if [ "$DRY_RUN" = "1" ]; then
    echo "[dry run] tasks, in order:"
    for ds in $DATASETS; do run_dataset "$ds"; done
    exit 0
fi

mkdir -p "$REPO_ROOT/results"
if [ "$SETUP" = "1" ]; then
    # serially, before anything runs in parallel: concurrent first use would race on the
    # compile cache
    echo "Instantiating and precompiling the Julia environments ..." | tee -a "$RUN_LOG"
    julia_run --project="$REPO_ROOT" -e 'using Pkg; Pkg.instantiate(); using DiffusionEvolution' 2>&1 | tee -a "$RUN_LOG"
    if [ "$DO_FIGURES" = "1" ]; then
        julia_run --project="$FIG_SCRIPTS" -e "using Pkg; Pkg.develop(path=\"$REPO_ROOT\"); Pkg.instantiate(); Pkg.precompile()" \
            2>&1 | tee -a "$RUN_LOG"
    fi
fi

STARTED_AT=$(date +%s)
echo "=== analysis started $(date) ===" | tee -a "$RUN_LOG"
if [ "$JOBS" = "2" ]; then
    pids=()
    for ds in $DATASETS; do
        run_dataset "$ds" 2>&1 | tee -a "$RUN_LOG" &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || true; done
else
    for ds in $DATASETS; do run_dataset "$ds" 2>&1 | tee -a "$RUN_LOG"; done
fi

# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
TOTAL=$(( $(date +%s) - STARTED_AT ))
n_ok=0; n_fail=0; n_skip=0; failed=()
for f in "$STATUS_DIR"/*; do
    [ -e "$f" ] || continue
    read -r state name _ < "$f"
    case "$state" in
        OK)      n_ok=$((n_ok + 1)) ;;
        SKIPPED) n_skip=$((n_skip + 1)) ;;
        FAILED)  n_fail=$((n_fail + 1)); failed+=("$name") ;;
    esac
done
{
    echo
    echo "=== summary ($(date)) ==="
    printf 'elapsed: %02dh%02dm%02ds\n' $((TOTAL/3600)) $(((TOTAL%3600)/60)) $((TOTAL%60))
    echo "ok: $n_ok   skipped: $n_skip   failed: $n_fail"
    if [ "$n_fail" -gt 0 ]; then
        echo "failed tasks (logs in results/<mdhfr|pse1>/$RUN_DIR/logs/analysis/):"
        printf '  %s\n' "${failed[@]}"
    fi
    for ds in $DATASETS; do echo "figures: results/$(results_subdir "$ds")/$RUN_DIR/figures/"; done
    echo "run log: $RUN_LOG"
} | tee -a "$RUN_LOG"
[ "$n_fail" -eq 0 ] || exit 1
