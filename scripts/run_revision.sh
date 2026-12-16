#!/usr/bin/env bash
#
# Run the full DiffusionEvolution pipeline for both data sets:
#   * "full"    models trained on every experimental round, with every downstream
#               analysis            -> results/{mdhfr,pse1}/run_revision/
#   * "lastout" models trained without the last experimental round, used only for
#               random_seq_analysis -> results/{mdhfr,pse1}/run_revision_lastout/
#
# The script is self-contained and machine independent: it finds the repository
# from its own location, uses only `julia`, bash and xargs (no tmux), and runs the
# per-dimension trainings in parallel over the available cores.
#
#   bash scripts/run_revision.sh                 # everything, default settings
#   bash scripts/run_revision.sh --help          # all options
#
# See REQUIREMENTS below for what must be in place before running.

set -euo pipefail

# ---------------------------------------------------------------------------
# REQUIREMENTS
#   * Julia on PATH (or set JULIA_CMD, see --help), with the project installed:
#         julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
#   * The `data/` directory from data.zip (see the reproduction guide), holding
#     the round alignments, the natural sequences and the contact maps.
#   * PyPlot/matplotlib working (the analyses save figures).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# defaults
# ---------------------------------------------------------------------------
RUN_DIR_DEFAULT="run_revision"
DIMS_DEFAULT="10 25 50 75 100 125 150 175 200 225 250 275 300 325 350 400 450 500 550 600"
DATASETS_DEFAULT="dhfr " #pse1"
CONTROLS_DEFAULT="pc_weighted" #"uniform profile site_mut pc_profile"
# plmdca --gamma: "yes" if gamma was learned (it is, in the revision), so that the
# gamma summary plot is produced; "no" skips it.
GAMMA_DEFAULT="yes"

VARIANTS_DEFAULT="full lastout"
# analyses run on the lastout models (they have no contact scores, so only the
# random-sequence / trajectory analysis applies)
LASTOUT_ANALYSES="random_seq_analysis"

RUN_DIR="$RUN_DIR_DEFAULT"
VARIANTS="$VARIANTS_DEFAULT"
DIMS="$DIMS_DEFAULT"
DATASETS="$DATASETS_DEFAULT"
CONTROLS="$CONTROLS_DEFAULT"
GAMMA="$GAMMA_DEFAULT"
STAGES="analysis"
TRAIN_JOBS=""
ANALYSIS_JOBS=""
THREADS_PER_JOB=""
RESUME=0
# --resume: gradient tolerance a leftover checkpoint is tested against before it is
# continued (the g_abstol of the training scripts, see src/analysis/train_and_analysis_*.jl)
RESUME_TOL_DEFAULT="1.0e-4"
RESUME_TOL="$RESUME_TOL_DEFAULT"
# --delete: allow a fresh training to overwrite models that are already trained
DELETE=0
USE_PCA_CACHE=1
KEEP_PCA_CACHE=0
DRY_RUN=0
LIST_ONLY=0
# --model anisotropic: fit dx = -MΓ(x-θ)dt + sqrt(2M)dw (diagonal M) warm-started from the
# isotropic fits in --warm-dir (src/learn_anisotropic.jl); default results dir run_anisotropic
# --model fullnoise: the same with M = LL' full symmetric positive definite (src/learn_fullnoise.jl),
# trained from scratch with the isotropic initialization (M = gamma0 I); default dir run_fullnoise
MODEL="isotropic"
WARM_DIR="run_revision"
RUN_DIR_SET=0
ANALYSES_SET=0
CONTROLS_SET=0

usage() {
    cat <<'EOF'
Usage: bash scripts/run_revision.sh [options]

Runs, for every data set, latent dimension and training variant:
  stage "train"     the OU model fit + contact scores   (one job per dimension,
                    run in parallel; results/<ds>/<run>/<ds>_analysis_d_<d>/)
  stage "analysis"  plmdca, low_rank_mf, evcouplings, J_divergence and
                    random_seq_analysis (one run per random control)

Two training variants, each with its own results directory:
  full     every experimental round        -> results/<ds>/<run-dir>/
           all the analyses
  lastout  last experimental round held out -> results/<ds>/<run-dir>_lastout/
           random_seq_analysis only; the Potts tensors / contact scores are not
           computed for these models, since nothing downstream uses them

Options:
  --run-dir NAME        results subdirectory (default: run_revision; the lastout
                        models go to <run-dir>_lastout)
  --variants "full lastout"   which training variants to run (default: both)
  --dims "10 25 ..."    latent dimensions (default: 10 25 50 ... 300)
  --datasets "dhfr pse1"  which data sets (default: both)
  --stages "train analysis"   which stages to run (default: both)
  --analyses "a b c"    subset of: plmdca low_rank_mf evcouplings J_divergence
                        random_seq_analysis   (default: all of them)
  --controls "uniform profile site_mut pc_weighted pc_profile"   random controls (default:
                        the first three; --model fullnoise adds pc_weighted).
                        pc_weighted: mutations on the sites the top-d PCs weight, tuned per
                        round to the data's in-subspace fraction, substituted residue uniform
                        over the 19 non-wild-type amino acids; one control and summary per d.
                        pc_profile: as pc_weighted, but the substituted residue is drawn from
                        the training rounds' per-site profile. The uniform residue of the
                        other controls places residues never seen at that position (~8 per
                        sequence for DHFR, ~13 for PSE1, against a median of 0 in the data),
                        which a profile HMM alone detects (AUC 0.88 DHFR, 1.00 PSE1);
                        pc_profile removes that first-order giveaway (AUC 0.55 DHFR at d=200)
                        while leaving the signal in place (oracle 0.92). One control per d.
  --gamma yes|no        whether gamma was learned, for the plmdca summary plot
                        (default: yes; the revision learns gamma)
  --jobs N              parallel training jobs (default: cores / threads-per-job)
  --analysis-jobs N     parallel analysis jobs (default: 2; these are memory hungry)
  --threads-per-job N   BLAS/OpenMP threads per job (default: 2)
  --no-pca-cache        do not share the PCA between the fits: every job recomputes it
                        (the default builds results/<ds>/<run>/pca_cache.jld2 once per
                        data set and variant, which saves ~20 s per job)
  --keep-pca-cache      keep those cache files instead of deleting them after training
  --resume              skip finished trainings (<model>.done) and continue killed
                        ones from their <model>.checkpoint.jld2 (saved every 10 min).
                        A checkpoint whose fit had already converged to --resume-tol
                        is skipped too, instead of being continued
  --resume-tol TOL      gradient tolerance of that convergence test (default: 1.0e-4,
                        the g_abstol of the training scripts)
  --delete              retrain from scratch and overwrite models that are already
                        trained (or have a checkpoint). Without --delete or --resume
                        the script refuses to start the training stage if any model
                        it would train already exists. Not compatible with --resume
  --model isotropic|anisotropic|fullnoise
                        isotropic (default): the submitted model. anisotropic: the
                        diagonal-mobility model dx = -MΓ(x-θ)dt + sqrt(2M)dw, each fit
                        warm-started from the isotropic fit of the same data set,
                        variant and d in --warm-dir (which must exist). Default run dir
                        becomes run_anisotropic (lastout analyses: random_seq_analysis on it)
                        fullnoise: the same with a full symmetric positive-definite M = LL',
                        trained from scratch with the initialization of the isotropic fits
                        (natural-sequence J, θ = 0) and M = γ0·I, γ0 = estimate_gamma; no
                        warm start needed. Default run dir run_fullnoise; prior on the
                        correlation factor from DE_FULLNOISE_PRIOR_N (default prior_J)
  --warm-dir NAME       results subdirectory of the isotropic fits used as warm starts by
                        --model anisotropic (default: run_revision, and
                        run_revision_lastout for the lastout variant)
  --dry-run             print what would run, run nothing
  --list                print the plan and exit
  -h, --help            this message

Environment:
  JULIA_CMD   julia executable (and flags) to use, e.g. JULIA_CMD="julia +1.12.3".
              A shim is put first on PATH so the Julia subprocesses that the CLI
              starts use it too. Default: julia

Everything is written under results/<mdhfr|pse1>/<run-dir>[_lastout]/; trained models
are never overwritten unless you pass --delete (or continued with --resume). Per-job output is in
<job dir>/stdout.log and stderr.log, and a run log in results/<run-dir>.log.
EOF
}

# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------
ANALYSES_DEFAULT="plmdca low_rank_mf evcouplings J_divergence random_seq_analysis"
ANALYSES="$ANALYSES_DEFAULT"

# internal re-entry: "$0" __job <spec>   (used by xargs, see run_pool)
INTERNAL_SPEC=""
if [ "${1:-}" = "__job" ]; then
    INTERNAL_SPEC="${2:-}"
    shift 2
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --run-dir)         RUN_DIR="$2"; RUN_DIR_SET=1; shift 2 ;;
        --model)           MODEL="$2"; shift 2 ;;
        --warm-dir)        WARM_DIR="$2"; shift 2 ;;
        --variants)        VARIANTS="$2"; shift 2 ;;
        --dims)            DIMS="$2"; shift 2 ;;
        --datasets)        DATASETS="$2"; shift 2 ;;
        --stages)          STAGES="$2"; shift 2 ;;
        --analyses)        ANALYSES="$2"; ANALYSES_SET=1; shift 2 ;;
        --controls)        CONTROLS="$2"; CONTROLS_SET=1; shift 2 ;;
        --gamma)           GAMMA="$2"; shift 2 ;;
        --jobs)            TRAIN_JOBS="$2"; shift 2 ;;
        --analysis-jobs)   ANALYSIS_JOBS="$2"; shift 2 ;;
        --threads-per-job) THREADS_PER_JOB="$2"; shift 2 ;;
        --resume)          RESUME=1; shift ;;
        --resume-tol)      RESUME_TOL="$2"; shift 2 ;;
        --delete)          DELETE=1; shift ;;
        --keep-pca-cache)  KEEP_PCA_CACHE=1; shift ;;
        --no-pca-cache)    USE_PCA_CACHE=0; shift ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --list)            LIST_ONLY=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ "$RESUME" = "1" ] && [ "$DELETE" = "1" ]; then
    echo "ERROR: --resume and --delete are mutually exclusive (continue the trained models, or overwrite them)" >&2
    exit 2
fi
case "$GAMMA" in yes|no) ;; *) echo "--gamma must be yes or no" >&2; exit 2 ;; esac
case "$MODEL" in
    isotropic) ;;
    anisotropic)
        [ "$RUN_DIR_SET" = "1" ] || RUN_DIR="run_anisotropic"
        if [ "$ANALYSES_SET" = "0" ]; then
            ANALYSES="plmdca low_rank_mf evcouplings J_divergence random_seq_analysis"
        fi
        ;;
    fullnoise)
        [ "$RUN_DIR_SET" = "1" ] || RUN_DIR="run_fullnoise"
        [ "$CONTROLS_SET" = "1" ] || CONTROLS="uniform profile site_mut pc_weighted"
        ;;
    *) echo "--model must be isotropic, anisotropic or fullnoise" >&2; exit 2 ;;
esac
for v in $VARIANTS; do
    case "$v" in full|lastout) ;; *) echo "--variants must be full and/or lastout" >&2; exit 2 ;; esac
done

# ---------------------------------------------------------------------------
# repository, julia, cores
# ---------------------------------------------------------------------------
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
cd "$REPO_ROOT"

JULIA_CMD="${JULIA_CMD:-julia}"
# shellcheck disable=SC2206
JULIA_ARR=($JULIA_CMD)
JULIA_BIN="$(command -v "${JULIA_ARR[0]}" || true)"
if [ -z "$JULIA_BIN" ]; then
    echo "ERROR: julia not found on PATH (JULIA_CMD=\"$JULIA_CMD\")." >&2
    echo "Install Julia (see DiffusionEvolution_reproduction_guide.md) or set JULIA_CMD." >&2
    exit 1
fi
JULIA_EXTRA_ARGS=("${JULIA_ARR[@]:1}")

detect_cores() {
    if command -v nproc >/dev/null 2>&1; then nproc
    elif command -v sysctl >/dev/null 2>&1; then sysctl -n hw.ncpu
    else echo 4
    fi
}
CORES="$(detect_cores)"
THREADS_PER_JOB="${THREADS_PER_JOB:-2}"
if [ -z "$TRAIN_JOBS" ]; then
    TRAIN_JOBS=$(( CORES / THREADS_PER_JOB ))
    [ "$TRAIN_JOBS" -lt 1 ] && TRAIN_JOBS=1
fi
ANALYSIS_JOBS="${ANALYSIS_JOBS:-2}"

# A shim directory so that the `julia` subprocesses started by bin/cli.jl use the
# same interpreter (and flags) as this script.
SHIM_DIR=""
setup_shim() {
    SHIM_DIR="$(mktemp -d "${TMPDIR:-/tmp}/de_julia_shim.XXXXXX")"
    {
        echo '#!/bin/sh'
        printf 'exec %q' "$JULIA_BIN"
        for a in ${JULIA_EXTRA_ARGS+"${JULIA_EXTRA_ARGS[@]}"}; do printf ' %q' "$a"; done
        echo ' "$@"'
    } > "$SHIM_DIR/julia"
    chmod +x "$SHIM_DIR/julia"
    PATH="$SHIM_DIR:$PATH"
    export PATH
}
cleanup() {
    if [ -n "${SHIM_DIR:-}" ]; then rm -rf "$SHIM_DIR"; fi
    return 0
}
trap cleanup EXIT

julia_run() { "$JULIA_BIN" ${JULIA_EXTRA_ARGS+"${JULIA_EXTRA_ARGS[@]}"} "$@"; }

# results/<mdhfr|pse1>: the DHFR results live under "mdhfr"
results_subdir() { [ "$1" = "dhfr" ] && echo "mdhfr" || echo "$1"; }
# file prefix of a model directory
model_prefix()   { [ "$1" = "dhfr" ] && echo "mdhfr_analysis_d" || echo "pse1_analysis_d"; }
train_script()   {
    if [ "$MODEL" = "anisotropic" ]; then
        [ "$1" = "dhfr" ] && echo "scripts/mdhfr/dhfr_aniso_analysis.jl" || echo "scripts/pse1/pse1_aniso_analysis.jl"
    elif [ "$MODEL" = "fullnoise" ]; then
        [ "$1" = "dhfr" ] && echo "scripts/mdhfr/dhfr_fullnoise_analysis.jl" || echo "scripts/pse1/pse1_fullnoise_analysis.jl"
    else
        [ "$1" = "dhfr" ] && echo "scripts/mdhfr/dhfr_analysis.jl" || echo "scripts/pse1/pse1_analysis.jl"
    fi
}
# output root of the fit an anisotropic / full-noise one is warm-started from
warm_root() {
    local dir prefix
    dir="$WARM_DIR"; [ "$2" = "lastout" ] && dir="${WARM_DIR}_lastout"
    prefix="$(model_prefix "$1")"
    echo "$REPO_ROOT/results/$(results_subdir "$1")/$dir/${prefix}_$3/${prefix}_$3"
}
# results directory of a training variant: <run-dir> for full, <run-dir>_lastout
variant_dir()    { [ "$1" = "lastout" ] && echo "${RUN_DIR}_lastout" || echo "$RUN_DIR"; }
# PCA cache shared by every dimension of one (data set, variant): the PCA of the natural
# sequences costs the same whatever d is, so it is computed once before the fits start.
pca_cache_file() { echo "$REPO_ROOT/results/$(results_subdir "$1")/$(variant_dir "$2")/pca_cache.jld2"; }

STATUS_DIR=""   # set in main

# ---------------------------------------------------------------------------
# internal job runner: executed by xargs as  "$0" __job <spec>
#   spec = train:<dataset>:<variant>:<d>
#          analysis:<dataset>:<variant>:<task>[:<control>]
#   variant = full | lastout
# ---------------------------------------------------------------------------
run_job() {
    local spec="$1"
    local kind dataset variant rest
    IFS=':' read -r kind dataset variant rest <<< "$spec"
    local run_dir
    run_dir="$(variant_dir "$variant")"

    export OMP_NUM_THREADS="$THREADS_PER_JOB"
    export OPENBLAS_NUM_THREADS="$THREADS_PER_JOB"
    export MKL_NUM_THREADS="$THREADS_PER_JOB"
    export VECLIB_MAXIMUM_THREADS="$THREADS_PER_JOB"
    export JULIA_NUM_THREADS="$THREADS_PER_JOB"
    # keep matplotlib headless and thread safe in parallel jobs
    export MPLBACKEND="${MPLBACKEND:-Agg}"

    local sub prefix status_file start end rc
    sub="$(results_subdir "$dataset")"
    prefix="$(model_prefix "$dataset")"
    status_file="$STATUS_DIR/$(echo "$spec" | tr ':' '_')"
    start=$(date +%s)

    if [ "$kind" = "train" ]; then
        local d="$rest"
        local outdir="$REPO_ROOT/results/$sub/$run_dir/${prefix}_${d}"
        local output_root="$outdir/${prefix}_${d}"
        mkdir -p "$outdir"
        if [ "$RESUME" = "1" ]; then
            # finished = .done written as the last step of the training script; full runs
            # made before the .done marker existed count as finished when their last
            # output (the contact plot) exists and no checkpoint is left over
            if [ -f "${output_root}.done" ] || { [ "$variant" = "full" ] && [ -f "${output_root}.pars.jld2" ] && \
                    [ -f "${output_root}.contact.png" ] && [ ! -f "${output_root}.checkpoint.jld2" ]; }; then
                echo "[skip] $dataset $variant d=$d already trained"
                echo "SKIPPED $spec 0" > "$status_file"
                return 0
            fi
            if [ -f "${output_root}.checkpoint.jld2" ]; then
                # a fit that had already converged when it was killed is not continued:
                # resuming it would only repeat the optimization's last iteration
                local why rc_conv
                set +e
                why="$(julia_run --project="$REPO_ROOT" "$REPO_ROOT/scripts/checkpoint_converged.jl" \
                    "${output_root}.checkpoint.jld2" "$RESUME_TOL" 2>/dev/null)"
                rc_conv=$?
                set -e
                if [ "$rc_conv" -eq 0 ]; then
                    echo "[skip] $dataset $variant d=$d checkpoint already converged ($why)"
                    echo "SKIPPED $spec 0" > "$status_file"
                    return 0
                fi
                echo "[resume] $dataset $variant d=$d from ${output_root}.checkpoint.jld2 ($why)"
            fi
        else
            # a fresh run must not pick up the checkpoint of an earlier, killed run
            rm -f "${output_root}.checkpoint.jld2" "${output_root}.done"
        fi
        local extra_args=()
        [ "$MODEL" = "anisotropic" ] && extra_args=("$(warm_root "$dataset" "$variant" "$d")")
        echo "[start] train $dataset $variant d=$d  -> $outdir"
        set +e
        DE_PCA_CACHE="$(pca_cache_file "$dataset" "$variant")" \
        julia_run --project="$REPO_ROOT" "$REPO_ROOT/$(train_script "$dataset")" "$d" "$output_root" "$variant" \
            ${extra_args+"${extra_args[@]}"} > "$outdir/stdout.log" 2> "$outdir/stderr.log"
        rc=$?
        set -e
    else
        local task control logdir
        task="${rest%%:*}"
        control="${rest#*:}"
        [ "$control" = "$task" ] && control=""
        logdir="$REPO_ROOT/results/$sub/$run_dir/logs"
        mkdir -p "$logdir"
        local logbase="$logdir/${task}${control:+_$control}"
        echo "[start] $task $dataset $variant ${control:+($control)}"
        set +e
        if [ "$task" = "random_seq_analysis" ]; then
            julia_run --project="$REPO_ROOT" "$REPO_ROOT/bin/cli.jl" --run random_seq_analysis \
                --data "$dataset" --dir "$run_dir" --random_seq "$control" \
                > "$logbase.stdout.log" 2> "$logbase.stderr.log"
        elif [ "$task" = "plmdca" ]; then
            julia_run --project="$REPO_ROOT" "$REPO_ROOT/bin/cli.jl" --run plmdca \
                --data "$dataset" --dir "$run_dir" --gamma "$GAMMA" \
                > "$logbase.stdout.log" 2> "$logbase.stderr.log"
        else
            julia_run --project="$REPO_ROOT" "$REPO_ROOT/bin/cli.jl" --run "$task" \
                --data "$dataset" --dir "$run_dir" \
                > "$logbase.stdout.log" 2> "$logbase.stderr.log"
        fi
        rc=$?
        set -e
    fi

    end=$(date +%s)
    if [ "$rc" -eq 0 ]; then
        echo "OK $spec $((end - start))" > "$status_file"
        echo "[done ] $spec  ($((end - start))s)"
    else
        echo "FAILED $spec $((end - start))" > "$status_file"
        echo "[FAIL ] $spec  (exit $rc, $((end - start))s)" >&2
    fi
    return 0   # never abort the pool: failures are reported in the summary
}

if [ -n "$INTERNAL_SPEC" ]; then
    STATUS_DIR="${DE_STATUS_DIR:?internal error: DE_STATUS_DIR not set}"
    RUN_DIR="${DE_RUN_DIR:-$RUN_DIR}"
    GAMMA="${DE_GAMMA:-$GAMMA}"
    RESUME="${DE_RESUME:-$RESUME}"
    RESUME_TOL="${DE_RESUME_TOL:-$RESUME_TOL}"
    THREADS_PER_JOB="${DE_THREADS:-$THREADS_PER_JOB}"
    MODEL="${DE_MODEL:-$MODEL}"
    WARM_DIR="${DE_WARM_DIR:-$WARM_DIR}"
    run_job "$INTERNAL_SPEC"
    exit 0
fi

# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------
train_specs=()
analysis_specs=()
for ds in $DATASETS; do
    case "$ds" in dhfr|pse1) ;; *) echo "Unknown dataset: $ds" >&2; exit 2 ;; esac
    for variant in $VARIANTS; do
        for d in $DIMS; do train_specs+=("train:$ds:$variant:$d"); done
        for task in $ANALYSES; do
            # the lastout models only feed the random-sequence / trajectory analysis
            if [ "$variant" = "lastout" ]; then
                case " $LASTOUT_ANALYSES " in *" $task "*) ;; *) continue ;; esac
            fi
            if [ "$task" = "random_seq_analysis" ]; then
                for c in $CONTROLS; do analysis_specs+=("analysis:$ds:$variant:$task:$c"); done
            else
                analysis_specs+=("analysis:$ds:$variant:$task")
            fi
        done
    done
done

echo "DiffusionEvolution full run"
echo "  repository      : $REPO_ROOT"
echo "  julia           : $JULIA_BIN ${JULIA_EXTRA_ARGS[*]:-}"
echo "  model           : $MODEL$([ "$MODEL" = "anisotropic" ] && echo "   (warm start from results/{mdhfr,pse1}/$WARM_DIR[_lastout])")$([ "$MODEL" = "fullnoise" ] && echo "   (from scratch, M = gamma0 I)")"
echo "  results run dir : $RUN_DIR   (results/{mdhfr,pse1}/$RUN_DIR)"
echo "  variants        : $VARIANTS   (lastout -> results/{mdhfr,pse1}/${RUN_DIR}_lastout)"
echo "  data sets       : $DATASETS"
echo "  dimensions      : $DIMS"
echo "  stages          : $STAGES"
echo "  analyses        : $ANALYSES"
echo "  controls        : $CONTROLS"
echo "  cores detected  : $CORES"
echo "  training        : $TRAIN_JOBS jobs x $THREADS_PER_JOB threads"
echo "  analysis        : $ANALYSIS_JOBS jobs x $THREADS_PER_JOB threads"
echo "  training jobs   : ${#train_specs[@]}"
echo "  analysis jobs   : ${#analysis_specs[@]}"
echo

if [ "$LIST_ONLY" = "1" ]; then
    printf '%s\n' "${train_specs[@]}" "${analysis_specs[@]}"
    exit 0
fi

# sanity: the data files the pipeline reads
missing=0
need_files=""
for ds in $DATASETS; do
    if [ "$ds" = "dhfr" ]; then
        need_files="$need_files data/dhfr/mDHFR_clean.fasta data/dhfr/mDHFR.fasta data/dhfr/contact_map.npy"
        need_files="$need_files data/dhfr/Round1_Q15_C10_aa.aln data/dhfr/Round5_Q15_C10_aa.aln"
        need_files="$need_files data/dhfr/Gen15_aa.aln"
    else
        need_files="$need_files data/pse1/PSE1_clean.fasta data/pse1/PSE1.fas data/pse1/contact_map.jld2"
        need_files="$need_files data/pse1/Rnd10.fas data/pse1/Rnd20_init.fas"
    fi
done
for f in $need_files; do
    if [ ! -f "$REPO_ROOT/$f" ]; then echo "ERROR: missing input file: $f" >&2; missing=1; fi
done
if [ "$missing" = "1" ]; then
    echo "Install the data/ directory first (see DiffusionEvolution_reproduction_guide.md)." >&2
    exit 1
fi

# anisotropic fits need the isotropic fit they are warm-started from
if [ "$MODEL" = "anisotropic" ]; then
    case " $STAGES " in
        *" train "*)
            missing_warm=()
            for spec in "${train_specs[@]}"; do
                IFS=':' read -r _k ds variant d <<< "$spec"
                wr="$(warm_root "$ds" "$variant" "$d")"
                [ -f "${wr}.pars.jld2" ] && [ -f "${wr}.settings.jld2" ] || missing_warm+=("${wr#"$REPO_ROOT/"}")
            done
            if [ "${#missing_warm[@]}" -gt 0 ]; then
                echo "ERROR: --model $MODEL: missing warm starts:" >&2
                printf '  %s\n' "${missing_warm[@]}" >&2
                exit 1
            fi
            ;;
    esac
fi

# Guard against overwriting trained models by accident (e.g. forgetting --resume): a
# fresh training of a model that is already trained, or has a checkpoint of a killed run,
# needs an explicit --delete.
case " $STAGES " in
    *" train "*)
        if [ "$RESUME" = "0" ] && [ "$DELETE" = "0" ]; then
            existing=()
            for spec in "${train_specs[@]}"; do
                IFS=':' read -r _k ds variant d <<< "$spec"
                prefix="$(model_prefix "$ds")"
                output_root="$REPO_ROOT/results/$(results_subdir "$ds")/$(variant_dir "$variant")/${prefix}_${d}/${prefix}_${d}"
                found=""
                for ext in pars.jld2 done checkpoint.jld2; do
                    [ -f "${output_root}.$ext" ] && found="$found .$ext"
                done
                [ -n "$found" ] && existing+=("${output_root#"$REPO_ROOT/"}  ($found )")
            done
            if [ "${#existing[@]}" -gt 0 ]; then
                {
                    echo "WARNING: ${#existing[@]} of the ${#train_specs[@]} models to train already exist and would be overwritten:"
                    printf '  %s\n' "${existing[@]}"
                    echo
                    echo "Nothing was run. Re-run with"
                    echo "  --resume   to skip the finished models and continue the killed ones, or"
                    echo "  --delete   to retrain them from scratch, overwriting the existing models."
                } >&2
                exit 1
            fi
        fi
        ;;
esac

if [ "$DRY_RUN" = "1" ]; then
    echo "[dry run] would run, in this order:"
    case " $STAGES " in *" train "*) printf '  %s\n' "${train_specs[@]}" ;; esac
    case " $STAGES " in *" analysis "*) printf '  %s\n' "${analysis_specs[@]}" ;; esac
    exit 0
fi

setup_shim

RUN_LOG="$REPO_ROOT/results/$RUN_DIR.log"
mkdir -p "$REPO_ROOT/results"
STATUS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/de_status.XXXXXX")"
export DE_STATUS_DIR="$STATUS_DIR" DE_RUN_DIR="$RUN_DIR" DE_GAMMA="$GAMMA" \
       DE_RESUME="$RESUME" DE_RESUME_TOL="$RESUME_TOL" DE_THREADS="$THREADS_PER_JOB" \
       DE_MODEL="$MODEL" DE_WARM_DIR="$WARM_DIR"

# Precompile once, serially: parallel first-use would race on the compile cache.
echo "Instantiating and precompiling the Julia environment ..." | tee -a "$RUN_LOG"
julia_run --project="$REPO_ROOT" -e 'using Pkg; Pkg.instantiate(); using DiffusionEvolution; println("DiffusionEvolution loaded.")' 2>&1 | tee -a "$RUN_LOG"

run_pool() {
    local njobs="$1"; shift
    [ "$#" -eq 0 ] && return 0
    if ! printf '%s\n' "$@" | xargs -P "$njobs" -I{} "$SCRIPT_PATH" __job {} 2>&1 | tee -a "$RUN_LOG"; then
        echo "[warn] the job pool returned a non-zero status; see the summary below" | tee -a "$RUN_LOG"
    fi
}

STARTED_AT=$(date +%s)
PCA_CACHES=()
case " $STAGES " in
    *" train "*)
        if [ "$USE_PCA_CACHE" = "1" ]; then
            # one PCA per (data set, variant), at the largest dimension of the run; every
            # fit with d <= d_max reads it (a stale or too small cache is ignored by the
            # training script, which then computes the PCA itself)
            d_max=0
            for d in $DIMS; do [ "$d" -gt "$d_max" ] && d_max="$d"; done
            echo "=== stage: PCA cache, d_max=$d_max ($(date)) ===" | tee -a "$RUN_LOG"
            for ds in $DATASETS; do
                for variant in $VARIANTS; do
                    cache="$(pca_cache_file "$ds" "$variant")"
                    PCA_CACHES+=("$cache")
                    if [ "$RESUME" = "1" ] && [ -f "$cache" ]; then
                        echo "[skip] PCA cache $cache exists" | tee -a "$RUN_LOG"
                        continue
                    fi
                    mkdir -p "$(dirname "$cache")"
                    if ! julia_run --project="$REPO_ROOT" "$REPO_ROOT/scripts/build_pca_cache.jl" \
                            "$ds" "$variant" "$d_max" "$cache" 2>&1 | tee -a "$RUN_LOG"; then
                        echo "[warn] could not build $cache; the fits will compute the PCA themselves" | tee -a "$RUN_LOG"
                    fi
                done
            done
        fi
        echo "=== stage: training ($(date)) ===" | tee -a "$RUN_LOG"
        run_pool "$TRAIN_JOBS" "${train_specs[@]}"
        if [ "$KEEP_PCA_CACHE" != "1" ] && [ "${#PCA_CACHES[@]}" -gt 0 ]; then
            rm -f "${PCA_CACHES[@]}"
        fi
        ;;
esac

# The analyses read the .pars.jld2 / .scores.*.tsv of the trained models, so they
# only start once every training has finished.
case " $STAGES " in
    *" analysis "*)
        echo "=== stage: analyses ($(date)) ===" | tee -a "$RUN_LOG"
        run_pool "$ANALYSIS_JOBS" "${analysis_specs[@]}"
        ;;
esac

# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
TOTAL=$(( $(date +%s) - STARTED_AT ))
n_ok=0; n_fail=0; n_skip=0
failed=()
for f in "$STATUS_DIR"/*; do
    [ -e "$f" ] || continue
    read -r state spec _secs < "$f"
    case "$state" in
        OK)      n_ok=$((n_ok + 1)) ;;
        SKIPPED) n_skip=$((n_skip + 1)) ;;
        FAILED)  n_fail=$((n_fail + 1)); failed+=("$spec") ;;
    esac
done

{
    echo
    echo "=== summary ($(date)) ==="
    printf 'elapsed: %02dh%02dm%02ds\n' $((TOTAL/3600)) $(((TOTAL%3600)/60)) $((TOTAL%60))
    echo "ok: $n_ok   skipped: $n_skip   failed: $n_fail"
    if [ "$n_fail" -gt 0 ]; then
        echo "failed jobs:"
        printf '  %s\n' "${failed[@]}"
        echo "see the stderr.log of each job under results/{mdhfr,pse1}/$RUN_DIR[_lastout]/"
    fi
    echo "results in: results/{mdhfr,pse1}/$RUN_DIR/"
    case " $VARIANTS " in *" lastout "*) echo "            results/{mdhfr,pse1}/${RUN_DIR}_lastout/" ;; esac
    echo "run log   : $RUN_LOG"
} | tee -a "$RUN_LOG"

rm -rf "$STATUS_DIR"
[ "$n_fail" -eq 0 ] || exit 1
