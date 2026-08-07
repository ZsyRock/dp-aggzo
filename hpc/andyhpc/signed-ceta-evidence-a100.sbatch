#!/usr/bin/env bash
#SBATCH --job-name=dpzo-signed-ceta-evidence
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64000M
#SBATCH --time=1-12:00:00
#SBATCH --signal=B:USR1@7200
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?immutable source snapshot is required}"
: "${DPAGGZO_ENV:?pinned environment is required}"
: "${OUTPUT_ROOT:?output root is required}"
: "${DPAGGZO_RUN_ID:?run id is required}"
: "${DPAGGZO_RESUME:?resume flag is required}"

SITE=$DPAGGZO_REPO/hpc/andyhpc
MANIFEST=$SITE/signed-ceta-evidence-manifest.py
GATE=$SITE/signed-ceta-evidence-gate.py
RUNNER=$SITE/signed-ceta-evidence-run-lane.sh
module purge
# shellcheck source=env.sh
source "$SITE/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-6}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export DPAGGZO_SUBMISSION_MANIFEST=$OUTPUT_ROOT/submission_manifest.json

"$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --verify-existing
"$PYTHON_BIN" "$SITE/verify_paper_assets.py"

manifest_get() {
    "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --get "$1"
}
LANE_CONCURRENCY=$(manifest_get execution.lane_concurrency)
LANE_CPUS=$(manifest_get execution.cpus_per_task)
LANE_MEMORY_MIB=$(manifest_get execution.memory_per_task_mib)
EXPECTED_GPU_TYPE=$(manifest_get execution.gpu_type)
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
if ((${#GPU_NAMES[@]} != LANE_CONCURRENCY)); then
    echo "expected $LANE_CONCURRENCY allocated GPUs; found ${#GPU_NAMES[@]}" >&2
    exit 2
fi
for name in "${GPU_NAMES[@]}"; do
    [[ "${name^^}" == *"${EXPECTED_GPU_TYPE^^}"* ]] || {
        echo "expected $LANE_CONCURRENCY $EXPECTED_GPU_TYPE GPUs; found ${GPU_NAMES[*]}" >&2
        exit 2
    }
done

ATTEMPTS=$OUTPUT_ROOT/attempts
install -d -m 700 "$ATTEMPTS"
ATTEMPT=$ATTEMPTS/${SLURM_JOB_ID:?}
mkdir -m 700 "$ATTEMPT"
export TMPDIR=$ATTEMPT/tmp
install -d -m 700 "$TMPDIR"
nvidia-smi >"$ATTEMPT/nvidia-smi.txt"
chmod 600 "$ATTEMPT/nvidia-smi.txt"

export DPAGGZO_SHARED_STOP_MARKER=$ATTEMPT/STOP_REQUESTED
publish_stop() {
    local reason=${1:-unknown}
    if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'utc=%s reason=%s job=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$reason" "$SLURM_JOB_ID" \
            >"$DPAGGZO_SHARED_STOP_MARKER/request.txt"
        chmod 600 "$DPAGGZO_SHARED_STOP_MARKER/request.txt"
    fi
}
trap 'publish_stop USR1' USR1
trap 'publish_stop TERM' TERM
trap 'publish_stop INT' INT

export DPAGGZO_SOURCE_COMMIT DPAGGZO_SOURCE_HASH
DPAGGZO_SOURCE_COMMIT=$(manifest_get repository.commit)
DPAGGZO_SOURCE_HASH=$(manifest_get repository.checkout_tree_sha256)
export SIGNED_CETA_EVIDENCE_CANDIDATE_MULTIPLIERS
SIGNED_CETA_EVIDENCE_CANDIDATE_MULTIPLIERS=$( \
    manifest_get design.C_candidate_multipliers | tr -d '[] ' \
)
EXPANSION_SCRIPT=$(manifest_get design.expansion_analysis.script)
EXPANSION_WINDOW_MULTIPLIERS=$(
    manifest_get design.expansion_analysis.observation_window_multipliers |
        tr -d '[] '
)
EXPANSION_NOISE_FRACTIONS=$(
    manifest_get design.expansion_analysis.noise_fractions | tr -d '[] '
)
EXPANSION_ACTION_FACTOR=$(
    manifest_get design.expansion_analysis.action_factor
)
EXPANSION_RELEASE_REPEATS=$(
    manifest_get design.expansion_analysis.release_repeats
)
EXPANSION_SEED=$(manifest_get seeds.oracle_seed)
record_stage() {
    "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --record-stage "$1" \
        --stage-status "$2" --stage-detail "$3"
}
stage_status() {
    local path=$OUTPUT_ROOT/$(manifest_get "stages.$1.relative_dir")/STAGE_STATUS.json
    if [[ -f "$path" ]]; then
        "$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$path"
    else
        printf 'pending\n'
    fi
}
json_passed() {
    "$PYTHON_BIN" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "$1"
}
record_progress() {
    "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --progress
    chmod -R go-rwx "$OUTPUT_ROOT"
}
stop_if_requested() {
    if [[ -d "$DPAGGZO_SHARED_STOP_MARKER" ]]; then
        record_progress
        exit 75
    fi
}

run_lane() {
    local lane_index=$1 phase=$2 label lane_resume
    local relative mode initial_c initial_eta steps snapshots
    relative=$(manifest_get "lanes.$lane_index.run_relative_dir")
    mode=$(manifest_get "lanes.$lane_index.mode")
    initial_c=$(manifest_get "lanes.$lane_index.initial_C")
    initial_eta=$(manifest_get "lanes.$lane_index.initial_eta")
    steps=$(manifest_get "lanes.$lane_index.steps")
    snapshots=$(manifest_get "lanes.$lane_index.state_steps" | tr -d '[] ')
    label=$(manifest_get "lanes.$lane_index.name")
    local root=$OUTPUT_ROOT/$relative
    if [[ "$DPAGGZO_RESUME" == 1 && -f "$root/LANE_COMPLETE" ]]; then
        printf 'already complete; skipping lane %s\n' "$label"
        return 0
    fi
    lane_resume=$(lane_resume_mode "$root")
    install -d -m 700 "$root" "$root/attempts/$SLURM_JOB_ID"
    srun --exact --exclusive --kill-on-bad-exit=0 \
        --nodes=1 --ntasks=1 --cpus-per-task="$LANE_CPUS" --gpus-per-task=1 \
        --gpu-bind=single:1 --mem="${LANE_MEMORY_MIB}M" --unbuffered \
        --output="$ATTEMPT/${label}.stdout.log" \
        --error="$ATTEMPT/${label}.stderr.log" \
        env DPAGGZO_TRAJECTORY_ID="$relative" DPAGGZO_RESUME="$lane_resume" \
        bash "$RUNNER" "$root" "$phase" "$mode" "$initial_c" \
        "$initial_eta" "$steps" "$snapshots" \
        "$(manifest_get "lanes.$lane_index.seeds.train_seed")" \
        "$(manifest_get "lanes.$lane_index.seeds.direction_seed")" \
        "$(manifest_get "lanes.$lane_index.seeds.sampler_seed")" \
        "$(manifest_get "lanes.$lane_index.seeds.dp_noise_seed")" \
        "$(manifest_get "lanes.$lane_index.seeds.oracle_seed")"
}

lane_resume_mode() {
    local root=$1 unexpected
    if [[ "$DPAGGZO_RESUME" == 0 || ! -e "$root" ]]; then
        printf '0\n'
        return
    fi
    if [[ -e "$root/LANE_COMPLETE" || -e "$root/final_metrics.json" || \
          -e "$root/model_output" || -e "$root/signed_oracle_output" ]]; then
        printf '1\n'
        return
    fi
    # A prior batch attempt may have created only its bookkeeping directory
    # before Slurm stopped.  That lane has never started and is safe to launch
    # fresh.  Any other artifact is ambiguous and therefore fails closed.
    unexpected=$(find "$root" -mindepth 1 -maxdepth 1 ! -name attempts -print -quit)
    if [[ -n "$unexpected" ]]; then
        echo "ambiguous unstarted lane artifact: $unexpected" >&2
        return 2
    fi
    printf '0\n'
}

wait_for_lane() {
    local pid=$1 lane_rc
    while true; do
        wait "$pid"
        lane_rc=$?
        # A trapped batch-shell signal interrupts `wait` even though the
        # background srun is still alive.  Keep waiting so every step is
        # reaped after the shared stop marker reaches its trainer.
        if kill -0 "$pid" 2>/dev/null; then
            continue
        fi
        return "$lane_rc"
    done
}

run_lane_group() {
    local phase=$1 start=$2
    local end=$((start + 4)) wave_start wave_end index
    for ((wave_start = start; wave_start < end; wave_start += LANE_CONCURRENCY)); do
        stop_if_requested
        wave_end=$((wave_start + LANE_CONCURRENCY))
        ((wave_end <= end)) || wave_end=$end
        local -a pids=()
        for ((index = wave_start; index < wave_end; index++)); do
            run_lane "$index" "$phase" &
            pids+=("$!")
        done
        local rc=0 pid lane_rc
        set +e
        for pid in "${pids[@]}"; do
            wait_for_lane "$pid"
            lane_rc=$?
            ((lane_rc == 0)) || rc=$lane_rc
        done
        set -e
        stop_if_requested
        if ((rc != 0)); then
            record_progress
            echo "$phase lane wave failed with exit code $rc" >&2
            exit "$rc"
        fi
    done
}

offline_replay_complete() {
    local replay_dir=$1
    [[ -s "$replay_dir/analysis_summary.json" ]] || return 1
    [[ -s "$replay_dir/per_step.csv" ]] || return 1
    "$PYTHON_BIN" -c \
        'import csv,json,sys
with open(sys.argv[1], encoding="utf-8") as stream:
    payload = json.load(stream)
with open(sys.argv[2], encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
assert isinstance(payload, dict) and isinstance(payload.get("rows"), list)
assert len(rows) == len(payload["rows"])' \
        "$replay_dir/analysis_summary.json" "$replay_dir/per_step.csv"
}

analyze_all_signed_snapshots() {
    local lane_parent=$1 output=$2
    [[ -f "$output/analysis_summary.json" ]] && return 0
    if [[ -e "$output" ]]; then
        local quarantine=$ATTEMPT/incomplete-$(basename -- "$output")
        [[ ! -e "$quarantine" ]] || {
            echo "incomplete-analysis quarantine already exists: $quarantine" >&2
            return 1
        }
        mv -- "$output" "$quarantine"
    fi
    local -a states=()
    local directory
    while IFS= read -r directory; do
        [[ -f "$directory/COMPLETE" ]] && states+=("$directory")
    done < <(
        find "$lane_parent" -type d -name 'state-step-*-signed-*' -print | sort
    )
    ((${#states[@]} > 0)) || { echo "no complete Signed snapshots" >&2; return 1; }
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" scripts/analyze_signed_oracle_feasibility.py \
            "${states[@]}" --output-dir "$output" --plots
    )
}

expansion_analysis_complete() {
    local root=$1
    [[ -s "$root/analysis/aggregate.json" ]] || return 1
    [[ -s "$root/analysis/per_state.jsonl" ]] || return 1
    "$PYTHON_BIN" -c \
        'import json,sys
with open(sys.argv[1], encoding="utf-8") as stream:
    payload = json.load(stream)
assert isinstance(payload, dict)
with open(sys.argv[2], encoding="utf-8") as stream:
    assert any(line.strip() for line in stream)' \
        "$root/analysis/aggregate.json" "$root/analysis/per_state.jsonl"
}

analyze_signed_ceta_expansion() {
    local lane_root=$1 root=$2 quarantine
    expansion_analysis_complete "$root" && return 0
    if [[ -e "$root" ]]; then
        quarantine=$ATTEMPT/incomplete-signed-ceta-expansion
        [[ ! -e "$quarantine" ]] || {
            echo "incomplete expansion-analysis quarantine exists: $quarantine" >&2
            return 1
        }
        mv -- "$root" "$quarantine"
    fi
    install -d -m 700 "$root"
    [[ -f "$DPAGGZO_REPO/$EXPANSION_SCRIPT" ]] || {
        echo "missing expansion analyzer: $DPAGGZO_REPO/$EXPANSION_SCRIPT" >&2
        return 1
    }
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" "$EXPANSION_SCRIPT" \
            --run-root "$lane_root" \
            --output-dir "$root/analysis" \
            --observation-window-multipliers \
                "$EXPANSION_WINDOW_MULTIPLIERS" \
            --noise-fractions "$EXPANSION_NOISE_FRACTIONS" \
            --action-factor "$EXPANSION_ACTION_FACTOR" \
            --release-repeats "$EXPANSION_RELEASE_REPEATS" \
            --seed "$EXPANSION_SEED" \
            >"$root/stdout.log" 2>"$root/stderr.log"
    )
    expansion_analysis_complete "$root"
}

# Stage 0: deterministic CPU replay of the already-completed pilot.  This
# catches source/selector drift before any new model is loaded.
OFFLINE=$OUTPUT_ROOT/$(manifest_get stages.0.relative_dir)
if [[ "$(stage_status 0)" == pending ]]; then
    install -d -m 700 "$OFFLINE"
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" -m pytest -q \
            tests/test_oracle_ceta_controller.py \
            tests/test_replay_oracle_ceta_policy.py \
            tests/test_signed_ceta_evidence_hpc.py \
            >"$OFFLINE/pytest.log" 2>&1
        if offline_replay_complete "$OFFLINE/replay"; then
            printf 'reusing complete pending-stage replay at %s\n' \
                "$OFFLINE/replay" >"$OFFLINE/replay.stdout.json"
        else
            "$PYTHON_BIN" scripts/replay_oracle_ceta_policy.py \
                --run-root "$(manifest_get provenance.offline_replay.path)" \
                --output-dir "$OFFLINE/replay" \
                >"$OFFLINE/replay.stdout.json"
        fi
    )
    "$PYTHON_BIN" "$GATE" --stage offline_replay \
        --input "$OFFLINE/replay/analysis_summary.json" \
        --output "$OFFLINE/GATE.json"
    if json_passed "$OFFLINE/GATE.json"; then
        record_stage offline_replay passed replay_and_unit_tests_passed
    else
        record_stage offline_replay failed deterministic_replay_gate_failed
    fi
fi
stop_if_requested
if [[ "$(stage_status 0)" != passed ]]; then
    [[ "$(stage_status 1)" != pending ]] || \
        record_stage frozen_oracle_gold blocked offline_replay_gate_failed
    [[ "$(stage_status 2)" != pending ]] || \
        record_stage corrected_raw_live blocked offline_replay_gate_failed
    [[ "$(stage_status 3)" != pending ]] || \
        record_stage online_signed blocked offline_replay_gate_failed
    record_progress
    "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --finalize
    chmod -R go-rwx "$OUTPUT_ROOT"
    echo "offline replay gate failed; GPU stages were blocked and recorded" >&2
    exit 0
fi

# Stage 1: four 2x2-factorial initial controls.  Every fixed trajectory saves
# exact frozen empirical-loss surfaces plus raw/noiseless/noisy estimators.
GOLD=$OUTPUT_ROOT/$(manifest_get stages.1.relative_dir)
if [[ "$(stage_status 1)" == pending ]]; then
    run_lane_group gold 0
    analyze_all_signed_snapshots "$GOLD/lanes" "$GOLD/aggregate_analysis"
    EXPANSION=$GOLD/signed-ceta-expansion
    analyze_signed_ceta_expansion "$GOLD/lanes" "$EXPANSION"
    "$PYTHON_BIN" "$GATE" --stage frozen_oracle_gold \
        --input "$GOLD/aggregate_analysis/analysis_summary.json" \
        --expansion-input "$EXPANSION/analysis/aggregate.json" \
        --manifest "$OUTPUT_ROOT/submission_manifest.json" \
        --output "$GOLD/GATE.json"
    if json_passed "$GOLD/GATE.json"; then
        record_stage frozen_oracle_gold passed gates_A_B_C_passed
    else
        record_stage frozen_oracle_gold failed gates_A_B_or_C_failed
    fi
fi

# Stage 2 is intentionally conditional.  A failed scientific Gate B is not
# repaired by running a longer closed-loop trajectory with the same surrogate.
LIVE=$OUTPUT_ROOT/$(manifest_get stages.2.relative_dir)
if [[ "$(stage_status 1)" == passed ]]; then
    if [[ "$(stage_status 2)" == pending ]]; then
        run_lane_group live 4
        ANALYSIS=$LIVE/trajectory_analysis
        if [[ ! -f "$ANALYSIS/analysis_summary.json" ]]; then
            if [[ -e "$ANALYSIS" ]]; then
                QUARANTINE=$ATTEMPT/incomplete-live-trajectory-analysis
                [[ ! -e "$QUARANTINE" ]] || {
                    echo "live-analysis quarantine already exists" >&2
                    exit 1
                }
                mv -- "$ANALYSIS" "$QUARANTINE"
            fi
            (
                cd "$DPAGGZO_REPO"
                "$PYTHON_BIN" scripts/analyze_oracle_ceta.py \
                    --fixed-run "$LIVE/lanes/fixed" \
                    --adaptive-run "$LIVE/lanes/joint" \
                    --c-only-run "$LIVE/lanes/c_only" \
                    --eta-only-run "$LIVE/lanes/eta_only" \
                    --output-dir "$ANALYSIS" --plots
            )
        fi
        analyze_all_signed_snapshots "$LIVE/lanes" "$LIVE/signed_analysis"
        "$PYTHON_BIN" "$GATE" --stage corrected_raw_live \
            --input "$ANALYSIS/analysis_summary.json" \
            --events "$LIVE/lanes/joint/model_output/privacy_events.jsonl" \
            --manifest "$OUTPUT_ROOT/submission_manifest.json" \
            --output "$LIVE/GATE.json"
        if json_passed "$LIVE/GATE.json"; then
            record_stage corrected_raw_live passed live_paired_gate_passed
        else
            record_stage corrected_raw_live failed live_paired_gate_failed
        fi
    fi
elif [[ "$(stage_status 2)" == pending ]]; then
    install -d -m 700 "$LIVE"
    record_stage corrected_raw_live blocked frozen_oracle_gold_gate_failed
fi

# The authoritative plan explicitly forbids a noisy release-only online lane
# in this source snapshot.  This marker prevents a missing lane from being
# misread as an accidental omission.
ONLINE=$OUTPUT_ROOT/$(manifest_get stages.3.relative_dir)
if [[ "$(stage_status 3)" == pending ]]; then
    install -d -m 700 "$ONLINE"
    record_stage online_signed blocked \
        blocked_by_preregistered_gate_and_not_implemented
fi

record_progress
"$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --finalize
trap - USR1 TERM INT
chmod -R go-rwx "$OUTPUT_ROOT"
printf 'Signed C/eta evidence allocation completed: %s\n' "$OUTPUT_ROOT"
