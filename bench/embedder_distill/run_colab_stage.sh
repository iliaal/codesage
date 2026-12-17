#!/usr/bin/env bash
# Launch (or attach to) a Step 3 Colab GPU stage with:
#   - G4 -> H100 -> A100 -> L4 fallback
#   - Detached background execution inside the Colab VM
#   - Short snapshot polling (`timeout 45 colab exec` every 30s) so long-lived
#     Colab websockets never hang or drop the GPU job
#   - Private HF token provisioning (never printed)
#   - Guaranteed Colab runtime teardown on exit
#
# Usage:
#   bash bench/embedder_distill/run_colab_stage.sh stage1 [--phase all|resume_1bc|qgen|embed_mine|rerank_score]
#   bash bench/embedder_distill/run_colab_stage.sh stage2 [--arm all|12l|6l]
#   bash bench/embedder_distill/run_colab_stage.sh attach <SESSION_NAME>

set -euo pipefail

if [[ $# -lt 1 ]]; then
	echo "Usage: $0 <stage1|stage2|attach> [args...]" >&2
	exit 2
fi

STAGE="$1"
shift
EXTRA_ARGS=("$@")

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DISTILL_DIR="${REPO_ROOT}/bench/embedder_distill"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"

SESSION=""

cleanup() {
	local rc=$?
	echo "" >&2
	echo "[colab-wrapper] Cleaning up Colab runtimes (exit code=${rc})..." >&2
	colab --auth=adc stop --all >/dev/null 2>&1 || true
	colab --auth=adc usage >&2 || true
	exit "$rc"
}
trap cleanup EXIT INT TERM

if [[ "$STAGE" == "attach" ]]; then
	if [[ ${#EXTRA_ARGS[@]} -lt 1 ]]; then
		echo "Usage: $0 attach <SESSION_NAME>" >&2
		exit 2
	fi
	SESSION="${EXTRA_ARGS[0]}"
	echo "[colab-wrapper] Attaching to live Colab session=${SESSION}" >&2
else
	if [[ ! -f "$HF_TOKEN_FILE" ]]; then
		echo "Missing HF token file at $HF_TOKEN_FILE" >&2
		exit 1
	fi

	case "$STAGE" in
	stage1)
		TARGET_SCRIPT="/content/step3_code/colab/01_generate_and_score.py"
		BASE_SESSION="step3-s1-$(date +%H%M%S)"
		;;
	stage2)
		TARGET_SCRIPT="/content/step3_code/colab/02_distill_and_export.py"
		BASE_SESSION="step3-s2-$(date +%H%M%S)"
		;;
	stage1c_and_2)
		TARGET_SCRIPT="__CHAIN_1C_AND_2__"
		BASE_SESSION="step3-s1c2-$(date +%H%M%S)"
		;;
	*)
		echo "Unknown stage: $STAGE (expected stage1, stage2, stage1c_and_2, or attach)" >&2
		exit 2
		;;
	esac

	GPU_LIST="${COLAB_GPUS:-G4 H100 A100 L4}"
	SELECTED_GPU=""
	for round in 1 2; do
		cur_list="$GPU_LIST"
		if [[ "$round" -eq 2 && -z "${COLAB_GPUS:-}" ]]; then
			cur_list="A100 L4"
		fi
		for gpu in $cur_list; do
			local_retries=0
			if [[ "$gpu" == "L4" ]]; then
				local_retries=3
			fi
			cand_session="${BASE_SESSION}-${gpu}"
			echo "[colab-wrapper] Round ${round}: trying GPU=${gpu} (session=${cand_session})..." >&2
			if COLAB_CLI_ASSIGN_RETRIES="${local_retries}" colab --auth=adc new -s "${cand_session}" --gpu "$gpu"; then
				SELECTED_GPU="$gpu"
				SESSION="${cand_session}"
				break 2
			fi
			echo "[colab-wrapper] GPU=${gpu} unavailable, falling back..." >&2
			colab --auth=adc stop --all >/dev/null 2>&1 || true
			sleep 1
		done
		sleep 5
	done

	if [[ -z "$SELECTED_GPU" ]]; then
		echo "[colab-wrapper] Failed to acquire any GPU from: $GPU_LIST" >&2
		exit 1
	fi

	echo "[colab-wrapper] Acquired GPU=${SELECTED_GPU} on session=${SESSION}" >&2

	timeout 60 colab --auth=adc exec -s "$SESSION" --timeout 45 <<'PY'
import pathlib, torch
pathlib.Path("/content/step3_code/colab").mkdir(parents=True, exist_ok=True)
pathlib.Path("/content/step3").mkdir(parents=True, exist_ok=True)
print("Remote GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB", flush=True)
PY

	colab --auth=adc upload -s "$SESSION" "$HF_TOKEN_FILE" /content/.hf_token
	colab --auth=adc upload -s "$SESSION" "${DISTILL_DIR}/export_jina_onnx.py" /content/step3_code/export_jina_onnx.py
	colab --auth=adc upload -s "$SESSION" "${DISTILL_DIR}/colab/01_generate_and_score.py" /content/step3_code/colab/01_generate_and_score.py
	colab --auth=adc upload -s "$SESSION" "${DISTILL_DIR}/colab/02_distill_and_export.py" /content/step3_code/colab/02_distill_and_export.py

	ARGS_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})"

	timeout 60 colab --auth=adc exec -s "$SESSION" --timeout 45 <<PY
import json, os, pathlib, shlex, subprocess, sys

tok_src = pathlib.Path("/content/.hf_token")
tok_dst = pathlib.Path.home() / ".cache" / "huggingface" / "token"
tok_dst.parent.mkdir(parents=True, exist_ok=True)
token_val = tok_src.read_text(encoding="utf-8").strip()
tok_dst.write_text(token_val, encoding="utf-8")
tok_dst.chmod(0o600)
tok_src.unlink(missing_ok=True)

log_path = pathlib.Path("/content/step3/worker.log")
rc_path = pathlib.Path("/content/step3/worker.rc")
pid_path = pathlib.Path("/content/step3/worker.pid")
for p in (log_path, rc_path, pid_path):
    p.unlink(missing_ok=True)

target = "${TARGET_SCRIPT}"
extra = json.loads(${ARGS_JSON@Q})
if target == "__CHAIN_1C_AND_2__":
    cmd1 = [sys.executable, "-u", "/content/step3_code/colab/01_generate_and_score.py", "--phase", "rerank_score"]
    cmd2 = [sys.executable, "-u", "/content/step3_code/colab/02_distill_and_export.py", "--arm", "all"] + extra
    shell_cmd = (
        " ".join(shlex.quote(c) for c in cmd1)
        + f" >> {shlex.quote(str(log_path))} 2>&1 && "
        + " ".join(shlex.quote(c) for c in cmd2)
        + f" >> {shlex.quote(str(log_path))} 2>&1; echo \$? > {shlex.quote(str(rc_path))}"
    )
    cmd = cmd1 + ["&&"] + cmd2
else:
    cmd = [sys.executable, "-u", target] + extra
    shell_cmd = (
        " ".join(shlex.quote(c) for c in cmd)
        + f" >> {shlex.quote(str(log_path))} 2>&1; echo \$? > {shlex.quote(str(rc_path))}"
    )
env = dict(os.environ)
env["HF_TOKEN"] = token_val
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(
    ["bash", "-c", shell_cmd],
    env=env,
    start_new_session=True,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
pid_path.write_text(str(proc.pid), encoding="utf-8")
print(f"[colab-wrapper] Launched detached worker pid={proc.pid}: {cmd}", flush=True)
PY
fi

# Instant snapshot polling every 30s (no long-lived websockets!).
OFFSET=0
CONSEC_ERRORS=0
while true; do
	POLL_OUT=""
	if POLL_OUT="$(
		timeout 45 colab --auth=adc exec -s "$SESSION" --timeout 30 <<PY
import pathlib

log_path = pathlib.Path("/content/step3/worker.log")
rc_path = pathlib.Path("/content/step3/worker.rc")
offset = ${OFFSET}
if log_path.is_file():
    size = log_path.stat().st_size
    if size > offset:
        # Cap per-poll chunk at 256 KiB to keep single exec replies fast.
        read_len = min(size - offset, 262144)
        with log_path.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read(read_len)
        offset += len(chunk)
        print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
done_rc = rc_path.read_text(encoding="utf-8").strip() if rc_path.is_file() else "-1"
print(f"\n__COLAB_STATE__ OFFSET={offset} DONE={done_rc}", flush=True)
PY
	)"; then
		CONSEC_ERRORS=0
		printf '%s\n' "$POLL_OUT" | grep -v '^__COLAB_STATE__' || true
		STATE_LINE="$(printf '%s\n' "$POLL_OUT" | grep '^__COLAB_STATE__' | tail -n 1 || true)"
		if [[ -n "$STATE_LINE" ]]; then
			NEW_OFFSET="$(printf '%s\n' "$STATE_LINE" | sed -n 's/.*OFFSET=\([0-9]*\).*/\1/p')"
			DONE_RC="$(printf '%s\n' "$STATE_LINE" | sed -n 's/.*DONE=\([-0-9]*\).*/\1/p')"
			if [[ -n "$NEW_OFFSET" ]]; then
				OFFSET="$NEW_OFFSET"
			fi
			if [[ -n "$DONE_RC" && "$DONE_RC" != "-1" ]]; then
				echo "[colab-wrapper] Remote worker exited with rc=${DONE_RC}" >&2
				exit "$DONE_RC"
			fi
		fi
		sleep 30
	else
		CONSEC_ERRORS=$((CONSEC_ERRORS + 1))
		echo "[colab-wrapper] Poll glitch (${CONSEC_ERRORS}/10); retrying in 20s..." >&2
		if [[ "$CONSEC_ERRORS" -ge 10 ]]; then
			echo "[colab-wrapper] Lost Colab session after 10 consecutive poll failures." >&2
			exit 1
		fi
		sleep 20
	fi
done
