"""Evaluate a SmolVLA checkpoint on one RB-Y1 task in Isaac Sim, in the oracle's environment.

  ./vla_lab/eval_smolvla.sh --policy-path <RUN_FOLDER>/checkpoints/last/pretrained_model --output <EVAL_DIR>

Same scene, cameras, 15 fps control and success_original as collection. Each episode starts from a
fixed layout seed (vla_lab/eval_seeds/Txx.json) and ends at success_original or at the task horizon
(vla_lab/eval_horizons.json: 2 x the longest oracle demonstration). The policy sees the three camera
images, the 16-D RB-Y1 state and the task's language instruction, exactly like the training data, and
its 16-D action is applied as in the collector: arm joint targets directly, gripper 0/1 as the
open/close command of the slew-limited fingers.
"""
import argparse
import json
import math
import sys
import time
from collections import deque
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_paths as paths
from weightfix import enable_weightfix

TASKS = [f"T{i}" for i in range(1, 11)]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--policy-path", type=Path, required=True, help="<RUN_FOLDER>/checkpoints/<step|last>/pretrained_model")
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--output", type=Path, required=True, help="evaluation folder (one subfolder per task)")
p.add_argument("--episodes", type=int, default=50, help="first N seeds of the task's seed list")
p.add_argument("--seeds-dir", type=Path, default=paths.ROOT / "vla_lab/eval_seeds")
p.add_argument("--horizons", type=Path, default=paths.ROOT / "vla_lab/eval_horizons.json")
p.add_argument("--device", default="cuda")
p.add_argument("--no-video", action="store_true", help="do not keep one success and one failure video")
p.add_argument("--three-view", action="store_true", help="show live left wrist, front, and right wrist camera views side by side")
p.add_argument("--n-action-steps", type=int, help="execute this many actions of each 50-step chunk before re-planning (default: checkpoint config)")
p.add_argument("--vision-weight", type=float, help="override the checkpoint's vision cross-attention weight")
p.add_argument("--state-weight", type=float, help="override the checkpoint's state cross-attention weight")
p.add_argument("--smooth_3diff", dest="jerk_smoothing_lambda", type=float, default=0.0, metavar="LAMBDA",
               help="third-difference penalty for arm targets (default: 0, disabled)")
a = p.parse_args()
if any(w is not None and (not math.isfinite(w) or w <= 0) for w in (a.vision_weight, a.state_weight)):
    p.error("--vision-weight and --state-weight must be finite and positive")
if not math.isfinite(a.jerk_smoothing_lambda) or a.jerk_smoothing_lambda < 0:
    p.error("--smooth_3diff must be finite and nonnegative")

seeds = json.loads((a.seeds_dir / f"{a.task}.json").read_text())["seeds"][: a.episodes]
horizon = int(json.loads(a.horizons.read_text())[a.task])
out = (a.output.expanduser().resolve() / a.task)
out.mkdir(parents=True, exist_ok=True)
paths.prepare_assets()
enable_weightfix()

import pinocchio  # noqa: F401  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp

app = SimulationApp({"headless": not a.three_view, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import rby1_format as R
import sim_env
from video import Mp4Writer

env = sim_env.TaskEnv(app, a.task, front_video_size=None if a.no_video else (960, 540))
instruction = env.meta["Language Instruction"]
arm_idx, _ = R._idx(env.names)
arm_joint_names = [env.names[index] for index in arm_idx]
t_load = time.monotonic()
policy = SmolVLAPolicy.from_pretrained(str(a.policy_path))
if a.vision_weight is not None:
    policy.config.expert_vision_attention_weight = a.vision_weight
if a.state_weight is not None:
    policy.config.expert_state_attention_weight = a.state_weight
policy_device = torch.device(a.device)
policy.to(policy_device).eval()
if a.n_action_steps:
    policy.config.n_action_steps = a.n_action_steps
smoother = None
if a.jerk_smoothing_lambda:
    sys.path.insert(0, str(paths.ROOT / "vla_lab"))
    smoother = import_module("3mooothing").JerkSmoother(policy.config.chunk_size, a.jerk_smoothing_lambda)
pre, post = make_pre_post_processors(policy.config, pretrained_path=str(a.policy_path),
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
cuda_events = (
    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    if policy_device.type == "cuda" else None
)
print(f"POLICY {a.policy_path} loaded in {time.monotonic() - t_load:.1f} s; chunk {policy.config.chunk_size}, "
      f"n_action_steps {policy.config.n_action_steps}; horizon {horizon} steps; "
      f"vision weight {policy.config.expert_vision_attention_weight:g}, "
      f"state weight {policy.config.expert_state_attention_weight:g}", flush=True)


#########################
# Rollout viewports
#########################


def dock_wrist_viewports():
    import omni.ui as ui
    from omni.kit.viewport.utility import create_viewport_window, get_active_viewport_and_window
    from pxr import Sdf, UsdGeom

    viewport, front_window = get_active_viewport_and_window(window_name="Viewport")
    if viewport is None or front_window is None:
        raise RuntimeError("The Isaac Sim default viewport is unavailable")

    if not UsdGeom.Camera.Get(env.stage, sim_env.FRONT_CAMERA):
        raise RuntimeError(f"Front preview camera is unavailable: {sim_env.FRONT_CAMERA}")
    viewport.camera_path = Sdf.Path(sim_env.FRONT_CAMERA)

    wrist_windows = []
    for title, camera, position, ratio in (
        ("Left Wrist Camera", "left_hand", ui.DockPosition.LEFT, 1 / 3),
        ("Right Wrist Camera", "right_hand", ui.DockPosition.RIGHT, 1 / 2),
    ):
        width, height = env.camera_sizes[camera]
        window = create_viewport_window(
            name=title, usd_context_name=viewport.usd_context_name,
            width=width, height=height, camera_path=Sdf.Path(sim_env.CAMERA_PATHS[camera]),
        )
        if window is None:
            raise RuntimeError(f"Could not create {title}")
        wrist_windows.append(window)
        app.update()
        if not window.dock_in_window(front_window.title, position, ratio):
            raise RuntimeError(f"Could not dock {title} beside the front viewport")
        app.update()
    return wrist_windows


wrist_viewports = dock_wrist_viewports() if a.three_view else []


#########################
# Rollout observations
#########################


def observation():
    images, _ = env.capture()
    q = env.get_q()
    batch = {"observation.state": torch.from_numpy(R.state16(q[None], env.names)).float(), "task": [instruction]}
    for cam, key in R.CAMERA_KEYS.items():
        img = torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float() / 255.0
        batch[f"observation.images.{key}"] = img[None]
    return batch, q


def trace_row(q):
    """Observable signals for the failure analysis: TCPs, gripper openings, object centres, fixture joints."""
    env.fk(q)
    row = {"tcp_left": env.tcp("left")[0].tolist(), "tcp_right": env.tcp("right")[0].tolist(),
           "open_right": float(R.opening(q, R._idx(env.names)[1], "right")), "open_left": float(R.opening(q, R._idx(env.names)[1], "left"))}
    for o in env.meta["objects"]:
        try:
            row[o["name"]] = env.object_center(o["name"])[:3].round(4).tolist()
        except Exception:
            pass
    for k in env.success.arts:
        for n, v in env.fixture_joints(k).items():
            if abs(v) > 1e-4 or "Drawer" in n or "micro" in n or "knob" in n:
                row[n] = round(float(v), 4)
    return row


LANDMARKS = {"T4": [("handle", "Drawer001")], "T7": [("handle", "Drawer001")], "T9": [("handle", "Drawer003")],
             "T5": [("handle", "Microwave089_door")]}


def landmarks():
    """Ground-truth targets at reset (robot frame) used by the failure analysis."""
    out = {}
    for name, link in LANDMARKS.get(a.task, []):
        out[name] = env.handle_point(link).round(4).tolist()
    if a.task == "T6":
        out["knob"] = env.knob_center().round(4).tolist()
    return out


#########################
# Policy timing
#########################


def timed_action(batch, predict_chunk=False):
    new_chunk = predict_chunk or policy._check_get_actions_condition()
    record_gpu = new_chunk and cuda_events is not None
    call_start = time.perf_counter()
    with torch.inference_mode():
        policy_input = pre(batch)
        if record_gpu:
            stream = torch.cuda.current_stream(policy_device)
            cuda_events[0].record(stream)
        inference_start = time.perf_counter()
        predict = policy.predict_action_chunk if predict_chunk else policy.select_action
        action = predict(policy_input)
        inference_ms = (time.perf_counter() - inference_start) * 1000 if new_chunk else np.nan
        if record_gpu:
            cuda_events[1].record(stream)
        action = post(action)
    action = action.float().cpu().numpy()
    call_ms = (time.perf_counter() - call_start) * 1000
    if record_gpu:
        cuda_events[1].synchronize()
        inference_ms = cuda_events[0].elapsed_time(cuda_events[1])
    return action, call_ms, new_chunk, inference_ms


def next_action(batch, pending_actions, applied_targets):
    if smoother is None:
        action, call_ms, new_chunk, inference_ms = timed_action(batch)
        action = action.reshape(-1)
        return action, action[:len(arm_idx)], call_ms, new_chunk, inference_ms
    if pending_actions:
        call_start = time.perf_counter()
        action, arm_target = pending_actions.popleft()
        return action, arm_target, (time.perf_counter() - call_start) * 1000, False, np.nan

    chunk, call_ms, new_chunk, inference_ms = timed_action(batch, predict_chunk=True)
    actions = chunk[0]
    arm_targets = smoother.smooth(actions[:, :len(arm_idx)], applied_targets[-3:])
    steps = policy.config.n_action_steps
    pending_actions.extend(zip(actions[:steps], arm_targets[:steps], strict=True))
    action, arm_target = pending_actions.popleft()
    return action, arm_target, call_ms, new_chunk, inference_ms


#########################
# Evaluation and recording
#########################


results = []
kept = {"success": None, "failure": None}
t_all = time.monotonic()
for i, seed in enumerate(seeds):
    env.reset(seed)
    marks = landmarks()
    policy.reset()
    torch.manual_seed(seed)
    writer = None
    if not a.no_video and (kept["success"] is None or kept["failure"] is None):
        writer = Mp4Writer(out / f"_tmp_seed{seed}.mp4", sim_env.FPS)
    t0 = time.monotonic()
    success, steps, trace, actions = False, 0, [], []
    applied_targets, measured_before, measured_after = [], [], []
    time_before, time_after = [], []
    call_times, chunk_starts, inference_times = [], [], []
    pending_actions = deque()
    self_contact = {}  # "link|link" -> frames in contact (PhysX contact report; fingers of one hand excluded)
    for steps in range(1, horizon + 1):
        if a.three_view and not app.is_running():
            if writer is not None:
                writer.close()
                writer.path.unlink(missing_ok=True)
            app.close()
            raise SystemExit("Error: Isaac Sim was closed before the model rollout finished")
        env.success.update()
        if env.success.success_original:
            success = True
            break
        batch, q = observation()
        trace.append(trace_row(q))
        measured_before.append(q[arm_idx])
        time_before.append(env.time)
        act, arm_target, call_ms, new_chunk, inference_ms = next_action(batch, pending_actions, applied_targets)
        actions.append(act.tolist())
        call_times.append(call_ms)
        chunk_starts.append(new_chunk)
        inference_times.append(inference_ms)
        env.target[arm_idx] = arm_target
        env.grip_open["right"], env.grip_open["left"] = bool(act[14] > 0.5), bool(act[15] > 0.5)
        env.finger_step()
        applied_targets.append(env.target[arm_idx])
        if writer is not None:
            writer.frame(env.front_image(), f"{a.task} seed {seed} | step {steps}/{horizon} | t={env.time:5.1f}s")
        env.apply(env.target.copy())
        measured_after.append(env.get_q()[arm_idx])
        time_after.append(env.time)
        for pair in env.self_contact:
            if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                self_contact["|".join(pair)] = self_contact.get("|".join(pair), 0) + 1
    wall = time.monotonic() - t0
    rec = {"task": a.task, "seed": seed, "success": success, "steps": steps, "sim_seconds": round(steps / sim_env.FPS, 2),
           "wall_seconds": round(wall, 1), "self_contact_frames": self_contact}
    results.append(rec)
    np.savez_compressed(
        out / f"episode_seed{seed}.npz",
        actions=np.asarray(actions, dtype=np.float32).reshape(-1, len(R.NAMES)),
        trace=np.asarray([json.dumps(r) for r in trace], dtype=str),
        landmarks=json.dumps(marks),
        success=success,
        arm_joint_names=np.asarray(arm_joint_names),
        applied_arm_targets=np.asarray(applied_targets, dtype=np.float32).reshape(-1, len(arm_idx)),
        measured_arm_angles_before=np.asarray(measured_before, dtype=np.float32).reshape(-1, len(arm_idx)),
        measured_arm_angles_after=np.asarray(measured_after, dtype=np.float32).reshape(-1, len(arm_idx)),
        sim_time_before_s=np.asarray(time_before, dtype=np.float64),
        sim_time_after_s=np.asarray(time_after, dtype=np.float64),
        policy_call_ms=np.asarray(call_times, dtype=np.float64),
        new_action_chunk=np.asarray(chunk_starts, dtype=bool),
        chunk_inference_ms=np.asarray(inference_times, dtype=np.float64),
        chunk_inference_timer="cuda_event" if cuda_events is not None else "wall_clock",
    )
    if writer is not None:
        writer.close()
        key = "success" if success else "failure"
        if kept[key] is None and writer.path.exists():
            dest = out / f"{a.task}_{key}_seed{seed}.mp4"
            writer.path.replace(dest)
            kept[key] = dest.name
        elif writer.path.exists():
            writer.path.unlink()
    done = sum(r["success"] for r in results)
    print(f"[{a.task}] episode {i + 1}/{len(seeds)} seed {seed}: {'SUCCESS' if success else 'fail'} "
          f"({steps} steps, {wall:.0f} s) | {done}/{i + 1}", flush=True)

summary = {"task": a.task, "instruction": instruction, "policy_path": str(a.policy_path), "episodes": len(results),
           "expert_vision_attention_weight": policy.config.expert_vision_attention_weight,
           "expert_state_attention_weight": policy.config.expert_state_attention_weight,
           "successes": sum(r["success"] for r in results),
           "episodes_with_self_contact": sum(bool(r["self_contact_frames"]) for r in results), "horizon_steps": horizon, "seeds": [seeds[0], seeds[-1]],
           "wall_minutes": round((time.monotonic() - t_all) / 60, 1), "videos": kept}
if smoother is not None:
    summary["jerk_smoothing_lambda"] = a.jerk_smoothing_lambda
(out / "episodes.json").write_text(json.dumps(results, indent=2))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("TASK_SUMMARY", json.dumps(summary), flush=True)
app.close()
