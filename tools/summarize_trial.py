"""Measure world displacement during policy operation from Gazebo pose/info text."""
import argparse
import json
import math
import re
from pathlib import Path


def fields(block):
    return {key: float(value) for key, value in re.findall(r"(\w+): ([-\deE+.]+)", block)}


def model_poses(path):
    model = re.compile(r'pose \{\s*name: "robotis_op3"\s+id: \d+\s+position \{([^}]*)\}'
                       r'\s*orientation \{([^}]*)\}', re.S)
    # A capture can end within a message. Use only complete robot poses.
    for message in path.read_text().split("header {")[1:]:
        match = model.search(message)
        if match is None:
            continue
        stamp = fields(message.partition("pose {")[0])
        p, q = map(fields, match.groups())
        x, y, z, w = (q.get(k, 0) for k in "xyzw")
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        yield (stamp.get("sec", 0) + 1e-9*stamp.get("nsec", 0),
               p.get("x", 0), p.get("y", 0), p.get("z", 0), yaw)


def summarize(log_path, pose_path):
    log = log_path.read_text(errors="replace")
    start = re.search(r"standing transition complete at sim_time=([\d.]+); starting PPO", log)
    end = re.search(r"completed ([\d.]+)s \((\d+) policy steps\); max_tilt=([\d.]+)", log)
    stop = re.search(r"\[op3_ppo_walking\]: ([^\n]+); policy output disabled", log)
    result = {"completed": bool(end), "stop": stop[1] if stop else None,
              "cooldown_complete": "cooldown complete" in log}
    if not (start and end):
        return result
    duration = float(end[1])
    t0 = float(start[1])
    result.update(duration_s=duration, steps=int(end[2]), max_tilt_rad=float(end[3]))
    rows = [p for p in model_poses(pose_path) if t0 <= p[0] <= t0+duration]
    if len(rows) < 2 or rows[0][0]-t0 > 0.05 or t0+duration-rows[-1][0] > 0.05:
        raise ValueError("pose recording does not cover the active interval")
    first, last = rows[0], rows[-1]
    dx, dy = last[1]-first[1], last[2]-first[2]
    elapsed = last[0]-first[0]
    # Measure deviation from the line through the first pose along its heading.
    c, s = math.cos(first[4]), math.sin(first[4])
    lateral = [-(p[1]-first[1])*s + (p[2]-first[2])*c for p in rows]
    return dict(result, along_line_m=c*dx+s*dy, final_cross_track_m=lateral[-1],
                peak_cross_track_m=max(map(abs, lateral)),
                rms_cross_track_m=math.sqrt(sum(e*e for e in lateral)/len(lateral)),
                pose_interval_s=elapsed, dx_m=dx, dy_m=dy,
                mean_world_vx_mps=dx/elapsed, min_base_z_m=min(p[3] for p in rows),
                yaw_change_rad=math.remainder(last[4]-first[4], 2*math.pi))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch_log", type=Path)
    parser.add_argument("pose_capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.launch_log, args.pose_capture), indent=2))
