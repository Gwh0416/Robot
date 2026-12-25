"""One short set-down proposal for an observed block lifted during a lateral push."""
import cv2
import numpy as np


SUPPORTED = {f"push_{color}_block_{direction}" for color in ("red", "blue") for direction in ("left", "right")}


def estimate_block(rgb, depth, view, focal, color):
    rgb = np.asarray(rgb, dtype=float)
    r, g, b = np.moveaxis(rgb, -1, 0)
    primary, other = (r, np.maximum(g, b)) if color == "red" else (b, np.maximum(r, g))
    mask = (primary >= 65) & (primary >= 1.65 * np.maximum(other, 1)) & np.isfinite(depth) & (depth > 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    candidates = [i for i in range(1, count) if 14 <= stats[i, cv2.CC_STAT_AREA] <= 1200]
    if not candidates:
        return None
    candidates.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    label = candidates[0]
    if len(candidates) > 1 and stats[candidates[1], cv2.CC_STAT_AREA] >= .65 * stats[label, cv2.CC_STAT_AREA]:
        return None
    rows, cols = np.where(labels == label)
    z = depth[rows, cols].astype(float)
    camera_points = np.stack(((cols + .5 - rgb.shape[1] / 2) * z / focal,
                              -(rows + .5 - rgb.shape[0] / 2) * z / focal,
                              -z, np.ones_like(z)))
    world = np.linalg.inv(np.asarray(view).reshape(4, 4).T) @ camera_points
    xyz = np.median(world[:3], axis=1)
    span = np.ptp(np.quantile(world[:3], [.05, .95], axis=1), axis=0)
    if np.max(span) > .13:
        return None
    return xyz


def set_down(initial_xyz, current_xyz, robot, position_scale):
    if initial_xyz is None or current_xyz is None:
        return None, {"reason": "target_not_visible"}
    change = np.asarray(current_xyz) - np.asarray(initial_xyz)
    tcp_distance = np.linalg.norm(np.asarray(current_xyz) - robot[:3])
    metadata = dict(initial_xyz=initial_xyz, current_xyz=current_xyz, observed_rise_m=float(change[2]),
                    tcp_distance_m=float(tcp_distance), gripper_width_m=float(robot[6]))
    if robot[-1] >= 0 or not .025 <= robot[6] <= .075 or tcp_distance > .065 or change[2] < .06:
        return None, dict(metadata, reason="lift_gate_not_met")

    plan = np.zeros((12, 7), dtype=np.float32)
    # Preserve progress along the requested push axis. Return toward the initially observed support strip.
    plan[:9, 1] = np.clip(-change[1] / (9 * position_scale), -.85, .85)
    plan[:9, 2] = -np.clip((change[2] - .012) / (9 * position_scale), .1, .9)
    plan[:9, 6] = -1
    plan[9:, 6] = 1
    plan[11, 2] = .55
    return plan, dict(metadata, reason="set_down")
