"""Measure the final attempt at an ordered target from native replay frames."""

from math import hypot


def target_bounds(course, jump):
    targets = course["route"]["targets"]
    low, high = ((targets[jump - 1],) * 2 if jump <= len(targets)
                 else (course["goal"]["min"], course["goal"]["max"]))
    return (low["x"], low["y"] + 1, low["z"]), (high["x"] + 1, high["y"] + 1, high["z"] + 1)


def segment(frames):
    """Return the frames since the last credited ordered landing."""
    landed = [i for i, frame in enumerate(frames)
              if (frame.get("reward_components") or {}).get("landing") == 1]
    return len(landed), frames[landed[-1] if landed else 0:]


def failure_diagnostics(course, frames, landings):
    measured, frames = segment(frames)
    if measured != landings:
        raise ValueError(f"expected {landings} credited landings, found {measured} in replay")
    jump = landings + 1
    low, high = target_bounds(course, jump)
    start, end = frames[0], frames[-1]
    takeoff = next((i for i in range(len(frames) - 1, 0, -1) if frames[i]["jumped"]), None)
    launch = frames[takeoff] if takeoff else None
    result = {
        "jump": jump, "status": end["status"], "stage_start_tick": start["tick"],
        "target_min": low, "target_max": high, "takeoff_tick": launch["tick"] if launch else None,
        "takeoff_position": frames[takeoff - 1]["position"] if takeoff else None,
        "launch_velocity": launch["velocity"] if launch else None,
        "launch_horizontal_speed": hypot(launch["velocity"][0], launch["velocity"][2]) if launch else None,
        "terminal_position": end["position"],
    }
    if launch is None:
        result["category"] = ("walk_off" if end["position"][1] < start["position"][1] - .25
                              else "no_takeoff")
        return result

    flight = frames[takeoff - 1:]
    contact = next((i for i, frame in enumerate(flight[2:], 2) if frame["grounded"]), None)
    if contact is not None:
        flight = flight[:contact + 1]
    highest = max(frame["position"][1] for frame in flight)
    result["apex_above_target"] = highest - low[1]
    for previous, current in zip(flight, flight[1:]):
        a, b = previous["position"], current["position"]
        if a[1] >= low[1] >= b[1] and a[1] > b[1]:
            portion = (a[1] - low[1]) / (a[1] - b[1])
            x, z = (a[axis] + portion * (b[axis] - a[axis]) for axis in (0, 2))
            outside_x = x - min(max(x, low[0]), high[0])
            outside_z = z - min(max(z, low[2]), high[2])
            origin = result["takeoff_position"]
            dx = (low[0] + high[0]) / 2 - origin[0]
            dz = (low[2] + high[2]) / 2 - origin[2]
            magnitude = hypot(dx, dz) or 1
            along = (dx * outside_x + dz * outside_z) / magnitude
            across = (dz * outside_x - dx * outside_z) / magnitude
            outside = hypot(outside_x, outside_z)
            if outside == 0:
                category = "inside_target_at_descent"
            elif abs(along) < abs(across):
                category = "lateral_miss"
            else:
                category = "overshoot" if along > 0 else "undershoot"
            result.update(category=category, descent_tick=previous["tick"] + portion,
                          descent_position=(x, low[1], z), outside_target=outside,
                          along_target=along, across_target=across)
            return result

    if highest < low[1]:
        result["category"] = "below_target_height"
    elif contact is not None:
        result["category"] = "other_surface_contact"
    else:
        result["category"] = "no_descending_crossing"
    return result
