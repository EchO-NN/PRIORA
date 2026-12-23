"""One final Isaac action buffer, including the end signal."""

ROWS = 1000


def terminal_hold(motion, last):
    # Isaac drains this buffer before acting on episode_done unless it ends
    # the episode earlier. A separate concluding action would count again.
    packet = motion.hold()
    result = packet["result"]
    for name, value in result.items():
        if name == "need_depth":
            continue
        if name.endswith("_effector"):
            result[name] = [last.get(name, value)[-1]] * ROWS
        else:
            # Keep the zero base delta from hold(). For Cartesian commands
            # use measured joints rather than repeating a Cartesian target.
            previous = last.get(name)
            if name != "wheels" and previous and previous["kind"] == "JOINT_ABS":
                value["values"] = [previous["values"][-1]]
            value["values"] *= ROWS
    result.update(need_depth=False, episode_done=True)
    return packet
