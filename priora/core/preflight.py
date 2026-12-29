"""Convert EEF plans to joint trajectories with the active adapter's IK."""


def check(m, p, packet):
    result = packet["result"]
    if result["right_arm"]["kind"] != "EEF_ABS":
        return packet
    if m.chains:
        # Local chains solve all samples, including intermediate positions.
        result.update(
            {
                arm: {
                    "kind": "JOINT_ABS",
                    "values": chain.solve(result[arm]["values"], m.q[arm]),
                }
                for arm, chain in m.chains.items()
            }
        )
        return packet
    return m.native_ik(p, packet)
