from numba import njit
import math


@njit(cache=True, fastmath=True)
def signed_cop_bos_margin(cop, bos):

    px = cop[0]
    py = cop[1]

    min_dist2 = 1e100

    has_pos = False
    has_neg = False

    for i in range(4):

        j = i + 1

        if j == 4:
            j = 0

        ax, ay = bos[i, 0], bos[i, 1]

        bx, by = bos[j, 0], bos[j, 1]

        abx, aby = (bx - ax), (by - ay)

        apx, apy = (px - ax), (py - ay)

        cross = (abx * apy - aby * apx)

        if cross > 1e-10:
            has_pos = True

        elif cross < -1e-10:
            has_neg = True

        denom = (abx * abx + aby * aby)

        if denom > 1e-12:

            t = (apx * abx + apy * aby) / denom

            if t < 0.0:
                t = 0.0

            elif t > 1.0:
                t = 1.0

            dx = px - (ax + t * abx)

            dy = py - (ay + t * aby)

        else:

            dx = apx
            dy = apy

        dist2 = (dx * dx + dy * dy)

        if dist2 < min_dist2:
            min_dist2 = dist2

    margin = math.sqrt(min_dist2)

    if has_pos and has_neg:
        return -margin

    return margin