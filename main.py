import os
import sys

BITS = [1 << i for i in range(40)]


def solve(u, raw):
    """Exact minimum set cover size for one instance, or -1.

    Iterative deepening from a lower bound: decide whether `rem`
    subsets can cover the still-uncovered elements, branching on the
    rarest uncovered element.  Node bounds: the `rem` largest subset
    gains must reach the uncovered count (gains are kept packed one
    byte per subset in a big int and updated by subtracting a
    precomputed vector for the newly covered elements), a greedy
    element packing in both element orders, and a fractional packing
    weight w_e = 1 / (largest subset containing e), which is dual
    feasible because every subset S has w_e <= 1/|S| for e in S.
    """
    full = (1 << u) - 1
    union = 0
    for m in raw:
        union |= m
    if union != full:
        return -1
    uniq = set(raw)
    uniq.discard(0)
    if full in uniq:
        return 1
    # Drop subsets dominated by another (a superset is never worse).
    masks = sorted(sorted(uniq, reverse=True),
                   key=int.bit_count, reverse=True)
    keep = []
    for m in masks:
        for k in keep:
            if m | k == k:
                break
        else:
            keep.append(m)
    masks = keep

    # Renumber elements rarest-first, so the lowest set bit of the
    # uncovered mask is a rarest uncovered element and a greedy
    # packing can just take lowest set bits.
    freq = [0] * u
    conf = [0] * u  # conf[e]: elements sharing some subset with e
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            freq[e] += 1
            conf[e] |= m
            mm ^= lsb
    order = sorted(range(u), key=lambda e: (freq[e], conf[e].bit_count()))
    newbit = [0] * u
    for new_e, old_e in enumerate(order):
        newbit[old_e] = 1 << new_e
    renumbered = []
    for m in masks:
        nm = 0
        mm = m
        while mm:
            lsb = mm & -mm
            nm |= newbit[lsb.bit_length() - 1]
            mm ^= lsb
        renumbered.append(nm)
    masks = renumbered
    nsub = len(masks)

    elem_subs = [[] for _ in range(u)]
    conf = [0] * u
    maxsize = [0] * u
    # vec[e]: packed gain vector, byte i is 1 if subset i contains e.
    vec = [0] * u
    for i, m in enumerate(masks):
        byte = 1 << (8 * i)
        size = m.bit_count()
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            elem_subs[e].append(i)
            conf[e] |= m
            vec[e] += byte
            if size > maxsize[e]:
                maxsize[e] = size
            mm ^= lsb
    packed0 = sum(vec)  # byte i = size of subset i
    weight = [1.0 / maxsize[e] for e in range(u)]
    wsum0 = sum(weight)

    # Upper bound: greedy by largest gain, and greedy weighted by
    # element rarity.
    left = full
    ub = 0
    while left:
        best = 0
        best_gain = -1
        for m in masks:
            g = (m & left).bit_count()
            if g > best_gain:
                best_gain = g
                best = m
        left &= ~best
        ub += 1
    rarity = [1.0 / len(elem_subs[e]) for e in range(u)]
    left = full
    cnt = 0
    while left:
        best = 0
        best_score = -1.0
        for m in masks:
            g = m & left
            s = 0.0
            while g:
                lsb = g & -g
                s += rarity[lsb.bit_length() - 1]
                g ^= lsb
            if s > best_score:
                best_score = s
                best = m
        left &= ~best
        cnt += 1
    if cnt < ub:
        ub = cnt

    # Lower bounds: largest subset sizes summing to u, element
    # packing, and the fractional packing weight.
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    total = 0
    lb = 0
    while total < u:
        total += sizes[lb]
        lb += 1
    rest = full
    cnt = 0
    while rest:
        e = (rest & -rest).bit_length() - 1
        cnt += 1
        rest &= ~conf[e]
    if cnt > lb:
        lb = cnt
    wlb = int(wsum0)
    if wsum0 > wlb + 1e-9:
        wlb += 1
    if wlb > lb:
        lb = wlb
    if lb >= ub:
        return ub

    failed = {}

    def dfs(left, rem, packed, wsum):
        if not left:
            return True
        e = (left & -left).bit_length() - 1
        cand = elem_subs[e]
        if rem == 1:
            for i in cand:
                if masks[i] & left == left:
                    return True
            return False
        prev = failed.get(left)
        if prev is not None and prev >= rem:
            return False
        pop = left.bit_count()
        if rem >= pop:
            return True
        if wsum > rem + 1e-9:
            failed[left] = rem
            return False
        gains = packed.to_bytes(nsub, "little")
        # The rem largest gains must cover pop new elements.
        need = rem
        covered = 0
        v = max(gains)
        if v >= pop:
            return True
        while need and v:
            c = gains.count(v)
            if c:
                take = c if c < need else need
                covered += take * v
                need -= take
                if covered >= pop:
                    break
            v -= 1
        if covered < pop:
            failed[left] = rem
            return False
        # Packing bounds: elements no two sharing a subset each need
        # their own subset.  Greedy from both ends of the element
        # order.
        rest = left
        cnt = 0
        while rest:
            e2 = (rest & -rest).bit_length() - 1
            cnt += 1
            if cnt > rem:
                failed[left] = rem
                return False
            rest &= ~conf[e2]
        rest = left
        cnt = 0
        while rest:
            e2 = rest.bit_length() - 1
            cnt += 1
            if cnt > rem:
                failed[left] = rem
                return False
            rest &= ~conf[e2]
        for i in sorted(cand, key=gains.__getitem__, reverse=True):
            m = masks[i]
            delta = 0
            dw = 0.0
            mm = m & left
            while mm:
                lsb = mm & -mm
                e3 = lsb.bit_length() - 1
                delta += vec[e3]
                dw += weight[e3]
                mm ^= lsb
            if dfs(left & ~m, rem - 1, packed - delta, wsum - dw):
                return True
        failed[left] = rem
        return False

    for k in range(lb, ub):
        if dfs(full, k, packed0, wsum0):
            return k
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    try:
        for fn in os.listdir(in_dir):
            if fn.endswith(".in"):
                name = fn
                break
    except OSError:
        name = None
    if name is None:
        data = sys.stdin.buffer.read()
    else:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    t = nums[0]
    p = 1
    bits = BITS
    out = []
    for _ in range(t):
        u = nums[p]
        mcount = nums[p + 1]
        p += 2
        raw = []
        for _ in range(mcount):
            k = nums[p]
            p += 1
            mask = 0
            for e in nums[p:p + k]:
                mask |= bits[e]
            p += k
            raw.append(mask)
        out.append(str(solve(u, raw)))
    text = "\n".join(out) + "\n"
    if name is None:
        sys.stdout.write(text)
    else:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
