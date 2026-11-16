"""Cold-path equal-count bidirectional AllToAll relay allocation.

Tries the maximum uniform count first; exact backtracking for the eight-card
domain avoids falsely reducing K due to an unlucky greedy pair order. Runtime
admission and resource updates are exclusively C++.
"""
import itertools
from a5_ccu_machine_topology import relay_candidates
from a5_physical_resources import row_links


def balanced_plan(entries, edges, devices, available, layer, inventory, relay_pool=None):
    if len(devices) < 2 or len(set(devices)) != len(devices) or not set(devices) <= set(available):
        raise ValueError('invalid collective devices')
    pool = sorted(set(available) - set(devices)) if relay_pool is None else sorted(set(relay_pool))
    if set(pool) & set(devices) or not set(pool) <= set(available):
        raise ValueError('relay pool must be outside this collective and inside managed scope')
    pairs = list(itertools.combinations(devices, 2))
    candidates = {}
    for src, dst in pairs:
        candidates[src, dst] = []
        for relay in pool:
            for original in relay_candidates(entries, edges, src, dst, relay, 'all', layer):
                row = dict(original, src_phy=src, dst_phy=dst, route_id=1000 + relay, weight=1)
                try:
                    inventory.validate(row)
                except ValueError:
                    continue
                candidates[src, dst].append(row)
    upper = min((len(available) - len(devices)) // (len(devices) - 1), len(pool))
    attempts = 0
    for count in range(upper, -1, -1):
        options = {}
        for pair in pairs:
            options[pair] = []
            for rows in itertools.combinations(candidates[pair], count):
                if len({r['relay_phy'] for r in rows}) != count:
                    continue
                if count and (len({r['src_die'] for r in rows}) != 1 or len({r['dst_die'] for r in rows}) != 1):
                    continue
                links = [link for row in rows for link in row_links(row)]
                if len(links) != len(set(links)):
                    continue
                options[pair].append((list(rows), set(links)))
        order = sorted(pairs, key=lambda pair: len(options[pair]))
        selected = {}
        def search(index, used, dies, endpoint_relays):
            nonlocal attempts
            attempts += 1
            if attempts > 2000000:
                raise ValueError('balanced topology search budget exhausted; no maximality claim')
            if index == len(order):
                return True
            pair = order[index]
            for rows, links in options[pair]:
                if used & links:
                    continue
                # The agreed uniform bound budgets a relay once per endpoint,
                # not once globally: disjoint endpoint pairs may share a relay.
                roles = {(device, r['relay_phy']) for device in pair for r in rows}
                if endpoint_relays & roles:
                    continue
                current = {} if not rows else {pair[0]: rows[0]['src_die'], pair[1]: rows[0]['dst_die']}
                if any(device in dies and dies[device] != die for device, die in current.items()):
                    continue
                selected[pair] = rows
                if search(index + 1, used | links, {**dies, **current}, endpoint_relays | roles):
                    return True
            selected.pop(pair, None)
            return False
        if search(0, set(), {}, set()):
            return dict(communication_devices=devices, uniform_relay_count=count, uniform_upper_bound=upper,
                        pairs=[dict(devices=list(pair), relays=selected[pair]) for pair in pairs],
                        search_states=attempts, bidirectional=True)
    raise ValueError('internal planner error')
