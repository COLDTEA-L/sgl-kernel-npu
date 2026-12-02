"""Post-run checks; never part of the timed operator or device planning."""


def check_node_plans(metrics):
    nodes = {}
    for m in metrics:
        assert m['plan_scope'] == 'physical_node'
        before, after, accepted = m['model_peak_before'], m['model_peak_after'], m['plan_accepted']
        assert accepted in (0, 1)
        assert (after < before) if accepted else (after == before)
        assert bool(m['node_alternate_flows']) == bool(accepted)
        assert m['selected_policy'] in (0, 1, 2)
        assert bool(m['selected_policy']) == bool(accepted)
        assert after <= min(before, m['half_split_peak'])
        group = nodes.setdefault(m['plan_node'], [])
        group.append(m)
    for group in nodes.values():
        fields = ('model_peak_before', 'model_peak_after', 'plan_accepted', 'node_alternate_flows', 'half_split_peak', 'selected_policy')
        assert all(tuple(m[k] for k in fields) == tuple(group[0][k] for k in fields) for m in group), 'same-node plans disagree'
        assert sum(sum(m['relay_flows']) for m in group) == group[0]['node_alternate_flows'], 'published local rows do not reconstruct the node plan'
