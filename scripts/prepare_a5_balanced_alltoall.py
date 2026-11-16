#!/usr/bin/env python3
"""Generate a balanced N-rank bidirectional relay plan (planning, no execution)."""
import argparse
import json
from pathlib import Path
from a5_ccu_machine_topology import add_machine_arguments, load_machine
from a5_physical_resources import PhysicalInventory
from a5_balanced_relay_plan import balanced_plan
from resolve_a5_explicit_multirelay_eids import csv_ints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_machine_arguments(p)
    p.add_argument('--managed-devices', default='0,1,2,3,4,5,6,7')
    p.add_argument('--devices', required=True)
    p.add_argument('--output-dir', required=True, type=Path)
    a = p.parse_args()
    managed = csv_ints(a.managed_devices, '--managed-devices', require_unique=True)
    devices = csv_ints(a.devices, '--devices', require_unique=True)
    if len(managed) != 8 or len(devices) not in (2, 4, 8):
        p.error('this single-node planner supports 2/4/8 participants in eight managed cards')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    a.diagnostics_json = a.output_dir / 'provenance.json'
    entries, edges, provenance = load_machine(a, set(managed))
    inventory = PhysicalInventory(provenance['topology_json'], a.diagnostics_json)
    result = balanced_plan(entries, edges, devices, managed, a.net_layer, inventory)
    result['direct'] = 'SDK default at runtime for every pair; not manually configured'
    (a.output_dir / 'balanced_alltoall.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(uniform_relay_count=result['uniform_relay_count'], pairs=len(result['pairs']))))


if __name__ == '__main__':
    main()
