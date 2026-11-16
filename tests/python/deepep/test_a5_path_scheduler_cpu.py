"""Topology/planner tests plus real C++ coordinator/client integration (no NPU)."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import socket
import time
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
from a5_physical_resources import PhysicalInventory, link_key, row_links
from a5_balanced_relay_plan import balanced_plan
from run_a5_serial_scheduler import load_config, write_plan
from resolve_a5_explicit_multirelay_eids import FIELDS


def inventory_fixture(root):
    topology = dict(version='2.0', peer_count=8, peer_list=[dict(local_id=i) for i in range(8)], edge_list=[])
    bindings = []
    def eid(a, b): return '2001:0db8:0000:0000:0000:0000:0000:%04x' % (a * 16 + b + 1)
    for a in range(8):
        for b in range(8):
            if a != b:
                bindings.append(dict(device=a, die=0, port=b, eid=eid(a, b), net_layer=0,
                    net_instance_id='fixture', verified=True, plane_id='0', name='udmac0', index=b))
            if a < b:
                topology['edge_list'].append(dict(net_layer=0, protocols=['UB_CTP'], link_type='PEER2PEER',
                    local_a=a, local_b=b, local_a_ports=[f'0/{b}'], local_b_ports=[f'0/{a}']))
    topology['edge_count'] = len(topology['edge_list'])
    (root / 'topology.json').write_text(json.dumps(topology))
    (root / 'provenance.json').write_text(json.dumps(dict(source='rootinfo+atlas+live_hccn',
        topology_json_sha256=hashlib.sha256((root / 'topology.json').read_bytes()).hexdigest(), bindings=bindings)))
    return PhysicalInventory(root / 'topology.json', root / 'provenance.json')


def config_fixture(root, scenario='shared', maximum=False, direct_only=False):
    inv = inventory_fixture(root)
    specs = [('a', [2, 3], [0, 1]), ('b', [0, 1], [2, 3])]
    if scenario == 'same_relay': specs[1] = ('b', [4, 5], [0, 1])
    if scenario == 'disjoint': specs[1] = ('b', [4, 5], [6, 7])
    jobs = []
    for name, devices, pool in specs:
        plan = balanced_plan(inv.provenance['bindings'], inv.edges, devices, list(range(8)), 0, inv,
                             [] if direct_only else (None if maximum else pool))
        rows = plan['pairs'][0]['relays']
        manifest = root / (name + '.tsv')
        manifest.write_text('\t'.join(FIELDS) + '\n' + ''.join('\t'.join(str(r[k]) for k in FIELDS) + '\n' for r in rows))
        job = dict(name=name, devices=devices, policy='direct' if direct_only else 'mixed')
        if rows: job.update(relay_phys=[r['relay_phy'] for r in rows], relay_manifest=manifest.name)
        jobs.append(job)
    path = root / 'config.json'
    path.write_text(json.dumps(dict(resource_mode='directed_link', expectation='any' if direct_only else (
        'shared' if scenario == 'same_relay' else scenario), topology_json='topology.json',
        provenance_json='provenance.json', managed_devices=list(range(8)), jobs=jobs)))
    return path


class TopologyTests(unittest.TestCase):
    def test_opposite_directions_independent(self):
        self.assertNotEqual(link_key(2, 0, 0, 0, 0, 2), link_key(0, 0, 2, 2, 0, 0))

    def test_bidirectional_paths_and_direct_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            jobs = load_config(config_fixture(Path(temp)))
            self.assertEqual(len(set(jobs[0]['resources']) & set(jobs[1]['resources'])), 8)
            self.assertTrue(all('<->' not in r for r in jobs[0]['resources']))
            self.assertEqual(len(jobs[0]['direct_candidates']), 1)
            self.assertEqual(len(jobs[0]['direct_candidates'][0]['resources']), 2)

    def test_shared_relay_without_same_direction_link_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'no shared same-direction'):
                load_config(config_fixture(Path(temp), 'same_relay'))

    def test_no_relay_configuration_is_direct_only(self):
        with tempfile.TemporaryDirectory() as temp:
            jobs = load_config(config_fixture(Path(temp), direct_only=True))
            self.assertTrue(all(not j['relay_phys'] and not j['resources'] and j['direct_candidates'] for j in jobs))

    def test_balanced_maximum_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            inv = inventory_fixture(Path(temp))
            for devices, count in [([2, 3], 6), ([0, 1, 2, 3], 1), (list(range(8)), 0)]:
                plan = balanced_plan(inv.provenance['bindings'], inv.edges, devices, list(range(8)), 0, inv)
                self.assertEqual(plan['uniform_relay_count'], count)
                links, roles = [], []
                for pair in plan['pairs']:
                    self.assertEqual(len(pair['relays']), count)
                    for row in pair['relays']:
                        links.extend(row_links(row))
                        roles.extend((endpoint, row['relay_phy']) for endpoint in pair['devices'])
                self.assertEqual(len(links), len(set(links)))
                self.assertEqual(len(roles), len(set(roles)))

    def test_topology_limit_reduces_uniform_count_for_every_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            inv = inventory_fixture(Path(temp))
            entries = [b for b in inv.provenance['bindings'] if not (b['device'] == 2 and b['port'] == 7)]
            plan = balanced_plan(entries, inv.edges, [2, 3], list(range(8)), 0, inv)
            self.assertEqual(plan['uniform_relay_count'], 5)
            plan4 = balanced_plan(entries, inv.edges, [0, 1, 2, 3], list(range(8)), 0, inv, [4])
            self.assertEqual(plan4['uniform_relay_count'], 0) # one relay cannot serve all 3 peers per rank

    def test_wrong_manifest_port_and_ambiguous_eid_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = config_fixture(root)
            with (root / 'a.tsv').open() as f: rows = list(csv.DictReader(f, delimiter='\t'))
            rows[0]['src_port'] = '7'
            inv = PhysicalInventory(root / 'topology.json', root / 'provenance.json')
            with self.assertRaisesRegex(ValueError, 'uniquely select'): inv.validate(rows[0])
            data = inv.provenance
            clone = dict(next(b for b in data['bindings'] if b['device'] == 2 and b['port'] == 3))
            clone['port'] = 7; data['bindings'].append(clone)
            (root / 'provenance.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'direct mapping'): load_config(path)

    def test_hash_and_manual_conflict_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = config_fixture(root)
            c = json.loads(path.read_text()); c['jobs'][0]['extra_resources'] = ['fake']
            path.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError, 'invented'): load_config(path)
            (root / 'topology.json').write_text((root / 'topology.json').read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'provenance'): load_config(path)


class CppIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get('A5_SCHEDULER_CPU_CLIENT')
        if not value: raise unittest.SkipTest('set A5_SCHEDULER_CPU_CLIENT to compiled CPU fixture')
        cls.worker = Path(value)
        cls.server = cls.worker.parent / 'a5_host_scheduler'
        if not cls.server.is_file(): raise RuntimeError('C++ coordinator missing')

    def run_case(self, root, scenario='shared', mode='serialize', maximum=False, direct_only=False, extra=(), worker=None):
        config = config_fixture(root, scenario, maximum, direct_only)
        command = [sys.executable, str(ROOT / 'scripts/run_a5_serial_scheduler.py'), '--binary', str(worker or self.worker),
            '--scheduler-binary', str(self.server), '--config', str(config), '--output-root', str(root / 'out'),
            '--iters', '4', '--warmup-iters', '1', '--timeout', '5', '--schedule', mode, '--cohort-barrier'] + list(extra)
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return result, next((root / 'out').iterdir())

    def test_real_cpp_admission_matrix(self):
        for scenario, mode, maximum, direct in [('shared', 'serialize', False, False),
                ('shared', 'uncontrolled', False, False), ('disjoint', 'serialize', False, False),
                ('shared', 'serialize', True, False), ('shared', 'serialize', False, True)]:
            with self.subTest(scenario=scenario, mode=mode, maximum=maximum, direct=direct), tempfile.TemporaryDirectory() as temp:
                result, out = self.run_case(Path(temp), scenario, mode, maximum, direct)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr + (out / 'coordinator.log').read_text())
                report = json.loads((out / 'summary.json').read_text()); self.assertEqual(report['measured_collectives'], 12)
                self.assertEqual(report['blocked_collectives'] > 0, scenario == 'shared' and mode == 'serialize' and not direct)
                active, done, overlap = {}, {}, False
                for e in map(json.loads, (out / 'events.jsonl').read_text().splitlines()):
                    if e['event'] == 'GRANT':
                        shared = any(set(e['resources']) & ids for ids in active.values())
                        overlap |= shared
                        if mode == 'serialize': self.assertFalse(shared)
                        active[e['ticket']] = set(e['resources']); done[e['ticket']] = set()
                    elif e['event'] == 'DONE': done[e['ticket']].add(e['rank'])
                    elif e['event'] == 'RELEASE':
                        self.assertEqual(done[e['ticket']], {0, 1}); active.pop(e['ticket'])
                self.assertFalse(active)
                if mode == 'uncontrolled': self.assertTrue(overlap)

    def test_isolated_plan_same_catalog(self):
        with tempfile.TemporaryDirectory() as temp:
            result, out = self.run_case(Path(temp), maximum=True, extra=['--only-job', 'a'])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((out / 'summary.json').read_text())['measured_collectives'], 6)

    def test_worker_without_done_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); fake = root / 'empty'
            fake.write_text('#!/usr/bin/env python3\n'); fake.chmod(0o755)
            result, out = self.run_case(root, worker=fake)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('SERIAL_SCHEDULER_ALL_WORKERS_PASS', result.stdout)

    def test_unmapped_sdk_direct_rejected_before_go(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); config = config_fixture(root)
            jobs = load_config(config); write_plan(jobs, root, 4, 'serialize', False, 4096, False)
            endpoint = root / 's'
            server = subprocess.Popen([str(self.server), str(root / 'coordinator.plan'), str(endpoint),
                str(root / 'events'), str(root / 'metrics'), '5'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                deadline = time.monotonic() + 3
                while not endpoint.exists() and server.poll() is None and time.monotonic() < deadline: time.sleep(0.01)
                client.connect(str(endpoint))
                client.sendall(b'HELLO2 a 0 2001::bad 2001::dead\n')
                stdout, stderr = server.communicate(timeout=5)
                self.assertNotEqual(server.returncode, 0)
                self.assertIn('absent from verified', stderr)
                self.assertNotIn('GRANT', (root / 'events').read_text())
            finally:
                client.close()
                if server.poll() is None: server.kill(); server.wait()


if __name__ == '__main__': unittest.main()
