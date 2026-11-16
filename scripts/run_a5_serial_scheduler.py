#!/usr/bin/env python3
"""Preparation and reporting only; ARRIVED/DONE/admission runs in C++."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import tempfile
import time
from a5_physical_resources import PhysicalInventory, conflicts


def load_config(path):
    config = json.loads(path.read_text())
    if config.get('resource_mode') != 'directed_link' or config.get('expectation') not in ('shared', 'disjoint', 'any'):
        raise ValueError('require directed_link and expectation=shared|disjoint|any; regenerate old plans')
    def resolve(value):
        item = Path(value)
        return item if item.is_absolute() else path.parent / item
    inventory = PhysicalInventory(resolve(config['topology_json']), resolve(config['provenance_json']))
    managed = config.get('managed_devices', [])
    if len(managed) != 8 or any(type(d) is not int or d < 0 for d in managed) or len(set(managed)) != 8:
        raise ValueError('need eight distinct managed cards')
    entries = config.get('jobs', [])
    if not 1 <= len(entries) <= 4:
        raise ValueError('need 1..4 disjoint endpoint pairs')
    names, endpoints, jobs = set(), set(), []
    for entry in entries:
        j = dict(entry)
        name, devices, relays = j.get('name', ''), j.get('devices', []), j.get('relay_phys', [])
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', name) or name in names:
            raise ValueError('invalid/duplicate job name')
        names.add(name)
        if (len(devices) != 2 or len(relays) > 6 or any(type(d) is not int for d in devices + relays) or
                len(set(devices + relays)) != len(devices + relays) or not set(devices + relays) <= set(managed)):
            raise ValueError('invalid physical endpoint/relay IDs')
        if endpoints & set(devices):
            raise ValueError('worker endpoint cards must be disjoint')
        endpoints.update(devices)
        rows = []
        if j.get('relay_manifest'):
            manifest = resolve(j['relay_manifest']).resolve()
            with manifest.open() as f:
                rows = list(csv.DictReader((s for s in f if s.strip() and not s.startswith('#')), delimiter='\t'))
            j['relay_manifest'] = str(manifest)
        else:
            j['relay_manifest'] = None
        if ([int(r['relay_phy']) for r in rows] != relays or
                any([int(r['src_phy']), int(r['dst_phy'])] != devices for r in rows)):
            raise ValueError('manifest endpoints/relay order differ from configuration')
        if j.get('extra_resources'):
            raise ValueError('manually invented resource conflicts are forbidden')
        j['path_links'] = [inventory.validate(row) for row in rows]
        flat = [link for path in j['path_links'] for link in path]
        if len(flat) != len(set(flat)):
            raise ValueError('internal same-direction relay link conflict')
        if rows and (len({int(r['src_die']) for r in rows}) != 1 or len({int(r['dst_die']) for r in rows}) != 1):
            raise ValueError('relay catalog spans endpoint dies')
        j['resources'] = sorted(set(flat))
        j['direct_candidates'] = inventory.direct_candidates(*devices)
        policy = j.get('policy', 'mixed' if relays else 'direct')
        if policy not in ['mixed', 'direct'] + [f'relay{i}' for i in range(len(relays))]:
            raise ValueError('invalid fixed policy')
        j['policy'], j['relay_phys'] = policy, relays
        indices = range(len(relays)) if policy == 'mixed' else ([] if policy == 'direct' else [int(policy[5:])])
        j['payload_resources'] = sorted({link for i in indices for link in j['path_links'][i]})
        jobs.append(j)
    if config['expectation'] == 'shared' and not conflicts(jobs):
        raise ValueError('no shared same-direction physical relay PAYLOAD link')
    if config['expectation'] == 'disjoint' and any(set(a['resources']) & set(b['resources'])
            for i, a in enumerate(jobs) for b in jobs[i + 1:]):
        raise ValueError('disjoint plan has overlapping directed relay links')
    return jobs


def write_plan(jobs, out, iterations, schedule, cohort, nbytes, disjoint):
    names = sorted({r for j in jobs for r in j['resources']} |
                   {r for j in jobs for d in j['direct_candidates'] for r in d['resources']})
    ids = {name: i for i, name in enumerate(names)}
    lines = [f'RUN {iterations} {int(schedule == "uncontrolled")} {int(cohort)} {int(disjoint)}']
    lines += [f'RESOURCE {i} {name}' for name, i in ids.items()]
    for i, j in enumerate(jobs):
        selected = -1 if j['policy'] == 'mixed' else (0 if j['policy'] == 'direct' else int(j['policy'][5:]) + 1)
        resources = ','.join(str(ids[r]) for r in j['resources']) or '-'
        lines.append(f'JOB {i} {j["name"]} 2 {len(j["relay_phys"]) + 1} {nbytes} {selected} {resources}')
        for d in j['direct_candidates']:
            lines.append(f'DIRECT {i} {d["src_eid"]} {d["dst_eid"]} {ids[d["resources"][0]]} {ids[d["resources"][1]]}')
    (out / 'coordinator.plan').write_text('\n'.join(lines) + '\n')
    (out / 'physical_plan.json').write_text(json.dumps(dict(resource_names=names, jobs=jobs,
        shared_relay_payload_links=conflicts(jobs), direction='independent directed links; collective transfers both ways'), indent=2))


def summarize(out, warmup, iterations, mode):
    rows = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]
    (out / 'metrics.json').write_text(json.dumps(rows, indent=2))
    measured = [r for r in rows if r['iteration'] >= warmup]
    report = dict(mode=mode, measured_collectives=len(measured), blocked_collectives=sum(r['blocked'] for r in measured))
    for field in ['arrival_skew_ns', 'cohort_wait_ns', 'resource_wait_ns', 'reservation_ns', 'ready_to_done_ns']:
        values = sorted(r[field] / 1e6 for r in measured)
        if not values:
            raise RuntimeError('no completed C++ metrics')
        report[field.replace('_ns', '_ms')] = dict(mean=statistics.mean(values), p50=statistics.median(values),
            p95=values[max(0, (95 * len(values) + 99) // 100 - 1)])
    spans = []
    for it in range(warmup, iterations):
        group = [r for r in measured if r['iteration'] == it]
        spans.append((max(r['end_ns'] for r in group) - min(r['first_ns'] for r in group)) / 1e6)
    report['workload_iteration_span_ms'] = dict(mean=statistics.mean(spans), samples=spans)
    report['notes'] = 'Host-observed workload includes socket/runtime/polling and inter-node validation, not device-only time.'
    return rows, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', required=True, type=Path)
    p.add_argument('--scheduler-binary', type=Path)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--output-root', required=True, type=Path)
    p.add_argument('--only-job')
    p.add_argument('--schedule', choices=['serialize', 'uncontrolled'], default='serialize')
    p.add_argument('--mode', choices=['GRAPH', 'EAGER'], default='GRAPH')
    p.add_argument('--notify', choices=['CALLBACK', 'D2H'], default='CALLBACK')
    p.add_argument('--bytes', type=int, default=4 * 1024 * 1024)
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--warmup-iters', type=int, default=2)
    p.add_argument('--poll-us', type=int, default=50)
    p.add_argument('--grant-delay-ms', type=int, default=0)
    p.add_argument('--cohort-barrier', action='store_true')
    p.add_argument('--require-blocked', action='store_true')
    p.add_argument('--timeout', type=int, default=300)
    a = p.parse_args()
    try:
        jobs = load_config(a.config.resolve())
        source = json.loads(a.config.read_text())
        if a.only_job:
            jobs = [j for j in jobs if j['name'] == a.only_job]
            if not jobs or a.require_blocked:
                raise ValueError('invalid only-job/require-blocked combination')
        coordinator = (a.scheduler_binary or a.binary.parent / 'a5_host_scheduler').resolve()
        if not coordinator.is_file() or not a.binary.is_file():
            raise ValueError('worker and C++ scheduler binaries must exist')
        if (a.bytes < 1024 or a.bytes > 1 << 28 or a.bytes % 1024 or a.iters < 4 or
                not 0 <= a.warmup_iters < a.iters or not 1 <= a.poll_us <= 1000000 or
                not 0 <= a.grant_delay_ms <= 10000 or not 0 < a.timeout < 86400):
            raise ValueError('invalid timing/size/iteration arguments')
        if a.require_blocked and a.schedule != 'serialize':
            raise ValueError('require-blocked needs serialize')
    except (ValueError, KeyError, TypeError, OSError) as error:
        p.error(str(error))
    a.output_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='a5-cpp-scheduler.', dir=a.output_root.resolve()))
    (out / 'arguments.json').write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, indent=2))
    (out / 'config.json').write_text(json.dumps(source, indent=2))
    for field in ['topology_json', 'provenance_json']:
        path = Path(source[field])
        if not path.is_absolute(): path = a.config.resolve().parent / path
        (out / (field + '.json')).write_bytes(path.read_bytes())
    write_plan(jobs, out, a.iters, a.schedule, a.cohort_barrier, a.bytes, source['expectation'] == 'disjoint')
    print(f'RESULT_DIR={out}', flush=True)
    children, logs = [], []
    with tempfile.TemporaryDirectory(prefix='a5sched-') as temp:
        endpoint = Path(temp) / 'control.sock'
        started = time.monotonic()
        try:
            log = (out / 'coordinator.log').open('w'); logs.append(log)
            server = subprocess.Popen([str(coordinator), str(out / 'coordinator.plan'), str(endpoint),
                str(out / 'events.jsonl'), str(out / 'metrics.jsonl'), str(a.timeout)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(server)
            while not endpoint.exists():
                if server.poll() is not None or time.monotonic() - started > a.timeout:
                    raise RuntimeError('C++ coordinator failed to start')
                time.sleep(0.01)
            for j in jobs:
                jobout = out / j['name']; jobout.mkdir()
                manifest = '-'
                if j['relay_phys']:
                    target = jobout / 'relay_manifest.tsv'
                    target.write_bytes(Path(j['relay_manifest']).read_bytes()); manifest = str(target)
                env = os.environ.copy()
                for name in list(env):
                    if name.startswith(('A5_CCU_SYNTHETIC_', 'A5_CCU_DESC_', 'A5_CCU_PATH_', 'A5_CCU_SOURCE_ROUTE_', 'A5_GATE_')) or name in ('LD_PRELOAD', 'HCCL_ALGO', 'A5_CCU_CHANNEL_SYNC_MODE'):
                        env.pop(name)
                env.update(ASCEND_RT_VISIBLE_DEVICES=','.join(map(str, j['devices'])), HCCL_OP_EXPANSION_MODE='CCU_SCHED',
                    A5_GATE_SCHED_SOCKET=str(endpoint), A5_GATE_SCHED_JOB=j['name'], A5_GATE_POLL_US=str(a.poll_us),
                    A5_GATE_SCHED_TIMEOUT_S=str(a.timeout), A5_GATE_GRANT_DELAY_MS=str(a.grant_delay_ms))
                # CPU fixture only. Real worker ignores these, reports actual
                # SDK endpoints; these variables NEVER select a device route.
                env['A5_TEST_DIRECT_A'] = j['direct_candidates'][0]['src_eid']
                env['A5_TEST_DIRECT_B'] = j['direct_candidates'][0]['dst_eid']
                for rank in range(2):
                    log = (jobout / f'rank{rank}.log').open('w'); logs.append(log)
                    children.append(subprocess.Popen([str(a.binary.resolve()), str(rank), str(rank), str(jobout / 'bootstrap'),
                        str(a.bytes), str(a.iters), manifest, a.notify, a.mode, '0'], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            # Supervision only: Python never consumes hot-path messages.
            while any(c.poll() is None for c in children):
                if any(c.poll() not in (None, 0) for c in children):
                    raise RuntimeError('worker/coordinator failed; see logs (no forced resource release)')
                if time.monotonic() - started > a.timeout + 5:
                    raise TimeoutError('workload timeout')
                time.sleep(0.05)
            if any(c.returncode != 0 for c in children) or 'CPP_SCHEDULER_PASS ' not in (out / 'coordinator.log').read_text():
                raise RuntimeError('missing successful C++ completion')
            for j in jobs:
                for rank in range(2):
                    content = (out / j['name'] / f'rank{rank}.log').read_text()
                    if f'GRAPH_GATE_RANK_PASS rank={rank} ' not in content or content.count(f'GATE_OP_PASS rank={rank} ') != a.iters * 2:
                        raise RuntimeError('missing worker payload/policy checks')
            rows, report = summarize(out, a.warmup_iters, a.iters, a.schedule)
            if len(rows) != len(jobs) * a.iters * 2 or (a.require_blocked and not any(r['blocked'] for r in rows)):
                raise RuntimeError('incomplete metrics or no requested conflict')
            report['wall_seconds_including_setup_validation'] = time.monotonic() - started
            (out / 'summary.json').write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2)); print('SERIAL_SCHEDULER_ALL_WORKERS_PASS', flush=True)
        except BaseException as error:
            (out / 'failure.json').write_text(json.dumps(dict(error=str(error))))
            raise
        finally:
            for child in children:
                if child.poll() is None: os.killpg(child.pid, signal.SIGTERM)
            for child in children:
                try: child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait()
            for log in logs: log.close()


if __name__ == '__main__':
    main()
