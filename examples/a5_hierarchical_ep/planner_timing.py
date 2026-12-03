"""Optional raw device SYS_CNT diagnostics; never infer a timer frequency."""
import math
import statistics

FIELDS = ('begin', 'prepared', 'loaded', 'solved', 'end_plan', 'published',
          'payload_done', 'engine', 'phase')
ENGINES = {0: 'direct_or_error', 1: 'reference', 2: 'compact64', 3: 'register32'}
INTERVALS = {'prepare': (0, 1), 'load_setup': (1, 2), 'solve': (2, 3),
             'commit': (3, 4), 'plan_total': (0, 4), 'publish': (4, 5),
             'payload_wait': (5, 6)}


def validate_sample(sample):
    if len(sample) != 9 or any(type(x) is not int or x < 0 for x in sample):
        raise ValueError('expected nine nonnegative integer timing words')
    if sample[0] == 0 or any(sample[i] > sample[i+1] for i in range(6)):
        raise ValueError('missing or non-monotonic device timer sample')
    if sample[7] not in ENGINES:
        raise ValueError('unknown planner engine')
    return sample


def summarize_timing(samples, timer_hz=None):
    if not samples:
        raise ValueError('empty timing samples')
    if timer_hz is not None and (not math.isfinite(timer_hz) or timer_hz <= 0):
        raise ValueError('timer_hz must be a positive verified frequency')
    for sample in samples:
        validate_sample(sample)
    medians = {name: statistics.median(s[b]-s[a] for s in samples)
               for name, (a, b) in INTERVALS.items()}
    result = dict(unit='SYS_CNT ticks', samples=len(samples),
                  engine_ids=sorted({s[7] for s in samples}),
                  phase_ids=sorted({s[8] for s in samples}), p50_ticks=medians,
                  includes_boundary_barriers=True)
    if timer_hz is not None:
        result.update(timer_hz=timer_hz, frequency_source='user_supplied_verified',
                      p50_us={k:v*1e6/timer_hz for k,v in medians.items()})
    return result
