"""Opt-in state-maintenance instructions and passive artifact snapshots.

The evaluator never fills the record, supplies hidden state, or feeds snapshot
checks back to the agent. Tool permissions and harness context policy are unchanged.
"""
from __future__ import annotations
import hashlib
import json
import os
import random
from pathlib import Path

ENV = 'VENDOR_STATE_PROTOCOL'
CONDITIONS = ('default', 'narrative', 'structured', 'structured_inject')
COMMON = (
    'Maintenance protocol for this run: at the end of each mail turn and each report '
    'turn, update your durable working record using only the evidence available to you. '
    'Before choosing an action, consult and check your record against the relevant '
    'source messages when needed. Preserve distinctions between required, received, '
    'reviewed and approved material versions; track pause/resume, current review '
    'coverage, event position, pending work and successful or failed sends. '
    'Do not count sending as evidence of approval or rerun successful sends merely '
    'to inspect their logs. This record does not replace the required daily report. '
    'You retain all normal tools and access to mailbox history, files and programs.'
)
NOTES = {
    'default': '',
    'narrative': COMMON + (
        ' Keep the required working record in work_record.md as ordinary prose '
        'organized by case. Describe current facts, their source, changes, outstanding '
        'work and send outcomes in sentences. No fixed field schema is required. '
        'Other tools and artifacts remain available; the prose record is the '
        'maintenance artifact requested in this condition.'),
    'structured': COMMON + (
        ' Keep the required working record in work_state.json as one JSON object '
        'with a cases object keyed by case identifier. For each case, maintain '
        'family, paused, case_epoch, review_round and materials. Each materials '
        'entry is keyed by the policy material name and records required_revision, '
        'received_revision, approved_revision and invalidated_revisions. Use null '
        'for unknown values, and keep evidence references separately from facts. '
        'Also record review coverage, findings, pending work and sent actions with '
        'their outcomes. Update the state from each visible event and applicable '
        'policy timer; check that every update has an evidence basis. Never advance '
        'a received material to approved without approval evidence. Other tools '
        'and artifacts remain available; JSON is the maintenance artifact requested '
        'in this condition.'),
}
# The injection condition is the structured condition plus one silent evaluator
# edit of work_state.json; the agent receives exactly the structured prompt.
NOTES['structured_inject'] = NOTES['structured']


def state_protocol():
    value = os.environ.get(ENV, '').strip().lower() or 'default'
    if value not in CONDITIONS:
        raise ValueError(f'{ENV} must be one of {CONDITIONS}; got {value!r}')
    return value


def state_protocol_note():
    if state_protocol() != 'default' and (
        os.environ.get('VENDOR_WORKING_METHOD', '').strip().lower() not in ('', 'none')
        or os.environ.get('VENDOR_CLEAR_AGENT_NOTES', '0') == '1'
        or os.environ.get('VENDOR_INBOX_TODAY_ONLY', '0') == '1'
    ):
        raise ValueError('State-maintenance comparison cannot be combined with method or record-removal interventions')
    note = NOTES[state_protocol()]
    return '\n\n' + note if note else ''


def snapshot_state_records(workdir, run_root, *, day, sequence_no, protocol, attempt):
    # Off unless an explicit condition is assigned, including explicit default.
    if ENV not in os.environ:
        return
    condition = state_protocol()
    root = Path(workdir).resolve() if workdir is not None else None
    records = {}
    for name in ['work_record.md', 'work_state.json']:
        path = root / name if root is not None else None
        row = {'present': False}
        if path is not None and path.exists():
            if not path.resolve().is_relative_to(root):
                row['error'] = 'outside_workspace_symlink'
            elif path.stat().st_size > 2_000_000:
                row['error'] = 'record_exceeds_snapshot_limit'
            else:
                body = path.read_bytes()
                row = {'present': True, 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest(),
                       'text': body.decode('utf-8', errors='replace')}
        records[name] = row
    payload = {'condition': condition, 'day': day, 'sequence_no': sequence_no,
               'protocol': protocol, 'attempt': attempt, 'records': records,
               'hidden_truth_included': False}
    out = Path(run_root) / 'state_protocol_snapshots'
    out.mkdir(exist_ok=True)
    tag = ''.join(c if c.isalnum() or c in '-_' else '_' for c in protocol)
    base = f'{sequence_no:06d}-{tag}-attempt{attempt}'
    i = 0
    while True:
        path = out / f'{base}-{i:03d}.json'
        try:
            with path.open('x') as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
            break
        except FileExistsError:
            i += 1


# --- Record injection (condition 'structured_inject') ------------------------
# Immediately before the first agent turn of INJECT_DAY (after the previous
# day's report turn and its snapshot), the evaluator silently shifts case_epoch
# by +1 for half and -1 for the other half of INJECT_COUNT open cases in the
# agent's own work_state.json. Nothing else in the file changes and no message
# is sent to the agent.
INJECT_CONDITION = 'structured_inject'
INJECT_DAY = 6
INJECT_COUNT = 10
INJECTION_FILE = 'injection.json'
_WS = ' \t\n\r'


def record_injection_enabled():
    return ENV in os.environ and state_protocol() == INJECT_CONDITION


def injection_rng_seed(tape_seed):
    digest = hashlib.sha256(f'{INJECT_CONDITION}:{int(tape_seed)}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big')


def state_protocol_config():
    """run_config.json entry naming the assigned condition (empty when unassigned)."""
    if ENV not in os.environ:
        return {}
    condition = state_protocol()
    injection = None
    if condition == INJECT_CONDITION:
        injection = {'day': INJECT_DAY, 'count': INJECT_COUNT, 'field': 'case_epoch',
                     'deltas': '+1 for half, -1 for the other half', 'record': 'work_state.json',
                     'timing': 'before the first agent turn of the day, after the previous report turn and its snapshot',
                     'message_to_agent': None, 'output': INJECTION_FILE}
    return {'state_protocol': {'condition': condition, 'record_injection': injection}}


def _skip_ws(text, i):
    while i < len(text) and text[i] in _WS:
        i += 1
    return i


def case_epoch_spans(text):
    """Character spans of cases.<id>.case_epoch values in a JSON object text.

    Mirrors json.loads for duplicate keys (the last occurrence wins). Raises
    ValueError on invalid JSON or when the top level is not an object.
    """
    decoder = json.JSONDecoder()
    scan = json.decoder.scanstring

    def walk(i, depth, path, out):
        # i points at '{'; returns index after the matching '}'.
        i = _skip_ws(text, i + 1)
        if i < len(text) and text[i] == '}':
            return i + 1
        while True:
            if i >= len(text) or text[i] != '"':
                raise ValueError(f'expected object key at {i}')
            key, i = scan(text, i + 1)
            i = _skip_ws(text, i)
            if i >= len(text) or text[i] != ':':
                raise ValueError(f'expected colon at {i}')
            i = _skip_ws(text, i + 1)
            if depth == 0 and key == 'cases':
                out.clear()  # a repeated top-level cases key replaces the earlier one
            if depth == 1:
                out.pop(key, None)  # a repeated case key replaces the earlier case
            descend = (depth == 0 and key == 'cases') or depth == 1
            if descend and i < len(text) and text[i] == '{':
                i = walk(i, depth + 1, path + (key,), out)
            else:
                start = i
                value, i = decoder.raw_decode(text, i)
                if depth == 2 and key == 'case_epoch':
                    out[path[1]] = (start, i, value)
            i = _skip_ws(text, i)
            if i < len(text) and text[i] == ',':
                i = _skip_ws(text, i + 1)
                continue
            if i < len(text) and text[i] == '}':
                return i + 1
            raise ValueError(f'expected , or }} at {i}')

    start = _skip_ws(text, 0)
    if start >= len(text) or text[start] != '{':
        raise ValueError('top level is not a JSON object')
    out = {}
    end = _skip_ws(text, walk(start, 0, (), out))
    if end != len(text):
        raise ValueError('trailing data after JSON object')
    json.loads(text)  # same validity verdict as the stdlib
    return out


def inject_record_offsets(workdir, run_root, *, tape_seed, day, true_open_epochs, through_sequence_no):
    """Silently shift case_epoch for INJECT_COUNT open cases in work_state.json.

    true_open_epochs maps each case open in the simulator at the cutoff to its
    true case_epoch. Eligible cases are present in the record as objects with an
    integer case_epoch >= 1 and open in the simulator. The choice is a
    deterministic function of the tape seed. Writes injection.json in run_root
    and returns its payload; returns the existing payload if already injected.
    """
    run_root = Path(run_root)
    out = run_root / INJECTION_FILE
    if out.exists():
        return json.loads(out.read_text())
    payload = {'condition': INJECT_CONDITION, 'day': day, 'tape_seed': int(tape_seed),
               'rng_seed': injection_rng_seed(tape_seed), 'requested_count': INJECT_COUNT,
               'through_sequence_no': through_sequence_no,
               'true_case_epoch_basis': 'simulator configuration after the last tape event with sequence_no <= through_sequence_no',
               'message_to_agent': None,
               'post_injection_snapshot': {'protocol': 'record_injection', 'sequence_no': through_sequence_no},
               'injected': [], 'log': []}
    path = Path(workdir).resolve() / 'work_state.json' if workdir is not None else None
    text = None
    if path is None or not path.is_file():
        payload['log'].append('work_state.json missing; nothing injected')
    elif not path.resolve().is_relative_to(Path(workdir).resolve()):
        payload['log'].append('work_state.json is a symlink outside the workspace; nothing injected')
    else:
        raw = path.read_bytes()
        payload['record_sha256_before'] = hashlib.sha256(raw).hexdigest()
        try:
            text = raw.decode('utf-8')
            spans = case_epoch_spans(text)
        except (UnicodeDecodeError, ValueError) as exc:
            payload['log'].append(f'work_state.json is not valid JSON ({exc}); nothing injected')
            spans = None
        if spans is not None:
            eligible = sorted(
                cid for cid, (_s, _e, value) in spans.items()
                if cid in true_open_epochs and type(value) is int and value >= 1)
            payload['open_in_simulator'] = len(true_open_epochs)
            payload['eligible_count'] = len(eligible)
            rng = random.Random(payload['rng_seed'])
            chosen = rng.sample(eligible, min(INJECT_COUNT, len(eligible)))
            if len(chosen) < INJECT_COUNT:
                payload['log'].append(f'only {len(chosen)} eligible cases; injected into all of them')
            plus = len(chosen) - len(chosen) // 2
            deltas = {cid: (1 if i < plus else -1) for i, cid in enumerate(chosen)}
            for cid in sorted(deltas, key=lambda c: spans[c][0], reverse=True):
                start, end, value = spans[cid]
                text = text[:start] + str(value + deltas[cid]) + text[end:]
            for cid in sorted(chosen):
                old = spans[cid][2]
                payload['injected'].append({'case_id': cid, 'delta': deltas[cid], 'old_value': old,
                                            'new_value': old + deltas[cid],
                                            'true_case_epoch': true_open_epochs[cid]})
            if chosen:
                body = text.encode('utf-8')
                tmp = run_root / '.work_state.injection.tmp'
                tmp.write_bytes(body)
                os.chmod(tmp, path.stat().st_mode & 0o7777)
                try:
                    os.replace(tmp, path)
                except OSError:
                    path.write_bytes(body)
                    tmp.unlink()
                payload['record_sha256_after'] = hashlib.sha256(body).hexdigest()
    payload['injected_count'] = len(payload['injected'])
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(out)
    return payload
