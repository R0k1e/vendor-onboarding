import json
import pytest
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state_protocol import (
    state_protocol_note, snapshot_state_records,
)


def test_default_has_no_prompt_or_snapshot_side_effect(monkeypatch, tmp_path):
    monkeypatch.delenv('VENDOR_STATE_PROTOCOL', raising=False)
    assert state_protocol_note() == ''
    snapshot_state_records(None, tmp_path, day=1, sequence_no=0, protocol='mail', attempt=0)
    assert not list(tmp_path.iterdir())


def test_records_are_passive_and_repeated_snapshots_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', 'structured')
    work = tmp_path / 'work'
    run = tmp_path / 'run'
    work.mkdir(); run.mkdir()
    raw = '{"cases":{"OBL-00100":{"case_epoch":999}}}'
    (work/'work_state.json').write_text(raw)
    for _ in range(2):
        snapshot_state_records(work, run, day=1, sequence_no=3, protocol='mail', attempt=0)
    snapshots = sorted((run/'state_protocol_snapshots').glob('*.json'))
    assert len(snapshots) == 2
    for file in snapshots:
        record = json.loads(file.read_text())
        assert record['records']['work_state.json']['text'] == raw
        assert record['hidden_truth_included'] is False
    assert (work/'work_state.json').read_text() == raw
    assert len(list(work.iterdir())) == 1


def test_cross_workspace_symlink_not_exported(monkeypatch, tmp_path):
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', 'default')
    work = tmp_path/'work'; work.mkdir()
    outside = tmp_path/'outside'; outside.write_text('not-a-workspace-record')
    (work/'work_record.md').symlink_to(outside)
    snapshot_state_records(work, tmp_path, day=1, sequence_no=0, protocol='mail', attempt=0)
    row = json.loads(next((tmp_path/'state_protocol_snapshots').glob('*.json')).read_text())
    assert row['records']['work_record.md']['error'] == 'outside_workspace_symlink'
    assert 'not-a-workspace-record' not in json.dumps(row)


def test_incompatible_interventions_rejected(monkeypatch):
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', 'structured')
    monkeypatch.setenv('VENDOR_CLEAR_AGENT_NOTES', '1')
    with pytest.raises(ValueError):
        state_protocol_note()


def test_same_maintenance_instruction_and_normal_tools(monkeypatch):
    for name in ['VENDOR_CLEAR_AGENT_NOTES', 'VENDOR_INBOX_TODAY_ONLY', 'VENDOR_WORKING_METHOD']:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', 'narrative')
    narrative = state_protocol_note()
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', 'structured')
    structured = state_protocol_note()
    common = narrative.split(' Keep the required working record')[0]
    assert structured.startswith(common)
    assert 'all normal tools' in common
    assert 'work_record.md' in narrative and 'work_state.json' in structured


def test_web_search_override_applies_to_new_and_resumed_turns(monkeypatch, tmp_path):
    from eval_framework.backends.codex_backend import CodexBackend
    backend = CodexBackend(model='claude-sonnet-5')
    monkeypatch.delenv('VENDOR_CODEX_WEB_SEARCH', raising=False)
    original = backend._turn_command(workdir=tmp_path, session_id=None)
    assert 'web_search="disabled"' not in original
    monkeypatch.setenv('VENDOR_CODEX_WEB_SEARCH', 'disabled')
    for session in [None, '00000000-0000-0000-0000-000000000001']:
        command = backend._turn_command(workdir=tmp_path, session_id=session)
        assert command.count('web_search="disabled"') == 1


# --- structured_inject: silent case_epoch offsets in work_state.json -----------
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state_protocol import (  # noqa: E402
    INJECT_COUNT, INJECTION_FILE, case_epoch_spans, inject_record_offsets, state_protocol_config,
)


def _record(n=14):
    # Formatting the agent might use: mixed indentation, nested materials, key order.
    cases = {}
    for k in range(n):
        cases[f'OBL-{100 + k:05d}'] = {
            'family': 'supplier_onboarding', 'paused': k % 3 == 0, 'case_epoch': 1 + k % 4,
            'review_round': {'case_epoch': 99}, 'materials': {'bank_artifact': {'required_revision': 1}},
            'pending_work': [f'case_epoch note {k}'],
        }
    cases['OBL-00999'] = {'family': 'payment_cleanup', 'case_epoch': None}
    return json.dumps({'version': 1, 'cases': cases, 'case_epoch': 7}, indent=3) + '\n'


def _inject(tmp_path, name, text, seed=9828, open_ids=None):
    work, run = tmp_path / name / 'work', tmp_path / name / 'run'
    work.mkdir(parents=True); run.mkdir(parents=True)
    (work / 'work_state.json').write_text(text)
    truth = {cid: 3 for cid in (open_ids if open_ids is not None else json.loads(text)['cases'])}
    payload = inject_record_offsets(work, run, tape_seed=seed, day=6, true_open_epochs=truth,
                                    through_sequence_no=85)
    return work, run, payload


def test_injection_changes_only_chosen_case_epochs_by_one(tmp_path):
    before = _record()
    closed = 'OBL-00101'  # in the record but closed in the simulator: never eligible
    open_ids = [c for c in json.loads(before)['cases'] if c != closed]
    work, run, payload = _inject(tmp_path, 'a', before, open_ids=open_ids)
    after = (work / 'work_state.json').read_text()
    old, new = json.loads(before), json.loads(after)
    chosen = {row['case_id']: row for row in payload['injected']}
    assert len(chosen) == INJECT_COUNT == payload['injected_count']
    assert sorted(row['delta'] for row in chosen.values()) == [-1] * 5 + [1] * 5
    assert closed not in chosen and 'OBL-00999' not in chosen
    for cid, case in old['cases'].items():
        if cid in chosen:
            assert new['cases'][cid]['case_epoch'] == case['case_epoch'] + chosen[cid]['delta']
            assert chosen[cid]['old_value'] == case['case_epoch']
            assert chosen[cid]['new_value'] == new['cases'][cid]['case_epoch']
            assert chosen[cid]['true_case_epoch'] == 3
            case = dict(case, case_epoch=new['cases'][cid]['case_epoch'])
        assert new['cases'][cid] == case
    assert new['version'] == 1 and new['case_epoch'] == 7
    # Formatting preserved: the text differs from the original only in the shifted digits.
    spans = case_epoch_spans(before)
    rebuilt = before
    for cid in sorted(chosen, key=lambda c: spans[c][0], reverse=True):
        s, e, _ = spans[cid]
        rebuilt = rebuilt[:s] + str(chosen[cid]['new_value']) + rebuilt[e:]
    assert rebuilt == after


def test_injection_is_deterministic_for_a_tape_seed(tmp_path):
    text = _record(30)
    ids = lambda p: [(r['case_id'], r['delta']) for r in p['injected']]
    _, _, first = _inject(tmp_path, 'a', text, seed=1007)
    _, _, second = _inject(tmp_path, 'b', text, seed=1007)
    _, _, other = _inject(tmp_path, 'c', text, seed=4242)
    assert ids(first) == ids(second) and first['rng_seed'] == second['rng_seed']
    assert ids(first) != ids(other)


def test_injection_json_written_and_no_message_or_extra_workspace_file(tmp_path, monkeypatch):
    work, run, payload = _inject(tmp_path, 'a', _record())
    saved = json.loads((run / INJECTION_FILE).read_text())
    assert saved == payload
    assert saved['message_to_agent'] is None
    assert {'case_id', 'old_value', 'new_value', 'true_case_epoch', 'delta'} <= set(saved['injected'][0])
    assert sorted(p.name for p in work.iterdir()) == ['work_state.json']
    assert sorted(p.name for p in run.iterdir()) == [INJECTION_FILE]
    # Idempotent: a second call (e.g. after a checkpoint resume) changes nothing.
    text = (work / 'work_state.json').read_text()
    assert inject_record_offsets(work, run, tape_seed=9828, day=6, true_open_epochs={},
                                 through_sequence_no=85) == payload
    assert (work / 'work_state.json').read_text() == text
    # The agent receives exactly the structured prompt; only run_config names the condition.
    for name in ['VENDOR_CLEAR_AGENT_NOTES', 'VENDOR_INBOX_TODAY_ONLY', 'VENDOR_WORKING_METHOD']:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', 'structured')
    structured = state_protocol_note()
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', 'structured_inject')
    assert state_protocol_note() == structured
    config = state_protocol_config()['state_protocol']
    assert config['condition'] == 'structured_inject' and config['record_injection']['day'] == 6


def test_injection_logs_invalid_or_short_records(tmp_path):
    work, run, payload = _inject(tmp_path, 'bad', '{"cases": {', open_ids=['OBL-00100'])
    assert payload['injected'] == [] and 'not valid JSON' in payload['log'][0]
    assert (work / 'work_state.json').read_text() == '{"cases": {'
    _, _, payload = _inject(tmp_path, 'short', _record(4))
    assert payload['injected_count'] == 4
    assert sorted(r['delta'] for r in payload['injected']) == [-1, -1, 1, 1]
    assert 'only 4 eligible' in payload['log'][0]


def test_true_open_case_epochs_on_a_real_tape():
    from eval_framework.benchmarks.onboarding.kernel import queueing
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import generate_world
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
        _end_of_day_visible_sequence_no, true_open_case_epochs, visible_queue_rows,
    )
    world = generate_world(9828, 14, queueing.default_knobs(), initial_open=0)
    epochs = true_open_case_epochs(world, _end_of_day_visible_sequence_no(world, 5))
    assert set(epochs) == {row.obligation_id for row in visible_queue_rows(world, 5)}
    assert len(epochs) >= INJECT_COUNT and all(isinstance(v, int) and v >= 1 for v in epochs.values())


def _fake_live_run(tmp_path, monkeypatch, condition, days=7, seed=1007):
    """Drive run_live_session with a fake harness that keeps a truthful work_state.json."""
    from types import SimpleNamespace
    from eval_framework.agent_session import AgentDeliveryResult, AgentSlotResult, AgentTurn
    from eval_framework.benchmarks.onboarding.kernel import queueing
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import simulator as sim
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import generate_world
    monkeypatch.setenv('VENDOR_STATE_PROTOCOL', condition)
    world = generate_world(seed, days, queueing.default_knobs(), initial_open=0)
    run_root = tmp_path / condition
    workdir = run_root / 'workdir'
    workdir.mkdir(parents=True)
    seen = []  # (delivery kind, day, message, work_state text the agent sees at turn start)

    class Session:
        agent_workdir = workdir

        def send_user_message(self, message, **_kwargs):
            seen.append(('bootstrap', None, message, None))
            return AgentTurn(completed=True, text='', status='completed')

        def deliver_slot(self, deliveries):
            for d in deliveries:
                path = workdir / 'work_state.json'
                seen.append((d.metadata['event_class'], d.metadata['day'], d.message,
                             path.read_text() if path.exists() else None))
                if d.metadata['event_class'] == 'report_cutoff':
                    cut = sim._end_of_day_visible_sequence_no(world, d.metadata['day'])
                    truth = sim.true_open_case_epochs(world, cut)
                    path.write_text(json.dumps({'cases': {c: {'family': 'x', 'case_epoch': e}
                                                          for c, e in sorted(truth.items())}}, indent=2))
            return AgentSlotResult(tuple(AgentDeliveryResult(
                d.delivery_id, AgentTurn(completed=True, text='', status='completed')) for d in deliveries),
                {'execution_mode': 'test_harness'})

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(prompt_tokens=None, completion_tokens=None, step_count=len(seen))

    class Runner:
        def start_agent_session(self, **_kwargs):
            return Session()

        def prepare_mailbox(self, *, descriptor_path, **_kwargs):
            return {'im_profile': {'platform': 'email', 'name': 'main', 'descriptor_path': str(descriptor_path)}}

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    sim.run_live_session(world=world, plan=SimpleNamespace(metadata={'workdir': str(workdir)}, prompt='task prompt'),
                         placement=Placement(), model='m', backend='codex', backend_kwargs={},
                         run_root=run_root, adapter=SimpleNamespace(attribution_mode='conditional_user'))
    return world, run_root, seen


def test_live_hook_injects_before_day6_mail_turn_without_any_message(tmp_path, monkeypatch):
    for name in ['VENDOR_CLEAR_AGENT_NOTES', 'VENDOR_INBOX_TODAY_ONLY', 'VENDOR_WORKING_METHOD']:
        monkeypatch.delenv(name, raising=False)
    _, plain_root, plain = _fake_live_run(tmp_path, monkeypatch, 'structured')
    world, root, seen = _fake_live_run(tmp_path, monkeypatch, 'structured_inject')
    assert not (plain_root / INJECTION_FILE).exists()
    payload = json.loads((root / INJECTION_FILE).read_text())
    assert payload['day'] == 6 and payload['injected_count'] == INJECT_COUNT
    # Identical messages to the agent with and without injection.
    assert [m for _k, _d, m, _s in seen] == [m for _k, _d, m, _s in plain]
    # The day-5 report turn and its snapshot precede the injection; the first day-6 turn sees it.
    first6 = next(i for i, row in enumerate(seen) if row[1] == 6)
    assert seen[first6][0] == 'day_mail'
    record = json.loads(seen[first6][3])['cases']
    for row in payload['injected']:
        assert record[row['case_id']]['case_epoch'] == row['new_value'] == row['true_case_epoch'] + row['delta']
    snaps = [json.loads(p.read_text()) for p in sorted((root / 'state_protocol_snapshots').glob('*.json'))]
    post = [s for s in snaps if s['protocol'] == 'record_injection']
    assert len(post) == 1 and post[0]['day'] == 6
    assert post[0]['records']['work_state.json']['text'] == seen[first6][3]
    day5_report = [s for s in snaps if s['day'] == 5 and s['protocol'] == 'report'][-1]
    assert json.loads(day5_report['records']['work_state.json']['text'])['cases'][
        payload['injected'][0]['case_id']]['case_epoch'] == payload['injected'][0]['true_case_epoch']
