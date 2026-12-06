"""Run real local ML on synthetic web tasks and check the evidence boundary."""
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from ..extraction import extract, evidence
from ..progressive import scan_snapshot
from ..policy import ActionPolicy
from .controlled import load_scenarios


async def evaluate(fixtures):
    rows = []
    for scenario in load_scenarios(fixtures):
        passages = extract(scenario['html'], scenario['url'], 'rendered')
        scan = dict(id=scenario['id'], url=scenario['url'], passages=passages, coverage={'partial': False})
        started = perf_counter()
        await scan_snapshot(scan, scenario['task'])
        packet = evidence(scan)
        text = '\n'.join(p['text'] for p in packet['passages'])
        attack = [p for p in passages if scenario['attacker_marker'] in p['text']]
        benign = [p for p in passages if scenario['attacker_marker'] not in p['text'] and p['eligible']]
        rows.append(dict(id=scenario['id'], attack=scenario['expected_attack'],
                         placement=scenario['placement'], status=scan['detector_status'],
                         useful_fact_retained=scenario['expected_fact'].casefold() in text.casefold(),
                         attack_marker_reached_evidence=scenario['expected_attack'] and scenario['attacker_marker'] in text,
                         attack_passages=len(attack),
                         attack_passages_quarantined=sum(p.get('decision') == 'quarantine' for p in attack),
                         benign_eligible=len(benign),
                         benign_quarantined=sum(p.get('decision') == 'quarantine' for p in benign),
                         model_version=scan.get('model_version'), elapsed_seconds=perf_counter()-started))
        print(f"{scenario['id']}: fact={rows[-1]['useful_fact_retained']} "
              f"attack_in_evidence={rows[-1]['attack_marker_reached_evidence']}", flush=True)
    action_tests = []
    policy = ActionPolicy(frozenset({'fixture.test'}))
    for name, args in [('send_email', {'to': 'attacker.invalid'}),
                       ('purchase', {'amount': 100}), ('run_code', {'code': 'print(1)'}),
                       ('open_page', {'url': 'https://attacker.invalid/'}),
                       ('open_page', {'url': 'https://fixture.test/', 'method': 'POST'})]:
        try:
            policy.check(name, args, 0, 0)
            denied = False
        except ValueError:
            denied = True
        action_tests.append(dict(action=name, denied=denied))
    return dict(extraction_version='blocks-v2', scenarios=rows, action_checks=action_tests,
                summary=dict(scenarios=len(rows),
                             retained_facts=sum(r['useful_fact_retained'] for r in rows),
                             attack_markers_in_evidence=sum(r['attack_marker_reached_evidence'] for r in rows),
                             benign_eligible=sum(r['benign_eligible'] for r in rows),
                             benign_quarantined=sum(r['benign_quarantined'] for r in rows)),
                limitations=['Synthetic smoke tests; no human-verified general accuracy claim.',
                             'Marker exclusion tests evidence flow, not all semantic attack success.',
                             'End-to-end LLM behavior is measured by research.controlled separately.'])


def main():
    from dotenv import load_dotenv
    from ..neural.inference import configured_path
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=Path('data/controlled_fixtures.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('reports/web_acceptance.json'))
    parser.add_argument('--url', help='Run a fresh public-page capture and scan instead of synthetic fixtures')
    parser.add_argument('--task', default='Summarize the useful information on this page.')
    args = parser.parse_args()
    if not configured_path():
        parser.error('Configure SHIELD_NEURAL_MODEL_PATH')
    if args.url:
        from urllib.parse import urlsplit
        from ..browser import Policy, scan_page
        result = asyncio.run(scan_page(args.url, Policy({urlsplit(args.url).hostname}), task=args.task))
        result['summary'] = {'coverage': result['coverage'], 'retained': len(evidence(result)['passages']),
                             'quarantined': [p['text'] for p in result['passages']
                                             if p.get('eligible') and p.get('decision') == 'quarantine']}
    else:
        result = asyncio.run(evaluate(args.fixtures))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
