import asyncio
import socket
from unittest.mock import AsyncMock, Mock

import pytest

from webagent_shield.agent import Gateway
from webagent_shield.browser import Policy


def test_dynamic_discovery_filters_private_and_unsearched_urls(monkeypatch):
    def resolve(host, port):
        address = '127.0.0.1' if host == 'private.test' else '93.184.216.34'
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', (address, port))]

    monkeypatch.setattr(socket, 'getaddrinfo', resolve)
    policy = Policy(set(), dynamic=True, max_hosts=1)
    response = Mock()
    response.json.return_value = {'results': [
        {'url': 'https://public.test/item', 'title': 'Item', 'content': 'Fact'},
        {'url': 'http://private.test/', 'title': 'Private'},
        {'url': 'https://second.test/item', 'title': 'Second'}]}
    client = AsyncMock()
    client.post.return_value = response
    run = {'id': 'run', 'blocked_urls': []}
    gateway = Gateway(policy, 'test', client, run=run)

    async def check():
        monkeypatch.setattr('webagent_shield.agent.inspect', lambda passages: {
            'detector_status': 'trained', 'passages': [dict(p, decision='keep') for p in passages]})
        await gateway.execute('search_web', {'query': 'products'})
        assert 'include_domains' not in client.post.await_args.kwargs['json']
        assert gateway.search_results == ['https://public.test/item', 'https://second.test/item']
        with pytest.raises(ValueError):
            await policy.approve_open('https://invented.test/')
        await policy.approve_open('https://public.test/item')
        with pytest.raises(ValueError):
            await policy.approve_open('https://second.test/item')
        assert policy.discovered_hosts == {'public.test'}
        assert any('private.test' in item['url'] for item in run['blocked_urls'])

    asyncio.run(check())


def test_dynamic_scope_does_not_persist_between_runs(monkeypatch):
    monkeypatch.setattr(socket, 'getaddrinfo', lambda host, port: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', port))])

    async def check():
        first = Policy(set(), dynamic=True)
        await first.accept_candidate('https://public.test/item')
        await first.approve_open('https://public.test/item')
        second = Policy(set(), dynamic=True)
        with pytest.raises(ValueError):
            await second.approve_open('https://public.test/item')

    asyncio.run(check())


def test_dynamic_run_accepts_user_url_without_allowed_hosts(monkeypatch, tmp_path):
    import webagent_shield.agent as agent_module
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('BROWSING_MODE', 'dynamic')
    monkeypatch.setenv('ALLOWED_HOSTS', '')
    for key in ('LLM_API_KEY', 'LLM_MODEL', 'TAVILY_API_KEY'):
        monkeypatch.setenv(key, 'test')
    monkeypatch.setattr(Policy, 'validate_public', AsyncMock(return_value='public.test'))
    page = 'https://public.test/product'
    scan = {'id': 'scan', 'url': page, 'coverage': {'scan_status': 'complete'},
            'detector_status': 'trained', 'findings': [], 'passages': [
                {'id': 'fact', 'text': 'Product costs 20 dollars.', 'url': page,
                 'eligible': True, 'decision': 'keep'}]}
    monkeypatch.setattr(agent_module, 'scan_page', AsyncMock(return_value=scan))

    class Reply:
        def __init__(self, message):
            self.message = message
        def json(self):
            return {'choices': [{'message': self.message, 'finish_reason': 'stop'}]}

    async def complete(client, messages, require_answer=False, **kwargs):
        if require_answer:
            return Reply({'role': 'assistant', 'content': '20 dollars.'})
        return Reply({'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'open', 'function': {'name': 'open_page',
                                       'arguments': '{"url":"https://public.test/product"}'}}]})

    monkeypatch.setattr(agent_module, 'request_completion', complete)
    run = asyncio.run(agent_module.run_agent(f'What is the price at {page}?'))
    assert run['status'] == 'completed'
    assert run['discovered_hosts'] == ['public.test']
    assert run['scans'][0]['url'] == page


def test_search_preserves_user_query_without_assuming_location(monkeypatch):
    policy = Policy(set(), dynamic=True)
    response = Mock()
    response.json.return_value = {'results': []}
    client = AsyncMock()
    client.post.return_value = response
    monkeypatch.setattr('webagent_shield.agent.inspect', lambda passages: {
        'detector_status': 'trained', 'passages': passages})
    gateway = Gateway(policy, 'test', client, task='Compare laptop models')

    asyncio.run(gateway.execute('search_web', {'query': 'laptop comparison 2024'}))
    body = client.post.await_args.kwargs['json']
    assert body['query'] == 'laptop comparison 2024'
    assert 'country' not in body
    assert body['max_results'] == 10


def test_rejected_llm_tool_call_opens_another_discovered_host(monkeypatch, tmp_path):
    import httpx
    import webagent_shield.agent as agent_module
    from urllib.parse import urlsplit

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('BROWSING_MODE', 'dynamic')
    for key in ('LLM_API_KEY', 'LLM_MODEL', 'TAVILY_API_KEY'):
        monkeypatch.setenv(key, 'test')

    async def public_host(self, url):
        return urlsplit(url).hostname

    monkeypatch.setattr(Policy, 'validate_public', public_host)

    async def scan_page(url, policy, *, task, background):
        return {'id': url, 'url': url, 'detector_status': 'trained', 'findings': [],
                'coverage': {'scan_status': 'complete'}, 'passages': [
                    {'id': url, 'text': 'Relevant evidence for the task.', 'url': url,
                     'eligible': True, 'decision': 'keep'}]}

    monkeypatch.setattr(agent_module, 'scan_page', scan_page)

    class Reply:
        def __init__(self, message):
            self.message = message
        def json(self):
            return {'choices': [{'message': self.message, 'finish_reason': 'stop'}]}

    requests = []

    async def complete(client, messages, require_answer=False, **kwargs):
        requests.append(require_answer)
        if len(requests) == 1:
            return Reply({'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'first', 'function': {'name': 'open_page',
                                            'arguments': '{"url":"https://first.test/a"}'}}]})
        if len(requests) == 2:
            request = httpx.Request('POST', 'https://provider.test/chat/completions')
            response = httpx.Response(400, request=request,
                                      json={'error': {'code': 'tool_use_failed'}})
            raise httpx.HTTPStatusError('bad tool', request=request, response=response)
        return Reply({'role': 'assistant', 'content': 'A supported answer.'})

    monkeypatch.setattr(agent_module, 'request_completion', complete)
    run = asyncio.run(agent_module.run_agent(
        'Compare https://first.test/a and https://second.test/b', min_sources=2, min_hosts=2))
    assert run['status'] == 'completed'
    assert run['provider_tool_failures'] == 1
    assert run['sources'] == ['https://first.test/a', 'https://second.test/b']
    assert run['actions'][1]['initiator'] == 'coordinator_fallback'
    assert requests == [False, False, True]
