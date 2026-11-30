# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Codex backend tests: simulated subprocesses only, no live model calls.

Adapted from the Docs2KG fork. Run from backend/: python -m unittest tests.test_codex
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

from src.codex import client as codex_model

_SERVER = r"""
import json, os, sys, time

def send(value):
  print(json.dumps(value), flush=True)

for line in sys.stdin:
  request = json.loads(line)
  with open(os.environ['FAKE_LOG'], 'a') as log:
    log.write(json.dumps(request) + '\n')
  method = request['method']
  if method == 'initialized':
    continue
  mode = os.environ.get('FAKE_MODE', 'ok')
  result = {}
  if method == 'initialize':
    assert 'OPENAI_API_KEY' not in os.environ
    assert 'CODEX_API_KEY' not in os.environ
    assert 'OPENAI_BASE_URL' not in os.environ
    if mode == 'timeout':
      time.sleep(30)
    if mode == 'exit':
      sys.exit(1)
    if mode == 'invalid':
      print('not json', flush=True)
      continue
  if method == 'account/read':
    result = {'account': {'type': 'chatgpt'}}
    if mode == 'apikey':
      result = {'account': {'type': 'apiKey'}}
    if mode == 'logged_out':
      result = {'account': None}
  if method == 'thread/start':
    assert request['params']['ephemeral']
    assert request['params']['modelProvider'] == 'openai'
    assert request['params']['sandbox'] == 'read-only'
    assert request['params']['approvalPolicy'] == 'never'
    result = {'thread': {'id': 'thread1'}}
    if mode == 'rpc_error':
      send({'id': request['id'], 'error': {'message': 'model unavailable'}})
      continue
  if method == 'account/rateLimits/read':
    result = {'rateLimits': {'primary': {'usedPercent': 10}}}
    if mode == 'exhausted':
      result['rateLimits']['primary']['usedPercent'] = 100
    if mode == 'unknown_limits':
      result = {}
    if mode == 'null_windows':
      result = {'rateLimits': {'primary': None, 'secondary': None}}
  if method != 'turn/start' or mode != 'early_events':
    send({'id': request['id'], 'result': result})
  if method == 'turn/start':
    if mode == 'interactive':
      send({'id': 99, 'method': 'item/commandExecution/requestApproval',
            'params': {}})
      continue
    if mode == 'auth_changed':
      send({'method': 'account/updated', 'params': {'authMode': 'apikey'}})
      continue
    if mode == 'quota':
      send({'method': 'turn/completed', 'params': {'threadId': 'thread1',
        'turn': {'status': 'failed', 'error': {'message': 'Usage limit reached'}}}})
      continue
    if mode != 'empty':
      send({'method': 'item/completed', 'params': {'threadId': 'thread1',
        'item': {'id': 'comment', 'type': 'agentMessage',
                 'phase': 'commentary', 'text': 'Thinking...'}}})
      send({'method': 'item/completed', 'params': {'threadId': 'thread1',
        'item': {'id': 'answer', 'type': 'agentMessage',
                 'phase': 'final_answer',
                 'text': os.environ.get('FAKE_ANSWER', 'Hello Ω!STOP ignored')}}})
    send({'method': 'turn/completed', 'params': {'threadId': 'thread1',
      'turn': {'status': 'completed'}}})
    if mode == 'early_events':
      send({'id': request['id'], 'result': result})
"""


class CodexClientTest(unittest.TestCase):

    def setUp(self):
            super().setUp()
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            self.log = Path(directory.name) / 'requests.jsonl'
            server = Path(directory.name) / 'codex'
            server.write_text(f'#!{sys.executable}\n' + _SERVER)
            server.chmod(0o700)
            environment = mock.patch.dict(
                    os.environ,
                    {
                            'FAKE_LOG': str(self.log),
                            'FAKE_MODE': 'ok',
                            'OPENAI_API_KEY': 'must-not-be-used',
                            'CODEX_API_KEY': 'must-not-be-used',
                            'OPENAI_BASE_URL': 'https://must-not-be-used.invalid',
                    },
            )
            environment.start()
            self.addCleanup(environment.stop)
            self.model = codex_model.CodexClient(
                    model_name='subscription-model', codex_path=str(server)
            )

    def requests(self):
            return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_no_history_shared_between_calls(self):
            self.model.complete('First')
            self.model.complete('Second')
            inputs = [
                    r['params']['input'][0]['text']
                    for r in self.requests()
                    if r['method'] == 'turn/start'
            ]
            self.assertIn('First', inputs[0])
            self.assertNotIn('First', inputs[1])

    def test_refuses_api_key_or_missing_login_before_starting_thread(self):
            for mode in ('apikey', 'logged_out'):
                with self.subTest(mode=mode):
                    os.environ['FAKE_MODE'] = mode
                    with self.assertRaisesRegex(codex_model.CodexError, 'codex login'):
                        self.model.complete('Never send this')
            self.assertFalse(
                    any(r['method'] == 'thread/start' for r in self.requests())
            )

    def test_missing_cli_has_setup_instructions(self):
            with self.assertRaisesRegex(ValueError, 'Codex CLI not found'):
                codex_model.CodexClient('model', codex_path='/missing/codex')

    def test_exhausted_or_unknown_quota_stops_before_starting_thread(self):
            for mode in ('exhausted', 'unknown_limits', 'null_windows'):
                with self.subTest(mode=mode):
                    os.environ['FAKE_MODE'] = mode
                    with self.assertRaises(codex_model.CodexError):
                        self.model.complete('Never send this')
            self.assertFalse(
                    any(r['method'] == 'thread/start' for r in self.requests())
            )

    def test_timeout_terminates_process(self):
            os.environ['FAKE_MODE'] = 'timeout'
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                self.model.complete('Test', timeout=0.2)
            self.assertLess(time.monotonic() - start, 5)

    def test_invalid_timeout(self):
            for timeout in (0, -1, float('inf'), float('nan')):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    self.model.complete('Test', timeout=timeout)

    def test_server_failures_are_reported(self):
            for mode, message in (
                    ('exit', 'exited unexpectedly'),
                    ('invalid', 'Invalid JSON'),
                    ('rpc_error', 'model unavailable'),
                    ('empty', 'without a text'),
                    ('interactive', 'unsupported interactive'),
                    ('auth_changed', 'no longer using ChatGPT'),
            ):
                with self.subTest(mode=mode):
                    os.environ['FAKE_MODE'] = mode
                    with self.assertRaisesRegex(codex_model.CodexError, message):
                        self.model.complete('Test')

    def test_notifications_before_turn_start_response_are_preserved(self):
            os.environ['FAKE_MODE'] = 'early_events'
            self.assertEqual(self.model.complete('Test'), 'Hello Ω!STOP ignored')


class ChatCodexTest(CodexClientTest):
    """LangChain wrapper, structured output and graph extraction."""

    def setUp(self):
        super().setUp()
        from src.codex import ChatCodex
        server = self.model._codex_path
        self.chat = ChatCodex(model='subscription-model', codex_path=server, timeout=5)

    def last_prompt(self):
        return [r for r in self.requests() if r['method'] == 'turn/start'][-1][
            'params']['input'][0]['text']

    def test_invoke_flattens_messages_and_applies_stop(self):
        from langchain_core.messages import HumanMessage, SystemMessage
        reply = self.chat.invoke(
            [SystemMessage(content='Be terse.'), HumanMessage(content='Hi')],
            stop=['STOP'],
        )
        self.assertEqual(reply.content, 'Hello Ω!')
        self.assertEqual(self.last_prompt(), '[System]\nBe terse.\n\n[User]\nHi')
        start = [r for r in self.requests() if r['method'] == 'thread/start'][-1]
        self.assertEqual(start['params']['model'], 'subscription-model')

    def test_structured_output_parses_fenced_json_into_pydantic(self):
        from pydantic import BaseModel

        class Person(BaseModel):
            name: str
            age: int

        os.environ['FAKE_ANSWER'] = '```json\n{"name": "Ada", "age": 36}\n```'
        result = self.chat.with_structured_output(Person).invoke('Who?')
        self.assertEqual(result, Person(name='Ada', age=36))
        self.assertIn('"age"', self.last_prompt())
        raw = self.chat.with_structured_output(Person, include_raw=True).invoke('Who?')
        self.assertEqual(raw['parsed'].name, 'Ada')
        self.assertIsNone(raw['parsing_error'])

    def test_structured_output_mismatch(self):
        from pydantic import BaseModel, ValidationError
        from src.codex.chat_model import CodexStructuredOutputError

        class Person(BaseModel):
            name: str

        os.environ['FAKE_ANSWER'] = 'I cannot help with that.'
        with self.assertRaises((CodexStructuredOutputError, ValidationError)):
            self.chat.with_structured_output(Person).invoke('Who?')
        # include_raw reports instead of raising, exposing JSON as a tool call.
        os.environ['FAKE_ANSWER'] = '{"nickname": "Ada"}'
        result = self.chat.with_structured_output(Person, include_raw=True).invoke('Who?')
        self.assertIsNone(result['parsed'])
        self.assertIsInstance(result['parsing_error'], ValidationError)
        self.assertEqual(result['raw'].tool_calls[0]['args'], {'nickname': 'Ada'})

    def test_graph_extraction_keeps_valid_parts_of_mismatched_reply(self):
        import asyncio
        from langchain_core.documents import Document
        from src import llm as llm_module

        os.environ['FAKE_ANSWER'] = json.dumps({
            'nodes': [{'id': 'Rutherford House', 'type': 'Building'},
                      {'id': 'Wellington', 'type': 'City'}],
            'relationships': [
                {'source_node_id': 'Rutherford House', 'source_node_type': 'Building',
                 'target_node_id': 'Wellington', 'target_node_type': 'City',
                 'type': 'LOCATED_IN'},
                {'source_node_id': 'Rutherford House', 'type': 'BROKEN'},
            ],
        })
        with self.assertLogs(level='WARNING'):
            documents, _ = asyncio.run(llm_module.get_graph_document_list(
                self.chat, [Document(page_content='Rutherford House is in Wellington.')],
                [], [], None))
        graph = documents[0]
        self.assertEqual({n.id for n in graph.nodes}, {'Rutherford House', 'Wellington'})
        self.assertEqual([r.type for r in graph.relationships], ['LOCATED_IN'])

    def test_get_llm_dispatches_codex_and_graph_extraction_works(self):
        import asyncio
        from langchain_core.documents import Document
        from src import llm as llm_module

        os.environ['LLM_MODEL_CONFIG_CODEX_GPT_6_LUNA'] = 'gpt-6-luna'
        os.environ['CODEX_PATH'] = self.model._codex_path
        llm, model_name, handler = llm_module.get_llm('codex_gpt_6_luna')
        self.assertEqual((type(llm).__name__, model_name), ('ChatCodex', 'gpt-6-luna'))
        self.assertEqual(llm_module.get_llm_model_name(llm), 'gpt-6-luna')

        os.environ['FAKE_ANSWER'] = json.dumps({
            'nodes': [
                {'id': 'Rutherford House', 'type': 'Building',
                 'properties': [{'key': 'description', 'value': 'VUW building'}]},
                {'id': 'Wellington', 'type': 'City'},
            ],
            'relationships': [{
                'source_node_id': 'Rutherford House', 'source_node_type': 'Building',
                'target_node_id': 'Wellington', 'target_node_type': 'City',
                'type': 'LOCATED_IN',
            }],
        })
        documents, _ = asyncio.run(llm_module.get_graph_document_list(
            llm, [Document(page_content='Rutherford House is in Wellington.')],
            [], [], handler))
        graph = documents[0]
        self.assertEqual({n.id for n in graph.nodes}, {'Rutherford House', 'Wellington'})
        self.assertEqual([r.type for r in graph.relationships], ['LOCATED_IN'])
        building = next(n for n in graph.nodes if n.id == 'Rutherford House')
        self.assertEqual(building.properties.get('description'), 'VUW building')


if __name__ == '__main__':
    unittest.main()

