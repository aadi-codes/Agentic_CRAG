"""Offline contract checks for Gemini migration; no API call or model download."""
import ast
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def build_adapter():
    """Compile the adapter separately to avoid importing optional heavyweight ML modules."""
    tree = ast.parse((ROOT / 'src/models.py').read_text(encoding='utf-8'))
    names = {'GeminiChat', 'usage_from_message'}
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    ns = {'SimpleNamespace': types.SimpleNamespace,
          '_cloud_usage': {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'thinking_tokens': 0, 'total_tokens': 0},
          'time': types.SimpleNamespace(sleep=lambda n: None),
          'log': lambda *args: None}
    exec(compile(ast.Module(body=nodes,type_ignores=[]), 'models.py', 'exec'), ns)
    return ns


class FakeResult:
    def __init__(self, text, status='STOP'):
        self.text = text
        self.candidates = [types.SimpleNamespace(finish_reason=types.SimpleNamespace(name=status))]
        self.usage_metadata = types.SimpleNamespace(prompt_token_count=11,candidates_token_count=5,
                                                    thoughts_token_count=3,total_token_count=19)


class FakeClient:
    def __init__(self, outputs):
        self.outputs=list(outputs)
        self.calls=[]
    class Models:
        def __init__(self,outer): self.outer=outer
        def generate_content(self,**kwargs):
            self.outer.calls.append(kwargs)
            result=self.outer.outputs.pop(0)
            if isinstance(result, Exception): raise result
            return result
    @property
    def models(self): return self.Models(self)


class GeminiMigrationTests(unittest.TestCase):
    def setUp(self):
        types_mod = types.ModuleType('google.genai.types')
        types_mod.ThinkingConfig=lambda **kw: types.SimpleNamespace(**kw)
        types_mod.GenerateContentConfig=lambda **kw: types.SimpleNamespace(**kw)
        genai_mod=types.ModuleType('google.genai')
        genai_mod.types=types_mod
        google_mod=types.ModuleType('google')
        google_mod.genai=genai_mod
        self.patch_modules=patch.dict(sys.modules,{'google':google_mod,'google.genai':genai_mod,'google.genai.types':types_mod})
        self.patch_modules.start()
        self.addCleanup(self.patch_modules.stop)
        self.ns=build_adapter()

    def test_json_mode_and_usage(self):
        client=FakeClient([FakeResult('{"g":true}')])
        obj=self.ns['GeminiChat']('gemini-3.8-flash',512,True,'low',True,client)
        msg=obj.invoke('Return JSON')
        self.assertEqual(msg.content,'{"g":true}')
        self.assertEqual(self.ns['_cloud_usage']['total_tokens'],19)
        self.assertEqual(self.ns['_cloud_usage']['thinking_tokens'],3)
        self.assertEqual(client.calls[0]['config'].response_mime_type,'application/json')
        self.assertEqual(client.calls[0]['config'].thinking_config.thinking_level,'low')

    def test_thinking_reduced_after_truncation(self):
        client=FakeClient([FakeResult('',status='MAX_TOKENS'),FakeResult('Completed')])
        obj=self.ns['GeminiChat']('gemini-3.8-flash',1024,False,'medium',True,client)
        self.assertEqual(obj.invoke('Q').content,'Completed')
        self.assertEqual(client.calls[0]['config'].thinking_config.thinking_level,'medium')
        self.assertEqual(client.calls[1]['config'].thinking_config.thinking_level,'low')
        self.assertEqual(self.ns['_cloud_usage']['calls'],2)

    def test_rate_limit_is_not_silently_retried(self):
        exc=RuntimeError('RESOURCE_EXHAUSTED')
        client=FakeClient([exc])
        obj=self.ns['GeminiChat']('gemini-3.8-flash',1024,False,'low',True,client)
        with self.assertRaises(RuntimeError): obj.invoke('Q')
        self.assertEqual(len(client.calls),1)

    def test_code_contains_no_groq_sdk_or_old_key(self):
        for f in (ROOT/'src/models.py',ROOT/'evaluate.py',ROOT/'requirements.txt',ROOT/'.env.example'):
            src=f.read_text(encoding='utf-8').lower()
            self.assertNotIn('langchain_groq',src)
            self.assertNotIn('groq_api_key',src)

    def test_dataset_unchanged(self):
        import json
        data=json.loads((ROOT/'test_queries.json').read_text(encoding='utf-8'))
        self.assertEqual(len(data),100)

if __name__ == '__main__':
    unittest.main()
