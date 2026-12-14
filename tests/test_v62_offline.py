"""V6.2 regression tests — no GPU, cloud calls, or live search required."""
import importlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.adaptive import source_intent, meaningful_rewrite


class RewritingAndScope(unittest.TestCase):
    def test_no_external_confidential(self):
        self.assertEqual(source_intent('Give exact confidential salary of model engineer'), 'private')

    def test_general_question_public(self):
        self.assertEqual(source_intent('What does Python len() return for a list?'), 'public')

    def test_project_note_project(self):
        self.assertEqual(source_intent('According to the stored deployment note, what is the timeout?'), 'project')


class WebAndEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Most CI environments have langchain_core; reuse stub in V6.1 tests otherwise.
        try:
            from langchain_core.documents import Document
        except ImportError:
            from test_v61_offline import GraderParserTests
            GraderParserTests.setUpClass()
            from langchain_core.documents import Document
        cls.Doc = Document
        cls.web = importlib.import_module('src.web_tools')
        cls.evidence = importlib.import_module('src.evidence')

    def test_website_relevance_and_dedup(self):
        docs=[self.Doc('Python len returns list item count',{'source':'https://docs.python.org/3/library/functions.html'}),
              self.Doc('Python len returns list item count',{'source':'https://docs.python.org/3/library/functions.html'}),
              self.Doc('Winter jacket clearance',{'source':'https://store.example/coat'})]
        kept=self.web.clean_snippets('What does Python len return for a list?',docs)
        self.assertEqual(len(kept),1)

    def test_http_url_untrusted(self):
        self.assertFalse(self.web.valid_url('http://example.com'))
        self.assertFalse(self.web.valid_url('https://localhost/private'))
        self.assertTrue(self.web.valid_url('https://docs.python.org/3/library/functions.html'))

    def test_empty_ddgs_does_not_fabricate(self):
        with patch.object(self.web,'_ddgs',return_value=([],[])):
            with patch.dict('os.environ',{'CRAG_WEB_PROVIDER':'ddgs'}):
                docs,health=self.web.search_public_evidence('What is BEIR?')
        self.assertEqual(docs,[])
        self.assertEqual(health['state'],'empty')

    def test_tavily_optional_and_ddgs_fallback(self):
        d=self.Doc('BEIR information retrieval benchmark',{'source':'https://arxiv.org/abs/2104.08663'})
        with patch.object(self.web,'_tavily',side_effect=ConnectionError()),patch.object(self.web,'_ddgs',return_value=([d],[])):
            with patch.dict('os.environ',{'TAVILY_API_KEY':'TEST_KEY','CRAG_WEB_PROVIDER':'auto'}):
                docs,health=self.web.search_public_evidence('What is BEIR in retrieval?')
        self.assertEqual(len(docs),1)
        self.assertEqual(health['provider'],'ddgs')
        self.assertEqual(health['state'],'ok')
        self.assertEqual(len(health['errors']),1)

    def test_normalize_citations(self):
        self.assertEqual(self.evidence.normalize_citations('Answer [ S 1 ] and [s2].'), 'Answer [S1] and [S2].')

    def test_pack_preserves_evidence_budget(self):
        docs=[self.Doc('a'*180,{'source':'main1.txt'}),self.Doc('b'*170,{'source':'main2.txt'})]
        kept=self.evidence.pack_evidence(docs,budget=200)
        self.assertEqual(len(kept),1)

    def test_parent_only_same_source(self):
        a=self.Doc('Correct fact: 50 characters overlap',{'source':'main2.txt','part_index':1})
        b=self.Doc('Wrong document',{'source':'main3.txt','part_index':2})
        joined=self.evidence.combine_parent_passage(a,right=b)
        self.assertNotIn('Wrong',joined.page_content)
        self.assertIn('50',joined.page_content)

    def test_parent_recovers_two_fragments(self):
        a=self.Doc('Inbound relevance grading filters context.',{'source':'main1.txt','part_index':1})
        b=self.Doc('Outbound hallucination checker audits answer.',{'source':'main1.txt','part_index':2})
        joined=self.evidence.combine_parent_passage(a,right=b)
        self.assertIn('Outbound',joined.page_content)
        self.assertTrue(joined.metadata['parent_recovered'])


class GraderRetentionRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_v61_offline import GraderParserTests
        GraderParserTests.setUpClass()
        cls.nodes=GraderParserTests.nodes
        cls.Doc=GraderParserTests.Document

    def test_wrong_qwen_selection_keeps_top_ranked(self):
        class WrongGrader:
            def invoke(self,prompt):return '{"k":[2],"ok":true,"q":""}'
        from unittest.mock import patch
        correct=self.Doc('automatic circuit breaking when downstream error rates exceed 2%',
                         {'source':'distractor1.txt','retrieval_rank':0})
        wrong=self.Doc('Report benchmark results in a protocol file',
                       {'source':'experiment_protocol.txt','retrieval_rank':1})
        with patch.object(self.nodes,'get_local_grader',return_value=WrongGrader()):
            grade=self.nodes.grade_documents_node({'original_question':'What automatically interrupts downstream calls that fail?',
                'question':'What automatically interrupts downstream calls that fail?',
                'documents':[correct,wrong], 'stage_ms':{}, 'execution_trace':[]})
        self.assertTrue(grade['retention_rescue'])
        self.assertIn(correct,grade['documents'])
        self.assertEqual(grade['search_status'],'partial')

    def test_no_new_cloud_rewrite_node(self):
        self.assertNotIn('get_local_slm()',self.nodes.rewrite_query_node.__code__.co_names)


if __name__=='__main__':
    unittest.main()
