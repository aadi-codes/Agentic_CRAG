"""V6.3 regression tests: file-level source signals are not answer proof.
No model/Groq/network needed.
"""
import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from src.selection import select_evidence_indices
from src.adaptive import classify_query

ROOT=Path(__file__).resolve().parents[1]
class Doc:
    def __init__(self,rank,source='notes.txt'):
        self.page_content=f'passage {rank}'
        self.metadata={'retrieval_rank':rank,'source':source}

class SelectionRegression(unittest.TestCase):
    def test_keep_top_two_when_qwen_wrong(self):
        docs=[Doc(0),Doc(1),Doc(2),Doc(3)]
        got,rescue=select_evidence_indices(docs,[4],max_keep=4,protect_top=2)
        self.assertEqual(got,[1,2,4]);self.assertTrue(rescue)
    def test_keep_qwen_positives(self):
        docs=[Doc(0),Doc(1),Doc(2),Doc(3)]
        got,_=select_evidence_indices(docs,[3],max_keep=4,protect_top=2)
        self.assertEqual(got,[1,2,3])
    def test_max_context_budget(self):
        docs=[Doc(i) for i in range(8)]
        got,_=select_evidence_indices(docs,list(range(1,9)),max_keep=4)
        self.assertEqual(len(got),4)
    def test_fallback_if_model_selects_nothing(self):
        docs=[Doc(0),Doc(1),Doc(2)]
        got,rescue=select_evidence_indices(docs,[],max_keep=2,protect_top=0)
        self.assertEqual(got,[1]);self.assertTrue(rescue)
    def test_cannot_select_invalid_indices(self):
        got,_=select_evidence_indices([Doc(0),Doc(1)],[0,3,'2',True],max_keep=2,protect_top=1)
        self.assertEqual(got,[1])
    def test_independent_of_reference_answers(self):
        text=(ROOT/'src'/'selection.py').read_text().lower()
        self.assertNotIn('reference_answer',text)
        self.assertNotIn('reference_sources',text)
    def test_500_default(self):
        self.assertIn("'CRAG_CHUNK_SIZE','500'",(ROOT/'src'/'vector_store.py').read_text())
    def test_overlap_50_default(self):
        self.assertIn("'CRAG_CHUNK_OVERLAP','50'",(ROOT/'src'/'vector_store.py').read_text())
    def test_same_100_queries(self):
        import json
        d=json.loads((ROOT/'test_queries.json').read_text())
        self.assertEqual(len(d),100)
    def test_adaptive_default_budget(self):
        with patch.dict(os.environ,{},clear=False):
            for name in ('CRAG_SIMPLE_K','CRAG_MODERATE_K','CRAG_COMPLEX_K'):
                os.environ.pop(name,None)
            self.assertEqual(classify_query('What is RAG?').local_k,6)
            self.assertEqual(classify_query('Compare RAG versus CRAG on accuracy and latency.').local_k,8)
    def test_no_extra_cloud_node(self):
        s=(ROOT/'src'/'graph.py').read_text()
        self.assertEqual(s.count('workflow.add_node('),6)

if __name__=='__main__':unittest.main()

class WebSemanticScreening(unittest.TestCase):
    def test_rejects_unrelated_wordplay(self):
        from src.web_tools import rerank_public_snippets
        class D:
            def __init__(self,v):self.page_content=v
        docs=[D('One Piece anime Netflix episodes'),D('Overlapping text chunks preserve context')]
        out=rerank_public_snippets('How much of one text piece is carried over?',docs,lambda pairs:[-8,3],min_score=-4)
        self.assertEqual([d.page_content for d in out],['Overlapping text chunks preserve context'])
    def test_web_semantic_rerank_is_not_trust_score(self):
        from src.web_tools import rerank_public_snippets
        class D:
            page_content='A deliberately unrelated claim'
        self.assertEqual(rerank_public_snippets('test',[D()],lambda p:[-10],min_score=-4),[])
    def test_web_candidates_empty(self):
        from src.web_tools import rerank_public_snippets
        self.assertEqual(rerank_public_snippets('anything',[],lambda p:[]),[])
