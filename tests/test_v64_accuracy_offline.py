"""V6.4 accuracy-first regression checks. No Groq, HF, or network calls."""
import ast
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from src.query_expansion import lexical_query, query_terms, retrieval_variants
from src.coverage import select_coverage_anchors, answer_instruction, evidence_lexical_score
from src.adaptive import classify_query

ROOT=Path(__file__).resolve().parents[1]

class Doc:
    def __init__(self,text,rank=0,source='example.txt'):
        self.page_content=text
        self.metadata={'retrieval_rank':rank,'source':source}

class ContextualAccuracyTests(unittest.TestCase):
    def test_inbound_outbound_query_variants(self):
        self.assertIn('inbound', lexical_query('What input safeguard?'))
        self.assertIn('outbound', lexical_query('What output safeguard?'))

    def test_lexical_query_never_changes_the_source_question(self):
        q='What is the exact architecture?'
        self.assertEqual(retrieval_variants(q)[0],q)

    def test_question_aware_evidence_protection(self):
        docs=[Doc('An unrelated generic description',0),
              Doc('Inbound document relevance grading performs filtering',1),
              Doc('Outbound hallucination verification checks final drafts',2)]
        selected,rescued=select_coverage_anchors('Which input and output safeguards exist?',docs,[1],max_keep=3,protect_top=1)
        self.assertIn(2,selected)
        self.assertTrue(rescued)

    def test_original_words_weighted_more_than_synonyms(self):
        self.assertGreater(evidence_lexical_score('What does the input checker do?',
                            'The input checker checks submitted data'),
                           evidence_lexical_score('What does the input checker do?',
                            'A message about outgoing packets'))

    def test_answer_shape_hints_are_general(self):
        self.assertIn('both',answer_instruction('Which two safeguards?'))
        self.assertIn('mechanism',answer_instruction('What kind of workflow is used?'))
        self.assertIn('both subjects',answer_instruction('Compare a bi-encoder vs cross-encoder'))

    def test_more_retrieval_budget(self):
        with patch.dict(os.environ,{'CRAG_SIMPLE_K':'6','CRAG_MODERATE_K':'7','CRAG_COMPLEX_K':'8'}):
            self.assertEqual(classify_query('What is RAG?').local_k,6)
            self.assertEqual(classify_query('Compare RAG versus CRAG on accuracy and latency.').local_k,8)

    def test_index_metadata_mentions_source_title(self):
        src=(ROOT/'src'/'vector_store.py').read_text()
        self.assertIn("source_title",src)
        self.assertIn("CONTEXTUAL_INDEX",src)

    def test_short_document_retrieval_is_safe_and_verbatim(self):
        # Extract only source-recovery function, run with stubs.
        file=ROOT/'src'/'vector_store.py'
        tree=ast.parse(file.read_text(encoding='utf-8'))
        fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='_short_source_document')
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            content='Verified system architecture.\n'+'Local retrieval with source attribution.\n'*4
            (d/'safe.txt').write_text(content,encoding='utf-8')
            namespace={'DATA_DIR':tmp,'Path':Path,'Document':lambda page_content,metadata:Doc(page_content,source=metadata['source'])}
            exec(compile(ast.Module(body=[fn],type_ignores=[]),str(file),'exec'),namespace)
            recover=namespace['_short_source_document']
            self.assertEqual(recover(Doc('fragment',source='safe.txt')).page_content,content.strip())
            self.assertIsNone(recover(Doc('fragment',source='../secret.txt')))

    def test_no_benchmark_gold_in_new_runtime_logic(self):
        for f in ('coverage.py','query_expansion.py'):
            txt=(ROOT/'src'/f).read_text().lower()
            self.assertNotIn('reference_answer',txt)
            self.assertNotIn('reference_sources',txt)

    def test_six_node_graph_remains(self):
        src=(ROOT/'src'/'graph.py').read_text()
        self.assertEqual(src.count('workflow.add_node('),6)

if __name__=='__main__': unittest.main()
