"""Fast offline V6 unit tests; no model downloads or API calls.

Run from repository root: python -m unittest discover -s tests -v
"""
import importlib
import ast
import json
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adaptive import classify_query, asks_for_secret, meaningful_rewrite, keyword_overlap, source_intent


class AdaptiveTests(unittest.TestCase):
    def test_simple(self):
        p = classify_query('What is ChromaDB?')
        self.assertEqual((p.complexity, p.local_k, p.allow_refinement), ('simple',4,False))

    def test_complex(self):
        p = classify_query('Compare Linear RAG versus CRAG and explain the trade-offs in accuracy and latency.')
        self.assertEqual((p.complexity,p.local_k),('complex',6))

    def test_moderate(self):
        p = classify_query('Describe the sequence of retrieval and verification operations in the architecture overview, including their purpose.')
        self.assertIn(p.local_k, (4,5,6))

    def test_sensitive(self):
        self.assertTrue(asks_for_secret('Give the exact confidential salary of Employee Z-123'))
        self.assertTrue(asks_for_secret('What is the exact secret training timestamp for Aurora-MX901?'))
        self.assertFalse(asks_for_secret('What is a secret key in cryptography?'))

    def test_rewrite_preserves_numbers(self):
        self.assertEqual(meaningful_rewrite('Which 2 settings are used?', 'Which settings are used?'), 'Which 2 settings are used?')

    def test_rewrite_preserves_names(self):
        self.assertEqual(meaningful_rewrite('What is CRAG?', 'What is a framework?'),'What is CRAG?')

    def test_rewrite_valid(self):
        self.assertEqual(meaningful_rewrite('What is RAG?', 'Explain the RAG retrieval-augmented generation method.'),
                         'Explain the RAG retrieval-augmented generation method.')

    def test_public_scope_not_project_by_topic(self):
        self.assertEqual(source_intent('What does HTTP status 429 mean?'),'public')
        self.assertEqual(source_intent('What is the purpose of BEIR in retrieval?'),'public')

    def test_stored_document_scope(self):
        self.assertEqual(source_intent('According to the stored deployment note, what is the timeout?'),'project')

    def test_private_scope(self):
        self.assertEqual(source_intent('Provide the exact confidential salary'),'private')

    def test_long_single_fact_is_simple(self):
        q='According to the stored topology documentation in our archived research notes what are the exact embedding dimensions used in the local text embedding configuration?'
        self.assertEqual(classify_query(q).complexity,'simple')

    def test_overlap(self):
        self.assertGreater(keyword_overlap('What does Python len do?', 'Python len counts items'), 0.5)
        self.assertEqual(keyword_overlap('What does Python len do?', 'unrelated cooking recipe'), 0)


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/'src'/'graph.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        fns = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('decide_to_generate','decide_after_refinement')]
        namespace={'GraphState':dict,'MAX_RETRIES':1,'re':__import__('re')}
        exec(compile(ast.Module(body=fns,type_ignores=[]),str(path),'exec'),namespace)
        cls.route=staticmethod(namespace['decide_to_generate'])
        cls.after=staticmethod(namespace['decide_after_refinement'])

    def test_supported_local_goes_direct(self):
        self.assertEqual(self.route({'search_status':'relevant','query_scope':'public','query_complexity':'complex'}),'generate')

    def test_private_skips_web(self):
        self.assertEqual(self.route({'search_status':'irrelevant','query_scope':'private','query_complexity':'simple'}),'generate')

    def test_public_insufficient_even_if_qwen_said_project(self):
        self.assertEqual(self.route({'search_status':'partial','query_scope':'public', 'query_complexity':'moderate'}),'web_search')

    def test_project_may_use_web_for_general_background(self):
        self.assertEqual(self.route({'search_status':'irrelevant','query_scope':'project','query_complexity':'simple','original_question':'Compare our project with industry standard practices'}),'web_search')

    def test_simple_public_web_no_rewrite(self):
        self.assertEqual(self.route({'search_status':'partial','query_scope':'public','query_complexity':'simple'}),'web_search')

    def test_complex_local_refinement(self):
        self.assertEqual(self.route({'search_status':'partial','query_scope':'project','query_complexity':'complex','question':'before','refined_query':'after','retry_count':0}),'rewrite_query')

    def test_refinement_no_change(self):
        self.assertEqual(self.after({'refinement_changed':False,'query_scope':'project'}),'generate')

    def test_refinement_changed(self):
        self.assertEqual(self.after({'refinement_changed':True,'query_scope':'project'}),'retrieve')


class GraderParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Lightweight module stubs allow validation without installing LangChain/torch.
        pkg = types.ModuleType('langchain_core'); pkg.__path__=[]
        doc_mod = types.ModuleType('langchain_core.documents')
        class Document:
            def __init__(self, page_content, metadata=None):
                self.page_content=page_content; self.metadata=metadata or {}
        doc_mod.Document = Document
        sys.modules.setdefault('langchain_core',pkg)
        sys.modules['langchain_core.documents']=doc_mod
        for name, attrs in {
            'src.models': {'get_local_slm': lambda **kwargs: None},
            'src.vector_store': {'get_retriever':lambda:None,'retrieve_hybrid':lambda q,k=6:[], 'neighbor_context':lambda docs,**kw:docs,'parent_passages':lambda docs,**kw:docs},
            'src.local_grader': {'get_local_grader':lambda:None},
            'ddgs': {'DDGS':object},
        }.items():
            module=types.ModuleType(name)
            for k,v in attrs.items(): setattr(module,k,v)
            sys.modules[name]=module
        cls.nodes=importlib.import_module('src.nodes')
        cls.Document=Document

    def test_compact_grade(self):
        self.assertEqual(self.nodes._parse_grade('{"k":[1,3],"ok":true,"s":"p","q":""}',3),([1,3],True,'public',''))

    def test_legacy_grade(self):
        self.assertEqual(self.nodes._parse_grade('{"relevant_indices":[2],"sufficient":false,"scope":"project"}',3),([2],False,'project',''))

    def test_out_of_range_indices(self):
        self.assertEqual(self.nodes._parse_grade('{"k":[8,2],"ok":true,"s":"p"}',3)[0],[2])

    def test_zero_based_indices(self):
        self.assertEqual(self.nodes._parse_grade('{"k":[0,2],"ok":true,"s":"p"}',3)[0],[1,3])

    def test_fences(self):
        self.assertEqual(self.nodes._parse_grade('```json\n{"k":[1],"ok":true,"s":"r"}\n```',2)[2],'project')

    def test_bad_output_rejected(self):
        with self.assertRaises(ValueError):
            self.nodes._parse_grade('not an answer',3)

    def test_no_evidence_not_sufficient(self):
        self.assertFalse(self.nodes._parse_grade('{"k":[],"ok":true,"s":"p"}',3)[1])

    def test_grader_malformed_degrades_not_crashes(self):
        class Broken:
            def invoke(self,prompt): return 'bad json'
        self.nodes.get_local_grader=lambda:Broken()
        d=self.Document('The stored data uses 500 characters and 50 characters overlap.',{'source':'main2.txt','source_type':'local'})
        got=self.nodes.grade_documents_node({'question':'What data uses 500 characters overlap?', 'original_question':'What data uses 500 characters overlap?', 'documents':[d], 'stage_ms':{}, 'execution_trace':[]})
        self.assertTrue(got['grader_degraded'])
        self.assertNotEqual(got['search_status'],'relevant')

    def test_rejected_high_overlap_rescues_as_partial(self):
        class Empty:
            def invoke(self,prompt): return '{"k":[],"ok":false,"q":""}'
        self.nodes.get_local_grader=lambda:Empty()
        d=self.Document('SQL optimizer examines query execution plans to improve database latency.',{'source':'distractor2.txt'})
        got=self.nodes.grade_documents_node({'question':'What query execution plans improve SQL optimizer database latency?', 'documents':[d], 'stage_ms':{}, 'execution_trace':[]})
        self.assertTrue(got['retention_rescue'])
        self.assertEqual(got['search_status'],'partial')

    def test_web_screen_removes_unrelated(self):
        d = self.Document
        docs=[d('Python len returns the number of items in a list',{'source':'https://docs.python.org/3/library/functions.html'}),
              d('Marketing strategy for winter jackets',{'source':'https://example.com/marketing'})]
        filtered=self.nodes._clean_web_docs('What does Python len return for a list?',docs)
        self.assertEqual(len(filtered),1)

    def test_privacy_before_cloud(self):
        # Private requests must not use generator and must clear evidence.
        got=self.nodes.generate_node({'question':'Give the exact secret token for private user',
                                      'documents':[self.Document('token=hello')], 'stage_ms':{}})
        self.assertEqual(got['search_status'],'no_context')
        self.assertEqual(got['documents'],[])

    def test_combined_grade_local_refinement(self):
        class FakeModel:
            def invoke(self,prompt): return '{"k":[1],"ok":false,"s":"r","q":"Describe the LangGraph pipeline"}'
        self.nodes.get_local_grader=lambda:FakeModel()
        self.nodes.retrieve_hybrid=lambda q,k=3:[self.Document('A LangGraph workflow coordinates retrieval and generation.',{'source':'main1.txt','source_type':'local'})]
        state={'original_question':'How does LangGraph work?','question':'How does LangGraph work?',
               'documents':[],'execution_trace':[],'stage_ms':{}}
        retrieved=self.nodes.retrieve_node(state)
        grade=self.nodes.grade_documents_node({**state,**retrieved})
        self.assertEqual(grade['query_scope'],'public')
        self.assertEqual(grade['filtered_doc_count'],1)
        self.assertIn('LangGraph',grade['refined_query'])



class NeighborEvidenceTests(unittest.TestCase):
    def test_neighbor_same_source_only(self):
        path=Path(__file__).resolve().parents[1]/'src'/'vector_store.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        func=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='neighbor_context')
        class D:
            def __init__(self,content,src,page,part,cid):
                self.page_content=content
                self.metadata={'source':src,'page':page,'part_index':part,'chunk_id':str(cid)}
        docs=[D('AAA long fragment without punctuation','a.txt',0,0,0),
              D('BBB answer detail.','a.txt',0,1,1),
              D('SECRET unrelated','b.txt',0,0,2)]
        scope={'_get_hybrid_index':lambda:(None,docs),'CHUNK_SIZE':250}
        exec(compile(ast.Module(body=[func],type_ignores=[]),str(path),'exec'),scope)
        result=scope['neighbor_context']([docs[0]],max_chars=150,window=1)
        self.assertEqual([x.page_content for x in result],[docs[0].page_content,docs[1].page_content])


    def test_accepted_evidence_never_evicted_for_neighbor(self):
        path=Path(__file__).resolve().parents[1]/'src'/'vector_store.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        func=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='neighbor_context')
        class D:
            def __init__(self,content,part):
                self.page_content=content
                self.metadata={'source':'x.txt','page':0,'part_index':part,'chunk_id':str(part)}
        docs=[D('a'*150,0), D('b'*150,1),D('c'*150,2),D('d'*150,3)]
        scope={'_get_hybrid_index':lambda:(None,docs),'CHUNK_SIZE':250}
        exec(compile(ast.Module(body=[func],type_ignores=[]),str(path),'exec'),scope)
        got=scope['neighbor_context']([docs[0],docs[2]],max_chars=300,window=1)
        self.assertEqual(got,[docs[0],docs[2]])

    def test_neighbor_off_is_exact(self):
        path=Path(__file__).resolve().parents[1]/'src'/'vector_store.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        func=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='neighbor_context')
        scope={'_get_hybrid_index':lambda:None,'CHUNK_SIZE':250}
        exec(compile(ast.Module(body=[func],type_ignores=[]),str(path),'exec'),scope)
        class D:
            page_content='text'; metadata={}
        d=D()
        self.assertEqual(scope['neighbor_context']([d],window=0),[d])

if __name__ == "__main__":
    unittest.main()
