from grounding import parse_selection,generate_grounded_answer

def test_invalid_ids():
 assert parse_selection('{"ids":[99,true]}',[{'id':1}])==[]

def test_verified_selection():
 rows=[{'text':'A Python module is a file containing definitions and statements.'}]
 assert generate_grounded_answer('module',rows,lambda x:[[1,0] for _ in x],lambda *a,**k:'{"ids":[1]}') == rows[0]['text']+' [1]'

def test_empty_selection():
 assert generate_grounded_answer('module',[{'text':'A Python module is a file containing definitions and statements.'}],lambda x:[[1,0] for _ in x],lambda *a,**k:'{"ids":[]}') is None
