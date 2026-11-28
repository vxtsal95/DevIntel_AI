from core import chunks,signature,digest
from evaluate import metrics

def test_dedup():
    d=dict(text='hello world',url='u',title='t'); assert len(chunks([d,d],120))==1

def test_metrics():
    assert metrics([1,0,0])==(1,1,1)
    assert metrics([0,0,0])==(0,0,0)

def test_signature():
    assert signature('Python 3')!=signature('Python 2')
    assert digest('a')!=digest('b')
