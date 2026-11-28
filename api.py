from fastapi import FastAPI
from pydantic import BaseModel
from core import answer
app=FastAPI()
class Query(BaseModel):
    question:str
@app.post('/ask')
def ask(q:Query): return answer(q.question)
