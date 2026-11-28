import json,time
from core import embed,llm,DATA
import numpy as np
pairs=[('What is Python inheritance?','Explain inheritance in Python.',1),('What is a Python list?','Define a Python list.',1),('What is logistic regression?','Define logistic regression.',1),('What is cross-validation?','Explain cross-validation.',1),('What is a tuple?','Define a tuple.',1),('What is supervised learning?','What is unsupervised learning?',0),('How do I append to a list?','How do I remove from a list?',0),('What is Python 2?','What is Python 3?',0),('What is precision?','What is recall?',0),('How do I enable scaling?','How do I disable scaling?',0)]
def equivalent(a, b):
    prompt = f"""
Determine whether these questions request
exactly the same information.

Reject if they differ in:
- Technical concepts
- Function or class names
- Numbers or versions
- Negation
- Requested operation

Question A: {a}
Question B: {b}

Return only:
{{"equivalent": true}}

or:
{{"equivalent": false}}
"""

    for attempt in range(2):
        try:
            raw = llm(prompt, structured=True)

            decoder = json.JSONDecoder()

            for i, char in enumerate(raw):
                if char != "{":
                    continue

                try:
                    result, _ = decoder.raw_decode(raw[i:])
                except json.JSONDecodeError:
                    continue

                if isinstance(result, dict):
                    value = result.get("equivalent")

                    if isinstance(value, bool):
                        return value

        except Exception as error:
            print("Equivalence check failed:", error)

    return False
if __name__=='__main__':
 rows=[]
 for a,b,label in pairs:
  start=time.perf_counter();v=embed([a,b]);score=float(np.dot(*v));guard=equivalent(a,b);rows.append(dict(a=a,b=b,label=label,score=score,guard=guard,seconds=time.perf_counter()-start))
 report=[]
 for t in [.80,.85,.90,.95,.97]:
  for guarded in [False,True]:
   pred=[r['score']>=t and (r['guard'] or not guarded) for r in rows];report.append(dict(threshold=t,guarded=guarded,true_hits=sum(p and r['label']==1 for p,r in zip(pred,rows)),false_hits=sum(p and r['label']==0 for p,r in zip(pred,rows)),missed_equivalents=sum(not p and r['label']==1 for p,r in zip(pred,rows))))
 (DATA/'cache_experiments.json').write_text(json.dumps(dict(pairs=rows,results=report),indent=2));print(report)
