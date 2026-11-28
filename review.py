import csv,json,argparse
from pathlib import Path
D=Path(__file__).parent/'data'
keys=['faithfulness','relevance','hallucination','citation_correctness']
p=D/'human_review.csv'
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--compare',action='store_true');args=a.parse_args()
 rows=json.loads((D/'answer_results.json').read_text())
 if not args.compare:
  if p.exists(): raise SystemExit('Review file already exists; back it up before regenerating.')
  with p.open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=['question','expected','answer','sources',*keys,'notes']);w.writeheader()
   for r in rows:w.writerow(dict(question=r['question'],expected=r['expected'],answer=r['output']['answer'],sources=json.dumps(r['output'].get('sources',[]),ensure_ascii=False)))
 else:
  human={r['question']:r for r in csv.DictReader(p.open(encoding='utf-8-sig'))};report={}
  for k in keys:
   pairs=[(int(human[r['question']][k]),r['judge'][k]) for r in rows if r['question'] in human and human[r['question']][k] in ('0','1') and r.get('judge',{}).get(k) in (0,1)]
   report[k]={'paired_count':len(pairs),'agreement':sum(a==b for a,b in pairs)/len(pairs) if pairs else None}
  (D/'judge_agreement.json').write_text(json.dumps(report,indent=2));print(report)
