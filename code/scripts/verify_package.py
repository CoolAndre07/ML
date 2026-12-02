"""Read-only evidence/source checks; does not import ML libraries or train."""
from pathlib import Path
import json, hashlib, csv, re, math, sys

ROOT=Path(__file__).resolve().parents[2]
E=ROOT/'evidence'
def near(a,b):
    if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):
        raise AssertionError(f'Value mismatch: {a} versus {b}')
def number(text,label):
    m=re.search(r'^'+re.escape(label)+r'\s*([-+\deE.]+)',text,re.M)
    if not m:raise AssertionError('Missing stdout label: '+label)
    return float(m[1])
prov=json.loads((E/'provenance.json').read_text(encoding='utf-8'))
assert hashlib.sha256((E/'executed_final_notebook.ipynb').read_bytes()).hexdigest()==prov['sha256']
streams=json.loads((E/'notebook_stdout.json').read_text(encoding='utf-8'))
records=json.loads((E/'final_results.json').read_text(encoding='utf-8'))
for r in records:
    text=streams[str(r['source_cell'])]
    if r['dataset']=='Reddit-C':
        pairs=[('joint_w1','Time-model W1:'),('baseline_w1','Time-only baseline W1:')]
    else:
        pairs=[('joint_w1','Joint generated-time forecast W1:'),('baseline_w1','Time-only baseline forecast W1:'),('joint_accuracy','Joint generated-mark accuracy on matched events:'),('baseline_accuracy','Selected history-only accuracy on identical matched targets:')]
        assert sum(r['pred_class_counts'])==r['matched_events']==sum(r['true_class_counts'])
        near(r['coverage'],r['matched_events']/r['true_events'])
        assert r['matched_events']<=min(r['true_events'],r['pred_events'])
    for key,label in pairs:near(r[key],number(text,label))
    near(r['w1_reduction_pct'],100*(r['baseline_w1']-r['joint_w1'])/r['baseline_w1'])
    if r['nll_valid']:
        nlltext=streams[str(r['nll_cell'])]
        near(r['joint_nll'],number(nlltext,'Joint model time NLL (nats/event, conditional on true future count):'))
        near(r['baseline_nll'],number(nlltext,'Time-only baseline NLL (nats/event, conditional on true future count):'))
        near(r['nll_delta'],r['joint_nll']-r['baseline_nll'])
    else:assert r['joint_nll'] is None
for r in json.loads((E/'historical_weight_sensitivity.json').read_text(encoding='utf-8')):
    folder='stackoverflow' if r['dataset']=='StackOverflow' else 'taxi'
    tag='w_'+str(r['weight']).replace('.','p')
    rows=list(csv.DictReader((E/'historical_sweeps'/folder/tag/'metrics.csv').open(encoding='utf-8')))
    near(min(float(v['val_mark_loss']) for v in rows if v.get('val_mark_loss')),r['best_val_mark_loss'])
    assert 1+max(int(float(v['epoch'])) for v in rows if v.get('epoch'))==r['epochs']==30
manifest=json.loads((ROOT/'code'/'source_manifest.json').read_text(encoding='utf-8'))
for rel,digest in manifest['project_modules'].items():
    p=ROOT/'code'/'eventflow'/rel
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    compile(p.read_text(encoding='utf-8'),str(p),'exec')
count=0
for p in (ROOT/'code').rglob('*.py'):
    compile(p.read_text(encoding='utf-8'),str(p),'exec');count+=1
for notebook in (ROOT/'code').glob('*.ipynb'):
    run=json.loads(notebook.read_text(encoding='utf-8'))
    for i,c in enumerate(run['cells'],1):
        if c['cell_type']!='code':continue
        assert not c.get('outputs') and c.get('execution_count') is None
        # IPython shell/package magic is replaced only for this syntax check.
        src=''.join(c['source'])
        src='\n'.join(re.sub(r'^(\s*)[%!].*',r'\1pass',line) for line in src.splitlines())
        compile(src,f'{notebook.name}:cell_{i}','exec')
checksum_file=ROOT/'SHA256SUMS.json'
if checksum_file.exists():
    for rel,digest in json.loads(checksum_file.read_text(encoding='utf-8')).items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
print(f'PASS: saved metrics, counts, coverage, historical CSV minima, source hashes and {count} Python files.')
print('PASS: runnable notebook cell syntax and absence of stale outputs.')
print('Scope: no model training, no checkpoint loading, no GPU evaluation, no exact-likelihood certification.')
