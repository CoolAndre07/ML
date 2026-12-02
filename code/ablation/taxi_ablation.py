"""Paired Taxi objective ablation. No historical checkpoints or Lightning required.

Both fresh arms retain historical mark embeddings and the same two-pass model.
Only the coefficient of mark reconstruction loss changes. Results are a new
single-seed diagnostic, not replacements for the original proposal evidence.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path
import csv, gc, hashlib, importlib.metadata, json, math, os, platform
import random, shutil, subprocess, sys, time, zipfile
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'code' / 'eventflow'))
from nn.transformer import make_model
from nn.marked_transformer import MarkedPredictionPointDataModel
from point_processes.marked_losses import (
    encode_stick_breaking_times, decode_stick_breaking_times,
    discrete_flow_matching_loss, stick_breaking_logdet_u_to_times,
)


@dataclass(frozen=True)
class Config:
    protocol: str = 'taxi_objective_ablation_v1'
    dataset_revision: str = '31af59ee1ae184b5b7abbf0094099b1172d66e2a'
    dataset_content_sha256: str = 'e0f566f42a7fb5de8d829c0f9a9e119a13f2841be1969c6191f88f3a4e57ac50'
    time_decimal_places: int = 10
    seed: int = 123
    count_seed: int = 9123
    epochs: int = 30
    batch_size: int = 32
    eval_batch_size: int = 16
    nll_batch_size: int = 8
    d_model: int = 128
    d_ff: int = 256
    layers: int = 6
    heads: int = 4
    lr: float = 1e-3
    horizon: float = 4.0
    t_max: float = 24.0
    n_marks: int = 10
    grad_clip: float = 1.0
    forecast_steps: int = 25
    nll_probes: int = 2
    nll_validation_sequences: int = 16
    nll_absolute_tolerance: float = 0.05
    nll_relative_tolerance: float = 0.05
    checkpoint_every: int = 5


def clean_json(x):
    if isinstance(x, dict): return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean_json(v) for v in x]
    if isinstance(x, (np.integer, np.floating)): x = x.item()
    if isinstance(x, float) and not math.isfinite(x): return None
    if isinstance(x, Path): return str(x)
    return x


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean_json(value), indent=2, ensure_ascii=False,
                              allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_all(value):
    random.seed(value); np.random.seed(value % (2**32)); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)


@contextmanager
def isolated_rng(seed):
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices: torch.cuda.manual_seed_all(seed)
        yield


def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def state_digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode()); h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cpu_state(model): return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def normalize(x, cfg): return 2 * x / cfg.t_max - 1


def fixed_cut(last, cfg):
    hi = min(cfg.t_max - 2*cfg.horizon, float(last) - cfg.horizon)
    return cfg.horizon + .5 * max(0., hi - cfg.horizon)


def collate(rows, device):
    raw = [torch.as_tensor(r['time_since_start'], dtype=torch.float64) for r in rows]
    marks = [torch.as_tensor(r['type_event'], dtype=torch.long) for r in rows]
    lengths = torch.tensor([len(t) for t in raw])
    raw = pad_sequence(raw, batch_first=True)
    marks = pad_sequence(marks, batch_first=True)
    mask = torch.arange(raw.shape[1])[None] < lengths[:, None]
    return {'raw': raw.to(device), 'time': raw.float().to(device),
            'marks': marks.to(device), 'mask': mask.to(device),
            'last': raw[torch.arange(len(rows)), lengths-1].to(device)}


def batches(rows, size, order=None):
    order = range(len(rows)) if order is None else order
    for start in range(0, len(order), size):
        ids = list(order[start:start+size])
        yield ids, [rows[i] for i in ids]


def train_masks(b, cfg):
    last = b['last'].to(dtype=torch.float32)
    upper = torch.minimum(torch.full_like(last, cfg.t_max - 2*cfg.horizon), last-cfg.horizon)
    upper = upper.clamp_min(cfg.horizon)
    cuts = cfg.horizon + torch.rand_like(last) * (upper-cfg.horizon)
    cond = b['mask'] & (b['time'] <= cuts[:, None])
    future = b['mask'] & (b['time'] > cuts[:, None]) & (b['time'] < cuts[:, None]+cfg.horizon)
    return cuts, cond, future


def fixed_masks(b, cfg):
    cuts64 = torch.tensor([fixed_cut(x.item(), cfg) for x in b['last']],
                          dtype=torch.float64, device=b['raw'].device)
    cond = b['mask'] & (b['raw'] <= cuts64[:, None])
    future = b['mask'] & (b['raw'] > cuts64[:, None]) & (b['raw'] < cuts64[:, None]+cfg.horizon)
    return cuts64, cond, future


def pack_targets(b, cuts, future, cfg):
    delta = (b['time'] - cuts[:, None]).masked_fill(~future, 0.)
    order = delta.masked_fill(~future, float('inf')).argsort(dim=1)
    mask = future.gather(1, order)
    times = delta.gather(1, order).masked_fill(~mask, 0.)
    marks = b['marks'].gather(1, order).masked_fill(~mask, 0)
    return encode_stick_breaking_times(times, mask, cfg.horizon).float(), mask, marks


def model_factory(cfg, n_max, marked=True):
    base, count = make_model(d_model=cfg.d_model, d_ff=cfg.d_ff,
                             N=cfg.layers, h=cfg.heads, n_max=n_max)
    if marked: return MarkedPredictionPointDataModel(base, n_marks=cfg.n_marks)
    return count


def losses(model, b, cfg):
    cuts, cond, future = train_masks(b, cfg)
    target, mask, marks = pack_targets(b, cuts, future, cfg)
    z = torch.randn_like(target) * mask
    t = torch.rand(len(target), device=target.device)
    xt = t[:, None]*target + (1-t[:, None])*z + torch.randn_like(z)*1e-5
    state = torch.full_like(marks, cfg.n_marks)
    reveal = (torch.rand_like(target) < t[:, None]) & mask
    state[reveal] = marks[reveal]
    v, logits = model(xt*mask, mask, normalize(b['time'], cfg)*cond, cond,
                      t, normalize(cuts, cfg), state, b['marks'].masked_fill(~cond, 0))
    time_loss = (((target-z-v)*mask)**2).sum() / mask.sum().clamp_min(1)
    mark_loss = discrete_flow_matching_loss(logits, marks, mask, state, t,
                                           mask_token=cfg.n_marks)
    return time_loss, mark_loss, int(mask.sum().item())


def count_logits(model, b, cond, cfg):
    h = torch.full((len(b['time']),), cfg.horizon, device=b['time'].device)
    return model.point_logits(normalize(b['time'], cfg)*cond, cond, normalize(h, cfg))


def count_loss(model, b, cfg):
    _, cond, future = train_masks(b, cfg)
    logits = count_logits(model, b, cond, cfg)
    counts = future.sum(-1)
    onehot = F.one_hot(counts, num_classes=logits.shape[-1]).float()
    ce = F.binary_cross_entropy_with_logits(logits, onehot)
    ranks = torch.arange(logits.shape[-1], device=logits.device)[None]
    ot = (((counts[:, None]-ranks)**2) * logits.softmax(-1)).mean() / max(model.n_max**2, 1)
    return ce+ot


def prepare_data(drive_root, cfg):
    # Read the official pinned JSON directly: no datasets/Arrow/HF SDK upgrade is
    # needed in the Colab kernel, and existing Drive dataset folders stay intact.
    cache=Path(drive_root)/'taxi_ablation_v1'/'data'/cfg.dataset_revision
    cache.mkdir(parents=True,exist_ok=True)
    rows={};sources={}
    for split,name in [('train','train.json'),('validation','dev.json'),('test','test.json')]:
        path=cache/name
        url=f'https://huggingface.co/datasets/easytpp/taxi/resolve/{cfg.dataset_revision}/{name}'
        if not path.exists():
            print('Downloading',name,'from pinned Taxi revision...')
            temporary=path.with_suffix('.tmp')
            with urllib.request.urlopen(url,timeout=120) as response, temporary.open('wb') as f:
                shutil.copyfileobj(response,f)
            os.replace(temporary,path)
        rows[split]=json.loads(path.read_text(encoding='utf-8'))
        # Match the saved Hugging Face JSON-reader representation byte-for-byte.
        # Its float64 values are rounded to ten decimal places; raw JSON files
        # themselves are cached unchanged and their hashes are also recorded.
        for row in rows[split]:
            row['time_since_start']=[round(float(t),cfg.time_decimal_places)
                                      for t in row['time_since_start']]
        sources[split]={'url':url,'file_sha256':sha(path)}
    provenance={'dataset':'easytpp/taxi','source':'official fixed-revision JSON',
                'revision':cfg.dataset_revision,'files':sources,
                'time_preprocessing':f'Round to {cfg.time_decimal_places} decimal places to match verified saved Hugging Face data; then preserve float64 for diagnostics.'}
    expected = {'train':1400,'validation':200,'test':400}
    assert {s:len(r) for s,r in rows.items()} == expected, 'Unexpected Taxi split sizes; do not silently change the protocol.'
    h = hashlib.sha256()
    for split, seqs in rows.items():
        h.update(split.encode())
        for r in seqs:
            t = np.asarray(r['time_since_start'], dtype='<f8'); m = np.asarray(r['type_event'], dtype='<i8')
            assert len(t)>0 and len(t)==len(m) and np.isfinite(t).all()
            assert (np.diff(t)>=0).all() and t.min()>=0 and t.max()<=cfg.t_max+1e-6
            assert m.min()>=0 and m.max()<cfg.n_marks
            assert int(r.get('dim_process',cfg.n_marks))==cfg.n_marks
            h.update(np.asarray([len(t)],dtype='<i8').tobytes()); h.update(t.tobytes()); h.update(m.tobytes())
    assert h.hexdigest()==cfg.dataset_content_sha256, 'Taxi content fingerprint differs from the verified fixed source.'
    provenance.update(content_sha256=h.hexdigest(),split_sizes=expected)
    print('Taxi data:', expected, '| content SHA256:', h.hexdigest()[:16])
    return rows, provenance


def create_run(drive_root, cfg, provenance, device):
    code_hashes = {str(p.relative_to(REPO)): sha(p) for p in
                  [Path(__file__), REPO/'code/eventflow/nn/transformer.py',
                   REPO/'code/eventflow/nn/point_mlp.py',
                   REPO/'code/eventflow/nn/marked_transformer.py',
                   REPO/'code/eventflow/point_processes/marked_losses.py']}
    versions = {}
    for name in ['torch','numpy','einops','tqdm']:
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    protocol = {'config':asdict(cfg),'dataset':provenance,'code_hashes':code_hashes,
                'versions':versions,'device':str(device),
                'gpu':torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None}
    run_id=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    path=Path(drive_root)/'taxi_ablation_v1'/run_id
    path.mkdir(parents=True,exist_ok=True)
    save_json(path/'protocol.json',protocol)
    try: commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    except (OSError,subprocess.CalledProcessError): commit=None
    save_json(path/'runtime.json',{'python':sys.version,'platform':platform.platform(),
              'git_commit':commit,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
              'gpu':protocol['gpu'],'device':str(device),'versions':versions,
              'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    save_json(path/'runtime_packages.json',{d.metadata['Name']:d.version
              for d in importlib.metadata.distributions() if d.metadata['Name']})
    for source in code_hashes:
        target=path/'source'/source;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(REPO/source,target)
    return path


def save_checkpoint(path, payload):
    # Stage on local disk, then atomically replace the Drive copy.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        local=Path(td)/'state.pt';torch.save(payload,local)
        target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.tmp');shutil.copyfile(local,tmp);os.replace(tmp,target)


def load_state(path): return torch.load(path, map_location='cpu', weights_only=False)


def train_component(rows, cfg, run_dir, device, weight=None):
    """Fixed-epoch paired protocol with a common, fixed validation objective."""
    label='count' if weight is None else f'w{int(weight)}'
    folder=Path(run_dir)/label;folder.mkdir(exist_ok=True)
    done=folder/'training.json';best_path=folder/'best.pt';last_path=folder/'resume.pt'
    identity=sha(Path(run_dir)/'protocol.json')
    if done.exists() and best_path.exists():
        record=json.loads(done.read_text(encoding='utf-8'))
        assert record['protocol_sha256']==identity and record['completed_epochs']==cfg.epochs
        print(label,': completed run reused from this exact ablation protocol.')
        return record
    gc.collect()
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    n_max=max(len(r['time_since_start']) for r in rows['train'])
    start=time.perf_counter()
    seed=cfg.count_seed if weight is None else cfg.seed
    seed_all(seed)
    model=model_factory(cfg,n_max,marked=weight is not None).to(device)
    init_hash=state_digest(model.state_dict())
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg.lr,weight_decay=0.)
    first_epoch=0;best=float('inf');history=[];previous_wall=0.;train_wall=0.;peak_alloc=0;peak_reserved=0
    if last_path.exists():
        saved=load_state(last_path)
        assert saved['protocol_sha256']==identity and saved['weight']==weight and saved['initial_state_sha256']==init_hash
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key,value in state.items():
                if isinstance(value,torch.Tensor) and key!='step':state[key]=value.to(device)
        first_epoch=saved['next_epoch'];best=saved['best_score'];history=saved['history']
        previous_wall=saved['fit_wall_seconds'];train_wall=saved['train_wall_seconds']
        peak_alloc=saved['peak_allocated_bytes'];peak_reserved=saved['peak_reserved_bytes']
        print(label,': resume at epoch',first_epoch+1)
    if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats(device)
    for epoch in tqdm(range(first_epoch,cfg.epochs),desc=f'Train {label}',unit='epoch'):
        generator=torch.Generator().manual_seed(seed+epoch)
        order=torch.randperm(len(rows['train']),generator=generator).tolist()
        model.train();sum_t=0.;sum_m=0.;steps=0
        sync(device);t0=time.perf_counter()
        for batch_i,(_,items) in enumerate(batches(rows['train'],cfg.batch_size,order)):
            seed_all(seed+100000*(epoch+1)+batch_i)
            b=collate(items,device);optimizer.zero_grad(set_to_none=True)
            if weight is None:
                tl=count_loss(model,b,cfg);ml=tl.new_zeros(())
                loss=tl
            else:
                tl,ml,_=losses(model,b,cfg)
                # Both paths are always computed, including in the w=0 arm.
                loss=tl+float(weight)*ml
            if not torch.isfinite(loss):raise RuntimeError(f'{label}: non-finite train loss at epoch {epoch+1}')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip);optimizer.step()
            sum_t+=float(tl.detach());sum_m+=float(ml.detach());steps+=1
        sync(device);train_wall+=time.perf_counter()-t0
        model.eval();val_num=0.;val_den=0
        with isolated_rng(85001),torch.no_grad():
            for _,items in batches(rows['validation'],cfg.batch_size):
                b=collate(items,device)
                if weight is None:
                    value=count_loss(model,b,cfg);den=len(items)
                else:
                    value,_,den=losses(model,b,cfg)
                val_num+=float(value)*den;val_den+=den
        val=val_num/max(val_den,1)
        if not math.isfinite(val):raise RuntimeError(f'{label}: non-finite validation objective')
        history.append({'epoch':epoch+1,'train_time_or_count_loss':sum_t/max(steps,1),
                        'train_mark_loss':sum_m/max(steps,1),'validation_selection_score':val})
        if val<best:
            best=val
            save_checkpoint(best_path,{'model':cpu_state(model),'weight':weight,'epoch':epoch+1,
                           'protocol_sha256':identity,'selection_score':val})
        sync(device)
        if str(device).startswith('cuda'):
            peak_alloc=max(peak_alloc,torch.cuda.max_memory_allocated(device))
            peak_reserved=max(peak_reserved,torch.cuda.max_memory_reserved(device))
        if (epoch+1)%cfg.checkpoint_every==0 or epoch+1==cfg.epochs:
            save_checkpoint(last_path,{'model':cpu_state(model),'optimizer':optimizer.state_dict(),
                'weight':weight,'next_epoch':epoch+1,'best_score':best,'history':history,
                'protocol_sha256':identity,'initial_state_sha256':init_hash,
                'fit_wall_seconds':previous_wall+time.perf_counter()-start,
                'train_wall_seconds':train_wall,'peak_allocated_bytes':peak_alloc,
                'peak_reserved_bytes':peak_reserved})
        with (folder/'epochs.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
        tqdm.write(f'{label}: epoch {epoch+1:02}/{cfg.epochs}; validation={val:.5f}')
    sync(device)
    record={'label':label,'weight':weight,'seed':seed,'completed_epochs':cfg.epochs,
            'initial_state_sha256':init_hash,'best_epoch':load_state(best_path)['epoch'],
            'best_validation_selection_score':best,'protocol_sha256':identity,
            'fit_wall_seconds':previous_wall+time.perf_counter()-start,
            'train_wall_seconds':train_wall,'peak_allocated_bytes':peak_alloc,
            'peak_reserved_bytes':peak_reserved,'gpu':torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None,
            'resource_scope':'This component only; fit includes validation/checkpoint overhead; excludes dataset setup and test evaluation.',
            'selection_metric':'validation count BCE+OT' if weight is None else 'fixed-randomness validation time-flow MSE (same for both arms)',
            'best_checkpoint_sha256':sha(best_path),'resume_interval_epochs':cfg.checkpoint_every}
    save_json(done,record)
    del model,optimizer;gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return record


def restore(rows,cfg,run_dir,device,label):
    n_max=max(len(r['time_since_start']) for r in rows['train'])
    model=model_factory(cfg,n_max,marked=label!='count').to(device)
    state=load_state(Path(run_dir)/label/'best.pt')
    assert state['protocol_sha256']==sha(Path(run_dir)/'protocol.json')
    model.load_state_dict(state['model']);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model


def preflight(rows,cfg,run_dir,device):
    """Check real model forward/backward and the zero-versus-active mark signal."""
    seed_all(cfg.seed)
    n_max=max(len(r['time_since_start']) for r in rows['train'])
    model=model_factory(cfg,n_max).to(device)
    initial=cpu_state(model)
    b=collate(rows['train'][:min(4,len(rows['train']))],device)
    checks={}
    for weight in [0,2]:
        model.load_state_dict(initial);model.train();model.zero_grad(set_to_none=True)
        with isolated_rng(72123):
            tl,ml,n=losses(model,b,cfg);loss=tl+weight*ml
            assert n>0 and torch.isfinite(loss)
            loss.backward()
        mark_grad=float(model.mark_head.weight.grad.abs().sum())
        time_grad=float(model.final.weight.grad.abs().sum())
        assert math.isfinite(mark_grad) and time_grad>0
        assert mark_grad==0 if weight==0 else mark_grad>0
        checks[str(weight)]={'time_loss':float(tl.detach()),'mark_loss':float(ml.detach()),
                             'time_head_gradient_l1':time_grad,'mark_head_gradient_l1':mark_grad}
    assert checks['0']['time_loss']==checks['2']['time_loss']
    assert checks['0']['mark_loss']==checks['2']['mark_loss']
    save_json(Path(run_dir)/'preflight.json',{'passed':True,'checks':checks,'dtype':'float32',
              'device':str(device),'initial_state_sha256':state_digest(initial)})
    del model,b,initial;gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    print('Preflight PASSED: finite losses, matching random draws, active time gradients, mark gradient zero/positive for w=0/w=2.')
    return checks


def padded_scores(truth,pred,horizon):
    n=max(len(truth),len(pred))
    if n==0:return 0.,0.
    x=np.pad(np.asarray(truth,dtype=float),(0,n-len(truth)),constant_values=horizon)
    y=np.pad(np.asarray(pred,dtype=float),(0,n-len(pred)),constant_values=horizon)
    return float(np.abs(x-y).sum()/horizon),float(np.square(x-y).mean())


@torch.no_grad()
def generate_times(model,b,cond,cuts,counts,cfg,seed):
    n=int(counts.max().item())
    if n==0:return torch.empty((len(counts),0),device=b['time'].device)
    mask=torch.arange(n,device=counts.device)[None]<counts[:,None]
    generator=torch.Generator(device=counts.device).manual_seed(seed)
    z=torch.randn(mask.shape,generator=generator,device=counts.device)*mask
    marks=torch.full(mask.shape,cfg.n_marks,device=counts.device,dtype=torch.long)
    context=normalize(b['time'],cfg)*cond
    context_marks=b['marks'].masked_fill(~cond,0)
    for step in range(cfg.forecast_steps):
        t=torch.full((len(counts),),step/cfg.forecast_steps,device=counts.device)
        v,_=model(z*mask,mask,context,cond,t,normalize(cuts.float(),cfg),marks,context_marks,return_time_only=True)
        z=(z+v/cfg.forecast_steps)*mask
    return decode_stick_breaking_times(z,mask,cfg.horizon)


def evaluate_forecasts(rows,cfg,run_dir,device):
    result_path=Path(run_dir)/'forecast_results.json'
    if result_path.exists():return json.loads(result_path.read_text(encoding='utf-8'))
    count=restore(rows,cfg,run_dir,device,'count')
    outputs={}
    for label in ['w0','w2']:
        model=restore(rows,cfg,run_dir,device,label);records=[]
        start=time.perf_counter()
        for ids,items in tqdm(list(batches(rows['test'],cfg.eval_batch_size)),desc=f'Forecast {label}'):
            b=collate(items,device);cuts,cond,future=fixed_masks(b,cfg)
            with torch.no_grad():counts=count_logits(count,b,cond,cfg).argmax(-1)
            times=generate_times(model,b,cond,cuts,counts,cfg,seed=6027+ids[0])
            for j,idx in enumerate(ids):
                if not cond[j].any():continue
                true=(b['raw'][j][future[j]]-cuts[j]).cpu().numpy()
                pred=times[j,:int(counts[j])].cpu().double().numpy()
                assert np.isfinite(pred).all(), 'Non-finite generated times.'
                w1,mse=padded_scores(true,pred,cfg.horizon)
                records.append({'sequence_id':idx,'cut':float(cuts[j]),'true_times_relative':true.tolist(),
                    'predicted_times_relative':pred.tolist(),'true_count':len(true),'predicted_count':len(pred),
                    'forecast_w1':w1,'end_padded_rank_time_mse':mse,'count_abs_error':abs(len(pred)-len(true))})
        sync(device)
        outputs[label]={'forecast_w1':float(np.mean([r['forecast_w1'] for r in records])),
            'end_padded_rank_time_mse':float(np.mean([r['end_padded_rank_time_mse'] for r in records])),
            'count_mae':float(np.mean([r['count_abs_error'] for r in records])),
            'test_sequences':len(records),'evaluation_wall_seconds':time.perf_counter()-start,
            'mse_definition':'For each sequence pad the shorter ordered list with H, average squared rank errors, then average sequences. Empty-empty contributes zero. Not a replication of an unspecified paper MSE.',
            'count_conditioning':'predicted by the same fresh count model; true future count is not an input'}
        save_json(Path(run_dir)/f'predictions_{label}.json',records)
        del model;gc.collect()
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
    assert outputs['w0']['test_sequences']==outputs['w2']['test_sequences']
    assert outputs['w0']['count_mae']==outputs['w2']['count_mae']
    del count
    save_json(result_path,outputs)
    return outputs


def midpoint_reverse(field,target,mask,steps,probes):
    """Actual spatial-midpoint RK2 with the same Hutchinson probes at every stage."""
    x=target.detach();change=x.new_zeros(x.shape[0]);ds=-1./steps
    def value_and_div(value,t):
        with torch.enable_grad():
            q=value.detach().requires_grad_(True)
            velocity=field(q,t)*mask
            traces=[]
            for k,eps in enumerate(probes):
                grad=torch.autograd.grad((velocity*eps).sum(),q,
                                         retain_graph=k+1<len(probes),create_graph=False)[0]
                traces.append((grad*eps).sum(-1))
        return velocity.detach(),torch.stack(traces).mean(0).detach()
    for step in range(steps):
        t=1.+step*ds
        # A does not feed back into the velocity. Its first-stage derivative
        # is unnecessary: compute only the state predictor without a VJP.
        with torch.no_grad(): v1=field(x,t)*mask
        vm,divm=value_and_div(x+.5*ds*v1,t+.5*ds)
        x=(x+ds*vm)*mask;change+=ds*divm
    return x,change


def nll_for_rows(model,items,ids,cfg,device,steps):
    b=collate(items,device);cuts,cond,future=fixed_masks(b,cfg)
    counts=future.sum(-1);n=int(counts.max().item());B=len(items)
    if n==0:
        return [{'sequence_id':i,'events':0,'time_nll_sum':0.,'clipped':0,'finite':True} for i in ids]
    mask=torch.arange(n,device=device)[None]<counts[:,None]
    target=torch.zeros((B,n),dtype=torch.float64,device=device)
    for j in range(B):target[j,:int(counts[j])]=b['raw'][j][future[j]]-cuts[j]
    coords,clipped=encode_stick_breaking_times(target,mask,cfg.horizon,return_clipped=True,return_double=True)
    logdet=stick_breaking_logdet_u_to_times(coords,mask,cfg.horizon)
    generator=torch.Generator(device=device).manual_seed(92027+ids[0])
    probes=(torch.randint(0,2,(cfg.nll_probes,B,n),generator=generator,device=device).float()*2-1)*mask[None]
    context=normalize(b['time'],cfg)*cond;context_marks=b['marks'].masked_fill(~cond,0)
    mark_state=torch.full(mask.shape,cfg.n_marks,dtype=torch.long,device=device)
    def field(x,t):
        tf=torch.full((B,),t,device=device,dtype=x.dtype)
        v,_=model(x*mask,mask,context,cond,tf,normalize(cuts.float(),cfg),mark_state,context_marks,return_time_only=True)
        return v
    z,A=midpoint_reverse(field,coords.float(),mask,steps,probes)
    # The actual sampler is iid standard Gaussian in unconstrained coordinates.
    # It is NOT a sorted-Gaussian prior, so there is no n! term.
    logp0=(-.5*math.log(2*math.pi)-.5*z.double().square()).mul(mask).sum(-1)
    values=-(logp0+A.double())+logdet
    return [{'sequence_id':idx,'events':int(counts[j]),'time_nll_sum':float(values[j].detach()),
             'clipped':int(clipped[j]),'finite':bool(torch.isfinite(values[j]))} for j,idx in enumerate(ids)]


def nll_pass(model,seqs,cfg,device,steps,desc):
    records=[]
    for ids,items in tqdm(list(batches(seqs,cfg.nll_batch_size)),desc=desc):
        records.extend(nll_for_rows(model,items,ids,cfg,device,steps))
    events=sum(r['events'] for r in records)
    finite=all(r['finite'] for r in records)
    return {'nats_per_event':sum(r['time_nll_sum'] for r in records)/max(events,1) if finite else None,
            'events':events,'clipped_events':sum(r['clipped'] for r in records),
            'finite':finite,'sequences':len(records)},records


def evaluate_nll(rows,cfg,run_dir,device):
    path=Path(run_dir)/'nll_results.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    validation=rows['validation'][:cfg.nll_validation_sequences]
    checks={};models={}
    for label in ['w0','w2']:models[label]=restore(rows,cfg,run_dir,device,label)
    selected=None;stable=False
    for low,high in [(16,32),(32,64)]:
        statuses=[]
        for label,model in models.items():
            checks.setdefault(label,{})
            for steps in [low,high]:
                if str(steps) not in checks[label]:
                    summary,_=nll_pass(model,validation,cfg,device,steps,f'Validation NLL {label}/{steps}')
                    checks[label][str(steps)]=summary
            a,b=checks[label][str(low)],checks[label][str(high)]
            ok=a['finite'] and b['finite'] and a['clipped_events']==b['clipped_events']==0
            diff=abs(a['nats_per_event']-b['nats_per_event']) if ok else None
            tolerance=cfg.nll_absolute_tolerance+cfg.nll_relative_tolerance*abs(b['nats_per_event']) if ok else None
            statuses.append(bool(ok and diff<=tolerance))
            print(label,'NLL validation',low,'->',high,'change:',diff,'tolerance:',tolerance)
        selected=high;stable=all(statuses)
        if stable:break
    result={'solver':'reverse spatial-midpoint RK2; fixed Rademacher Hutchinson probes',
            'prior':'iid standard Gaussian in unconstrained coordinates; no order-statistic factor',
            'conditioning':'observed history and true future count; future marks excluded',
            'validation_checks':checks,'selected_steps':selected,'probes':cfg.nll_probes,
            'validation_stable':stable,'status':'operationally_valid' if stable else 'invalid_validation_diagnostic',
            'diagnostic_scope':'First validation sequences only; finite resolution/probe checks do not certify exact likelihood.'}
    if stable:
        for label,model in models.items():
            summary,records=nll_pass(model,rows['test'],cfg,device,selected,f'Test NLL {label}')
            result[label]=summary
            save_json(Path(run_dir)/f'nll_sequences_{label}.json',records)
        valid=all(result[label]['finite'] and result[label]['clipped_events']==0 for label in models)
        result['status']='operationally_valid' if valid else 'invalid_test_diagnostic'
    result['valid']=result['status']=='operationally_valid'
    del models;gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    save_json(path,result)
    return result


def export_results(cfg,run_dir):
    root=Path(run_dir)
    training={label:json.loads((root/label/'training.json').read_text(encoding='utf-8')) for label in ['count','w0','w2']}
    assert training['w0']['initial_state_sha256']==training['w2']['initial_state_sha256'],'Paired initialization failed.'
    forecast=json.loads((root/'forecast_results.json').read_text(encoding='utf-8'))
    nll=json.loads((root/'nll_results.json').read_text(encoding='utf-8'))
    table=[]
    for label in ['w0','w2']:
        r={'arm':label,'mark_loss_weight':0 if label=='w0' else 2,**forecast[label]}
        r['conditional_time_nll_nats_per_event']=nll[label]['nats_per_event'] if nll['valid'] else None
        r.update({k:training[label][k] for k in ['best_epoch','fit_wall_seconds','train_wall_seconds','peak_allocated_bytes','peak_reserved_bytes']})
        table.append(r)
    w0,w2=table
    result={'protocol':asdict(cfg),'scope':'Exploratory single-seed Taxi ablation; not a new cross-dataset proposal confirmation.',
            'changed_factor':'mark-loss coefficient only (0 versus 2); both arms retain historical mark embeddings',
            'initial_state_identical':True,'shared_count_model':training['count'],
            'rows':table,'nll_diagnostics':nll,'training':training,
            'delta_w1_w2_minus_w0':w2['forecast_w1']-w0['forecast_w1'],
            'w1_reduction_percent':100*(w0['forecast_w1']-w2['forecast_w1'])/max(abs(w0['forecast_w1']),1e-12),
            'delta_nll_w2_minus_w0':w2['conditional_time_nll_nats_per_event']-w0['conditional_time_nll_nats_per_event'] if nll['valid'] else None,
            'interpretation':'Lower W1/MSE/NLL is better. Single-seed differences do not establish training-seed robustness or statistical significance.',
            'prospective_changes_vs_old_run':'Both arms freshly trained in a raw PyTorch loop; common time-loss checkpoint selection; count horizon input fixed to H; true midpoint RK2 likelihood. Compare arms within this experiment; do not splice into old tables.'}
    save_json(root/'ablation_results.json',result)
    columns=['arm','mark_loss_weight','forecast_w1','end_padded_rank_time_mse','count_mae',
             'conditional_time_nll_nats_per_event','best_epoch','fit_wall_seconds','train_wall_seconds',
             'peak_allocated_bytes','peak_reserved_bytes','test_sequences']
    with (root/'ablation_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(table)
    lines=['# Taxi paired objective ablation','',
           '| Arm | W1 | End-padded rank MSE | Conditional time NLL | Fit seconds | Peak allocated GiB |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in table:
        nl=r['conditional_time_nll_nats_per_event']
        lines.append(f"| {r['arm']} | {r['forecast_w1']:.6f} | {r['end_padded_rank_time_mse']:.6f} | {nl if nl is not None else 'INVALID / NOT EVALUATED'} | {r['fit_wall_seconds']:.1f} | {r['peak_allocated_bytes']/2**30:.3f} |")
    lines += ['',result['scope'],result['changed_factor'],result['interpretation'],
              'Count-model fit cost is reported separately in ablation_results.json.',
              'NLL is approximate and conditional on true count. MSE is the explicitly defined padded rank diagnostic.',
              'Old proposal outcomes are not overwritten. Checkpoints remain in Drive and are not included in this results ZIP.']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(root/'checkpoint_hashes.json',{str(p.relative_to(root)):sha(p) for p in root.glob('*/best.pt')})
    zip_path=root/'taxi_ablation_results.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix not in ['.pt','.tmp','.zip']:
                z.write(p,p.relative_to(root))
    print('\n'.join(lines));print('\nRESULT ZIP:',zip_path)
    return zip_path,result
