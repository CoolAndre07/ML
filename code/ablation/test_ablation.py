"""Small CPU checks of the new experiment; not the report's training results."""
import sys,tempfile
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import taxi_ablation as ta


def synthetic_rows():
    rows=[]
    for j in range(8):
        times=[.1,.8,1.4,2.1,3.8,4.2,5.1,5.8,6.6,7.2,8.3,9.1,10.2,11.8]
        rows.append({'time_since_start':[t+j*.003 for t in times],
                     'type_event':[(i+j)%3 for i in range(len(times))],'dim_process':3})
    return {'train':rows[:4],'validation':rows[4:6],'test':rows[6:]}


def main():
    torch.set_num_threads(2)
    cfg=ta.Config(epochs=1,batch_size=2,eval_batch_size=2,nll_batch_size=2,
                  d_model=16,d_ff=32,layers=1,heads=2,n_marks=3,
                  checkpoint_every=1,forecast_steps=3,nll_validation_sequences=2)
    device=torch.device('cpu')
    times=torch.tensor([[.3,1.2,2.7]],dtype=torch.float64)
    mask=torch.ones_like(times,dtype=torch.bool)
    u,clips=ta.encode_stick_breaking_times(times,mask,4.,return_clipped=True,return_double=True)
    assert clips.sum()==0
    assert torch.allclose(ta.decode_stick_breaking_times(u,mask,4.),times,atol=1e-10)
    assert ta.padded_scores([],[],4.)==(0.,0.)
    assert ta.padded_scores([1.,2.],[1.],4.)==(.5,2.)
    # A linear CNF has known reverse state and divergence integral.
    x=torch.tensor([[.2,-.4]],dtype=torch.float32)
    m=torch.ones_like(x,dtype=torch.bool)
    eps=torch.ones((1,1,2))
    z,A=ta.midpoint_reverse(lambda q,t:.3*q,x,m,64,eps)
    assert torch.allclose(z,x*torch.exp(torch.tensor(-.3)),atol=2e-6)
    assert torch.allclose(A,torch.tensor([-.6]),atol=2e-6)
    with tempfile.TemporaryDirectory() as td:
        run=Path(td)
        ta.save_json(run/'protocol.json',{'test_only':True,'cfg':ta.asdict(cfg)})
        rows=synthetic_rows()
        ta.preflight(rows,cfg,run,device)
        records={label:ta.train_component(rows,cfg,run,device,weight) for label,weight in [('count',None),('w0',0),('w2',2)]}
        assert records['w0']['initial_state_sha256']==records['w2']['initial_state_sha256']
        forecast=ta.evaluate_forecasts(rows,cfg,run,device)
        assert forecast['w0']['test_sequences']==2
        for label in ['w0','w2']:
            model=ta.restore(rows,cfg,run,device,label)
            score,seqs=ta.nll_pass(model,rows['test'],cfg,device,4,'Synthetic NLL')
            assert score['finite'] and score['clipped_events']==0 and len(seqs)==2
        b=ta.collate(rows['test'],device)
        cuts,cond,_=ta.fixed_masks(b,cfg)
        empty=ta.generate_times(model,b,cond,cuts,torch.zeros(2,dtype=torch.long),cfg,123)
        assert empty.shape==(2,0)
        no_future=[{'time_since_start':[.1,.2],'type_event':[0,1]}]
        zero=ta.nll_for_rows(model,no_future,[0],cfg,device,4)
        assert zero[0]['events']==0 and zero[0]['time_nll_sum']==0
        # End-to-end solver validation and result/ZIP export must also work.
        ta.evaluate_nll(rows,cfg,run,device)
        archive,result=ta.export_results(cfg,run)
        assert archive.exists() and result['initial_state_identical']
        assert ta.train_component(rows,cfg,run,device,0)==records['w0']
        # Exercise interrupted training restoration separately.
        (run/'w0'/'training.json').unlink()
        resumed=ta.train_component(rows,cfg,run,device,0)
        assert resumed['completed_epochs']==1 and resumed['initial_state_sha256']==records['w0']['initial_state_sha256']
        # A genuine interruption must preserve optimizer state and random streams.
        from dataclasses import replace
        cfg2=replace(cfg,epochs=2)
        paused=run/'interrupted';fresh=run/'uninterrupted'
        for folder in [paused,fresh]:
            ta.save_json(folder/'protocol.json',{'test_only':True,'cfg':ta.asdict(cfg2)})
        original_save=ta.save_checkpoint
        def interrupt_after_epoch(path,payload):
            original_save(path,payload)
            if Path(path).name=='resume.pt' and payload['next_epoch']==1:
                raise RuntimeError('simulated interruption')
        ta.save_checkpoint=interrupt_after_epoch
        try:
            ta.train_component(rows,cfg2,paused,device,2)
            raise AssertionError('Expected simulated interruption')
        except RuntimeError as exc:
            assert str(exc)=='simulated interruption'
        finally:ta.save_checkpoint=original_save
        ta.train_component(rows,cfg2,paused,device,2)
        ta.train_component(rows,cfg2,fresh,device,2)
        interrupted_state=ta.load_state(paused/'w2'/'resume.pt')
        full_state=ta.load_state(fresh/'w2'/'resume.pt')
        assert ta.state_digest(interrupted_state['model'])==ta.state_digest(full_state['model'])
        assert interrupted_state['history']==full_state['history']
    print('PASS: transform, rank metrics, analytic RK2 trace/sign, real-model gradients, paired one-epoch training, resume, forecasts, NLL and ZIP export.')


if __name__=='__main__':main()
