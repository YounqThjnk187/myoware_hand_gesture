"""Offline parity, repeatable inference benchmark and paced dataset replay."""
import argparse, hashlib, importlib.metadata as md, json, os, platform, resource, time, subprocess
from pathlib import Path
import numpy as np
import joblib
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
from features import extract, windows, feature_names

p=argparse.ArgumentParser()
p.add_argument('mode',choices=['inspect','verify','bench','replay'])
p.add_argument('--bundle',type=Path,default=Path('.') if Path('model_config.json').is_file() else Path('ds1_bundle'))
p.add_argument('--out',type=Path,default=Path('pi_results'))
p.add_argument('--runs',type=int,default=1000)
p.add_argument('--warmup',type=int,default=50)
p.add_argument('--repeat',type=int,default=3)
p.add_argument('--threads',type=int,default=1)
p.add_argument('--trials',type=int,default=5)
p.add_argument('--unpaced',action='store_true')
a=p.parse_args()
if min(a.runs,a.repeat,a.threads,a.trials)<1 or a.warmup<0: p.error('positive counts required')
a.out.mkdir(parents=True,exist_ok=True)
b=a.bundle
cfg=json.loads((b/'model_config.json').read_text())
# integrity check is not authentication: load only a trusted bundle
for line in (b/'SHA256SUMS').read_text().splitlines():
    expected,name=line.split('  ',1)
    if hashlib.sha256((b/name).read_bytes()).hexdigest()!=expected: raise SystemExit(f'Checksum mismatch: {name}')
versions={k:md.version(k) for k in cfg['versions']}
if versions!=cfg['versions'] or platform.python_version_tuple()[:2]!=tuple(cfg['python'].split('.')[:2]):
    raise SystemExit(f'Environment mismatch. Expected {cfg["python"]}, {cfg["versions"]}; actual {platform.python_version()}, {versions}')

def command(*args):
    try: return subprocess.check_output(args,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): return None

def system():
    return {'platform':platform.platform(),'machine':platform.machine(),'python':platform.python_version(),
            'versions':versions,'threads':a.threads,'cpu_count':os.cpu_count(),
            'temperature':command('vcgencmd','measure_temp'),'throttled':command('vcgencmd','get_throttled'),
            'governor':command('cat','/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')}

def stats(ms):
    return dict(zip(['mean_ms','median_ms','p95_ms','p99_ms','max_ms'],map(float,[np.mean(ms),np.median(ms),np.percentile(ms,95),np.percentile(ms,99),np.max(ms)])))

def metrics(y,pred):
    return {'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),
            'macro_f1':f1_score(y,pred,labels=cfg['labels'],average='macro',zero_division=0)}

with threadpool_limits(limits=a.threads):
    t=time.perf_counter()
    bundle = joblib.load(b/'gesture_model.joblib')
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    load_ms=(time.perf_counter()-t)*1000
    if not callable(getattr(model, "predict", None)):
        raise TypeError("The loaded model must support predict().")
    assert feature_names(cfg['channels'])==cfg['feature_names']
    assert model.n_features_in_==len(cfg['feature_names'])
    d=np.load(b/'test_features.npz',allow_pickle=False); X,y,ref=d['X'],d['y'],d['prediction']
    r={'mode':a.mode,'system_before':system(),'config':cfg,'load_ms':load_ms,'model_bytes':(b/'gesture_model.joblib').stat().st_size}
    r['storage_format']='bundle' if isinstance(bundle, dict) else 'estimator'
    if isinstance(bundle, dict): r['bundle_keys']=[str(k) for k in bundle]
    if a.mode=='inspect': r['estimator']=str(model)
    elif a.mode=='verify':
        pred=model.predict(X); r.update(metrics(y,pred)); r['parity_count']=int(np.sum(pred==ref)); r['n']=len(y)
        replay=np.load(b/'replay_trials.npz',allow_pickle=False)
        w,_=windows(replay['signals'][0],cfg['window_samples'],cfg['hop_samples'])
        np.testing.assert_allclose(extract(w,cfg['channels']), replay['first_trial_features'],rtol=1e-7,atol=1e-9)
        r['feature_parity']=True
        if not np.array_equal(pred,ref): r['parity_pass']=False
        else: r['parity_pass']=True
    elif a.mode=='bench':
        rows=[]; summaries=[]
        for rep in range(a.repeat):
            for i in range(a.warmup): model.predict(X[i%len(X):i%len(X)+1])
            times=[]; cpu=time.process_time(); wall=time.perf_counter()
            for i in range(a.runs):
                j=(rep*a.runs+i)%len(X); start=time.perf_counter_ns(); model.predict(X[j:j+1]); ms=(time.perf_counter_ns()-start)/1e6
                times.append(ms); rows.append([rep,i,j,ms])
            elapsed=time.perf_counter()-wall
            summaries.append({'repeat':rep,**stats(times),'throughput_per_s':a.runs/elapsed,'process_cpu_percent':100*(time.process_time()-cpu)/elapsed})
        np.savetxt(a.out/'bench_latency.csv',rows,delimiter=',',header='repeat,index,test_row,latency_ms',comments='')
        r['repeats']=summaries
    else:
        z=np.load(b/'replay_trials.npz',allow_pickle=False); rows=[]; hop=cfg['hop_samples']; L=cfg['window_samples']; fs=cfg['fs_hz']
        for trial,(signal,label) in enumerate(zip(z['signals'][:a.trials],z['labels'][:a.trials])):
            base=time.perf_counter()
            for start in range(0,len(signal)-L+1,hop):
                due=base+(start+L)/fs
                if not a.unpaced: time.sleep(max(0,due-time.perf_counter()))
                t=time.perf_counter(); f=extract(signal[start:start+L],cfg['channels']); t1=time.perf_counter(); pred=model.predict(f[None,:])[0]; end=time.perf_counter()
                rows.append([trial,start,int(label),int(pred),(t1-t)*1000,(end-t1)*1000,(end-t)*1000,(end-due)*1000 if not a.unpaced else 0])
        arr=np.array(rows); np.savetxt(a.out/'replay.csv',arr,delimiter=',',header='trial,start,label,pred,feature_ms,predict_ms,compute_ms,completion_lag_ms',comments='')
        r.update(metrics(arr[:,2],arr[:,3])); r['compute']=stats(arr[:,6]); r['hop_budget_ms']=1000*hop/fs
        r['compute_over_budget_fraction']=float(np.mean(arr[:,6]>r['hop_budget_ms']))
        r['paced']=not a.unpaced; r['completion_lag']=stats(arr[:,7]) if not a.unpaced else None
        r['deadline_miss_fraction']=float(np.mean(arr[:,7]>r['hop_budget_ms'])) if not a.unpaced else None
        r['n_windows']=len(rows); r['n_trials']=min(a.trials,len(z['signals']))
    r['system_after']=system(); r['peak_process_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024 # Linux KiB
    (a.out/f'{a.mode}.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
    if a.mode=='verify' and not r['parity_pass']: raise SystemExit('Prediction parity failed')
