"""Dataset audit, grouped evaluation, locked test and deployment export."""
import hashlib, itertools, json, platform, shutil, importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from threadpoolctl import threadpool_limits
import joblib
from features import extract, windows, feature_names

LABELS=list(range(1,6)); FS=1000; SEED=42

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def inventory(root):
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():
            print(p.relative_to(root),p.stat().st_size)
            if p.suffix.lower()=='.mat':
                try: print('  MAT:',whosmat(p))
                except Exception as e:
                    print('  scipy:',str(e)[:180])
                    try:
                        import h5py
                        with h5py.File(p) as f: f.visititems(lambda n,o: print('  HDF5:',n,o.shape,o.dtype) if isinstance(o,h5py.Dataset) else None)
                    except Exception as e2: print('  HDF5:',e2)

def load_array(p,key=None):
    p=Path(p)
    if p.suffix.lower()=='.npy': return np.load(p,allow_pickle=False)
    if p.suffix.lower()!='.mat': raise ValueError('Only dense MAT or NPY supported; adapt verified schema explicitly')
    try:
        obj=loadmat(p,variable_names=[key] if key else None)
        candidates={k:v for k,v in obj.items() if not k.startswith('__') and isinstance(v,np.ndarray) and v.ndim==3 and np.issubdtype(v.dtype,np.number)}
        if key: return candidates[key]
        if len(candidates)==1: return next(iter(candidates.values()))
        raise ValueError(f'Select exact MAT key: {list(candidates)}')
    except (NotImplementedError,ValueError) as e:
        import h5py
        if not h5py.is_hdf5(p): raise e
        with h5py.File(p) as f:
            if not key: raise ValueError('Set exact HDF5 dataset key from inventory')
            return f[key][()]

def orient(x,n):
    target=(n,4500,3)
    options=[perm for perm in itertools.permutations(range(3)) if tuple(x.shape[i] for i in perm)==target] if x.ndim==3 else []
    if len(options)!=1: raise ValueError(f'Cannot safely orient {x.shape} into {target}')
    x=np.transpose(x,options[0]).astype(np.float32)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite data; document exclusions before continuing')
    return x

def load_trials(root, files=None, keys=None):
    root=Path(root); keys=keys or {}; sources=[]; parts=[]
    if files is None:
        matches={g:[p for p in root.rglob('*') if p.is_file() and p.stem.lower()==f'mov{g}' and p.suffix.lower() in ['.mat','.npy']] for g in LABELS}
        if all(len(v)==1 for v in matches.values()): files={g:v[0] for g,v in matches.items()}
        else:
            all_db=[p for p in root.rglob('*') if p.is_file() and p.stem.lower()=='emg_db' and p.suffix.lower() in ['.mat','.npy']]
            if len(all_db)!=1: raise ValueError('No unique Mov1..5 or EMG_DB. Inspect inventory and set FILES explicitly.')
            files={'all':all_db[0]}
    if set(files)=={'all'}:
        p=root/Path(files['all']); x=orient(load_array(p,keys.get('all')),2000); sources.append(p)
    elif set(files)==set(LABELS):
        for g in LABELS:
            p=root/Path(files[g]); parts.append(orient(load_array(p,keys.get(g)),400)); sources.append(p)
        x=np.concatenate(parts)
    else: raise ValueError('FILES must contain all five gestures or all')
    m=pd.DataFrame({'trial_id':[f'Mov{g}_{i:03d}' for g in LABELS for i in range(400)],'label':np.repeat(LABELS,400),'source_row':np.tile(np.arange(400),5)})
    # Exact duplicate trials can leak across partitions; stop for review.
    hashes=[hashlib.sha256(t.tobytes()).hexdigest() for t in x]
    if len(set(hashes))!=len(hashes): raise ValueError('Duplicate trial arrays; resolve before splitting')
    m['trial_sha256']=hashes
    return x,m,{str(p.relative_to(root)):sha(p) for p in sources}

def split_trials(m,mode,subject_csv=None,evidence=''):
    m=m.copy(); ids=np.arange(len(m))
    if mode=='subject':
        if not subject_csv or not evidence.strip(): raise ValueError('Verified trial_id -> subject_id CSV and evidence required; never infer from row order')
        s=pd.read_csv(subject_csv,dtype=str)
        if s.trial_id.duplicated().any() or set(s.trial_id)!=set(m.trial_id) or s.subject_id.isna().any(): raise ValueError('Invalid subject mapping')
        m=m.merge(s[['trial_id','subject_id']],on='trial_id',how='left',validate='one_to_one',sort=False)
        counts=pd.crosstab(m.subject_id,m.label)
        if counts.shape!=(20,5) or not (counts.to_numpy()==20).all(): raise ValueError('Mapping inconsistent with paper counts')
        subjects=np.random.default_rng(SEED).permutation(sorted(m.subject_id.unique()))
        m['split']=np.select([m.subject_id.isin(subjects[:12]),m.subject_id.isin(subjects[12:16])],['train','val'],default='test')
    elif mode=='trial':
        tr,rest=train_test_split(ids,test_size=.4,stratify=m.label,random_state=SEED)
        va,te=train_test_split(rest,test_size=.5,stratify=m.label.iloc[rest],random_state=SEED)
        m['split']=''; m.loc[tr,'split']='train'; m.loc[va,'split']='val'; m.loc[te,'split']='test'
    else: raise ValueError('Choose subject or trial')
    return m

def models():
    return {'LR':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED)),
            'LinearSVM':make_pipeline(StandardScaler(),LinearSVC(C=1,random_state=SEED,dual=False,max_iter=5000)),
            'RF':RandomForestClassifier(n_estimators=100,max_depth=16,min_samples_leaf=3,n_jobs=1,random_state=SEED)}

def matrix(x,m,L,hop):
    xx=[]; yy=[]; ii=[]
    for i,t in enumerate(x):
        w,_=windows(t,L,hop); f=extract(w,[0,1,2]); xx.append(f); yy.extend([m.label.iloc[i]]*len(f)); ii.extend([i]*len(f))
    return np.concatenate(xx),np.array(yy),np.array(ii)

def scores(y,p):
    return {'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)), 'accuracy':float(accuracy_score(y,p)), 'balanced_accuracy':float(balanced_accuracy_score(y,p))}

def cols(ch): return [c*5+i for c in ch for i in range(5)]

def run(x,m,source_hashes,out,mode,evidence='',sensitivity=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); b=out/'ds1_bundle'; b.mkdir()
    m.to_csv(out/'split_manifest.csv',index=False)
    # Fixed primary 200/50 ms. All 7 subsets x 3 models. Optional 100/300 ms, three channels only.
    combos=[c for k in (1,2,3) for c in itertools.combinations(range(3),k)]
    settings={200:combos}; settings.update({100:[(0,1,2)],300:[(0,1,2)]} if sensitivity else {})
    fitted=[]; cache={}; rows=[]
    with threadpool_limits(limits=1):
        for L,sets in settings.items():
            F,y,i=matrix(x,m,L,50); cache[L]=(F,y,i); split=m.split.to_numpy()[i]; tr=split=='train'; va=split=='val'
            for ch in sets:
                for name,model in models().items():
                    c=cols(ch); model.fit(F[tr][:,c],y[tr]); pred=model.predict(F[va][:,c]); row={'window_ms':L,'hop_ms':50,'channels':','.join(str(v+1) for v in ch),'n_channels':len(ch),'model':name,**scores(y[va],pred)}
                    rows.append(row); fitted.append((row,model,ch)); print(row,flush=True)
        pd.DataFrame(rows).to_csv(out/'validation.csv',index=False)
        # Deployment winner selected only from fixed-window validation, tie: fewer channels, then stable name/order.
        chosen=max([t for t in fitted if t[0]['window_ms']==200],key=lambda t:(t[0]['macro_f1'],-t[0]['n_channels']))
        (out/'locked_selection.json').write_text(json.dumps(chosen[0],indent=2))
        tests=[]; subject_rows=[]
        for row,model,ch in fitted:
            F,y,i=cache[row['window_ms']]; te=m.split.to_numpy()[i]=='test'; pred=model.predict(F[te][:,cols(ch)])
            tests.append({**{k:row[k] for k in ['window_ms','hop_ms','channels','n_channels','model']},**scores(y[te],pred)})
            group=m.iloc[i[te]]['subject_id'].to_numpy() if mode=='subject' else None
            if group is not None:
                for s in np.unique(group): subject_rows.append({**{k:row[k] for k in ['window_ms','channels','model']},'subject_id':s,**scores(y[te][group==s],pred[group==s])})
        pd.DataFrame(tests).to_csv(out/'test_results.csv',index=False)
        if subject_rows: pd.DataFrame(subject_rows).to_csv(out/'test_per_subject.csv',index=False)
        row,model,ch=chosen; F,y,i=cache[200]; te=m.split.to_numpy()[i]=='test'; X=F[te][:,cols(ch)]; Y=y[te]; pred=model.predict(X)
        np.savez_compressed(b/'test_features.npz',X=X,y=Y,prediction=pred,trial_id=m.trial_id.to_numpy(dtype=str)[i[te]])
        pd.DataFrame(confusion_matrix(Y,pred,labels=LABELS),index=LABELS,columns=LABELS).to_csv(out/'confusion_matrix.csv')
        (out/'classification_report.json').write_text(json.dumps(classification_report(Y,pred,labels=LABELS,output_dict=True,zero_division=0),indent=2))
        # Replay two held-out trials per class, fixed deterministic order, interleaved by class.
        picks=[m.index[(m.split=='test')&(m.label==g)].tolist()[:2] for g in LABELS]; ix=[j for group in zip(*picks) for j in group]
        w,_=windows(x[ix[0]],200,50); np.savez_compressed(b/'replay_trials.npz',signals=x[ix],labels=m.label.iloc[ix].to_numpy(),trial_id=m.trial_id.iloc[ix].to_numpy(dtype=str),first_trial_features=extract(w,ch))
        joblib.dump(model,b/'gesture_model.joblib',compress=3)
        packages=['numpy','scipy','scikit-learn','joblib','threadpoolctl']; versions={k:md.version(k) for k in packages}
        cfg={'dataset':'cinthyazuniga/ds1-emg-signals-average','source_sha256':source_hashes,'split_sha256':sha(out/'split_manifest.csv'),'split_mode':mode,'subject_mapping_evidence':evidence,'seed':SEED,'python':platform.python_version(),'versions':versions,'fs_hz':FS,'window_samples':200,'hop_samples':50,'channels':list(ch),'feature_names':feature_names(ch),'labels':LABELS,'label_names':{'1':'Mov1 (fist)','2':'Mov2','3':'Mov3 (rest)','4':'Mov4','5':'Mov5'},'signal_processing':'as supplied trial signal; no extra filtering or amplitude normalization; scaler inside LR/SVM','selected_model':row,'heldout_metrics':scores(Y,pred)}
        (b/'model_config.json').write_text(json.dumps(cfg,indent=2)); (b/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n')
        for name in ['features.py','pi_run.py']: shutil.copy(Path(__file__).parent/name,b/name)
        (b/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(b.iterdir()) if p.is_file()))
    return out
