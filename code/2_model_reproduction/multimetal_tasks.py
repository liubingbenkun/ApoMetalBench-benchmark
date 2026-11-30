"""Small shared checkpoint runner for the BiteNet adapter."""
from __future__ import annotations
import argparse, concurrent.futures as cf, csv, fcntl, hashlib, json, os
from pathlib import Path
import signal, sqlite3, subprocess, sys, tempfile, time
import pandas as pd
import psutil

PROJECT = Path(__file__).resolve().parents[2]
SCHEMA = "apometalbench_prediction_v1"
ENGINE_VERSION = "multimetal_tasks_v1"
PRED_COLUMNS = ["schema_version","model_id","run_id","dataset_id","item_id","input_id",
"input_structure_sha256","target_id","site_id","state","prediction_id","rank","native_score",
"native_score_name","native_score_higher_is_better","output_type","coordinate_x","coordinate_y",
"coordinate_z","predicted_residue_positions_json","predicted_residue_keys_json",
"predicted_metal_label","metal_label_space","metadata_json"]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def atomic_json(path, value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+".tmp"); q.write_text(json.dumps(value,indent=2,sort_keys=True)); q.replace(p)

def atomic_csv(path, rows, fields):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); q=p.with_suffix(p.suffix+".tmp")
    with q.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    q.replace(p)

def prepare(model,args,root):
    source=PROJECT/"data/processed/v1"/("apometalbench_qc_pass.csv" if args.scope=="full" else "apometalbench_nr30.csv")
    data=pd.read_csv(source,keep_default_na=False)
    data=data[data.metal.isin(model.SUPPORTED)].sort_values("site_id")
    if args.scope=="pilot":
        pool=data[data.metal=="ZN"].copy()
        pool["_size"]=(pd.to_numeric(pool.common_residue_count)-150).abs()
        data=pool.sort_values(["_size","site_id"]).head(1)
    if data.empty: raise RuntimeError("no_supported_targets")
    rows=[]; tasks={}; bypath={}
    for r in data.to_dict("records"):
        for state in ("holo","apo","afdb"):
            path=r[state+"_input_pdb"]
            if path not in bypath: bypath[path]=sha(path)
            uid=bypath[path]
            row=dict(item_id=r["site_id"]+"|"+state,site_id=r["site_id"],
                target_id=r["site_id"],site_family_id=r["site_family_id"],metal=r["metal"],
                state=state,input_pdb=path,input_sha256=uid,
                primary_uniprot_id=r.get("primary_uniprot_id",r.get("uniprot_accession","")),
                nr30_cluster_id=r.get("nr30_cluster_id",""))
            rows.append(row)
            classes=model.classes(r["metal"],args.metal_policy)
            for cls in classes:
                key=uid+"|"+cls
                tasks[key]=dict(task_id=key,input_sha256=uid,input_pdb=path,native_class=cls)
    fingerprint=hashlib.sha256(json.dumps({"engine":ENGINE_VERSION,"inference":model.INFERENCE_VERSION,
        "source":model.provenance(),"policy":args.metal_policy,
        "python":model.PYTHON},sort_keys=True).encode()).hexdigest()
    atomic_csv(root/"manifest.csv",rows,list(rows[0]))
    atomic_json(root/"run_metadata.json",dict(scope=args.scope,model=model.MODEL,targets=len(data),
        site_states=len(rows),unique_inputs=len({r["input_sha256"] for r in rows}),tasks=len(tasks),
        source=str(source),source_sha256=sha(source),fingerprint=fingerprint,policy=args.metal_policy,
        inference_provenance=model.provenance(),adapter_sha256=sha(model.__file__),
        runner_sha256=sha(Path(__file__)),workers=args.workers,gpus=args.gpus,
        memory_policy="one input/class per child; recycle every task; RSS guard; no model tensors retained in parent"))
    return rows,list(tasks.values()),fingerprint

def connect(root):
    con=sqlite3.connect(root/"tasks.sqlite")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS tasks(task_id TEXT PRIMARY KEY,fingerprint TEXT,status TEXT,result TEXT,error TEXT,runtime REAL,peak_rss_gb REAL,attempts INTEGER DEFAULT 0)")
    return con

def child_task(model,task,args,gpu):
    started=time.monotonic(); peak=0.0
    with tempfile.TemporaryDirectory(prefix=model.SLUG+"_") as work:
        payload=Path(work)/"task.json"; payload.write_text(json.dumps(task))
        log=Path(work)/"native.log"
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu if model.GPU else "",OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2",TF_NUM_INTRAOP_THREADS="2",
            TF_NUM_INTEROP_THREADS="1",TF_CPP_MIN_LOG_LEVEL="3",TF_FORCE_GPU_ALLOW_GROWTH="true",
            HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TORCH_COMPILE_DISABLE="1",
            PYTHONUNBUFFERED="1")
        with log.open("w") as stream:
            p=subprocess.Popen([model.PYTHON,str(Path(model.__file__).resolve()),"_worker",str(payload)],
                stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True,cwd=work)
            reason=""
            try:
                while p.poll() is None:
                    try:
                        proc=psutil.Process(p.pid)
                        rss=sum(x.memory_info().rss for x in [proc]+proc.children(recursive=True) if x.is_running())
                        peak=max(peak,rss/1024**3)
                    except (psutil.NoSuchProcess,psutil.AccessDenied): pass
                    if peak>args.max_rss_gb: reason="memory_guard_rss"
                    if time.monotonic()-started>args.timeout: reason="task_timeout"
                    if psutil.virtual_memory().available < 4*1024**3: reason="system_memory_guard"
                    if reason:
                        os.killpg(p.pid,signal.SIGTERM)
                        try: p.wait(timeout=10)
                        except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
                        break
                    time.sleep(0.5)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM); p.wait()
        text=log.read_text(errors="replace")
        result_path=Path(work)/"result.json"
        if p.returncode!=0 or reason or not result_path.exists():
            return ("failed",[],reason or ("exit="+str(p.returncode)+" "+text[-3500:]),
                    time.monotonic()-started,peak)
        result=json.loads(result_path.read_text())
        return ("ok" if result else "ok_no_predictions",result,"",time.monotonic()-started,peak)

def progress(con,expected,root,start,new_done,active,status):
    counts=dict(con.execute("SELECT status,count(*) FROM tasks WHERE task_id IN (SELECT task_id FROM expected) GROUP BY status").fetchall())
    completed=sum(counts.get(x,0) for x in ("ok","ok_no_predictions","failed"))
    rate=new_done/max(time.monotonic()-start,1)
    atomic_json(root/"progress.json",dict(status=status,total=expected,completed=completed,
        counts=counts,active=active,tasks_per_minute=rate*60,
        eta_seconds=(expected-completed)/rate if rate else None,
        parent_rss_gb=psutil.Process().memory_info().rss/1024**3,updated=time.time()))
    return counts

def export(model,args,root,rows,tasks,con):
    groups=sorted({t["native_class"] for t in tasks}) if model.GPU and args.metal_policy=="specialist" else ["all"]
    for group in groups:
        specialist=group!="all"
        selected=[r for r in rows if not specialist or group in model.classes(r["metal"],"specialist")]
        out=(PROJECT/"data/model_outputs"/(model.SLUG+"_"+group.lower())/root.name) if specialist else root
        out.mkdir(parents=True,exist_ok=True)
        atomic_csv(out/"manifest.csv",selected,list(selected[0]))
        statuses=[]; first={}
        for r in selected:
            first.setdefault(r["input_sha256"],r)
            needed=[r["input_sha256"]+"|"+c for c in ([group] if specialist else model.classes(r["metal"],args.metal_policy))]
            rec=[con.execute("SELECT status,error FROM tasks WHERE task_id=?",(k,)).fetchone() for k in needed]
            state="failed" if any(x and x[0]=="failed" for x in rec) else ("pending" if any(not x or x[0] not in ("ok","ok_no_predictions") for x in rec) else ("ok" if any(x[0]=="ok" for x in rec) else "ok_no_predictions"))
            statuses.append(dict(item_id=r["item_id"],status=state,error="; ".join(x[1] for x in rec if x and x[1])))
        atomic_csv(out/"run_status.csv",statuses,["item_id","status","error"])
        model_id=model.MODEL+("-"+group if specialist else "")
        def predictions():
            for uid,r in sorted(first.items()):
                classes=[group] if specialist else model.classes(r["metal"],args.metal_policy)
                records=[con.execute("SELECT status,result FROM tasks WHERE task_id=?",(uid+"|"+c,)).fetchone() for c in classes]
                if any(not x or x[0] not in ("ok","ok_no_predictions") for x in records): continue
                preds=[p for rec in records for p in json.loads(rec[1])]
                preds.sort(key=lambda p:(-p["score"],p["metal"],*p["xyz"]))
                for rank,p in enumerate(preds,1):
                    yield dict(schema_version=SCHEMA,model_id=model_id,run_id=root.name,
                        dataset_id="apometalbench_"+("qc_pass_v1" if args.scope=="full" else "nr30_v1"),
                        item_id=r["item_id"],input_id="sha256:"+uid,input_structure_sha256=uid,
                        target_id=r["site_id"],site_id=r["site_id"],state=r["state"],
                        prediction_id=model_id+"|"+uid+"|"+str(rank),rank=rank,native_score=p["score"],
                        native_score_name=model.SCORE,native_score_higher_is_better=True,
                        output_type="coordinate",coordinate_x=p["xyz"][0],coordinate_y=p["xyz"][1],
                        coordinate_z=p["xyz"][2],predicted_residue_positions_json="[]",
                        predicted_residue_keys_json=json.dumps(p.get("residues",[])),
                        predicted_metal_label=p["metal"],metal_label_space=model.SLUG+"_native_classes",
                        metadata_json=json.dumps(p.get("metadata",{}),sort_keys=True))
        atomic_csv(out/"site_results.csv",predictions(),PRED_COLUMNS)
        contract=dict(schema_version=SCHEMA,model_id=model_id,run_id=root.name,
            dataset_id="apometalbench_"+("qc_pass_v1" if args.scope=="full" else "nr30_v1"),
            adapter_version=model.INFERENCE_VERSION,native_output_type="coordinate",
            ranked_candidates=True,rank_source="secondary_derived" if model.GPU else "native_score_descending",
            rank_semantics=model.RANK, native_score_name=model.SCORE,native_score_higher_is_better=True,
            prediction_path=str(out/"site_results.csv"),prediction_sha256=sha(out/"site_results.csv"),
            manifest_path=str(out/"manifest.csv"),manifest_sha256=sha(out/"manifest.csv"),
            status_path=str(out/"run_status.csv"),
            supported_metals=[model.element(group)] if specialist else model.SUPPORTED,
            information_budget="fixed metal-specific predictor" if specialist else "all supported metal classes scanned for every input",
            prediction_filter=model.FILTER,formal_evaluation="code/3_evaluation/evaluation.py")
        atomic_json(out/"prediction_contract.json",contract)
    print("EXPORTED_CONTRACTS",len(groups),flush=True)

def main(model):
    if len(sys.argv)>1 and sys.argv[1]=="_worker":
        task_path=Path(sys.argv[2]); task=json.loads(task_path.read_text())
        predictions=model.predict(task,task_path.parent)
        atomic_json(task_path.parent/"result.json",predictions)
        return
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["prepare","run","export","status"],default="run",nargs="?")
    p.add_argument("--scope",choices=["pilot","full"],default="pilot")
    p.add_argument("--confirm-full-run",action="store_true")
    p.add_argument("--metal-policy",choices=["all","specialist"],default="all")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--gpus",default="0,1")
    p.add_argument("--max-rss-gb",type=float,default=24)
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--redo",choices=["none","failed"],default="none")
    args=p.parse_args()
    if args.scope=="full" and args.command=="run" and not args.confirm_full_run: p.error("full run requires confirmation")
    if not model.GPU: args.metal_policy="all"
    root=PROJECT/"data/model_outputs"/model.SLUG/("full_v1" if args.scope=="full" else "pilot_min")
    root.mkdir(parents=True,exist_ok=True)
    if args.command=="status":
        print((root/"progress.json").read_text() if (root/"progress.json").exists() else "not started"); return
    with (root/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,tasks,fp=prepare(model,args,root)
        print("EXPECTED",len(rows),"site-states",len(tasks),"native tasks",flush=True)
        if args.command=="prepare": return
        con=connect(root)
        con.execute("CREATE TEMP TABLE expected(task_id TEXT PRIMARY KEY)")
        con.executemany("INSERT INTO expected VALUES(?)",[(t["task_id"],) for t in tasks])
        for t in tasks:
            old=con.execute("SELECT fingerprint,status FROM tasks WHERE task_id=?",(t["task_id"],)).fetchone()
            if old and old[0]!=fp: raise RuntimeError("stale checkpoint; choose a new run version")
            if not old:
                con.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?)",(t["task_id"],fp,"pending","[]","",0,0,0))
            elif old[1]=="running" or (old[1]=="failed" and args.redo=="failed"):
                con.execute("UPDATE tasks SET status='pending' WHERE task_id=?",(t["task_id"],))
        con.commit()
        if args.command=="export": export(model,args,root,rows,tasks,con); return
        pending=[t for t in tasks if con.execute("SELECT status FROM tasks WHERE task_id=?",(t["task_id"],)).fetchone()[0]=="pending"]
        gpus=args.gpus.split(",")
        if model.GPU and args.workers>len(gpus): raise ValueError("one worker per GPU")
        start=time.monotonic(); done=0; consecutive=0
        progress(con,len(tasks),root,start,done,0,"running")
        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
            iterator=iter(pending); active={}; free=list(range(args.workers)); stop=False
            while active or not stop:
                while free and not stop:
                    task=next(iterator,None)
                    if task is None: stop=True; break
                    slot=free.pop()
                    con.execute("UPDATE tasks SET status='running',attempts=attempts+1 WHERE task_id=?",(task["task_id"],)); con.commit()
                    future=pool.submit(child_task,model,task,args,gpus[slot] if model.GPU else "")
                    active[future]=(task,slot)
                if not active: break
                finished,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
                for future in finished:
                    task,slot=active.pop(future); free.append(slot)
                    try: status,result,error,seconds,rss=future.result()
                    except Exception as exc: status,result,error,seconds,rss="failed",[],repr(exc),0,0
                    con.execute("UPDATE tasks SET status=?,result=?,error=?,runtime=?,peak_rss_gb=? WHERE task_id=?",
                        (status,json.dumps(result),error,seconds,rss,task["task_id"])); con.commit()
                    done+=1; consecutive=consecutive+1 if status=="failed" else 0
                    print(status,task["task_id"][:16],task["native_class"],"predictions",len(result),
                          "sec",round(seconds,1),"rss_GB",round(rss,2),error[-350:],flush=True)
                    if consecutive>=3: stop=True; print("STOP: three consecutive failures",flush=True)
                progress(con,len(tasks),root,start,done,len(active),"running")
        counts=progress(con,len(tasks),root,start,done,0,"finished")
        if counts.get("pending",0) or counts.get("running",0):
            progress(con,len(tasks),root,start,done,0,"attention_required"); raise RuntimeError("incomplete tasks; inspect failures")
        export(model,args,root,rows,tasks,con)
        progress(con,len(tasks),root,start,done,0,"complete_with_failures" if counts.get("failed",0) else "complete")
        print("DONE new_tasks",done,"counts",counts,flush=True)
