from __future__ import annotations

import argparse, csv, json, random, time, traceback
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate_loader, move_targets
from kyc_dataset import build_dataloaders
from models import UnifiedBenchmarkModel
from preprocessing import PreprocessConfig
from resource_monitor import ResourceMonitor


def deterministic(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def loaders(config, root):
    mapping = {2: 2, 3: 3, 4: 4, 5: 5} if config["ignore_sign"] else None
    return build_dataloaders(root / config["dataset_root"], train_batch_size=config["batch_size"],
        eval_batch_size=1, num_workers=0, seed=config["seed"], balance_document_classes=True,
        preprocess_config=PreprocessConfig(min_size=config["min_size"], max_size=config["max_size"], stride=32),
        model_handles_preprocessing=True, field_id_map=mapping)


def flatten_result(name, detector, backbone, loss_name, result):
    c, d, resources = result["test"]["classification"], result["test"]["detection"]["micro"], result["resources"]
    return {"rank": result["rank"], "model": name, "detector": detector, "backbone": backbone, "loss_variant": loss_name,
      "classification_accuracy": c["accuracy"], "classification_precision": c["precision"], "classification_recall": c["recall"],
      "classification_f1": c["f1"], "classification_tp": c["tp"], "classification_tn": c["tn"],
      "classification_fp": c["fp"], "classification_fn": c["fn"], "detection_precision": d["precision"],
      "detection_recall": d["recall"], "detection_f1": d["f1"], "detection_tp": d["tp"],
      "detection_tn": "undefined", "detection_fp": d["fp"], "detection_fn": d["fn"],
      "parameters": result["parameters"], "model_mb": result["model_mb"], "training_seconds": result["training_seconds"],
      "latency_ms": result["latency_ms"], "images_per_second": result["images_per_second"],
      "cpu_mean_percent": resources["cpu_percent"]["mean"], "cpu_peak_percent": resources["cpu_percent"]["peak"],
      "ram_peak_mb": resources["process_ram_mb"]["peak"], "gpu_mean_percent": resources["gpu_percent"]["mean"],
      "gpu_peak_percent": resources["gpu_percent"]["peak"], "gpu_memory_peak_mb": resources["gpu_memory_mb"]["peak"]}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="experiments.json"); ap.add_argument("--epochs",type=int); ap.add_argument("--resume",action="store_true"); ap.add_argument("--only-rank",type=int); ap.add_argument("--device",choices=("auto","cpu","cuda"),default="auto"); ap.add_argument("--output-dir",default="results"); args=ap.parse_args()
    root=Path(__file__).resolve().parent; config=json.loads((root/args.config).read_text()); epochs=args.epochs or config["epochs"]
    if args.device == "cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable")
    device=torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"); out=root/args.output_dir; out.mkdir(exist_ok=True)
    experiments=[(d,b,loss) for b in config["backbones"] for d in config["detectors"] for loss in config["loss_variants"]]
    if args.only_rank is not None:
        if not 1 <= args.only_rank <= len(experiments): raise SystemExit(f"--only-rank must be 1..{len(experiments)}")
        experiments_to_run=[(args.only_rank, experiments[args.only_rank-1])]
    else:
        experiments_to_run=list(enumerate(experiments,1))
    print(json.dumps({"device":str(device),"torch":torch.__version__,"cuda":torch.version.cuda,"experiments":len(experiments),"epochs":epochs},indent=2),flush=True)
    rows=[]
    for rank,(detector,backbone,loss_config) in experiments_to_run:
        loss_name=loss_config["name"]; name=f"{rank:02d}_{detector}_{backbone}_{loss_name}"; result_file=out/f"{name}.json"
        if args.resume and result_file.exists():
            result=json.loads(result_file.read_text()); rows.append(flatten_result(name,detector,backbone,loss_name,result)); print("RESUME",name); continue
        print(f"\n===== [{rank}/{len(experiments)}] {name} =====",flush=True); deterministic(config["seed"]); started=time.perf_counter()
        try:
            data=loaders(config,root); model=UnifiedBenchmarkModel(detector,backbone,True,config["min_size"],config["max_size"],config["score_threshold"],loss_config).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
            history=[]
            with ResourceMonitor() as monitor:
                for epoch in range(epochs):
                    data["train"].dataset.set_epoch(epoch); model.train(); losses=[]
                    for images,targets in data["train"]:
                        images=[x.to(device) for x in images]; targets=move_targets(targets,device); optimizer.zero_grad(set_to_none=True)
                        loss=model(images,targets)["loss_total"]; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step(); losses.append(float(loss.detach()))
                    valid=evaluate_loader(model,data["valid"],device,score_threshold=config["score_threshold"],iou_threshold=config["iou_threshold"],field_names={2:"name",3:"dob",4:"father name",5:"PII number"})
                    history.append({"epoch":epoch+1,"loss":sum(losses)/len(losses),"validation":valid}); print(json.dumps(history[-1]),flush=True)
                test=evaluate_loader(model,data["test"],device,score_threshold=config["score_threshold"],iou_threshold=config["iou_threshold"],field_names={2:"name",3:"dob",4:"father name",5:"PII number"})
                model.eval(); samples=[]
                with torch.inference_mode():
                    for i,(images,_) in enumerate(data["test"]):
                        if i>=20: break
                        if device.type=="cuda": torch.cuda.synchronize()
                        t=time.perf_counter(); model([x.to(device) for x in images])
                        if device.type=="cuda": torch.cuda.synchronize()
                        samples.append(time.perf_counter()-t)
            checkpoint=out/f"{name}.pt"; torch.save({"model":model.state_dict(),"config":config,"detector":detector,"backbone":backbone},checkpoint)
            result={"rank":rank,"status":"complete","loss_config":loss_config,"history":history,"test":test,"resources":monitor.summary(),
              "parameters":sum(p.numel() for p in model.parameters()),"model_mb":checkpoint.stat().st_size/2**20,
              "training_seconds":time.perf_counter()-started,"latency_ms":1000*sum(samples)/len(samples),"images_per_second":len(samples)/sum(samples)}
        except Exception as exc:
            result={"rank":rank,"status":"failed","error":repr(exc),"traceback":traceback.format_exc(),"training_seconds":time.perf_counter()-started}
            print(result["traceback"],flush=True); result_file.write_text(json.dumps(result,indent=2)); continue
        result_file.write_text(json.dumps(result,indent=2)); rows.append(flatten_result(name,detector,backbone,loss_name,result))
        with (out/"summary.csv").open("w",newline="",encoding="utf8") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("RESULT",json.dumps(rows[-1],indent=2),flush=True)
    if rows:
        ranked=sorted(rows,key=lambda r:r["detection_f1"],reverse=True); (out/"ranked.json").write_text(json.dumps(ranked,indent=2)); print("\nFINAL RANKING");
        for r in ranked: print(f'{r["model"]:45s} det_F1={r["detection_f1"]:.4f} cls_acc={r["classification_accuracy"]:.4f} latency={r["latency_ms"]:.1f}ms')


if __name__=="__main__": main()
