"""Evaluate an SNN visual tower with fixed three-level semantic labels."""
from __future__ import annotations
import argparse, importlib, json
from pathlib import Path
import torch
from CLIPs import get_clip
from clip_with_snn_visual import CLIPWithSNNVisual
from dataloader import DATASETS, build_dataloader
from op_count import SNNOpsCounter
from prompt import build_vanilla_prompt, encode_enriched_prompts
from to_snn.prototype import SNNArtifact
from to_snn.coding import CODING

def _coding(name):
    value=getattr(importlib.import_module('to_snn.coding'),name,None)
    if not isinstance(value,CODING): raise ValueError(f'unknown coding instance: {name!r}')
    return value

@torch.no_grad()
def evaluate(model, loader, device, timesteps, print_interval, log=None, enriched_prompt=False,
             n_sop=512):
    """Count the first n_sop images in loader order. Use a seeded shuffle for sampling."""
    if n_sop < 0:
        raise ValueError("n_sop must be nonnegative")
    counter = SNNOpsCounter(model.visual) if n_sop else None
    ds = loader.dataset
    levels = list(ds.class_names)
    names = ds.class_names
    idx={k:{n:i for i,n in enumerate(names[k])} for k in levels}
    prompts={'basic':[build_vanilla_prompt(n) for n in names['basic']],
             'subordinate':[build_vanilla_prompt(n) for n in names['subordinate']],
             'fine_grained':[build_vanilla_prompt(n) for n in names['fine_grained']]}
    logits_text = {k: prompts[k] for k in levels}
    text = encode_enriched_prompts(model, ds, device) if enriched_prompt else None
    total = 0
    depth = torch.zeros(timesteps)
    correct = {k: torch.zeros(timesteps) for k in levels}
    selected = {k: torch.zeros(timesteps) for k in levels}
    for batch_no,batch in enumerate(loader,1):
        images = batch['image'].to(device)
        b = images.shape[0]
        counted = min(b, max(0, n_sop - total))
        if counted:
            features = model.encode_image(images[:counted], timesteps, counter=counter)
            if counted < b:
                remaining = model.encode_image(images[counted:], timesteps)
                features = torch.cat((features, remaining), dim=1)
        else:
            features = model.encode_image(images, timesteps)
        if enriched_prompt:
            normalized = features / features.norm(dim=-1, keepdim=True)
            logits = {k: model.logit_scale.exp() * normalized @ text[k].to(dtype=normalized.dtype).T for k in levels}
        else:
            logits={k:model.calc_logits_from_image_features(features,logits_text[k]) for k in levels}
        target={k:torch.tensor([idx[k][v] for v in batch[k]],device=device) for k in levels}
        path=torch.stack([logits[k].gather(2,target[k][None,:,None].expand(timesteps,-1,1)).squeeze(-1) for k in levels],2)
        depth += (path.softmax(2)*torch.tensor([0.,.5,1.],device=device)).sum((1,2)).cpu()
        for i,k in enumerate(levels):
            correct[k] += (logits[k].argmax(2)==target[k][None,:]).sum(1).cpu()
            selected[k] += (path.argmax(2)==i).sum(1).cpu()
        total += b
        if log and batch_no % print_interval == 0:
            print(f"batch={batch_no} samples={total} semantic_depth={depth[-1].item()/total:.6f} "
                  f"accuracy={json.dumps({k: correct[k][-1].item()/total for k in levels})} "
                  f"selectivity={json.dumps({k: selected[k][-1].item()/total for k in levels})}",
                  file=log, flush=True)
    per=[{'timestep':i+1,'semantic_depth':depth[i].item()/total,'accuracy':{k:correct[k][i].item()/total for k in levels},'selectivity':{k:selected[k][i].item()/total for k in levels}} for i in range(timesteps)]
    sop_samples = min(n_sop, total)
    if counter is not None and sop_samples:
        for row, costs in zip(per, counter.per_timestep(sop_samples), strict=True):
            row.update(costs)
    return {'samples':total,'sop_samples':sop_samples,'timesteps':timesteps,'final':per[-1],'per_timestep':per}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument('--data', required=True)
    parser.add_argument('--clip', required=True)
    parser.add_argument('--snn', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--coding', required=True)
    parser.add_argument('--T', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--n-sop', type=int, default=512,
                        help="Number of shuffled images for operation counts (0 disables counting)")
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--print-interval', type=int, default=20)
    parser.add_argument("--enriched-prompt", action="store_true")
    args = parser.parse_args()
    if args.T < 1:
        parser.error('--T must be positive')
    if args.n_sop < 0:
        parser.error('--n-sop must be nonnegative')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ann = get_clip(args.clip, device=args.device)
    model = CLIPWithSNNVisual(ann, SNNArtifact.load(args.snn, map_location=args.device), _coding(args.coding))
    loader = build_dataloader(args.dataset, args.data, batch_size=args.batch_size, image_size=model.input_resolution, num_workers=args.workers)
    with (output_dir / 'evaluation.log').open('w') as log:
        summary = evaluate(model, loader, args.device, args.T, args.print_interval,
                           log, enriched_prompt=args.enriched_prompt, n_sop=args.n_sop)
        print(json.dumps(summary['final'], sort_keys=True), file=log)
    (output_dir / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
if __name__=='__main__': main()
