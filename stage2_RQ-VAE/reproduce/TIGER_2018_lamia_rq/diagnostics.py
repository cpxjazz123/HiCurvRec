"""Per-facet K-Means diagnostics for LAMIA."""
from __future__ import annotations
import numpy as np, torch

@torch.no_grad()
def all_diagnostics(model, embeddings, collaborative):
    parts=model.palettes(embeddings, collaborative)
    levels=[]
    for level, part in enumerate(parts):
        centers=(model.centroids_sem[level] if level < model.semantic_heads else model.centroids_col).to(part.device)
        codes=torch.cdist(part,centers).pow(2).argmin(-1)
        counts=torch.bincount(codes,minlength=centers.shape[0]).float(); prior=counts/counts.sum(); used=counts>0
        entropy=-float(torch.sum(prior[used]*torch.log(prior[used])))
        c=centers[used]; p=prior[used]; sigma2=float(part.var(dim=0,unbiased=False).mean())
        if c.shape[0]>1:
            overlap=float((p[:,None]*p[None,:]*torch.exp(-torch.cdist(c,c).pow(2)/(4*max(sigma2,1e-12)))).sum())
        else: overlap=1.0
        levels.append({"level":level,"active_codes":int(used.sum()),"perplexity":float(torch.exp(torch.tensor(entropy))),
                       "O_pi":overlap,"K_eff":1.0/max(overlap,1e-12),"sigma2":sigma2})
    tokens=model.get_indices(embeddings, collaborative).cpu().numpy().astype(np.int64); unique=int(len(np.unique(tokens,axis=0)))
    return {"levels":levels,"combined":{"items":int(len(tokens)),"raw_unique":unique,
            "collision":1.0-unique/len(tokens),"codebook_occupancy":[int(len(np.unique(tokens[:,i]))) for i in range(tokens.shape[1])]}}
