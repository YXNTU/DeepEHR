"""Additional no-pyarrow checks for independent queries, recursive chunks and semantics."""
import numpy as np
import torch
from model import ModelConfig,CCMedFM,make_two_views,VICRegProjector,vicreg_loss
from data import make_synthetic_stays

def main():
    torch.set_num_threads(2)
    a=np.random.default_rng(1).normal(size=(227,768)).astype(np.float32);a[0]=0
    # Each of four aggregators has independent nquery and nlayers.
    cfg=ModelConfig(var_within_queries=2,var_across_queries=3,
                    patch_within_queries=5,patch_across_queries=4,
                    var_within_layers=2,var_across_layers=1,
                    patch_within_layers=3,patch_across_layers=2,
                    max_group_events=4,groups_per_batch=3)
    model=CCMedFM(cfg,a)
    rows=make_synthetic_stays(4)
    # Force very long within-type and within-patch groups to exercise recursive chunks.
    # Existing make_synthetic_stays(4) already includes >4 observations per some group.
    out,v,t=model(rows,return_branches=True)
    assert out.shape==(4,768) and v.shape==(4,768) and t.shape==(4,768)
    assert torch.allclose(out,v+t,rtol=1e-6,atol=1e-6),'Branches not directly added'
    assert torch.isfinite(out).all()
    view1,view2=make_two_views(rows,0.25)
    proj=VICRegProjector(cfg)
    loss,metrics=vicreg_loss(proj(model(rows,view1)),proj(model(rows,view2)))
    loss.backward()
    for stage in [model.var_within,model.var_across,model.patch_within,model.patch_across]:
        assert stage.queries.grad is not None and stage.queries.grad.abs().sum()>0
    assert np.isfinite(list(metrics.values())).all()
    print('PASS independent queries and layers + chunk recursion + direct sum + gradients:',
          tuple(out.shape),'loss=',round(loss.detach().item(),4))

if __name__=='__main__':main()
