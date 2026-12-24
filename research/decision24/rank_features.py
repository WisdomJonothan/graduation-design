import torch
def setup(model):
    llm=model.model.language_model
    hidden={}
    def attach(i):
        def capture(m,x,y):
            h=y if torch.is_tensor(y) else y[0]
            if h.shape[1]>1:hidden[i]=h[0,-1].clone()
        llm.layers[i].register_forward_hook(capture)
    layers=[23,27,31,33,34]
    assert len(llm.layers)==36
    for i in layers:attach(i)
    def extract(logits):
        assert set(hidden)==set(layers)
        ix=logits.float().topk(8).indices
        if logits.argmax()!=ix[0]:
            j=(ix==logits.argmax()).nonzero().flatten()
            if len(j):ix[j[0]]=ix[0].clone()
            ix[0]=logits.argmax()
        early=llm.norm(torch.stack([hidden[i] for i in layers]))
        hidden.clear()
        scores=early.float()@model.lm_head.weight.index_select(0,ix).float().T
        return ix,torch.cat([scores,logits[ix].float()[None]],0)
    return extract
