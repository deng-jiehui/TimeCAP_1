"""A statement points to an observed channel and interval. Score and pool that pair."""
import torch
from torch import nn
from types import SimpleNamespace
from ground_baseline import CONFIG, Model
from ground_features import NUM_QUERY

ARMS = ('full','no_check','no_var','no_time','shuffle','unpaired','free','no_status_link',
        'no_numeric','no_phrase','text','evidence','no_domain')


class Grounded(nn.Module):
    def __init__(self, d, dim, width, arm):
        super().__init__()
        cfg = SimpleNamespace(**CONFIG,seq_len=d.x.shape[1],enc_in=d.x.shape[2],num_class=d.k)
        self.model = Model(cfg,torch.device('cpu'),patch_len=16,stride=8)
        self.card = nn.Linear(d.card.shape[1],d.k,bias=False)
        nn.init.zeros_(self.card.weight)
        # Preserve the source model's dropout stream and its initial scores.
        with torch.random.fork_rng(devices=[]):
            self.query = nn.Sequential(nn.Linear(1024+NUM_QUERY,width),nn.LayerNorm(width),nn.GELU())
            self.evidence = nn.Sequential(nn.Linear(dim,width),nn.LayerNorm(width),nn.GELU())
            self.context = nn.Linear(d.card.shape[1],width)
            self.combine = nn.Sequential(nn.Linear(4*width,width),nn.GELU(),nn.LayerNorm(width))
            self.score = nn.Linear(width,1)
            self.trust = nn.Linear(3,width,bias=False)
            self.read = nn.Linear(width,d.k,bias=False)
            nn.init.zeros_(self.read.weight)
        self.arm = arm

    def local(self, card, words, ev, mask, arm):
        q = self.query(words if arm!='evidence' else torch.zeros_like(words))
        r = self.evidence(ev)
        status = ev[:,:,-3:]
        if arm in ('free','unpaired'):
            # Soft matching vs a bag of records. Both are invariant to reordering records.
            affinity = q@r.transpose(1,2) / (q.size(-1)**.5)
            if arm=='unpaired':
                affinity = torch.zeros_like(affinity)
            weights = affinity.masked_fill(~mask[:,None,:],-1e4).softmax(-1)
            r, status = weights@r, weights@status
        fused = self.combine(torch.cat([q,r,q*r,torch.abs(q-r)],-1))
        # The three outcomes can have different feature gates; an unverified record
        # is not silently treated as a confirmed or contradicted observation.
        gated = fused*(1+self.trust(status).tanh())
        score = self.score(torch.tanh(gated+self.context(card)[:,None,:])).squeeze(-1)
        # An explicit zero-value slot permits abstention, even with no claims.
        score = torch.nn.functional.pad(score.masked_fill(~mask,-1e4),(0,1))
        weights = score.softmax(1)[:,:-1]
        return self.read((weights[:,:,None]*gated).sum(1)),weights

    def forward(self, x, s, card, words, ev, mask, arm=None):
        arm = arm or self.arm
        z,_ = self.model(x,s)
        if arm=='no_domain':
            card = torch.zeros_like(card)
        if arm=='no_phrase':
            words = torch.cat([torch.zeros_like(words[:,:,:1024]),words[:,:,1024:]],dim=2)
        correction,_ = self.local(card,words,ev,mask,arm)
        return z + self.card(card) + correction

