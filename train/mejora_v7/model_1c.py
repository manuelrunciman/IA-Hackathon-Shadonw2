"""70x35 dilated-residual encoder, bounded 18x9 self-attention neck."""
import torch
from torch import nn
from torch.nn import functional as F
from features_1c import CHANNELS


class Block(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.net=nn.Sequential(nn.GroupNorm(4,width),
            nn.Conv2d(width,width,3,padding=dilation,dilation=dilation,groups=width),
            nn.Conv2d(width,2*width,1),nn.GELU(),nn.Conv2d(2*width,width,1))

    def forward(self,x):
        return x+.3*self.net(x)


class Net1C(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.map=nn.Parameter(torch.zeros(1,8,70,35))
        self.stem=nn.Sequential(nn.Conv2d(CHANNELS,width,3,padding=1),Block(width,1))
        self.coarse=nn.Conv2d(width,width,3,padding=1)
        self.input=nn.Conv2d(width+9+8+4+4+4,width,3,padding=1)
        self.dilations=nn.Sequential(*(Block(width,d) for d in (1,2,4,8)))
        self.down=nn.Sequential(nn.Conv2d(width,2*width,3,stride=2,padding=1),Block(2*width,2))
        self.neck_norm=nn.LayerNorm(2*width)
        self.attn=nn.MultiheadAttention(2*width,4,batch_first=True)
        self.decode=nn.Sequential(nn.Conv2d(5*width,width,3,padding=1),Block(width,1))
        self.hour=nn.Embedding(24,width)
        self.utc_gate=nn.Sequential(nn.Linear(width+1,width),nn.Sigmoid())
        self.thermo=nn.Conv2d(width,2,1)
        self.uv=nn.Conv2d(width,2,1)
        for layer in (self.thermo,self.uv):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,features,static,grid,base,dynamic,hour,clim,mu,sd,denom):
        n=len(features)
        low=self.stem(features)
        coarse=self.coarse(low)
        high=F.grid_sample(coarse,grid.expand(n,-1,-1,-1),padding_mode='border',align_corners=True)
        base_norm=((base-mu)/sd).permute(0,3,1,2)
        clim_delta=((clim[hour]-base)/denom).permute(0,3,1,2)
        high=self.input(torch.cat((high,static.expand(n,-1,-1,-1),self.map.expand(n,-1,-1,-1),
                                   dynamic,base_norm,clim_delta),dim=1))
        high=self.dilations(high)
        mid=self.down(high)
        neck=F.adaptive_avg_pool2d(mid,(18,9)).flatten(2).transpose(1,2)
        norm=self.neck_norm(neck)
        neck=(neck+self.attn(norm,norm,norm,need_weights=False)[0]).transpose(1,2).reshape(n,-1,18,9)
        decoded=self.decode(torch.cat((high,F.interpolate(mid,size=(70,35),mode='bilinear',align_corners=False),
            F.interpolate(neck,size=(70,35),mode='bilinear',align_corners=False)),1))
        gate=self.utc_gate(torch.cat((self.hour(hour),(hour==0).float()[:,None]),1))
        decoded=decoded*gate[:,:,None,None]
        return torch.cat((self.thermo(decoded),self.uv(decoded)),1).permute(0,2,3,1)
