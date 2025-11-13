import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ====== (1) Optional: use official Mamba if available ======
try:
    from mamba_ssm.modules.mamba_simple import Mamba  # pip install mamba-ssm
    HAS_MAMBA = True
except Exception:
    Mamba = None
    HAS_MAMBA = False

# ====== (2) Fallback: PseudoMambaBlock (PyTorch-only, no external deps) ======
class PseudoMambaBlock(nn.Module):
    """
    A lightweight mixer block to approximate gated state-space mixing
    without external CUDA ops. Keeps dims and interfaces simple.
    """
    def __init__(self, d_model=128, expand=2, d_state=16, d_conv=4):
        super().__init__()
        hidden = d_model * expand
        self.norm = nn.LayerNorm(d_model)
        # token mixing via depthwise conv over sequence (projected to 2D square)
        self.dwconv = nn.Conv2d(d_model, d_model, kernel_size=d_conv, padding=d_conv//2, groups=d_model)
        # channel mixing (gated)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.act = nn.SiLU()
        self.gate = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        # x: (B, N, C)
        B, N, C = x.shape
        side = int(math.sqrt(N))
        if side * side != N:
            # if not perfect square, just do MLP mixing
            h = self.fc2(self.act(self.fc1(self.norm(x))))
            return x + h * self.gate

        h = self.norm(x)
        h = h.transpose(1, 2).contiguous().view(B, C, side, side)
        h = self.dwconv(h)
        h = h.view(B, C, N).transpose(1, 2).contiguous()  # (B,N,C)
        h = self.fc2(self.act(self.fc1(h)))
        return x + h * self.gate

# ====== (3) Patch Embedding ======
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, patch_size=16, d_model=128):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B,3,H,W) -> (B, N, C)
        feat = self.proj(x)
        B, C, Hp, Wp = feat.shape
        return feat.flatten(2).transpose(1, 2)  # (B, N, C)

# ====== (4) Backbone: stack Mamba/PseudoMamba, export 4 stages ======
class MambaBackbone(nn.Module):
    """
    Produce 4 feature maps [C1, C2, C3, C4] by tapping every 3 blocks.
    """
    def __init__(self, in_channels=3, patch_size=16, d_model=128,
                 n_total_layers=12, expand=2, d_state=16, d_conv=4):
        super().__init__()
        self.patch = PatchEmbedding(in_channels, patch_size, d_model)
        self.d_model = d_model
        self.blocks = nn.ModuleList([
            (Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
             if HAS_MAMBA else PseudoMambaBlock(d_model, expand, d_state, d_conv))
            for _ in range(n_total_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_total_layers)])

    def forward(self, x):
        B, _, H, W = x.shape
        seq = self.patch(x)  # (B, N, C)
        N = seq.shape[1]
        side = int(math.sqrt(N))

        outs = []
        h = seq
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            h = self.norms[i](h)
            if (i + 1) % 3 == 0:
                feat = h.transpose(1, 2).contiguous().view(B, self.d_model, side, side)
                outs.append(feat)

        while len(outs) < 4:
            outs.append(outs[-1])
        return outs[:4]  # [C1..C4]

# ====== (5) Spatial+Channel attention (SC) ======
class SC(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        # spatial selective convs
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, padding=9, dilation=3, groups=dim)
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv_out = nn.Conv2d(dim // 2, dim, 1)
        # channel SE
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        a1 = self.conv0(x)
        a2 = self.conv_spatial(a1)
        a1 = self.conv1(a1)
        a2 = self.conv2(a2)
        attn = torch.cat([a1, a2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        s = torch.cat([avg_attn, max_attn], dim=1)
        s = self.conv_squeeze(s).sigmoid()
        out = a1 * s[:, 0:1] + a2 * s[:, 1:2]
        out = self.conv_out(out)
        out = x * out
        # channel
        c = self.fc(self.avg(out))
        return out * c

# ====== (6) BiFPN (lightweight) ======
class BiFPNLayer(nn.Module):
    def __init__(self, in_channels_list, out_channels, eps=1e-4):
        super().__init__()
        n = len(in_channels_list)
        self.up_convs = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels_list])
        self.down_convs = nn.ModuleList([nn.Conv2d(c, out_channels, 3, padding=1) for c in in_channels_list])
        self.w_up = nn.Parameter(torch.ones(n))
        self.w_down = nn.Parameter(torch.ones(n))
        self.eps = eps
        self.fuse_up = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.fuse_down = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, xs):
        us = [conv(x) for conv, x in zip(self.up_convs, xs)]
        ws = F.relu(self.w_up); ws = ws / (ws.sum() + self.eps)
        up = sum(w * u for w, u in zip(ws, us))
        up = self.fuse_up(up)

        ds = [conv(x) for conv, x in zip(self.down_convs, xs)]
        wd = F.relu(self.w_down); wd = wd / (wd.sum() + self.eps)
        down = sum(w * d for w, d in zip(wd, ds))
        down = self.fuse_down(down)

        y = self.relu(up + down)
        return [y for _ in xs]

class BiFPN(nn.Module):
    def __init__(self, in_channels_list, out_channels, num_layers=3):
        super().__init__()
        self.layers = nn.ModuleList()
        cur = in_channels_list
        for _ in range(num_layers):
            layer = BiFPNLayer(cur, out_channels)
            self.layers.append(layer)
            cur = [out_channels] * len(cur)

    def forward(self, xs):
        for l in self.layers:
            xs = l(xs)
        return xs

# ====== (7) Optional Swin-like local attention (compact) ======
class LocalSelfAttention(nn.Module):
    """
    Very compact local self-attention over fixed 8x8 windows.
    Keeps code light; not a full Swin implementation.
    """
    def __init__(self, dim, win=8, heads=8):
        super().__init__()
        self.dim = dim; self.win = win; self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Conv2d(dim, dim*3, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.win == 0 and W % self.win == 0, "H,W must be multiples of window size"
        qkv = self.qkv(x)  # (B,3C,H,W)
        q, k, v = qkv.chunk(3, dim=1)
        # split heads
        def reshape(t):
            t = t.view(B, self.heads, C // self.heads, H, W)
            t = t.unfold(3, self.win, self.win).unfold(4, self.win, self.win)  # (B,h,d,H/',W',win,win)
            return t  # keep in 2D window grid
        q = reshape(q); k = reshape(k); v = reshape(v)
        # compute attention inside windows
        # flatten last win*win dims
        def flatten2(t):  # -> (B,h,H',W', d, S)
            return t.flatten(-2).permute(0,1,3,4,2,5)  # (B,h,H',W', d, S)
        qf, kf, vf = flatten2(q), flatten2(k), flatten2(v)
        attn = torch.matmul(qf.transpose(-2, -1) * self.scale, kf)  # (B,h,H',W', S, S)
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, vf.transpose(-2, -1))  # (B,h,H',W', S, d)
        out = out.transpose(-2, -1)  # (B,h,H',W', d, S)
        # restore windows
        d = C // self.heads; S = self.win * self.win
        out = out.permute(0,1,4,2,3,5).contiguous()  # (B,h,d,H',W',S)
        out = out.view(B, C, H // self.win, W // self.win, S)
        out = out.view(B, C, H // self.win, W // self.win, self.win, self.win)
        out = out.permute(0,1,2,4,3,5).contiguous().view(B, C, H, W)
        return self.proj(out)

# ====== (8) DropBlock (simple) ======
class DropBlock2D(nn.Module):
    def __init__(self, block_size=7, drop_prob=0.1):
        super().__init__()
        self.block_size = block_size
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        B, C, H, W = x.shape
        if H < self.block_size or W < self.block_size:
            return x
        gamma = self.drop_prob * (self.block_size ** 2) / (H * W)
        mask = (torch.rand(B, 1, H, W, device=x.device) < gamma).float()
        block = F.max_pool2d(mask, kernel_size=self.block_size, stride=1, padding=self.block_size // 2)
        block = 1 - block
        out = x * block * (block.numel() / block.sum())
        return out

# ====== (9) SCMamba model ======
class SCMamba(nn.Module):
    def __init__(
        self,
        num_classes=1000,
        in_channels=3,
        patch_size=16,
        d_model=128,
        n_total_layers=12,
        bifpn_channels=512,
        vit_embed_dim=512,
        num_heads=8,
        drop_rate=0.1,
        dropblock_block_size=7,
        dropblock_drop_prob=0.1,
    ):
        super().__init__()
        self.backbone = MambaBackbone(
            in_channels=in_channels,
            patch_size=patch_size,
            d_model=d_model,
            n_total_layers=n_total_layers
        )
        self.fpn = BiFPN([d_model]*4, bifpn_channels, num_layers=3)
        self.dropblock = DropBlock2D(dropblock_block_size, dropblock_drop_prob)

        # attention + SC on each pyramid level
        self.attn_blocks = nn.ModuleList([LocalSelfAttention(bifpn_channels, win=8, heads=num_heads) for _ in range(4)])
        self.sc_blocks   = nn.ModuleList([SC(bifpn_channels) for _ in range(4)])

        self.dropout = nn.Dropout(drop_rate)
        self.head = nn.Linear(bifpn_channels * 4, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if getattr(m, 'bias', None) is not None:
                nn.init.constant_(m.bias, 0.)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.weight, 1.)
            nn.init.constant_(m.bias, 0.)

    def forward(self, x):
        feats = self.backbone(x)       # [C1..C4], each (B,C,H',W')
        feats = self.fpn(feats)        # [P2..P5]
        feats = [self.dropblock(f) for f in feats]
        outs = []
        for f, attn, sc in zip(feats, self.attn_blocks, self.sc_blocks):
            f = attn(f)
            f = sc(f)
            outs.append(F.adaptive_avg_pool2d(f, 1).flatten(1))
        x = torch.cat(outs, dim=1)
        x = self.dropout(x)
        return self.head(x)
