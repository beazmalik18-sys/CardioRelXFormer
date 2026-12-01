"""
Neural network models used in the pipeline.

  * GATAutoencoder          - Stage 7, learns relationships between selected features
  * CardioRelXFormer        - Stage 8 default: GAT feature branch + CNN-Transformer
  * CNNTransformerClassifier - Stage 8 option "cnn_transformer" (signal only)
  * Net1D / build_ecgfounder - Stage 8 option "ecgfounder" (pretrained ECGFounder
                               backbone, PKUDigitalHealth/ECGFounder on Hugging Face)
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Stage 7: Graph Attention Network autoencoder
# ============================================================================
class GATEncoder(nn.Module):
    def __init__(self, in_dim=1, hidden_dim=16, out_dim=8, heads=4):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, concat=True)
        self.gat2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False)

    def forward(self, x, edge_index, return_attention=False):
        x, att1 = self.gat1(x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        x, att2 = self.gat2(x, edge_index, return_attention_weights=True)
        if return_attention:
            return x, (att1, att2)
        return x


class GATAutoencoder(nn.Module):
    """Encoder: 2 GAT layers -> node embeddings. Decoder: linear -> node value."""
    def __init__(self, in_dim=1, hidden_dim=16, embed_dim=8, heads=4):
        super().__init__()
        self.encoder = GATEncoder(in_dim, hidden_dim, embed_dim, heads)
        self.decoder = nn.Linear(embed_dim, in_dim)

    def forward(self, x, edge_index):
        z = self.encoder(x, edge_index)
        return self.decoder(z), z


# ============================================================================
# Stage 8 option A: CNN-Transformer
# ============================================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=7, pool=2):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.pool = nn.MaxPool1d(pool) if pool else nn.Identity()

    def forward(self, x):
        return self.pool(F.gelu(self.bn(self.conv(x))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class CNNTransformerClassifier(nn.Module):
    """CNN front-end (local morphology) + Transformer encoder (long-range context)."""
    def __init__(self, in_channels=12, num_classes=5, cnn_channels=(32, 64, 128),
                 kernel_size=7, d_model=128, nhead=8, num_layers=4,
                 dim_feedforward=256, dropout=0.2):
        super().__init__()
        blocks, c_in = [], in_channels
        for c_out in cnn_channels:
            blocks.append(ConvBlock(c_in, c_out, kernel_size, pool=2))
            c_in = c_out
        self.cnn = nn.Sequential(*blocks)
        assert c_in == d_model, "last cnn_channels entry must equal d_model"
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                           activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(d_model // 2, num_classes))

    def forward(self, x, f=None):
        feats = self.cnn(x).transpose(1, 2)                  # (B, L', d_model)
        cls = self.cls_token.expand(feats.size(0), -1, -1)
        seq = self.pos_enc(torch.cat([cls, feats], dim=1))
        return self.classifier(self.norm(self.transformer(seq)[:, 0]))


# ============================================================================
# Stage 8 option B: ECGFounder (Net1D backbone)
# ============================================================================
class MyConv1dPadSame(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, groups=groups)
        self.kernel_size, self.stride = kernel_size, stride

    def forward(self, x):
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        return self.conv(F.pad(x, (p // 2, p - p // 2), "constant", 0))


class MyMaxPool1dPadSame(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.max_pool = nn.MaxPool1d(kernel_size=kernel_size)

    def forward(self, x):
        p = max(0, self.kernel_size - 1)
        return self.max_pool(F.pad(x, (p // 2, p - p // 2), "constant", 0))


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, ratio, kernel_size, stride, groups,
                 downsample, is_first_block=False, use_bn=True, use_do=True):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.downsample = downsample
        self.stride = stride if downsample else 1
        self.is_first_block = is_first_block
        self.use_bn, self.use_do = use_bn, use_do
        mid = int(out_channels * ratio)
        self.bn1, self.act1, self.do1 = nn.BatchNorm1d(in_channels), Swish(), nn.Dropout(0.5)
        self.conv1 = MyConv1dPadSame(in_channels, mid, 1, 1)
        self.bn2, self.act2, self.do2 = nn.BatchNorm1d(mid), Swish(), nn.Dropout(0.5)
        self.conv2 = MyConv1dPadSame(mid, mid, kernel_size, self.stride, groups=groups)
        self.bn3, self.act3, self.do3 = nn.BatchNorm1d(mid), Swish(), nn.Dropout(0.5)
        self.conv3 = MyConv1dPadSame(mid, out_channels, 1, 1)
        self.se_fc1 = nn.Linear(out_channels, out_channels // 2)
        self.se_fc2 = nn.Linear(out_channels // 2, out_channels)
        self.se_act = Swish()
        if downsample:
            self.max_pool = MyMaxPool1dPadSame(kernel_size=self.stride)

    def forward(self, x):
        identity, out = x, x
        if not self.is_first_block:
            if self.use_bn: out = self.bn1(out)
            out = self.act1(out)
            if self.use_do: out = self.do1(out)
        out = self.conv1(out)
        if self.use_bn: out = self.bn2(out)
        out = self.act2(out)
        if self.use_do: out = self.do2(out)
        out = self.conv2(out)
        if self.use_bn: out = self.bn3(out)
        out = self.act3(out)
        if self.use_do: out = self.do3(out)
        out = self.conv3(out)
        se = torch.sigmoid(self.se_fc2(self.se_act(self.se_fc1(out.mean(-1)))))
        out = torch.einsum("abc,ab->abc", out, se)
        if self.downsample:
            identity = self.max_pool(identity)
        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            ch1 = (self.out_channels - self.in_channels) // 2
            ch2 = self.out_channels - self.in_channels - ch1
            identity = F.pad(identity, (ch1, ch2), "constant", 0).transpose(-1, -2)
        return out + identity


class BasicStage(nn.Module):
    def __init__(self, in_channels, out_channels, ratio, kernel_size, stride, groups,
                 i_stage, m_blocks, use_bn=True, use_do=True):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(m_blocks):
            self.blocks.append(BasicBlock(
                in_channels if i == 0 else out_channels, out_channels, ratio, kernel_size,
                stride if i == 0 else 1, groups, downsample=(i == 0),
                is_first_block=(i_stage == 0 and i == 0), use_bn=use_bn, use_do=use_do))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


class Net1D(nn.Module):
    def __init__(self, in_channels, base_filters, ratio, filter_list, m_blocks_list,
                 kernel_size, stride, groups_width, n_classes, use_bn=True, use_do=True):
        super().__init__()
        self.first_conv = MyConv1dPadSame(in_channels, base_filters, kernel_size, stride=2)
        self.first_bn = nn.BatchNorm1d(base_filters)
        self.first_act = Swish()
        self.use_bn = use_bn
        self.stages = nn.ModuleList()
        c_in = base_filters
        for i, (c_out, m) in enumerate(zip(filter_list, m_blocks_list)):
            self.stages.append(BasicStage(c_in, c_out, ratio, kernel_size, stride,
                                          c_out // groups_width, i, m, use_bn, use_do))
            c_in = c_out
        self.dense = nn.Linear(c_in, n_classes)

    def forward(self, x, f=None):
        out = self.first_conv(x)
        if self.use_bn:
            out = self.first_bn(out)
        out = self.first_act(out)
        for stage in self.stages:
            out = stage(out)
        return self.dense(out.mean(-1))


ECGFOUNDER_REPO = "PKUDigitalHealth/ECGFounder"
ECGFOUNDER_FILE = "12_lead_ECGFounder.pth"


def get_ecgfounder_checkpoint(dest_dir):
    """Return the path of the ECGFounder weights, downloading them if needed."""
    path = os.environ.get("ECGFOUNDER_CKPT", os.path.join(dest_dir, ECGFOUNDER_FILE))
    if os.path.exists(path):
        return path
    from huggingface_hub import hf_hub_download
    print(f"Downloading {ECGFOUNDER_FILE} from huggingface.co/{ECGFOUNDER_REPO} ...")
    return hf_hub_download(repo_id=ECGFOUNDER_REPO, filename=ECGFOUNDER_FILE, local_dir=dest_dir)


def build_ecgfounder(n_classes, checkpoint=None, linear_probe=False):
    model = Net1D(in_channels=12, base_filters=64, ratio=1,
                  filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                  m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
                  kernel_size=16, stride=2, groups_width=16,
                  use_bn=False, use_do=False, n_classes=n_classes)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        state = {k: v for k, v in state.items() if not k.startswith("dense.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded ECGFounder weights ({len(state)} tensors; "
              f"missing={len(missing)}, unexpected={len(unexpected)})")
    model.dense = nn.Linear(model.dense.in_features, n_classes)
    if linear_probe:
        for name, p in model.named_parameters():
            p.requires_grad = "dense" in name
    return model


# ============================================================================
# Stage 8 (default): CardioRelXFormer - GAT feature branch + CNN-Transformer
# ============================================================================
class FeatureGAT(nn.Module):
    """Two GATConv layers over the fixed feature graph; one graph per record (Eq. 15-16)."""
    def __init__(self, edge_index, n_nodes, hidden=16, heads=4, out_dim=32):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.n_nodes = n_nodes
        self.register_buffer("edge_index", edge_index.long())
        self.gat1 = GATConv(1, hidden, heads=heads, concat=True)
        self.gat2 = GATConv(hidden * heads, out_dim, heads=1, concat=False)
        self.node_emb = nn.Parameter(torch.zeros(1, n_nodes, out_dim))   # which feature is which
        nn.init.trunc_normal_(self.node_emb, std=0.02)
        self._cache = {}

    def batched_edges(self, B):
        if B not in self._cache or self._cache[B].device != self.edge_index.device:
            E = self.edge_index
            off = (torch.arange(B, device=E.device) * self.n_nodes).repeat_interleave(E.shape[1])
            self._cache[B] = E.repeat(1, B) + off
        return self._cache[B]

    def forward(self, f, return_attention=False):
        B = f.shape[0]
        x = f.reshape(B * self.n_nodes, 1)
        ei = self.batched_edges(B)
        h, att = self.gat1(x, ei, return_attention_weights=True)
        h = self.gat2(F.elu(h), ei)
        h = h.view(B, self.n_nodes, -1) + self.node_emb
        return (h, att) if return_attention else h


class CardioRelXFormer(nn.Module):
    """
    Signal branch : CNN blocks -> local morphology tokens (Eq. 17)
    Feature branch: GAT over the mRMR feature graph -> one token per feature
    Fusion        : [CLS] + signal tokens + feature tokens -> Transformer encoder
                    (scaled dot-product attention, Eq. 18) -> CLS -> softmax head (Eq. 21)
    The switches use_gat / use_transformer give the ablation variants.
    """
    def __init__(self, in_channels=12, num_classes=5, edge_index=None, n_feat_nodes=0,
                 cnn_channels=(32, 64, 128, 128), kernel_size=7, d_model=128, nhead=8,
                 num_layers=4, dim_feedforward=256, dropout=0.2,
                 use_gat=True, use_transformer=True):
        super().__init__()
        self.use_gat = use_gat and edge_index is not None and n_feat_nodes > 0
        self.use_transformer = use_transformer
        blocks, c_in = [], in_channels
        for c_out in cnn_channels:
            blocks.append(ConvBlock(c_in, c_out, kernel_size, pool=2))
            c_in = c_out
        self.cnn = nn.Sequential(*blocks)
        self.proj = nn.Identity() if c_in == d_model else nn.Linear(c_in, d_model)
        if self.use_gat:
            self.gat = FeatureGAT(edge_index, n_feat_nodes)
            self.feat_proj = nn.Linear(32, d_model)
        if use_transformer:
            self.pos_enc = PositionalEncoding(d_model)
            layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                               activation="gelu", batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            head_in = d_model
        else:
            head_in = d_model * (2 if self.use_gat else 1)
        self.norm = nn.LayerNorm(head_in)
        self.classifier = nn.Sequential(nn.Linear(head_in, d_model // 2), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(d_model // 2, num_classes))

    def forward(self, x, f=None):
        sig_tok = self.proj(self.cnn(x).transpose(1, 2))             # (B, T, d)
        feat_tok = self.feat_proj(self.gat(f)) if self.use_gat else None   # (B, n_feat, d)
        if self.use_transformer:
            cls = self.cls_token.expand(x.size(0), -1, -1)
            seq = self.pos_enc(torch.cat([cls, sig_tok], 1))
            if feat_tok is not None:
                seq = torch.cat([seq, feat_tok], 1)
            z = self.transformer(seq)[:, 0]
        else:
            z = sig_tok.mean(1)
            if feat_tok is not None:
                z = torch.cat([z, feat_tok.mean(1)], 1)
        return self.classifier(self.norm(z))


MODEL_NAMES = ["cardiorelxformer", "cnn_transformer", "ecgfounder"]


def build_classifier(name, n_classes, in_channels=12, edge_index=None, n_feat_nodes=0,
                     checkpoint=None, use_gat=True, use_transformer=True):
    if name == "cardiorelxformer":
        return CardioRelXFormer(in_channels, n_classes, edge_index, n_feat_nodes,
                                use_gat=use_gat, use_transformer=use_transformer)
    if name == "ecgfounder":
        return build_ecgfounder(n_classes, checkpoint)
    if name == "cnn_transformer":
        return CNNTransformerClassifier(in_channels=in_channels, num_classes=n_classes)
    raise ValueError(f"unknown model '{name}' (choose from {MODEL_NAMES})")
