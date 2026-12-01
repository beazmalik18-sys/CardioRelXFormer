"""
Neural network models used in the pipeline.

  * GATAutoencoder    - Stage 7 (paper Section 4.7), learns relationships between selected features
  * CardioRelXFormer  - Stage 8 (paper Section 4.8): GAT feature branch + CNN-Transformer;
                        its use_gat / use_transformer switches give the ablation variants (Section 5.5)
"""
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


# ============================================================================
# Stage 8: CardioRelXFormer - GAT feature branch + CNN-Transformer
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


MODEL_NAMES = ["cardiorelxformer"]


def build_classifier(name, n_classes, in_channels=12, edge_index=None, n_feat_nodes=0,
                     use_gat=True, use_transformer=True):
    if name == "cardiorelxformer":
        return CardioRelXFormer(in_channels, n_classes, edge_index, n_feat_nodes,
                                use_gat=use_gat, use_transformer=use_transformer)
    raise ValueError(f"unknown model '{name}' (choose from {MODEL_NAMES})")
