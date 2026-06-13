import math

import torch
import torch.nn as nn

from rfd3.model.layers.layer_utils import RMSNorm, Transition, linearNoBias


class _PPIInteractionBlock(nn.Module):
    def __init__(
        self,
        c_s: int,
        c_z: int,
        n_head: int,
        c_hidden: int,
        dropout: float,
        use_pair_bias: bool,
        gated_residual: bool,
        use_hotspot_bias: bool,
        use_idr_anchor_bias: bool,
        use_idr_score_bias: bool,
        hotspot_bias_scale: float | None = None,
        anchor_bias_scale: float | None = None,
        idr_score_bias_scale: float | None = None,
    ):
        super().__init__()
        if c_hidden % n_head != 0:
            raise ValueError(
                f"c_hidden ({c_hidden}) must be divisible by n_head ({n_head})."
            )
        self.n_head = n_head
        self.head_dim = c_hidden // n_head
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_pair_bias = use_pair_bias
        self.gated_residual = gated_residual
        self.use_hotspot_bias = use_hotspot_bias
        self.use_idr_anchor_bias = use_idr_anchor_bias
        self.use_idr_score_bias = use_idr_score_bias

        self.norm_q = RMSNorm(c_s)
        self.norm_kv = RMSNorm(c_s)
        self.to_q = linearNoBias(c_s, c_hidden)
        self.to_k = linearNoBias(c_s, c_hidden)
        self.to_v = linearNoBias(c_s, c_hidden)
        self.to_out = nn.Sequential(linearNoBias(c_hidden, c_s), nn.Dropout(dropout))
        self.transition = Transition(n=2, c=c_s)
        if gated_residual:
            self.to_gate = nn.Sequential(linearNoBias(c_s, c_s), nn.Sigmoid())

        if use_pair_bias:
            self.norm_pair = RMSNorm(c_z)
            self.to_pair_bias = linearNoBias(c_z, n_head)

        if use_hotspot_bias:
            self.hotspot_logit_scale = nn.Parameter(torch.tensor(1.0))
            if hotspot_bias_scale is not None:
                with torch.no_grad():
                    self.hotspot_logit_scale.copy_(torch.tensor(float(hotspot_bias_scale)))
        if use_idr_anchor_bias:
            self.anchor_logit_scale = nn.Parameter(torch.tensor(0.75))
            if anchor_bias_scale is not None:
                with torch.no_grad():
                    self.anchor_logit_scale.copy_(torch.tensor(float(anchor_bias_scale)))
        if use_idr_score_bias:
            self.idr_score_logit_scale = nn.Parameter(torch.tensor(0.5))
            if idr_score_bias_scale is not None:
                with torch.no_grad():
                    self.idr_score_logit_scale.copy_(torch.tensor(float(idr_score_bias_scale)))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        nn.init.xavier_uniform_(self.to_out[0].weight)
        if self.gated_residual:
            nn.init.xavier_uniform_(self.to_gate[0].weight)
        if self.use_pair_bias:
            nn.init.xavier_uniform_(self.to_pair_bias.weight)

    def _reshape_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_token, _ = x.shape
        x = x.view(batch_size, n_token, self.n_head, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def _key_bias(
        self,
        key_mask: torch.Tensor,
        hotspot_mask: torch.Tensor | None,
        anchor_mask: torch.Tensor | None,
        idr_score: torch.Tensor | None,
    ) -> torch.Tensor:
        bias = torch.zeros(
            key_mask.shape[0], 1, 1, key_mask.shape[1], device=key_mask.device
        ).float()
        if hotspot_mask is not None and self.use_hotspot_bias:
            hotspot_scale = self.hotspot_logit_scale.float().clamp(min=-2.0, max=2.0)
            hotspot_bias = hotspot_mask[:, None, None, :].to(dtype=bias.dtype)
            bias = bias + hotspot_scale * hotspot_bias
        if anchor_mask is not None and self.use_idr_anchor_bias:
            anchor_scale = self.anchor_logit_scale.float().clamp(min=-2.0, max=2.0)
            anchor_bias = anchor_mask[:, None, None, :].to(dtype=bias.dtype)
            bias = bias + anchor_scale * anchor_bias
        if idr_score is not None and self.use_idr_score_bias:
            score_scale = self.idr_score_logit_scale.float().clamp(min=-2.0, max=2.0)
            score_bias = idr_score[:, None, None, :].to(dtype=bias.dtype)
            bias = bias + score_scale * score_bias
        return bias * key_mask[:, None, None, :].to(dtype=bias.dtype)

    def _cross_attend(
        self,
        S_I: torch.Tensor,
        pair_bias: torch.Tensor | None,
        query_mask: torch.Tensor,
        key_mask: torch.Tensor,
        hotspot_mask: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        idr_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid_query_mask = query_mask & key_mask.any(dim=-1, keepdim=True)
        if not valid_query_mask.any():
            return S_I

        q = self._reshape_heads(self.to_q(self.norm_q(S_I)))
        k = self._reshape_heads(self.to_k(self.norm_kv(S_I)))
        v = self._reshape_heads(self.to_v(self.norm_kv(S_I)))

        attn_logits = (
            torch.einsum("bhid,bhjd->bhij", q.float(), k.float()) * float(self.scale)
        )
        if pair_bias is not None:
            attn_logits = attn_logits + pair_bias.permute(0, 3, 1, 2).float()
        attn_logits = attn_logits + self._key_bias(
            key_mask=key_mask,
            hotspot_mask=hotspot_mask,
            anchor_mask=anchor_mask,
            idr_score=idr_score,
        )
        attn_logits = attn_logits.masked_fill(~key_mask[:, None, None, :], -1e4)
        attn_logits = attn_logits.masked_fill(~valid_query_mask[:, None, :, None], 0.0)
        attn_logits = torch.nan_to_num(
            attn_logits, nan=0.0, posinf=30.0, neginf=-30.0
        ).clamp(min=-30.0, max=30.0)

        attn = torch.softmax(attn_logits, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0).to(v.dtype)
        attn = attn * valid_query_mask[:, None, :, None].to(attn.dtype)
        attended = torch.einsum("bhij,bhjd->bhid", attn, v)
        attended = attended.permute(0, 2, 1, 3).reshape(S_I.shape[0], S_I.shape[1], -1)
        attended = self.to_out(attended)
        if self.gated_residual:
            attended = attended * self.to_gate(S_I)
        attended = attended * valid_query_mask[..., None].to(attended.dtype)

        updated = S_I + attended
        ff = self.transition(updated)
        ff = ff * valid_query_mask[..., None].to(ff.dtype)
        return updated + ff

    def forward(
        self,
        S_I: torch.Tensor,
        pair_bias: torch.Tensor | None,
        binder_token_mask: torch.Tensor,
        target_token_mask: torch.Tensor,
        target_hotspot_token_mask: torch.Tensor | None = None,
        target_anchor_token_mask: torch.Tensor | None = None,
        target_idr_score: torch.Tensor | None = None,
        direction: str = "binder_to_target",
    ) -> torch.Tensor:
        S_I = self._cross_attend(
            S_I=S_I,
            pair_bias=pair_bias,
            query_mask=binder_token_mask,
            key_mask=target_token_mask,
            hotspot_mask=target_hotspot_token_mask,
            anchor_mask=target_anchor_token_mask,
            idr_score=target_idr_score,
        )
        if direction == "bidirectional":
            reverse_pair_bias = pair_bias.transpose(1, 2) if pair_bias is not None else None
            S_I = self._cross_attend(
                S_I=S_I,
                pair_bias=reverse_pair_bias,
                query_mask=target_token_mask,
                key_mask=binder_token_mask,
            )
        elif direction != "binder_to_target":
            raise ValueError(f"Unsupported ppi_cross_attention direction: {direction}")
        return S_I


class PPICrossAttentionAdapter(nn.Module):
    """Interface-aware binder-target interaction stack for IDP/PPI training."""

    def __init__(
        self,
        c_s: int,
        c_z: int,
        enabled: bool = False,
        direction: str = "binder_to_target",
        n_head: int = 4,
        c_hidden: int | None = None,
        dropout: float = 0.0,
        use_pair_bias: bool = True,
        gated_residual: bool = True,
        n_blocks: int = 2,
        use_hotspot_bias: bool = True,
        use_idr_anchor_bias: bool = True,
        use_idr_score_bias: bool = True,
        hotspot_bias_scale: float | None = None,
        anchor_bias_scale: float | None = None,
        idr_score_bias_scale: float | None = None,
        **_,
    ):
        super().__init__()
        self.enabled = enabled
        self.direction = direction
        c_hidden = c_hidden or c_s
        self.blocks = nn.ModuleList(
            [
                _PPIInteractionBlock(
                    c_s=c_s,
                    c_z=c_z,
                    n_head=n_head,
                    c_hidden=c_hidden,
                    dropout=dropout,
                    use_pair_bias=use_pair_bias,
                    gated_residual=gated_residual,
                    use_hotspot_bias=use_hotspot_bias,
                    use_idr_anchor_bias=use_idr_anchor_bias,
                    use_idr_score_bias=use_idr_score_bias,
                    hotspot_bias_scale=hotspot_bias_scale,
                    anchor_bias_scale=anchor_bias_scale,
                    idr_score_bias_scale=idr_score_bias_scale,
                )
                for _ in range(n_blocks)
            ]
        )
        self.use_pair_bias = use_pair_bias
        if use_pair_bias:
            self.norm_pair = RMSNorm(c_z)
            self.to_pair_bias = linearNoBias(c_z, n_head)
            nn.init.xavier_uniform_(self.to_pair_bias.weight)

    def forward(
        self,
        S_I: torch.Tensor,
        Z_II: torch.Tensor,
        binder_token_mask: torch.Tensor | None,
        target_token_mask: torch.Tensor | None,
        target_hotspot_token_mask: torch.Tensor | None = None,
        target_anchor_token_mask: torch.Tensor | None = None,
        target_idr_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.enabled:
            return S_I
        if binder_token_mask is None or target_token_mask is None:
            return S_I

        binder_token_mask = binder_token_mask.to(device=S_I.device, dtype=torch.bool)
        target_token_mask = target_token_mask.to(device=S_I.device, dtype=torch.bool)
        if target_hotspot_token_mask is not None:
            target_hotspot_token_mask = target_hotspot_token_mask.to(
                device=S_I.device, dtype=torch.bool
            )
        if target_anchor_token_mask is not None:
            target_anchor_token_mask = target_anchor_token_mask.to(
                device=S_I.device, dtype=torch.bool
            )
        if target_idr_score is not None:
            target_idr_score = target_idr_score.to(device=S_I.device, dtype=S_I.dtype)

        pair_bias = None
        if self.use_pair_bias:
            pair_bias = self.to_pair_bias(self.norm_pair(Z_II))

        for block in self.blocks:
            S_I = block(
                S_I=S_I,
                pair_bias=pair_bias,
                binder_token_mask=binder_token_mask,
                target_token_mask=target_token_mask,
                target_hotspot_token_mask=target_hotspot_token_mask,
                target_anchor_token_mask=target_anchor_token_mask,
                target_idr_score=target_idr_score,
                direction=self.direction,
            )
        return S_I
