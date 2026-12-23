import math
from functools import partial
from typing import Optional, Tuple, Union, List, Dict, Any

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

from .basic_var import AdaLNBeforeHead, AdaLNSelfAttn
from .helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_
from .vqvae import VQVAE, VectorQuantizer2

# Cross-attention residual gate selection
EEG_CROSS_ATTEN_GATE_TYPE = 'sigmoid'   # 'sigmoid' or 'tanh'
# Initial sigmoid gate value for cross-attention residual connection
EEG_CROSS_ATTEN_SIGMOID_GATE_INIT_RATIO = 0.5
# Initial hyper-tangent gate value for cross-attention residual connection
EEG_CROSS_ATTEN_TANH_GATE_INIT_RATIO = 0.0
# Print a warning message when imported
print(
    f'[var_eeg.py] Cross-attention residual gate type: {EEG_CROSS_ATTEN_GATE_TYPE}, '
    f'initial value: {EEG_CROSS_ATTEN_SIGMOID_GATE_INIT_RATIO if EEG_CROSS_ATTEN_GATE_TYPE == "sigmoid" else EEG_CROSS_ATTEN_TANH_GATE_INIT_RATIO}\n'
)

# Available experiment modes (first entry is the default baseline):
#   baseline_sos-high_atten-x_adaln-high   : high_emb → AdaLN + SOS, no cross-attn
#   sos-high_atten-low_adaln-high           : high_emb → AdaLN + SOS, low_emb → cross-attn
#   sos-high+low_atten-x_adaln-high+low     : concat(high, low) → proj → AdaLN + SOS, no cross-attn
#   sos-high_atten-x_adaln-low              : low_emb → AdaLN, high_emb → SOS, no cross-attn
#   sos-low_atten-x_adaln-low               : low_emb → AdaLN + SOS, no cross-attn
#   sos-low_atten-x_adaln-high              : high_emb → AdaLN, low_emb → SOS, no cross-attn
#   sos-high_atten-high/low-SEP_adaln-high  : high for sos and adaln and first x blocks uses high and
#                                             the rest use low for cross attention
#   sos-high_atten-low_adaln-low            : low for cross attention and adaln, high for sos
#   sos-high_atten-x_adaln-high+ALPHAlow    : similar to baseline, add a gated low input to adaln condition
#   sos-high_atten-high+low_adaln-low      : similar to baseline, use cat[high, low] for cross attention
#                                            low for adaln, high for sos (we've changed)
#   - sos-high_atten-high+low_adaln-low-KVEMB (with key value embedding)
#   - sos-high_atten-high+low_adaln-low-STACK (stack to make sequence length 2 in cross attention, without STACK uses CAT)
#   - sos-high_atten-high+low_adaln-low-KVEMB-STACK
#   sos-high_atten-RAGhigh+low_adaln-low-<RAG path> : uses RAG with current low/high embeddings for cross attention
#                                                     low for adaln
VAR_EEG_EXPERIMENT_MODE = 'baseline_sos-high_atten-x_adaln-high'
VALID_VAR_EEG_EXPERIMENT_MODES = (
    'baseline_sos-high_atten-x_adaln-high',
    'sos-high_atten-low_adaln-high',
    'sos-high+low_atten-x_adaln-high+low',
    'sos-high_atten-x_adaln-low',
    'sos-low_atten-x_adaln-low',
    'sos-low_atten-x_adaln-high',
    'sos-high_atten-high/low-SEP_adaln-high',
    'sos-high_atten-low_adaln-low',
    'sos-high_atten-x_adaln-high+ALPHAlow',
    'sos-high_atten-high+low_adaln-low',
    'sos-high_atten-high+low_adaln-low-KVEMB',
    'sos-high_atten-high+low_adaln-low-STACK',
    'sos-high_atten-high+low_adaln-low-KVEMB-STACK',
    'sos-high_atten-RAGhigh+low_adaln-low-'
)


class SharedAdaLin(nn.Linear):
    """Shared AdaLN linear layer that projects conditioning to 6*C and reshapes to (B, 1, 6, C)."""
    def forward(self, cond_BD: torch.Tensor) -> torch.Tensor:
        C = self.weight.shape[0] // 6
        return super().forward(cond_BD).view(-1, 1, 6, C)   # B16C


class AdaLNEnhancedAttn(AdaLNSelfAttn):
    """
    AdaLN self-attention block with optional cross-attention to an external guidance tensor.

    When cross_attn_config is None, behaves exactly like AdaLNSelfAttn.

    cross_attn_config (dict) expected keys:
      - cross_guidance_dim (int): dimension of the incoming cross-attention key/value tensor
      - cross_attn_num_heads (int, optional): number of heads; defaults to self-attention num_heads
      - cross_attn_drop (float, optional): attention-weight dropout in cross-attention
    """
    def __init__(
        self, block_idx, last_drop_p, embed_dim, cond_dim, shared_aln: bool, norm_layer,
        num_heads, mlp_ratio = 4., drop = 0., attn_drop = 0., drop_path = 0., attn_l2_norm = False,
        flash_if_available = False, fused_if_available = True,
        # Added cross attention parameters
        cross_attn_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            block_idx = block_idx, last_drop_p = last_drop_p, embed_dim = embed_dim,
            cond_dim = cond_dim, shared_aln = shared_aln, norm_layer = norm_layer,
            num_heads = num_heads, mlp_ratio = mlp_ratio, drop = drop, attn_drop = attn_drop,
            drop_path = drop_path, attn_l2_norm = attn_l2_norm,
            flash_if_available = flash_if_available, fused_if_available = fused_if_available,
        )

        self.cross_attn_enabled = cross_attn_config is not None

        if self.cross_attn_enabled:
            guidance_dim = cross_attn_config.get('cross_guidance_dim')
            if guidance_dim is None:
                raise ValueError('cross_attn_config must provide `cross_guidance_dim`.')
            cross_num_heads = int(cross_attn_config.get('cross_attn_num_heads', num_heads))
            if cross_num_heads <= 0:
                cross_num_heads = num_heads
            cross_attn_drop = float(cross_attn_config.get('cross_attn_drop', 0.0))

            self.cross_guidance_proj = nn.Sequential(
                nn.Linear(guidance_dim, embed_dim),
                nn.GELU(approximate = 'tanh'),
                nn.Linear(embed_dim, embed_dim),
            )
            self.cross_attn_norm = norm_layer(embed_dim, elementwise_affine = False)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim = embed_dim, num_heads = cross_num_heads,
                dropout = cross_attn_drop, batch_first = True,
            )
            # Residual gate for cross attention
            if EEG_CROSS_ATTEN_GATE_TYPE == 'sigmoid':
                init_value = EEG_CROSS_ATTEN_SIGMOID_GATE_INIT_RATIO
                init_logit = math.log(init_value / (1.0 - init_value))
            elif EEG_CROSS_ATTEN_GATE_TYPE == 'tanh':
                init_value = EEG_CROSS_ATTEN_TANH_GATE_INIT_RATIO
                init_logit = math.atanh(init_value)
            self.cross_residual_gate = nn.Parameter(torch.tensor(init_logit, dtype = torch.float32))
    
    # NOTE: attn_bias is None during inference because kv cache is enabled
    def forward(self, x, cond_BD, attn_bias, cross_guidance: Optional[torch.Tensor] = None):
        if not self.cross_attn_enabled:
            return super().forward(x = x, cond_BD = cond_BD, attn_bias = attn_bias)
        
        if self.shared_aln:
            gamma1, gamma2, scale1, scale2, shift1, shift2 = (self.ada_gss + cond_BD).unbind(2)
        else:
            gamma1, gamma2, scale1, scale2, shift1, shift2 = self.ada_lin(cond_BD).view(-1, 1, 6, self.C).unbind(2)
        
        # Self-attention should always run
        x = x + self.drop_path(self.attn(self.ln_wo_grad(x).mul(scale1.add(1)).add_(shift1), attn_bias = attn_bias).mul_(gamma1))
        
        # ======================
        # Cross attention block
        if cross_guidance is not None:
            if cross_guidance.dim() == 2:
                cross_guidance = cross_guidance.unsqueeze(1)
            elif cross_guidance.dim() != 3:
                raise ValueError(f'cross_guidance must be [B, D] or [B, T, D], got shape={tuple(cross_guidance.shape)}')
            kv = self.cross_guidance_proj(cross_guidance)
            cross_out, _ = self.cross_attn(
                query = self.cross_attn_norm(x),
                key = kv, value = kv, need_weights = False,
            )
            # pass residual gate with sigmoid
            if EEG_CROSS_ATTEN_GATE_TYPE == 'sigmoid':
                gate = torch.sigmoid(self.cross_residual_gate)
            elif EEG_CROSS_ATTEN_GATE_TYPE == 'tanh':
                gate = torch.tanh(self.cross_residual_gate)
            # gated residual connection for cross attention output
            x = x + gate * self.drop_path(cross_out)
        else:
            # We might supply None if we want to skip a scale
            pass           
        # Cross attention block ENDs
        # ======================
        
        x = x + self.drop_path(self.ffn(self.ln_wo_grad(x).mul(scale2.add(1)).add_(shift2)).mul(gamma2))
        return x


# Experiment wrapper
class ExperimentModule(nn.Module):
    """
    Encapsulates per-experiment wiring: how high_emb and low_emb are mixed into
    AdaLN conditioning and (optionally) cross-attention guidance.

    NOTE: Dropout on high_emb / low_emb is NOT handled here — it is applied centrally
    in VAREEG before any ExperimentModule method is called.

    Args:
        mode: one of VALID_VAR_EEG_EXPERIMENT_MODES
        high_emb_dim: dimension of the high-level EEG embedding (after high_to_var_proj, always 1024)
        low_emb_dim: dimension of the low-level EEG embedding (after low_to_var_proj, always 1024)
        model_embed_dim: VAR transformer embedding dimension C
        cross_attn_num_heads: number of heads for cross-attention (ignored unless mode uses cross-attn)
        cross_attn_drop: attention-weight dropout inside cross-attention
        use_cross_guidance_per_scale: per-scale boolean list; None means all True
    """
    def __init__(
        self,
        mode: str,
        high_emb_dim: int,
        low_emb_dim: int,
        model_embed_dim: int,
        cross_attn_num_heads: int = 4,
        cross_attn_drop: float = 0.0,
        use_cross_guidance_per_scale: Optional[List[bool]] = None,
    ):
        super().__init__()

        self.mode = mode
        self.high_emb_dim = high_emb_dim
        self.low_emb_dim = low_emb_dim

        # Resolved at __init__ time; queried by VAREEG to build blocks
        self.cross_guidance_source: str = 'none'   # 'none' | 'low' | 'high'
        self._cross_attn_config: Optional[Dict[str, Any]] = None
        self._use_cross_guidance_per_scale = use_cross_guidance_per_scale   # stored; resolved later

        # Set up for each experiment
        if mode == 'baseline_sos-high_atten-x_adaln-high':
            # high_emb drives AdaLN and SOS; low_emb is unused
            # We don't need guidance dict for this case
            # Nothing is registered here for the baseline

            # No cross guidance
            self.cross_guidance_source: str = 'none'
            self._cross_attn_config: Optional[Dict[str, Any]] = None

        elif mode == 'sos-high_atten-low_adaln-high':
            # high_emb drives AdaLN (blended with high projection) + SOS; low_emb → cross-attn
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            if high_emb_dim <= 0:
                raise ValueError(f'high_emb_dim must be > 0 for mode {mode}')

            # Low for cross attention
            self.cross_guidance_source = 'low'
            self._cross_attn_config = {
                'cross_guidance_dim': low_emb_dim,
                'cross_attn_num_heads': cross_attn_num_heads,
                'cross_attn_drop': cross_attn_drop,
            }

        elif mode == 'sos-high+low_atten-x_adaln-high+low':
            # Sanity check we have low level dimension for this experiment
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            
            # No cross attention needed
            self.cross_guidance_source: str = 'none'
            self._cross_attn_config: Optional[Dict[str, Any]] = None
            # Set up concat projection for eeg_emb + low-level guidance
            # use high level dimension as output
            self.concat_proj = nn.Linear(high_emb_dim + low_emb_dim, high_emb_dim)

        elif mode == 'sos-high_atten-x_adaln-low':
            # Sanity check we have low level dimension for this experiment
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            
            # Low for adaln, no cross attention needed
            self.cross_guidance_source: str = 'none'
            self._cross_attn_config: Optional[Dict[str, Any]] = None
            
            # Set up projection for low-level guidance to adaln condition space
            self.low_adaln_proj = nn.Linear(low_emb_dim, model_embed_dim)

        elif mode == 'sos-low_atten-x_adaln-low':
            # Sanity check we have low level dimension for this experiment
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            
            # Low for adaln and SOS, no cross attention needed
            self.cross_guidance_source: str = 'none'
            self._cross_attn_config: Optional[Dict[str, Any]] = None

        elif mode == 'sos-low_atten-x_adaln-high':
            # Sanity check we have low level dimension for this experiment
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            
            # Low for SOS, high for adaln, no cross attention needed
            self.cross_guidance_source: str = 'none'
            self._cross_attn_config: Optional[Dict[str, Any]] = None
            
            # Set up projection for high-level guidance to adaln condition space
            self.high_adaln_proj = nn.Linear(high_emb_dim, model_embed_dim)

        elif mode == 'sos-high_atten-high/low-SEP_adaln-high':
            # Sanity check that we have both low and high
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            if high_emb_dim <= 0:
                raise ValueError(f'high_emb_dim must be > 0 for mode {mode}')
            
            # make sure low and high dimensions are a match
            if low_emb_dim != high_emb_dim:
                raise ValueError(f'we expect high and low (after to VAR projector) to have the same dimension '
                                 f'Got HIGH({high_emb_dim}) and LOW({low_emb_dim})')

            # Mixed for cross attention
            # first 6 high and rest low (config for now)
            # format: <first source>_<cut>_<second source>
            self.cross_guidance_source = 'high_6_low'
            self._cross_attn_config = {
                'cross_guidance_dim': low_emb_dim, # high and low are the same
                'cross_attn_num_heads': cross_attn_num_heads,
                'cross_attn_drop': cross_attn_drop,
            }

        elif mode == 'sos-high_atten-low_adaln-low':
            # Sanity check that we have both low and high
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            if high_emb_dim <= 0:
                raise ValueError(f'high_emb_dim must be > 0 for mode {mode}')
            
            # Low for both adaln and cross attention
            self.cross_guidance_source = 'low'
            self._cross_attn_config = {
                'cross_guidance_dim': low_emb_dim,
                'cross_attn_num_heads': cross_attn_num_heads,
                'cross_attn_drop': cross_attn_drop,
            }

            # Set up projection for low-level guidance to adaln condition space
            self.low_adaln_proj = nn.Linear(low_emb_dim, model_embed_dim)

        elif mode == 'sos-high_atten-x_adaln-high+ALPHAlow':
            # Similar to baseline, add a gated low input to adaln condition
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            if high_emb_dim <= 0:
                raise ValueError(f'high_emb_dim must be > 0 for mode {mode}')

            # No cross attention needed
            self.cross_guidance_source: str = 'none'
            self._cross_attn_config: Optional[Dict[str, Any]] = None
            
            # Set up projection for low-level guidance to adaln condition space
            self.low_adaln_proj = nn.Linear(low_emb_dim, model_embed_dim)

            # Set up the gating parameter for low-level input to adaln condition
            # we use tanh here
            init_value = 0.0
            init_logit = math.atanh(init_value)
            self.low_adaln_gate = nn.Parameter(torch.tensor(init_logit, dtype = torch.float32))

        elif mode.startswith('sos-high_atten-high+low_adaln-low'):
            # Similar to baseline, but cross-attend to a length-2 KV sequence [high, low].
            # high drives AdaLN + SOS; the cross-attention lets each image token decide
            # how much high (semantic) vs low (low-level) to read, per position.
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            if high_emb_dim <= 0:
                raise ValueError(f'high_emb_dim must be > 0 for mode {mode}')

            # resolve CAT or STACK mode from the mode string
            if "-STACK" in mode:
                self.cross_guidance_source = 'high+low_STACK'
                # check to make sure high and low has the same dimension
                if low_emb_dim != high_emb_dim:
                    raise ValueError(f'For STACK mode, we expect high and low (after to VAR projector) to have the same dimension '
                                     f'Got HIGH({high_emb_dim}) and LOW({low_emb_dim})')
                # dimension
                cross_attention_dimension = (2, high_emb_dim)
            else:
                self.cross_guidance_source = 'high+low'
                # CAT mode, the dimension is the sum of high and low
                cross_attention_dimension = (high_emb_dim + low_emb_dim,)

            # set up config dict
            self._cross_attn_config = {
                'cross_guidance_dim': cross_attention_dimension[-1],
                'cross_attn_num_heads': cross_attn_num_heads,
                'cross_attn_drop': cross_attn_drop,
            }

            # learnable KV embeddings
            if "-KVEMB" in mode:
                self.kv_type_embed = nn.Parameter(torch.empty(1, *cross_attention_dimension))
                nn.init.trunc_normal_(self.kv_type_embed, mean = 0.0, std = 0.02)
            else:
                self.kv_type_embed = None

            # Set up projection for low-level guidance to adaln condition space
            self.low_adaln_proj = nn.Linear(low_emb_dim, model_embed_dim)

        elif mode.startswith('sos-high_atten-RAGhigh+low_adaln-low-'):
            # parse RAG path from the mode string
            # remove the prefix and use the rest as the RAG path
            prefix = 'sos-high_atten-RAGhigh+low_adaln-low-'
            rag_path = mode[len(prefix):]

            # import RAG module
            from module.image_database import ImagePairDatabase
            # create RAG instance
            self.rag = ImagePairDatabase(
                lmdb_path = rag_path,
                readonly = True,
                readahead = True,
                device = 'cuda' if torch.cuda.is_available() else 'cpu',
            )

            # RAG index key control string and settings
            rag_index_key = "attr:subject_id+attr:object_index+attr:image_index+attr:repetition_index+attr:split"
            rag_index_method_high = "attr:high_level_eeg_projected->side:high_level"
            rag_index_method_low = "attr:low_level_eeg_projected->side:low_level"
            top_k = 5
            self.rag_target_embeddings = "side:low_level+side:high_level"
            # create high and low level index dicts
            rag_index_high = self.rag.create_custom_index_dict(
                top_k = top_k,
                index_key_control_str = rag_index_key,
                index_method_control_str = rag_index_method_high,
                exclude_self_match = True,
                hash_keys = True,
            )
            rag_index_low = self.rag.create_custom_index_dict(
                top_k = top_k,
                index_key_control_str = rag_index_key,
                index_method_control_str = rag_index_method_low,
                exclude_self_match = True,
                hash_keys = True,
            )
            # make a list and set up weights
            self.rag_index_dicts = [rag_index_high, rag_index_low]
            self.rag_index_weights = [0.5, 1.0] # [high, low]
            # RAG pairwise drop ratio
            self.rag_pair_drop_rate = 0.1

            # setup embedding vectors
            # shape (4, high_emb_dim) for
            # eeg_high, eeg_low, rag_high, rag_low
            self.type_embeddings = \
                nn.Parameter(torch.empty(4, high_emb_dim))
            # initialize the type embeddings
            nn.init.trunc_normal_(self.type_embeddings, mean = 0.0, std = 0.02)

            # RAG-retrieved side embeddings are stored at 512-d; bridge each branch
            # to high_emb_dim (mirrors high_to_var_proj / low_to_var_proj in model_recon).
            self.raghigh_to_var_proj = nn.Linear(512, high_emb_dim)
            self.raglow_to_var_proj = nn.Linear(512, high_emb_dim)

            # sanity check
            if low_emb_dim <= 0:
                raise ValueError(f'low_emb_dim must be > 0 for mode {mode}')
            if high_emb_dim <= 0:
                raise ValueError(f'high_emb_dim must be > 0 for mode {mode}')
            
            # set up cross attention config
            self.cross_guidance_source = 'high+low_RAG'
            self._cross_attn_config = {
                'cross_guidance_dim': high_emb_dim,
                'cross_attn_num_heads': cross_attn_num_heads,
                'cross_attn_drop': cross_attn_drop,
            }

            # setup adaln low-level projection
            self.low_adaln_proj = nn.Linear(low_emb_dim, model_embed_dim)

        else:
            raise ValueError(f'Unsupported experiment mode: {mode}')

    # This function will return a list of bool flags for each block/scale
    def resolve_use_cross_guidance(self, patch_nums: Tuple[int, ...]) -> Tuple[bool, ...]:
        if self.cross_guidance_source == 'none':
            return tuple(False for _ in patch_nums)
        raw = self._use_cross_guidance_per_scale
        flags = list(raw) if raw is not None else [True] * len(patch_nums)
        if len(flags) != len(patch_nums):
            raise AssertionError(
                f'use_cross_guidance_per_scale length ({len(flags)}) must match '
                f'len(patch_nums) ({len(patch_nums)})'
            )
        return tuple(bool(f) for f in flags)

    # getter function (get cross attention dict to set up AdaLNEnhancedAttn)
    def get_cross_attn_config(self) -> Optional[Dict[str, Any]]:
        if self.cross_guidance_source == 'none':
            return None
        return self._cross_attn_config

    # Utility to supply the correct guidance tensor
    def select_cross_guidance(
        self,
        block_id: int,
        high_emb: Optional[torch.Tensor],
        low_emb: Optional[torch.Tensor],
        identity: Optional[List[Tuple[Any, ...]]] = None,
    ) -> Optional[torch.Tensor]:
        # We should STOP if this function is called but 'self.cross_guidance_source' is 'none'
        # There must be an mistake, as resolve_use_cross_guidance() clearly indicates whether
        # to use cross guidance or not for each block/scale
        if self.cross_guidance_source == 'none':
            raise ValueError('select_cross_guidance called but cross_guidance_source is "none"')
        
        # internal return flag
        return_flag = None
        
        if self.cross_guidance_source == 'low':
            return_flag = 'low'
        elif self.cross_guidance_source == 'high':
            return_flag = 'high'
        elif self.cross_guidance_source == 'high+low':
            return_flag = 'high+low'
        elif self.cross_guidance_source == 'high+low_STACK':
            return_flag = 'high+low_STACK'
        elif self.cross_guidance_source == 'high+low_RAG':
            return_flag = 'high+low_RAG'
        else:
            # we try to split self.cross_guidance_source
            # to locate the separation point
            try:
                first, sep, second = self.cross_guidance_source.split('_')
                sep = int(sep)
                # figure out what we should use
                if block_id < sep: # block_id starts from 0
                    return_flag = first
                else:
                    return_flag = second
            except Exception as e:
                raise ValueError(f'The provided cross guidance source strings is not valid ({self.cross_guidance_source})')
        
        # return on choice
        if return_flag == 'high':
            return high_emb
        if return_flag == 'low':
            return low_emb
        if return_flag == 'high+low':
            kv_seq = torch.cat((high_emb, low_emb), dim = -1)   # (B, 2D)
            if getattr(self, 'kv_type_embed', None) is not None:
                kv_seq = kv_seq + self.kv_type_embed.to(dtype = kv_seq.dtype)
            return kv_seq
        if return_flag == 'high+low_STACK':
            kv_seq = torch.stack((high_emb, low_emb), dim = 1)   # (B, 2, D)
            if getattr(self, 'kv_type_embed', None) is not None:
                kv_seq = kv_seq + self.kv_type_embed.to(dtype = kv_seq.dtype)
            return kv_seq
        if return_flag == 'high+low_RAG':
            # RAG retrieval runs in BOTH training and inference. The custom index
            # dicts hold train-split neighbours; test-split query keys are registered
            # ahead of time by create_RAG_custom_dict.py, so test `identity` tuples
            # resolve too.
            #
            # CFG note: at inference the EEG batch is doubled to (2B, D) = [cond; null]
            # while `identity` stays length B (it describes the conditional trials
            # only). We therefore query once for the B identities, then expand the
            # retrieved sequence to 2B by zero-padding the null half — mirroring how
            # high_emb/low_emb have their null half zeroed for the unconditional branch.

            # we do RAG retrieval on the identity tuples (always length B)
            retrieved = self.rag.query_custom_index_dict(
                query_key_elements = identity,
                target_embeddings = self.rag_target_embeddings,
                hash_keys = True,
                custom_index_dicts = self.rag_index_dicts,
                custom_index_dict_weights = self.rag_index_weights
            )
            # retrieved shape is (B, top-k * len(target_embeddings), D)
            # for second dimension, it will be (our custom_index_dicts has [high, low]):
            # - top-1 low
            # - top-1 high
            # - top-2 low
            # - top-2 high
            # - ...

            # make it a tensor and move to device
            retrieved = torch.tensor(retrieved, dtype = high_emb.dtype, device = high_emb.device)
            batch_size, total_k, dim = retrieved.shape

            # apply dropout first (pair-wise), on the raw retrieved features before projection.
            # Training-only regularisation — inference uses the full retrieved set.
            if self.training and self.rag_pair_drop_rate > 0:
                k = total_k // 2
                # we generate a (B, k) dropout mask, where True means we keep the pair and False means we drop the pair
                pair_mask = torch.rand(batch_size, k, device = retrieved.device) > self.rag_pair_drop_rate
                # we expand it to (B, 2k) by repeating each element twice (for high and low)
                expanded_mask = pair_mask.unsqueeze(2).repeat(1, 1, 2).view(batch_size, total_k)
                # apply the mask to retrieved tensor
                retrieved = retrieved.masked_fill(~expanded_mask.unsqueeze(2), 0.0)

            # Project RAG side embeddings (stored at 512-d) up to high_emb_dim, matching
            # high_emb / low_emb so they can share the cross-attention KV sequence.
            # query_custom_index_dict returns low/high alternating per neighbour
            # (rag_target_embeddings = "side:low_level+side:high_level"):
            #   indices 0,2,4,... = low ; indices 1,3,5,... = high
            projected = torch.empty(
                batch_size, total_k, high_emb.shape[-1],
                dtype = retrieved.dtype, device = retrieved.device,
            )
            projected[:, 0::2] = self.raglow_to_var_proj(retrieved[:, 0::2])
            projected[:, 1::2] = self.raghigh_to_var_proj(retrieved[:, 1::2])
            retrieved = projected

            # CFG alignment: if the EEG batch is doubled (2B) but we only retrieved B
            # rows, expand to 2B with the null (unconditional) half zeroed so it lines
            # up with the zeroed high_emb/low_emb null half.
            if high_emb.shape[0] != batch_size:
                retrieved = torch.cat((retrieved, torch.zeros_like(retrieved)), dim = 0)

            # we prepend high and low (each (xB, 1, D)) to the retrieved tensor
            # making it (xB, top-k * len(target_embeddings) + 2, D)
            retrieved = torch.cat((high_emb.unsqueeze(1), low_emb.unsqueeze(1), retrieved), dim = 1)

            # we add type embeddings to the retrieved tensor
            # type embedding shape is (4, D) for [eeg_high, eeg_low, rag_high, rag_low]
            # we need to construct a (total_k + 2,) index tensor to select the correct type embedding for each retrieved vector
            # the pattern is [eeg_high, eeg_low, rag_low, rag_high, rag_low, rag_high, ...] for total_k + 2 entries
            # (rag pairs are low-first to match the low/high alternating projection order above)
            type_indices = torch.tensor(
                [0, 1] + [3, 2] * (total_k // 2),
                dtype = torch.long,
                device = retrieved.device,
            )
            retrieved = retrieved + self.type_embeddings[type_indices].unsqueeze(0)  # (xB, total_k + 2, D)

            # return our tensor
            return retrieved

        # raise error if ended up here
        raise ValueError(f'Internal error, return_flag not valid ({return_flag})')

    # Helper: eeg_input processor
    def mix_sos_input(self, 
                      high_emb: torch.Tensor, 
                      low_emb: Optional[torch.Tensor]) -> torch.Tensor:
        if self.mode == 'sos-high+low_atten-x_adaln-high+low':

            # Cat last dimension (last dimension might be different)
            # i.e. (2, 1024) + (2, 32) -> (2, 1056)
            return self.concat_proj(torch.cat((high_emb, low_emb), dim = -1))
        
        # use low for SOS input in this mode
        if self.mode == 'sos-low_atten-x_adaln-low':
            return low_emb

        # use low for SOS input in this mode
        if self.mode == 'sos-low_atten-x_adaln-high':
            return low_emb
    
        # For others, just return eeg_emb directly
        return high_emb

    # Adaptive Layer Norm condition vector builder
    def build_adaln_cond(
        self,
        eeg_cond: torch.Tensor,
        high_emb: Optional[torch.Tensor],
        low_emb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        
        if self.mode == 'baseline_sos-high_atten-x_adaln-high':
            return eeg_cond

        if self.mode == 'sos-high_atten-low_adaln-high':
            return eeg_cond

        if self.mode == 'sos-high+low_atten-x_adaln-high+low':
            # mix_sos_input already folded both into eeg_cond; use it directly
            return eeg_cond
        
        if self.mode == 'sos-high_atten-x_adaln-low':
            return self.low_adaln_proj(low_emb)
        
        if self.mode == 'sos-low_atten-x_adaln-low':
            return eeg_cond # use the same (low) as conditioning vector
        
        if self.mode == 'sos-low_atten-x_adaln-high':
            return self.high_adaln_proj(high_emb)
        
        if self.mode == 'sos-high_atten-high/low-SEP_adaln-high':
            return eeg_cond # use the same (high) as conditioning vector
        
        if self.mode == 'sos-high_atten-low_adaln-low':
            return self.low_adaln_proj(low_emb)
        
        if self.mode == 'sos-high_atten-x_adaln-high+ALPHAlow':
            # Add a gated low-level input to the high-level conditioning
            low_contrib = torch.tanh(self.low_adaln_gate) * self.low_adaln_proj(low_emb)
            return eeg_cond + low_contrib
        
        if self.mode.startswith('sos-high_atten-high+low_adaln-low'):
            return self.low_adaln_proj(low_emb)
        
        if self.mode.startswith('sos-high_atten-RAGhigh+low_adaln-low-'):
            return self.low_adaln_proj(low_emb)


# VAREEG: VAE + autoregressive transformer for EEG-to-image generation
class VAREEG(nn.Module):
    def __init__(
        self,
        vae_local: VQVAE,
        depth = 16,
        embed_dim = 1024,
        num_heads = 16,
        mlp_ratio = 4.,
        drop_rate = 0.,
        attn_drop_rate = 0.,
        drop_path_rate = 0.,
        norm_eps = 1e-6,
        shared_aln = False,
        cond_drop_rate = 0.1,
        attn_l2_norm = False,
        patch_nums = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
        flash_if_available = True,
        fused_if_available = True,
        # High/low embedding dimensions (after to_var_proj — both always 1024)
        high_emb_dim: int = 1024,
        low_emb_dim: int = 1024,
        # Experiment configuration (passed straight to ExperimentModule)
        experiment_mode: str = VAR_EEG_EXPERIMENT_MODE,
        cross_attn_num_heads: int = 4,
        low_dropout: float = 0.0,
        high_dropout: float = 0.0,
        cross_attn_drop: float = 0.0,
        use_cross_guidance_per_scale: Optional[List[bool]] = None,
    ):
        super().__init__()

        """
        0. hyperparameters
        """
        assert embed_dim % num_heads == 0
        # Cvae is 'z_channels' in VQVAE
        self.Cvae, self.V = vae_local.Cvae, vae_local.vocab_size
        self.depth, self.C, self.D, self.num_heads = depth, embed_dim, embed_dim, num_heads
        self.experiment_mode = experiment_mode
        
        # drop rate - to drop EEG embeddings
        self.cond_drop_rate = cond_drop_rate
        self.prog_si = -1   # progressive training index (>= 0 to activate)

        # patch_nums: the number of patches for each scale;
        # the total number of tokens L = sum(pn^2 for pn in patch_nums)
        # patch number is the height and weight of each scale's feature map
        self.patch_nums: Tuple[int, ...] = patch_nums
        # Total length of tokens
        self.L = sum(pn ** 2 for pn in self.patch_nums)
        # Length of the first token (of the first scale)
        self.first_l = self.patch_nums[0] ** 2
        # begin_ends: list of (begin, end) indices for each scale's
        # tokens in the concatenated token sequence;
        # used for progressive training
        self.begin_ends: List[Tuple[int, int]] = []
        cur = 0
        for i, pn in enumerate(self.patch_nums):
            self.begin_ends.append((cur, cur + pn ** 2))
            cur += pn ** 2
        # (start_index, end_index) for each scale's tokens in the
        # concatenated token sequence (flattened)
        
        # num_stages_minus_1: the number of stages for progressive
        # training minus 1;
        self.num_stages_minus_1 = len(self.patch_nums) - 1
        # random generator for sampling during autoregressive inference;
        self.rng = torch.Generator(device = 'cuda' if torch.cuda.is_available() else 'cpu')
        
        """
        1. input (word) embedding
        """
        # Quantizer
        quant: VectorQuantizer2 = vae_local.quantize
        # VQVAE all-in-one
        self.vae_proxy: Tuple[VQVAE] = (vae_local,)
        # Just the quantizer
        self.vae_quant_proxy: Tuple[VectorQuantizer2] = (quant,)
        # word embedding: a linear layer to convert the quantized feature map
        # (after flattening and transposing) to the model's token embedding
        # dimension
        self.word_embed = nn.Linear(self.Cvae, self.C)
        
        """
        2. class embedding
        """
        init_std = math.sqrt(1 / self.C / 3)
        self.num_classes = 1654
        # embed_proj maps the SOS input vector (always high_emb_dim = 1024) to C
        # self.embed_proj = nn.Linear(200, self.C)
        self.embed_proj = nn.Linear(high_emb_dim, self.C)
        self.eeg_embed_dim = self.embed_proj.in_features   # kept for compatibility
        self.uniform_prob = torch.full(
            (1, self.num_classes), fill_value = 1.0 / self.num_classes,
            dtype = torch.float32,
            device = 'cuda' if torch.cuda.is_available() else 'cpu',
        )
        # self.class_emb = nn.Embedding(self.num_classes + 1, self.C)
        # nn.init.trunc_normal_(self.class_emb.weight.data, mean=0, std=init_std)
        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean = 0, std = init_std)

        # Set up experiment module and derive guidance configs from it.
        self.experiment_module = ExperimentModule(
            mode = experiment_mode,
            high_emb_dim = high_emb_dim,
            low_emb_dim = low_emb_dim,
            model_embed_dim = self.C,
            cross_attn_num_heads = cross_attn_num_heads,
            cross_attn_drop = cross_attn_drop,
            use_cross_guidance_per_scale = use_cross_guidance_per_scale,
        )
        self.use_cross_atten_guidance: Tuple[bool, ...] = self.experiment_module.resolve_use_cross_guidance(self.patch_nums)
        cross_attn_config = self.experiment_module.get_cross_attn_config()
        print(f'[VAREEG] experiment_mode = {experiment_mode}')
        
        # Dropout applied to high_emb / low_emb before any ExperimentModule call
        self.high_emb_drop = nn.Dropout(high_dropout) if high_dropout > 0.0 else nn.Identity()
        self.low_emb_drop = nn.Dropout(low_dropout) if low_dropout > 0.0 else nn.Identity()

        """
        3. absolute position embedding
        """
        pos_1LC = []
        # For each scale, create a positional embedding of shape (1, pn*pn, C) 
        # and concatenate them to get the final positional embedding of shape (1, L, C)
        # pn*pn is flattened sequence
        for i, pn in enumerate(self.patch_nums):
            pe = torch.empty(1, pn * pn, self.C)
            nn.init.trunc_normal_(pe, mean = 0, std = init_std)
            pos_1LC.append(pe)
        pos_1LC = torch.cat(pos_1LC, dim = 1)     # 1, L, C
        assert tuple(pos_1LC.shape) == (1, self.L, self.C)
        self.pos_1LC = nn.Parameter(pos_1LC)
        # level embedding (similar to GPT's segment embedding, used to distinguish different levels of token pyramid)
        # Each scale has its own level of embedding
        self.lvl_embed = nn.Embedding(len(self.patch_nums), self.C)
        nn.init.trunc_normal_(self.lvl_embed.weight.data, mean = 0, std = init_std)

        """
        4. backbone blocks
        """
        # shared adaptive layer norm for conditioning on EEG embeddings; 
        # if shared_aln is False, each block will have its own AdaLN
        self.shared_ada_lin = (
            nn.Sequential(nn.SiLU(inplace = False), SharedAdaLin(self.D, 6 * self.C))
            if shared_aln else nn.Identity()
        )
        # norm_layer for AdaLN; partial to fix the eps value
        norm_layer = partial(nn.LayerNorm, eps = norm_eps)
        # drop path rates for each block; used for stochastic depth; linearly increasing from 0 to drop_path_rate
        self.drop_path_rate = drop_path_rate
        # create blocks; each block has self-attention + FFN and optional cross-guidance attention
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule (linearly increasing)
        self.blocks = nn.ModuleList([
            AdaLNEnhancedAttn(
                cond_dim = self.D, shared_aln = shared_aln,
                block_idx = block_idx, embed_dim = self.C, norm_layer = norm_layer,
                num_heads = num_heads, mlp_ratio = mlp_ratio,
                drop = drop_rate, attn_drop = attn_drop_rate,
                drop_path = dpr[block_idx],
                last_drop_p = 0 if block_idx == 0 else dpr[block_idx - 1],
                attn_l2_norm = attn_l2_norm,
                flash_if_available = flash_if_available,
                fused_if_available = fused_if_available,
                cross_attn_config = cross_attn_config,
            )
            for block_idx in range(depth) # model depth for VAR (i.e. d16)
        ])
        
        fused_flags = [b.fused_add_norm_fn is not None for b in self.blocks]
        self.using_fused_add_norm_fn = any(fused_flags)
        print(
            f'\n[VAREEG constructor]  flash={flash_if_available} '
            f'({sum(b.attn.using_flash for b in self.blocks)}/{depth}), '
            f'fused_add_ln={sum(fused_flags)}/{depth}\n'
            f'  embed_dim={embed_dim}, num_heads={num_heads}, depth={depth}, '
            f'high_emb_dim={high_emb_dim}, low_emb_dim={low_emb_dim}',
            end = '\n\n', flush = True,
        )
        
        """
        5. attention mask used in training (for masking out the future)
           it won't be used in inference, since kv cache is enabled
        """
        d: torch.Tensor = torch.cat([torch.full((pn * pn,), i) for i, pn in enumerate(self.patch_nums)]).view(1, self.L, 1)
        dT = d.transpose(1, 2)    # dT: 11L
        lvl_1L = dT[:, 0].contiguous()
        self.register_buffer('lvl_1L', lvl_1L)
        attn_bias_for_masking = torch.where(d >= dT, 0., -torch.inf).reshape(1, 1, self.L, self.L)
        self.register_buffer('attn_bias_for_masking', attn_bias_for_masking.contiguous())
        
        """
        6. classifier head
           This head is used to convert the output of the last block to the logits for each token;
           it consists of an AdaLN and a Linear layer
        """
        self.head_nm = AdaLNBeforeHead(self.C, self.D, norm_layer = norm_layer)
        self.head = nn.Linear(self.C, self.V)
    
    def get_logits(self, h_or_h_and_residual: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], cond_BD: Optional[torch.Tensor]):
        if not isinstance(h_or_h_and_residual, torch.Tensor):
            h, resi = h_or_h_and_residual   # fused_add_norm must be used
            h = resi + self.blocks[-1].drop_path(h)
        else:                               # fused_add_norm is not used
            h = h_or_h_and_residual
        return self.head(self.head_nm(h.float(), cond_BD).float()).float()

    
    @torch.no_grad()
    def autoregressive_infer_cfg(
        self,
        B: int,
        high_emb: torch.Tensor,
        low_emb: Optional[torch.Tensor] = None,
        g_seed: Optional[int] = None,
        cfg: float = 1.5,
        top_k: int = 0,
        top_p: float = 0.0,
        more_smooth: bool = False,
        identity: Optional[List[Tuple[Any, ...]]] = None,
    ) -> torch.Tensor:   # returns reconstructed image (B, 3, H, W) in [0, 1]
        """
        Autoregressive image generation with classifier-free guidance.

        Args:
            B: batch size
            high_emb: high-level EEG embedding (B, high_emb_dim) — already projected by high_to_var_proj
            low_emb: low-level EEG embedding (B, low_emb_dim) — already projected by low_to_var_proj; may be None for baseline mode
            g_seed: random seed for sampling
            cfg: classifier-free guidance scale
            top_k / top_p: sampling parameters
            more_smooth: use gumbel softmax instead of argmax (visualization only)
            identity: optional list of per-sample trial-identity tuples
                      (subject_id, object_index, image_index, repetition_index, split)
                      from EEGImageReconDataset

        Returns:
            images (B, 3, H, W) in [0, 1]
        """
        if g_seed is None:
            rng = None
        else:
            self.rng.manual_seed(g_seed)
            rng = self.rng

        # Apply per-element dropout (no-op in eval mode)
        high_emb = self.high_emb_drop(high_emb)
        if low_emb is not None:
            low_emb = self.low_emb_drop(low_emb)

        # Mix SOS input (mode-dependent: baseline uses high_emb, concat mode mixes both)
        sos_input = self.experiment_module.mix_sos_input(high_emb, low_emb)
        # Duplicate for CFG null branch (zeros = unconditional)
        eeg_cond = self.embed_proj(torch.cat((sos_input, torch.full_like(sos_input, fill_value = 0)), dim = 0))  # (2B, C)
        sos = eeg_cond

        # Duplicate guidance tensors for CFG
        if high_emb is not None and high_emb.shape[0] == B:
            high_emb_cfg = torch.cat((high_emb, torch.zeros_like(high_emb)), dim = 0)
        else:
            high_emb_cfg = high_emb
        if low_emb is not None and low_emb.shape[0] == B:
            low_emb_cfg = torch.cat((low_emb, torch.zeros_like(low_emb)), dim = 0)
        else:
            low_emb_cfg = low_emb

        cond_BD = self.experiment_module.build_adaln_cond(
            eeg_cond = eeg_cond,
            high_emb = high_emb_cfg,
            low_emb = low_emb_cfg,
        )
        
        # initial token map for the first stage: SOS token + positional embedding + level embedding
        lvl_pos = self.lvl_embed(self.lvl_1L) + self.pos_1LC
        next_token_map: torch.Tensor = (
            sos.unsqueeze(1).expand(2 * B, self.first_l, -1)
            + self.pos_start.expand(2 * B, self.first_l, -1)
            + lvl_pos[:, :self.first_l]
        )

        cur_L = 0
        f_hat = sos.new_zeros(B, self.Cvae, self.patch_nums[-1], self.patch_nums[-1])

        for b in self.blocks:
            b.attn.kv_caching(True)

        for si, pn in enumerate(self.patch_nums):   # si: i-th segment
            ratio = si / self.num_stages_minus_1 if self.num_stages_minus_1 > 0 else 1.0
            # last_L = cur_L
            cur_L += pn * pn
            # assert self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].sum() == 0, f'AR with {(self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L] != 0).sum()} / {self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].numel()} mask item'
            cond_BD_or_gss = self.shared_ada_lin(cond_BD)
            x = next_token_map
            stage_cross_guidance = None
            if self.use_cross_atten_guidance[si]:
                stage_cross_guidance = self.experiment_module.select_cross_guidance(
                    block_id = si,
                    high_emb = high_emb_cfg,
                    low_emb = low_emb_cfg,
                    identity = identity,
                )
            AdaLNSelfAttn.forward
            for b in self.blocks:
                # Passing None falls back to the original self-attention-only flow.
                x = b(x = x, cond_BD = cond_BD_or_gss, attn_bias = None, cross_guidance = stage_cross_guidance)
            logits_BlV = self.get_logits(x, cond_BD) # shape (2B, L, V)
            
            t = cfg * ratio
            logits_BlV = (1 + t) * logits_BlV[:B] - t * logits_BlV[B:]
            
            if torch.isnan(logits_BlV).any() or torch.isinf(logits_BlV).any():
                print("Warning: Found NaN or inf in logits")
            idx_Bl = sample_with_top_k_top_p_(logits_BlV, rng = rng, top_k = top_k, top_p = top_p, num_samples = 1)[:, :, 0]
            if not more_smooth: # this is the default case
                h_BChw = self.vae_quant_proxy[0].embedding(idx_Bl)   # B, l, Cvae
            else:   # not used when evaluating FID/IS/Precision/Recall
                gum_t = max(0.27 * (1 - ratio * 0.95), 0.005)   # refer to mask-git
                h_BChw = gumbel_softmax_with_rng(logits_BlV.mul(1 + ratio), tau = gum_t, hard = False, dim = -1, rng = rng) @ self.vae_quant_proxy[0].embedding.weight.unsqueeze(0)
            
            h_BChw = h_BChw.transpose_(1, 2).reshape(B, self.Cvae, pn, pn)
            f_hat, next_token_map = self.vae_quant_proxy[0].get_next_autoregressive_input(si, len(self.patch_nums), f_hat, h_BChw)
            if si != self.num_stages_minus_1:   # prepare for next stage
                next_token_map = next_token_map.view(B, self.Cvae, -1).transpose(1, 2)
                next_token_map = self.word_embed(next_token_map) + lvl_pos[:, cur_L:cur_L + self.patch_nums[si + 1] ** 2]
                next_token_map = next_token_map.repeat(2, 1, 1)   # double the batch sizes due to CFG

            # im_output = self.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)
            # all_outputs.append(im_output)
        for b in self.blocks:
            b.attn.kv_caching(False)
        return self.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)   # de-normalize, from [-1, 1] to [0, 1]
    
    def forward(
        self,
        x_BLCv_wo_first_l: torch.Tensor,
        high_emb: torch.Tensor,
        low_emb: Optional[torch.Tensor] = None,
        identity: Optional[List[Tuple[Any, ...]]] = None,
    ) -> torch.Tensor:  # returns logits_BLV
        """
        Teacher-forcing forward pass.

        Args:
            x_BLCv_wo_first_l: quantized token input (B, L-first_l, Cvae)
            high_emb: high-level EEG embedding (B, high_emb_dim)
            low_emb: low-level EEG embedding (B, low_emb_dim); None for baseline mode
            identity: optional list of per-sample trial-identity tuples
                      (subject_id, object_index, image_index, repetition_index, split)
                      from EEGImageReconDataset

        Returns:
            logits_BLV (B, L, vocab_size)
        """
        # Determine the current stage of progressive training
        bg, ed = self.begin_ends[self.prog_si] if self.prog_si >= 0 else (0, self.L)
        B = x_BLCv_wo_first_l.shape[0]
        with torch.amp.autocast(enabled = False, device_type = 'cuda'):
            # Apply classifier-free guidance dropout (zeros out the whole embedding)
            dropout_mask = (torch.rand(B, 1, device = high_emb.device) < self.cond_drop_rate).expand_as(high_emb)
            high_emb = torch.where(dropout_mask, torch.zeros_like(high_emb), high_emb)
            if low_emb is not None:
                dropout_mask_low = (torch.rand(B, 1, device = low_emb.device) < self.cond_drop_rate).expand_as(low_emb)
                low_emb = torch.where(dropout_mask_low, torch.zeros_like(low_emb), low_emb)
            # Apply per-element dropout to both embeddings before any ExperimentModule call
            high_emb = self.high_emb_drop(high_emb)
            if low_emb is not None:
                low_emb = self.low_emb_drop(low_emb)
            sos_input = self.experiment_module.mix_sos_input(high_emb, low_emb)
            # Project EEG embeddings to model dimension
            eeg_cond = self.embed_proj(sos_input)   # (B, C)
            # sos = cond_BD = eeg_emb
            # Create initial tokens by combining projected embeddings and positional embeddings
            sos = eeg_cond.unsqueeze(1).expand(B, self.first_l, -1) + self.pos_start.expand(B, self.first_l, -1)

            # Concatenate initial tokens with teacher forcing input if not in first stage
            if self.prog_si == 0:
                x_BLC = sos
            else:
                x_BLC = torch.cat((sos, self.word_embed(x_BLCv_wo_first_l.float())), dim = 1)
            # Add level and positional embeddings to tokens
            x_BLC += self.lvl_embed(self.lvl_1L[:, :ed].expand(B, -1)) + self.pos_1LC[:, :ed]

        # Prepare attention bias for autoregressive masking
        attn_bias = self.attn_bias_for_masking[:, :, :ed, :ed]

        # Get conditioning for adaptive layer normalization (experiment-dependent)
        cond_BD = self.experiment_module.build_adaln_cond(
            eeg_cond = eeg_cond,
            high_emb = high_emb,
            low_emb = low_emb,
        )
        cond_BD_or_gss = self.shared_ada_lin(cond_BD)

        stage_idx = self.prog_si if self.prog_si >= 0 else self.num_stages_minus_1
        stage_cross_guidance = None
        if self.use_cross_atten_guidance[stage_idx]:
            stage_cross_guidance = self.experiment_module.select_cross_guidance(
                block_id = stage_idx,
                high_emb = high_emb,
                low_emb = low_emb,
                identity = identity,
            )
        
        # Ensure tensors are in the correct data type for mixed precision training
        # hack: get the dtype if mixed precision is used
        temp = x_BLC.new_ones(8, 8)
        main_type = torch.matmul(temp, temp).dtype
        
        x_BLC = x_BLC.to(dtype = main_type)
        cond_BD_or_gss = cond_BD_or_gss.to(dtype = main_type)
        attn_bias = attn_bias.to(dtype = main_type)

        # move cross_guidance to the same dtype as the rest of the model if it's not None
        if stage_cross_guidance is not None:
            stage_cross_guidance = stage_cross_guidance.to(dtype = main_type)
        
        # Process tokens through self-attention blocks
        AdaLNSelfAttn.forward
        for i, b in enumerate(self.blocks):
            # Passing None falls back to the original self-attention-only flow.
            x_BLC = b(x = x_BLC, cond_BD = cond_BD_or_gss, attn_bias = attn_bias, cross_guidance = stage_cross_guidance)
        # Convert final tokens to logits
        x_BLC = self.get_logits(x_BLC.float(), cond_BD)
        
        # Debugging code to ensure gradients flow through word_embed
        if self.prog_si == 0:
            if isinstance(self.word_embed, nn.Linear):
                x_BLC[0, 0, 0] += self.word_embed.weight[0, 0] * 0 + self.word_embed.bias[0] * 0
            else:
                s = sum(p.view(-1)[0] * 0 for p in self.word_embed.parameters() if p.requires_grad)
                x_BLC[0, 0, 0] += s
        return x_BLC    # logits BLV, V is vocab_size

    # Added a overridden utility function for checkpoint loading
    def load_state_dict(self, state_dict, strict = True):
        incompatible = super().load_state_dict(state_dict, strict = False)
        missing = incompatible.missing_keys
        unexpected = incompatible.unexpected_keys
        if strict and (missing or unexpected):
            raise RuntimeError(
                f'Error loading state_dict for {type(self).__name__}: '
                f'missing={missing}, unexpected={unexpected}'
            )
        if missing:
            print(f'[VAREEG] load_state_dict missing keys: {missing}')
        if unexpected:
            print(f'[VAREEG] load_state_dict unexpected keys: {unexpected}')
        return incompatible
    
    def init_weights(self, init_adaln = 0.5, init_adaln_gamma = 1e-5, init_head = 0.02, init_std = 0.02, conv_std_or_gain = 0.02):
        if init_std < 0:
            init_std = (1 / self.C / 3) ** 0.5
        print(f'[init_weights] {type(self).__name__} with {init_std=:g}')
        for m in self.modules():
            with_weight = hasattr(m, 'weight') and m.weight is not None
            with_bias = hasattr(m, 'bias') and m.bias is not None
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight.data, std = init_std)
                if with_bias:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight.data, std = init_std)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if with_weight:
                    m.weight.data.fill_(1.)
                if with_bias:
                    m.bias.data.zero_()
            # conv: VAR has no conv, only VQVAE has conv
            elif isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                if conv_std_or_gain > 0:
                    nn.init.trunc_normal_(m.weight.data, std = conv_std_or_gain)
                else:
                    nn.init.xavier_normal_(m.weight.data, gain = -conv_std_or_gain)
                if with_bias:
                    m.bias.data.zero_()

        if init_head >= 0:
            if isinstance(self.head, nn.Linear):
                self.head.weight.data.mul_(init_head)
                self.head.bias.data.zero_()
            elif isinstance(self.head, nn.Sequential):
                self.head[-1].weight.data.mul_(init_head)
                self.head[-1].bias.data.zero_()
        
        if isinstance(self.head_nm, AdaLNBeforeHead):
            self.head_nm.ada_lin[-1].weight.data.mul_(init_adaln)
            if hasattr(self.head_nm.ada_lin[-1], 'bias') and self.head_nm.ada_lin[-1].bias is not None:
                self.head_nm.ada_lin[-1].bias.data.zero_()
        
        depth = len(self.blocks)
        for block_idx, sab in enumerate(self.blocks):
            sab: AdaLNSelfAttn
            sab.attn.proj.weight.data.div_(math.sqrt(2 * depth))
            sab.ffn.fc2.weight.data.div_(math.sqrt(2 * depth))
            if hasattr(sab.ffn, 'fcg') and sab.ffn.fcg is not None:
                nn.init.ones_(sab.ffn.fcg.bias)
                nn.init.trunc_normal_(sab.ffn.fcg.weight, std = 1e-5)
            if hasattr(sab, 'ada_lin'):
                sab.ada_lin[-1].weight.data[2 * self.C:].mul_(init_adaln)
                sab.ada_lin[-1].weight.data[:2 * self.C].mul_(init_adaln_gamma)
                if hasattr(sab.ada_lin[-1], 'bias') and sab.ada_lin[-1].bias is not None:
                    sab.ada_lin[-1].bias.data.zero_()
            elif hasattr(sab, 'ada_gss'):
                sab.ada_gss.data[:, :, 2:].mul_(init_adaln)
                sab.ada_gss.data[:, :, :2].mul_(init_adaln_gamma)
    
    def extra_repr(self):
        return f'drop_path_rate={self.drop_path_rate:g}'


if __name__ == '__main__':

    # Export cache directories
    import os
    os.environ['HF_HOME'] = "./cache/huggingface"
    os.environ['TRANSFORMERS_CACHE'] = "./cache/huggingface/transformers"
    os.environ['TORCH_HOME'] = "./cache/torch"

    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B = 2
    patch_nums = (1, 2)

    vae = VQVAE(
        vocab_size = 256, z_channels = 16, ch = 64,
        test_mode = True, share_quant_resi = 4, v_patch_nums = patch_nums,
    ).to(device)

    HIGH_DIM = 1024   # after high_to_var_proj
    LOW_DIM = 1024    # after low_to_var_proj

    img = torch.randn(B, 3, 32, 32, device = device)
    with torch.no_grad():
        gt_idx_Bl = vae.img_to_idxBl(img)
        x_BLCv = vae.quantize.idxBl_to_var_input(gt_idx_Bl)

    def run_test(mode: str):
        print(f'\n[TEST] ===== experiment_mode = {mode} =====')
        var = VAREEG(
            vae_local = vae,
            depth = 2,
            embed_dim = 64,
            num_heads = 4,
            patch_nums = patch_nums,
            flash_if_available = False,
            fused_if_available = False,
            high_emb_dim = HIGH_DIM,
            low_emb_dim = LOW_DIM,
            experiment_mode = mode,
        ).to(device)
        var.train()

        high_emb = torch.randn(B, HIGH_DIM, device = device, requires_grad = True)
        low_emb = torch.randn(B, LOW_DIM, device = device, requires_grad = True)
        logits = var.forward(x_BLCv, high_emb, low_emb)
        print('forward logits shape:', tuple(logits.shape))
        assert logits.shape == (B, sum(pn * pn for pn in patch_nums), vae.vocab_size)
        loss = logits.mean()
        loss.backward()
        print(f'  high_emb.grad: {"YES" if high_emb.grad is not None else "NO"}')
        print(f'  low_emb.grad:  {"YES" if low_emb.grad is not None else "NO"}')

        var.eval()
        with torch.no_grad():
            gen = var.autoregressive_infer_cfg(
                B = 1,
                high_emb = torch.randn(1, HIGH_DIM, device = device),
                low_emb = torch.randn(1, LOW_DIM, device = device),
                cfg = 1.0, top_k = 0, top_p = 0.0,
            )
        print(f'  autoregressive output shape: {tuple(gen.shape)}')

    for m in VALID_VAR_EEG_EXPERIMENT_MODES:
        run_test(m)
