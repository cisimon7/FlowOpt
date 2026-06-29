import sys
import jax
import numpy as np
from math import prod
import equinox as eqx
import jax.numpy as jnp
from einops import rearrange, repeat
from jaxtyping import Float, Array
from typing import Callable, Optional, Tuple, Union
from jaxtyping import Array, Bool, Float, PRNGKeyArray


class CondMultiAgents(eqx.Module):
    layers1: list
    # layers2: list
    def __init__(self, num_agents=16, patch_size=(1, 1), emb_dim=32*6, dropout=0.1, key=None):

        num_patches = (num_agents // patch_size[0]) * (2 // patch_size[1])
        
        self.layers1 = [
            # eqx.nn.Lambda(lambda x: jax.lax.collapse(x, start_dimension=-2)),
            # eqx.nn.Conv1d(NUM_AGENTS, emb_dim, kernel_size=4, key=key),
            # eqx.nn.Dropout(dropout),
            # eqx.nn.Lambda(lambda x: jax.lax.collapse(x, start_dimension=-2)),

            eqx.nn.Lambda(lambda x: jax.lax.collapse(x, start_dimension=-2)),
            eqx.nn.ConvTranspose1d(num_agents, emb_dim*2, kernel_size=10*2, key=key),
            eqx.nn.Lambda(lambda x: jax.nn.leaky_relu(x)),
            eqx.nn.ConvTranspose1d(emb_dim*2, emb_dim, kernel_size=10*2, key=key),
            eqx.nn.AdaptiveAvgPool1d(num_patches)
        ]
        # self.layers2 = [
        #     eqx.nn.Conv2d(50, emb_dim, kernel_size=(1, 2), key=key),
        #     eqx.nn.Lambda(lambda x: jax.nn.leaky_relu(x)),
        #     eqx.nn.Dropout(dropout),
        #     eqx.nn.Conv2d(emb_dim, emb_dim, kernel_size=1, key=key),
        #     eqx.nn.Lambda(lambda x: jnp.transpose(jax.lax.collapse(x, start_dimension=-2), axes=(1, 0))),
        # ]

    def __call__(self, cond, key=None, inference=True) -> jnp.ndarray:
        cond1 = cond
        # cond2 = jnp.transpose(
        #     jax.vmap(circumscribe, in_axes=(None, 0))(0.5, cond2[..., 0]), 
        #     axes=(1, 0, 2)
        # )

        for layer in self.layers1:
            if isinstance(layer, eqx.nn.Dropout):
                cond1 = layer(cond1, key=key, inference=inference)
            else:
                cond1 = layer(cond1)

        # for layer in self.layers2:
        #     if isinstance(layer, eqx.nn.Dropout):
        #         cond2 = layer(cond2, key=key, inference=inference)
        #     else:
        #         cond2 = layer(cond2)
            
        return cond1.mT, 0
     

class PatchEmbed(eqx.Module):
    proj: eqx.nn.Conv2d
    
    def __init__(self, patch_size=16, channels=3, embed_dim=768, bias=True, *, key):
        key1, key2, key3 = jax.random.split(key, 3)
        self.proj = eqx.nn.Conv2d(
            channels, embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size, 
            use_bias=bias,
            key=key1
        )

        self.proj = eqx.tree_at(
            where=lambda conv: conv.weight, 
            pytree=self.proj, 
            replace=jax.nn.initializers.xavier_uniform()(
                key2, self.proj.weight.shape, self.proj.weight.dtype
            )
        )

        if bias:
            self.proj = eqx.tree_at(
                where=lambda conv: conv.bias, 
                pytree=self.proj, 
                replace=jax.nn.initializers.xavier_uniform()(
                    key3, self.proj.bias.shape, self.proj.weight.dtype
                )
            )
    
    def __call__(self, x):
        return rearrange(self.proj(x), 'c h w -> (h w) c')
    

class Modulation(eqx.Module):
    proj: eqx.nn.Sequential
    n: int = eqx.field(static=True)
    
    def __init__(self, dim, n, *, key):
        self.n = n
        key1, key2, key3 = jax.random.split(key, 3)
        self.proj = eqx.nn.Sequential([
            jax.nn.silu,
            eqx.nn.Linear(dim, n * dim, use_bias=True, key=key1)
        ])

        initializer = jax.nn.initializers.constant(0)
        self.proj = eqx.tree_at(
            where=lambda linear: (linear.weight, linear.bias),
            pytree=self.proj[-1],
            replace=(
                initializer(
                    key2, self.proj[-1].weight.shape, self.proj[-1].weight.dtype
                ),
                initializer(
                    key3, self.proj[-1].bias.shape, self.proj[-1].bias.dtype
                )
            )
        )
    
    def __call__(self, y):
        projected = self.proj(y)
        return [jnp.expand_dims(m, axis=-2) for m in jnp.split(projected, self.n)]
    

class ModulatedLayerNorm(eqx.Module):
    norm: eqx.nn.LayerNorm
    modulation: Modulation
    
    def __init__(self, dim, *, key, **ln_kwargs):
        self.norm = eqx.nn.LayerNorm(dim, **ln_kwargs)
        self.modulation = Modulation(dim, 2, key=key)
    
    def __call__(self, x, y):
        scale, shift = self.modulation(y)
        return jax.vmap(self.norm)(x) * (1 + scale) + shift
    

class DiTBlock(eqx.Module):
    norm1: ModulatedLayerNorm
    attn: eqx.nn.MultiheadAttention
    norm2: ModulatedLayerNorm
    mlp: eqx.nn.Sequential
    scale_modulation: Modulation
    
    def __init__(self, head_dim, num_heads, mlp_ratio=4.0, *, key):
        dim = head_dim * num_heads
        mlp_hidden_dim = int(dim * mlp_ratio)
        
        key1, key2, key3, key4, key5, key6 = jax.random.split(key, 6)
        
        self.norm1 = ModulatedLayerNorm(dim, key=key1, use_weight=False, use_bias=False, eps=1e-6)
        self.attn = eqx.nn.MultiheadAttention(
            num_heads=num_heads,
            query_size=dim,
            key_size=dim,
            value_size=dim,
            use_query_bias=True,
            use_key_bias=True,
            use_value_bias=True,
            output_size=dim,
            key=key2
        )
        self.norm2 = ModulatedLayerNorm(dim, key=key3, eps=1e-6)
        
        self.mlp = eqx.nn.Sequential([
            eqx.nn.Linear(dim, mlp_hidden_dim, key=key4),
            eqx.nn.Lambda(lambda x: jax.nn.gelu(x)),
            eqx.nn.Linear(mlp_hidden_dim, dim, key=key5)
        ])
        
        self.scale_modulation = Modulation(dim, 2, key=key6)
    
    def __call__(self, x, y, inference=True):
        gate_msa, gate_mlp = self.scale_modulation(y)
        attn_x = self.norm1(x, y)
        x = x + gate_msa * self.attn(attn_x, attn_x, attn_x, inference=inference)
        x = x + gate_mlp * jax.vmap(self.mlp)(self.norm2(x, y))
        return x
    

def get_sigma_embeds(
    sigma: float,
    log_scale: bool = True,
    scaling_factor: Float = 0.5,
) -> jnp.ndarray:
    """Convert sigma values to sinusoidal embeddings.
    
    Args:
        sigma: scalar
        scaling_factor: Scaling factor for sigma values
        log_scale: Whether to apply log scaling to sigma values
        
    Returns:
        Array of shape (B, 2) containing sinusoidal embeddings
    """

    # Apply log scaling if needed
    if log_scale:
        sigma = jnp.log(sigma)
    
    # Scale and compute sinusoidal embeddings
    s = sigma * scaling_factor
    return jnp.stack([jnp.sin(s), jnp.cos(s)], axis=-1)


class SigmaEmbedderSinCos(eqx.Module):
    scaling_factor: float = eqx.field(static=True)
    log_scale: bool = eqx.field(static=True)
    mlp: eqx.nn.Sequential
    
    def __init__(self, hidden_size: int, scaling_factor: float = 0.5, log_scale: bool = False, *, key):
        self.scaling_factor = scaling_factor
        self.log_scale = log_scale
        
        # Split the key for MLP initialization
        key1, key2 = jax.random.split(key)
        
        self.mlp = eqx.nn.Sequential([
            eqx.nn.Linear(2, hidden_size, use_bias=True, key=key1),
            eqx.nn.Lambda(lambda x: jax.nn.silu(x)),
            eqx.nn.Linear(hidden_size, hidden_size, use_bias=True, key=key2)
        ])
    
    def __call__(self, sigma: jnp.ndarray) -> jnp.ndarray:
        sig_embed = get_sigma_embeds(sigma, self.log_scale, self.scaling_factor)
        return self.mlp(sig_embed)  
    

def get_pos_embed(in_dim, patch_size, dim, N=10_000):
    n = (np.asarray(in_dim) // np.asarray(patch_size)).astype(np.int32)
    assert dim % 4 == 0, 'Embedding dimension must be multiple of 4!'
    omega = 1/N**jnp.linspace(0, 1, dim // 4, endpoint=False)
    freqs = jnp.outer(jnp.arange(n[0]), omega)
    embeds = repeat(jnp.stack([jnp.sin(freqs), jnp.cos(freqs)]),
                   ' b n d -> b n k d', k=n[1])
    # print(freqs.shape, omega.shape, jnp.stack([jnp.sin(freqs), jnp.cos(freqs)]).shape, embeds.shape)
    embeds_2d = jnp.concatenate([
        rearrange(embeds, 'b n k d -> (k n) (b d)'),
        rearrange(embeds, 'b n k d -> (n k) (b d)'),
    ], axis=1)

    return embeds_2d  # [1, n*n, dim]
    

class DiT(eqx.Module):
    in_dim: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    channels: int = eqx.field(static=True)
    pos_embed: jnp.ndarray  # [1, n*n, dim]
    x_embed: PatchEmbed
    sig_embed: SigmaEmbedderSinCos
    cond_embed: Optional[eqx.nn.Linear]
    blocks: list[DiTBlock]
    final_norm: ModulatedLayerNorm
    final_linear: eqx.nn.Linear
    cross_attn: eqx.Module
    
    def __init__(self, in_dim=32, channels=3, patch_size=2, depth=12,
                 head_dim=64, num_heads=6, mlp_ratio=4.0,
                 sig_embed=None, cond_embed=None, *, key):
        self.in_dim = in_dim
        self.channels = channels
        self.patch_size = patch_size
        
        dim = head_dim * num_heads
        
        # Positional embedding (fixed)
        self.pos_embed = get_pos_embed(in_dim, patch_size, dim)
        
        key, subkey = jax.random.split(key, 2)
        self.cross_attn = eqx.nn.MultiheadAttention(num_heads, dim, key=subkey)
        
        # Initialize layers
        keys = jax.random.split(key, 6 + depth)
        
        self.x_embed = PatchEmbed(patch_size, channels, dim, bias=True, key=keys[0])
        self.sig_embed = sig_embed or SigmaEmbedderSinCos(dim, key=keys[1])
        self.cond_embed = cond_embed
        
        # Create transformer blocks
        self.blocks = [DiTBlock(head_dim, num_heads, mlp_ratio, key=k) 
                      for k in keys[2:2+depth]]
        
        self.final_norm = ModulatedLayerNorm(dim, eps=1e-6, key=keys[-2])
        self.final_linear = eqx.nn.Linear(dim, prod(patch_size) * channels, key=keys[-1])
        
        # Initialize weights
        # self._init_weights()
    
    # def _init_weights(self):
    #     # Initialize final linear layer to zero
    #     final_w = jnp.zeros_like(self.final_linear.weight)
    #     final_b = jnp.zeros_like(self.final_linear.bias)
    #     self.final_linear = eqx.tree_at(
    #         lambda m: (m.weight, m.bias),
    #         self.final_linear,
    #         (final_w, final_b)
    #     )
    
    def unpatchify(self, x):
        patches = (np.asarray(self.in_dim) // np.asarray(self.patch_size)).astype(np.int32)
        # patches = np.asarray(self.in_dim) // self.patch_size
        return rearrange(x, '(ph pw) (psh psw c) -> c (ph psh) (pw psw)',
                         ph=patches[0], pw=patches[1],
                         psh=self.patch_size[0], psw=self.patch_size[1])
    
    def __call__(self, x, sigma, cond=None, key: Optional[PRNGKeyArray] = None, inference: Bool = True):
        # x: (C, H, W), sigma: (,) or scalar, cond: Optional[(*)]
        x = self.x_embed(x) + jax.lax.stop_gradient(self.pos_embed)
        
        # Handle different sigma shapes
        # if sigma.ndim == 0:
        #     sigma = jnp.full((x.shape[0],), sigma)
        # elif sigma.ndim > 1:
        #     sigma = sigma.squeeze()
        
        y = self.sig_embed(sigma)
        
        if self.cond_embed is not None:
            key, subkey = jax.random.split(key, 2)
            cond0, cond1 = self.cond_embed(cond, subkey, inference)
            # y += cond1
            x += cond0
            # y += jnp.sum(cond2, axis=0)
            # key, subkey = jax.random.split(key, 2)
            # x = self.cross_attn(x, cond2, cond2, key=subkey, inference=inference)
        
        # # Apply transformer blocks
        for block in self.blocks:
            # x = block(x, y)
            x = block(x, y, inference=inference)
        
        x = jax.vmap(self.final_linear)(self.final_norm(x, y))
        return self.unpatchify(x)


if __name__ == "__main__":
    key = jax.random.PRNGKey(000)
    key1, key2, key3, key4, key5, key6, key7 = jax.random.split(key, 7)

    patcher = PatchEmbed(patch_size=(16//4, 2), channels=11, embed_dim=64, key=key1)
    patches = patcher(np.random.randn(11, 16, 2))
    print(patches.shape)

    # modulator = Modulation(16, 2, key=key2)
    # mod = modulator(np.random.randn(16))
    # print([m.shape for m in mod])
    
    # modulator_norm = ModulatedLayerNorm(16, key=key3)
    # mod = modulator_norm(np.random.randn(16).astype(np.float32), np.random.randn(16).astype(np.float32))
    # print(mod.shape)

    # block = DiTBlock(8, 2, key=key4)
    # out = block(np.random.randn(4, 16).astype(np.float32), np.random.randn(16).astype(np.float32))
    # print(out.shape)

    # print(get_pos_embed((11, 2), (11//4, 2), 64).shape)

    # embedder = SigmaEmbedderSinCos(16, key=key5)
    # print(embedder(np.random.randn(1)[0]).shape)

    # dit = DiT(key=key6)    
    # dit_out = dit(np.random.randn(3, 32, 32), np.random.randn(1)[0])
    # print(dit_out.shape)

    # CondEmbedderLabel(32*6, 10, 0.1, key=key7)

    # print(
    #     np.array([16, 2]) // np.array([11/4, 2]),
    #     np.array([28, 28]) // np.array([4, 4])
    # )
