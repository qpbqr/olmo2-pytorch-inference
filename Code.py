import torch
import time
import math

torch.set_grad_enabled(False)

def load_olmo2(device='cpu'):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Olmo2Config
    from transformers.models.olmo2.modeling_olmo2 import Olmo2RotaryEmbedding
    repo_id = "allenai/OLMo-2-0425-1B-Instruct"
    state_dict_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
    state_dict = load_file(state_dict_path, device=device)
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    config = Olmo2Config.from_pretrained(repo_id)
    rot_emb = Olmo2RotaryEmbedding(config)
    (rope_cos_precomputed, rope_sin_precomputed) = rot_emb(torch.zeros(0,dtype=config.torch_dtype,device=device),torch.arange(config.max_position_embeddings,device=device)[None,:])
    rope_cos_precomputed = rope_cos_precomputed.squeeze(0).to(config.torch_dtype)
    rope_sin_precomputed = rope_sin_precomputed.squeeze(0).to(config.torch_dtype)
    head_size = config.hidden_size // config.num_attention_heads
    rope_precomputed = torch.zeros(config.max_position_embeddings, head_size//2, 2, 2, dtype=config.torch_dtype, device=device)
    rope_precomputed[:,:,0,0] = rope_cos_precomputed.view(config.max_position_embeddings, 2, head_size//2)[:,0,:]
    rope_precomputed[:,:,1,0] = -rope_sin_precomputed.view(config.max_position_embeddings, 2, head_size//2)[:,0,:]
    rope_precomputed[:,:,1,1] = rope_cos_precomputed.view(config.max_position_embeddings, 2, head_size//2)[:,1,:]
    rope_precomputed[:,:,0,1] = rope_sin_precomputed.view(config.max_position_embeddings, 2, head_size//2)[:,1,:]
    return (state_dict, tokenizer, config, rope_precomputed)

class BumpAllocatorScope:
    def __init__(self, alloc):
        self.alloc = alloc

    def __enter__(self):
        self.bytes_allocated = self.alloc.bytes_allocated

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.alloc.bytes_allocated = self.bytes_allocated

class BumpAllocator:
    def __init__(self, total_bytes):
        total_bytes = math.ceil(total_bytes / 256) * 256
        self.data = torch.empty(total_bytes // 8, dtype=torch.int64, device='cpu').view(torch.int8)
        self.bytes_allocated = 0

    def _get_rounded_bytes(self, shape, dtype):
        num_bytes = torch.empty(shape, device='meta', dtype=dtype).view(-1).view(torch.int8).shape[0]
        rounded_bytes = math.ceil(num_bytes / 256) * 256
        return rounded_bytes

    # allocates a new empty tensor from this bump allocator
    def alloc(self, shape, dtype):
        rounded_bytes = self._get_rounded_bytes(shape, dtype)
        num_bytes = torch.empty(shape, device='meta', dtype=dtype).view(-1).view(torch.int8).shape[0]

        if self.bytes_allocated + rounded_bytes > self.data.shape[0]:
            raise MemoryError(f"BumpAllocator out of memory. Tried to allocate {rounded_bytes} bytes (for {shape}, {dtype}) with {self.bytes_allocated}/{self.data.shape[0]} bytes already allocated.")
        
        allocated = self.data.device.type
        allocated = self.data[self.bytes_allocated:(self.bytes_allocated+num_bytes)].view(dtype).view(shape)
        self.bytes_allocated += rounded_bytes
        return allocated

    # builds a context manager used to scope bump allocations
    def scope(self):
        return BumpAllocatorScope(self)

class Olmo2Model(torch.nn.Module):
    def __init__(self,
                 config,               # Olmo2Config describing configuration for this model
                 state_dict,           # dict with weights of Olmo2 model
                 rope_precomputed,     # precomputed coefficients for RoPE
                 cache_seqlen=None,    # the length used for memory preallocated for the KV cache
                 max_inputlen=1        # the maximum number of tokens passed forward through the model at once
                ):
        super().__init__()
        if cache_seqlen is None:
            cache_seqlen = config.max_position_embeddings
        self.cache_seqlen = cache_seqlen
        self.max_inputlen = max_inputlen
        self.config = config
        self.state_dict = state_dict
        head_size = config.hidden_size // config.num_attention_heads

        self.register_buffer('k_cache', torch.zeros(config.num_hidden_layers, config.num_attention_heads, cache_seqlen, head_size, dtype=config.torch_dtype))
        self.register_buffer('v_cache', torch.zeros(config.num_hidden_layers, config.num_attention_heads, cache_seqlen, head_size, dtype=config.torch_dtype))
        self.register_buffer('embeddings', torch.zeros(max_inputlen, config.hidden_size, dtype=config.torch_dtype))
        self.register_buffer('positions', torch.zeros(max_inputlen, dtype=torch.int64))
        

        self.rope_precomputed = rope_precomputed
        
        self.register_buffer('rope_matrix', torch.zeros(max_inputlen, head_size//2, 2, 2, dtype=config.torch_dtype))
        self.register_buffer('attn_mask', torch.zeros(max_inputlen, cache_seqlen))
        self.register_buffer('cache_positions', torch.arange(cache_seqlen))
        
        self.attn_scaling = head_size**-0.5 # be sure to remember to use this when you implement attention!
        
        self.register_buffer('logits', torch.zeros(config.vocab_size, dtype=config.torch_dtype)) # last token logits
        
        dummy_alloc = BumpAllocator(1) 
        
        def get_bytes(shape, dtype):
            return dummy_alloc._get_rounded_bytes(shape, dtype)

        N = max_inputlen
        H = config.hidden_size
        I = config.intermediate_size
        C = cache_seqlen
        n_heads = config.num_attention_heads
        h_size = H // n_heads
        bf16 = config.torch_dtype
        fp32 = torch.float32

        mlp_peak = get_bytes((N, H), bf16) + \
                   get_bytes((N, I), bf16) + \
                   get_bytes((N, I), bf16)
        
        attn_peak_K_norm = get_bytes((N, H), bf16) + \
                           get_bytes((N, n_heads, h_size), bf16) + \
                           get_bytes((n_heads, N, h_size), bf16) + \
                           get_bytes((n_heads, N, h_size), bf16) + \
                           get_bytes((N, H), bf16) + \
                           get_bytes((N, H), fp32) + \
                           get_bytes((N,), fp32)

        attn_peak_head_loop = get_bytes((N, H), bf16) + \
                              get_bytes((N, n_heads, h_size), bf16) + \
                              get_bytes((n_heads, N, h_size), bf16) + \
                              get_bytes((N, C), bf16) + \
                              get_bytes((N, C), fp32) + \
                              get_bytes((N, 1), fp32) + \
                              get_bytes((N, 1), fp32) + \
                              get_bytes((N, h_size), bf16)

        bump_allocator_memory = max(mlp_peak, attn_peak_K_norm, attn_peak_head_loop)
        bump_allocator_memory += 256 * 10
        
        # --- End: Task 1.5 ---
        
        self.alloc = BumpAllocator(bump_allocator_memory)

    def to(self, *args, **kwargs):
        device = None
        if 'device' in kwargs:
            device = kwargs['device']
        elif len(args) > 0 and isinstance(args[0], (str, torch.device)):
            device = args[0]
        super().to(*args, **kwargs)
        if device is not None:
            self.alloc.data = self.alloc.data.to(device)
            self.rope_precomputed = self.rope_precomputed.to(device)
            for key in self.state_dict:
                self.state_dict[key] = self.state_dict[key].to(device)

        return self

    # compute the forward pass of the model
    # result has the output embeddings in the self.embeddings field
    #   and the logits of the LAST token in the input in the self.logits field 
    def forward(self, token_ids, positions):
        assert(len(token_ids.shape) == 1) # must be a vector
        assert(len(positions.shape) == 1) # must be a vector
        n_tokens = token_ids.shape[0]
        assert(n_tokens == positions.shape[0]) # number of position IDs must match number of tokens
        assert(n_tokens <= self.max_inputlen)
        self.positions[:n_tokens].copy_(positions)
        
        torch.index_select(self.state_dict['model.embed_tokens.weight'], 0, token_ids, out=self.embeddings[:n_tokens,:])
        torch.index_select(self.rope_precomputed, 0, positions, out=self.rope_matrix[:n_tokens])
        torch.le(self.cache_positions[None,:], positions[:,None], out=self.attn_mask[:n_tokens,:]) # 1 if shouldn't be masked, 0 otherwise
        
        self.attn_mask.neg_()
        self.attn_mask.reciprocal_()
        self.attn_mask.add_(1.0) # Mask is 0.0 for allowed, -inf for masked
        
        for ilayer in range(self.config.num_hidden_layers):
            self.self_attn_(ilayer, n_tokens)
            self.mlp_(ilayer, n_tokens)
            
        self.layer_norm_(self.embeddings[:n_tokens], self.state_dict['model.norm.weight'])
        torch.mv(self.state_dict['lm_head.weight'], self.embeddings[n_tokens-1], out=self.logits)

    def layer_norm_(self, x, weights):
        # compute layer norm with weights {weights}
        # this function mutates the tensor x
        assert(len(x.shape) == 2)
        assert(len(weights.shape) == 1)
        assert(x.shape[-1] == weights.shape[-1])
        # mutates x
        with self.alloc.scope():
            x_fp32 = self.alloc.alloc(x.shape, dtype=torch.float32)
            x_square_means = self.alloc.alloc((x.shape[0]), dtype=torch.float32)
            x_fp32.copy_(x)
            x_fp32.square_()
            torch.mean(x_fp32, dim=1, out=x_square_means)
            x_square_means.add_(self.config.rms_norm_eps)
            x_square_means.rsqrt_()
            x.mul_(x_square_means[:,None])
            x.mul_(weights[None,:])
            # both x_fp32 and x_square_means are freed at the end of this scope block
        return x

    def apply_rope_(self, q_or_k):
        # mutates q_or_k
        # q_or_k must be of shape (num_attention_heads, n_tokens, head_size)
        assert(len(q_or_k.shape) == 3)
        assert(q_or_k.shape[0] == self.config.num_attention_heads)
        n_tokens = q_or_k.shape[1]
        head_size = self.config.hidden_size // self.config.num_attention_heads
        assert(q_or_k.shape[2] == head_size)
        with self.alloc.scope():
            q_or_k_view = q_or_k.view(self.config.num_attention_heads, n_tokens, 2, head_size//2, 1).permute(0,1,3,4,2)
            q_or_k_postrope_alloc = self.alloc.alloc((self.config.num_attention_heads, n_tokens, 2, head_size//2, 1), dtype=self.config.torch_dtype)
            q_or_k_postrope_view = q_or_k_postrope_alloc.permute(0,1,3,4,2)
            torch.matmul(q_or_k_view, self.rope_matrix[:n_tokens].unsqueeze(0), out=q_or_k_postrope_view) 
            q_or_k_view.copy_(q_or_k_postrope_view)

    def self_attn_(self, ilayer, n_tokens):
        assert(self.alloc.bytes_allocated == 0) # check allocator is in expected state
        # make some convenient references to the embeddings, positions, & weights from the state dict
        q_norm_weight = self.state_dict[f'model.layers.{ilayer}.self_attn.q_norm.weight']
        q_proj_weight = self.state_dict[f'model.layers.{ilayer}.self_attn.q_proj.weight']
        k_norm_weight = self.state_dict[f'model.layers.{ilayer}.self_attn.k_norm.weight']
        k_proj_weight = self.state_dict[f'model.layers.{ilayer}.self_attn.k_proj.weight']
        v_proj_weight = self.state_dict[f'model.layers.{ilayer}.self_attn.v_proj.weight']
        o_proj_weight = self.state_dict[f'model.layers.{ilayer}.self_attn.o_proj.weight']
        layernorm_weight = self.state_dict[f'model.layers.{ilayer}.post_attention_layernorm.weight']
        embeddings = self.embeddings[:n_tokens,:]
        positions = self.positions[:n_tokens]
        head_size = self.config.hidden_size // self.config.num_attention_heads
        
        with self.alloc.scope():
            # 1. Store residual
            residual = self.alloc.alloc(embeddings.shape, dtype=self.config.torch_dtype)
            residual.copy_(embeddings)

            context = self.alloc.alloc((n_tokens, self.config.num_attention_heads, head_size), dtype=self.config.torch_dtype)
            q_heads = self.alloc.alloc((self.config.num_attention_heads, n_tokens, head_size), dtype=self.config.torch_dtype)

            # --- Q projection ---
            with self.alloc.scope(): 
                q_proj_tmp = self.alloc.alloc((n_tokens, self.config.hidden_size), dtype=self.config.torch_dtype)
                torch.mm(embeddings, q_proj_weight.t(), out=q_proj_tmp)
                self.layer_norm_(q_proj_tmp, q_norm_weight) 
                q_heads.copy_(q_proj_tmp.view(n_tokens, self.config.num_attention_heads, head_size).permute(1,0,2))
            self.apply_rope_(q_heads) 
            
            # --- K projection & cache ---
            with self.alloc.scope():
                k_heads = self.alloc.alloc((self.config.num_attention_heads, n_tokens, head_size), dtype=self.config.torch_dtype)
                with self.alloc.scope():
                    k_proj_tmp = self.alloc.alloc((n_tokens, self.config.hidden_size), dtype=self.config.torch_dtype)
                    torch.mm(embeddings, k_proj_weight.t(), out=k_proj_tmp)
                    self.layer_norm_(k_proj_tmp, k_norm_weight)
                    k_heads.copy_(k_proj_tmp.view(n_tokens, self.config.num_attention_heads, head_size).permute(1,0,2))
                self.apply_rope_(k_heads)
                self.k_cache[ilayer].index_copy_(1, positions, k_heads)
            
            # --- V projection & cache ---
            with self.alloc.scope():
                v_heads = self.alloc.alloc((self.config.num_attention_heads, n_tokens, head_size), dtype=self.config.torch_dtype)
                with self.alloc.scope():
                    v_proj_tmp = self.alloc.alloc((n_tokens, self.config.hidden_size), dtype=self.config.torch_dtype)
                    torch.mm(embeddings, v_proj_weight.t(), out=v_proj_tmp)
                    v_heads.copy_(v_proj_tmp.view(n_tokens, self.config.num_attention_heads, head_size).permute(1,0,2))
                self.v_cache[ilayer].index_copy_(1, positions, v_heads)

            # --- Attention Calculation ---
            attn_mask = self.attn_mask[:n_tokens,:] 
            cache_k = self.k_cache[ilayer] 
            cache_v = self.v_cache[ilayer] 

            for h in range(self.config.num_attention_heads):
                with self.alloc.scope():
                    q_head_h = q_heads[h] 
                    cache_k_h = cache_k[h] 
                    cache_v_h = cache_v[h] 

                    attn_scores = self.alloc.alloc((n_tokens, self.cache_seqlen), dtype=self.config.torch_dtype)
                    torch.mm(q_head_h, cache_k_h.t(), out=attn_scores)
                    attn_scores.mul_(self.attn_scaling)

                    # --- Safe Softmax ---
                    attn_scores_fp32 = self.alloc.alloc((n_tokens, self.cache_seqlen), dtype=torch.float32)
                    attn_scores_fp32.copy_(attn_scores)
                    attn_scores_fp32.add_(attn_mask) 
                    row_max = self.alloc.alloc((n_tokens, 1), dtype=torch.float32)
                    torch.amax(attn_scores_fp32, dim=1, keepdim=True, out=row_max)
                    attn_scores_fp32.sub_(row_max) 
                    torch.exp(attn_scores_fp32, out=attn_scores_fp32)
                    row_sum = self.alloc.alloc((n_tokens, 1), dtype=torch.float32)
                    torch.sum(attn_scores_fp32, dim=1, keepdim=True, out=row_sum)
                    attn_scores_fp32.div_(row_sum) 
                    attn_scores.copy_(attn_scores_fp32) 
                    # --- End Safe Softmax ---
                    
                    head_out = self.alloc.alloc((n_tokens, head_size), dtype=self.config.torch_dtype)
                    torch.mm(attn_scores, cache_v_h, out=head_out)
                    context[:,h,:].copy_(head_out)

            # --- O projection, Norm, and Residual ---
            attn_input = context.view(n_tokens, self.config.hidden_size)
            torch.mm(attn_input, o_proj_weight.t(), out=embeddings)
            self.layer_norm_(embeddings, layernorm_weight)
            embeddings.add_(residual)

    def mlp_(self, ilayer, n_tokens):
        assert(self.alloc.bytes_allocated == 0)
        assert(self.config.hidden_act == 'silu')
        # make some convenient references to the embeddings and the weights from the state dict
        up_proj_weight = self.state_dict[f'model.layers.{ilayer}.mlp.up_proj.weight']
        gate_proj_weight = self.state_dict[f'model.layers.{ilayer}.mlp.gate_proj.weight']
        down_proj_weight = self.state_dict[f'model.layers.{ilayer}.mlp.down_proj.weight']
        layernorm_weight = self.state_dict[f'model.layers.{ilayer}.post_feedforward_layernorm.weight']
        embeddings = self.embeddings[:n_tokens,:]
        
        with self.alloc.scope():
            # 1. Store residual
            residual = self.alloc.alloc(embeddings.shape, dtype=self.config.torch_dtype)
            residual.copy_(embeddings)

            # 2. Compute block(x)
            intermediate_size = self.config.intermediate_size
            up_out = self.alloc.alloc((n_tokens, intermediate_size), dtype=self.config.torch_dtype)
            torch.mm(embeddings, up_proj_weight.t(), out=up_out)
            
            with self.alloc.scope():
                gate_out = self.alloc.alloc((n_tokens, intermediate_size), dtype=self.config.torch_dtype)
                torch.mm(embeddings, gate_proj_weight.t(), out=gate_out)
                torch.nn.functional.silu(gate_out, inplace=True)
                up_out.mul_(gate_out) 
            
            torch.mm(up_out, down_proj_weight.t(), out=embeddings)

            # 3. Apply post_feedforward_layernorm
            self.layer_norm_(embeddings, layernorm_weight)
            
            # 4. Add residual
            embeddings.add_(residual)

# simple greedy decoding; prints result as it's being generated
def generate(prompt, olmo_model, tokenizer, max_tokens_to_generate=128):
    enc = tokenizer.encode(prompt)
    ii = 0
    device = olmo_model.embeddings.device 
    
    while ii < len(enc):
        enc_ii = enc[ii:(ii+olmo_model.max_inputlen)]
        input_tokens = torch.tensor(enc_ii, device=device)
        input_positions = torch.arange(len(enc_ii), device=device) + ii
        olmo_model(input_tokens, input_positions)
        ii += olmo_model.max_inputlen
    
    a = olmo_model.logits.argmax().item()
    
    print(f'{tokenizer.decode(a)}', end='', flush=True)
    
    for ii in range(max_tokens_to_generate):
        input_tokens = torch.tensor([a], device=device)
        input_positions = torch.tensor([ii + len(enc)], device=device)
        olmo_model(input_tokens, input_positions)
        a = olmo_model.logits.argmax().item()
        
        if a == tokenizer.eos_token_id:
            break
            
        print(f'{tokenizer.decode(a)}', end='', flush=True)

if __name__ == "__main__":
    device = 'cuda' 
    input_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    print(f"Loading model to {device}...")
    (state_dict, tokenizer, config, rope_precomputed) = load_olmo2(device=device)
    print("Model loaded.")

    print("\n--- Task 1.4: Testing Generation ---")
    prompt = '<|endoftext|><|user|>\nWhat is 13+5?\n<|assistant|>\n'

    try:
        gen_model = Olmo2Model(config, state_dict, rope_precomputed, max_inputlen=8).to(device)
        generate(prompt, gen_model, tokenizer)
        del gen_model
        print("\n--- End of Generation Test ---")
    except Exception as e:
        print(f"\nGeneration test failed: {e}")
        if 'BumpAllocator' in str(e):
             print("TIP: Your bump_allocator_memory calculation might be too small.")
        import traceback
        traceback.print_exc()



    print("\n--- Task 3: Benchmarking Run Time ---")

    run_times = {}

    for size in input_sizes:
        print(f"Benchmarking with max_inputlen = {size}...")
        try:
            olmo_model = Olmo2Model(config, state_dict, rope_precomputed, max_inputlen = size).to(device)
            
            input_tokens = torch.zeros(size, dtype=torch.int64, device=device)
            input_positions = torch.arange(size, device=device)

            olmo_model(input_tokens, input_positions)
            
            if device == 'cuda':
                torch.cuda.synchronize()
            

            N_RUNS = 10
            start = time.time()
            for _ in range(N_RUNS):
                olmo_model(input_tokens, input_positions)
            
            if device == 'cuda':
                torch.cuda.synchronize()
            stop = time.time()
            
            avg_time = (stop - start) / N_RUNS
            run_times[size] = avg_time
            print(f"  Avg time for {size} tokens: {avg_time:.6f} seconds")
            
            del olmo_model

        except Exception as e:
            print(f"  Failed to benchmark {size} tokens: {e}")
            if 'BumpAllocator' in str(e):
                print(f"  STOPPING: BumpAllocator out of memory. Your calculation in __init__ might need adjustment, or you've hit your GPU RAM limit.")
                break
            else:
                print(f"  STOPPING: An unexpected error occurred.")
                import traceback
                traceback.print_exc()
                break


    print("\n--- Task 3.2: Benchmarking Results ---")
    print("Input Size | Avg. Time (s)")
    print("---------------------------------")
    for size, t in run_times.items():
        print(f"{size:<10} | {t:.6f}")
    
    print("\n--- Task 2.2: Specific Runtimes ---")
    if 1 in run_times:
        print(f"Time for a single forward with 1 token: {run_times[1]:.6f} seconds")
    if 8 in run_times:
        print(f"Time for a single forward with 8 tokens: {run_times[8]:.6f} seconds")