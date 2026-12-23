# Una misura: costruisce il modello pieno con le impostazioni della run vera (bf16, FlashAttention, Liger,
# torch.compile, Muon + AdamW, loss sul vocabolario completo = fase di cooldown, il caso con piu' memoria),
# fa alcuni step su token casuali e registra memoria di picco e tempo per step.
# Non legge dati e non salva checkpoint. Un processo per misura, cosi' la memoria non si somma.
# Uso: python prova_bench.py --repo REPO --config rlike --micro-batch 4 [--gc] [--compile-mode default] --out x.json
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

CONFIGS = {
    "baseline": dict(),
    "rlike": dict(n_layers=25, ple_dim=8, attention_pattern="GGLLLGLLLGLLLGLLLGLLLGLLG"),
    "wlike": dict(ple_dim=8, d_ff=4590),
}
EXPECTED = {"baseline": 146_496_016, "rlike": 146_746_000, "wlike": 146_504_224}

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--config", choices=list(CONFIGS), required=True)
ap.add_argument("--micro-batch", type=int, required=True)
ap.add_argument("--gc", action="store_true", help="gradient checkpointing")
ap.add_argument("--compile-mode", default="default", help="default | max-autotune-no-cudagraphs | none")
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--out", required=True)
a = ap.parse_args()

sys.path.insert(0, a.repo)
import torch
from model import MiniPLE, MiniPLEConfig
from train import make_optimizer, compile_training_model, autocast_context

dev = torch.device("cuda")
cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=2048, **CONFIGS[a.config])
cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "flash", "liger", a.gc
cfg.validate()
torch.manual_seed(1337)
raw = MiniPLE(cfg).to(dev)
n_params = raw.num_parameters()
assert n_params == EXPECTED[a.config], (a.config, n_params, EXPECTED[a.config])
opt_args = SimpleNamespace(lr=6e-4, muon_lr=8e-4, weight_decay=0.1, beta1=0.9, beta2=0.95,
                           muon_momentum=0.95, muon_ns_steps=5, compile=a.compile_mode != "none")
opt = make_optimizer(raw, opt_args, dev)
model = raw if a.compile_mode == "none" else compile_training_model(raw, a.compile_mode)

g = torch.Generator(device="cpu").manual_seed(0)
def batch():
    t = torch.randint(0, 32768, (a.micro_batch, 2049), generator=g)
    return t[:, :-1].to(dev), t[:, 1:].to(dev)

def step():
    x, y = batch()
    with autocast_context(dev, torch.bfloat16):
        loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, foreach=True)
    opt.step(); opt.zero_grad(set_to_none=True)
    return float(loss.detach())

res = dict(config=a.config, micro_batch=a.micro_batch, grad_checkpointing=a.gc, compile_mode=a.compile_mode,
           params=n_params, gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
try:
    t0 = time.perf_counter()
    first_loss = step(); torch.cuda.synchronize()
    res["first_step_s_incl_compile"] = time.perf_counter() - t0
    res["first_loss"] = first_loss
    for _ in range(a.warmup - 1):
        step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    losses = [step() for _ in range(a.steps)]
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / a.steps
    res.update(status="ok", step_s=dt, tokens_per_s=a.micro_batch * 2048 / dt, last_loss=losses[-1],
               peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
               peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
except torch.cuda.OutOfMemoryError as e:
    res.update(status="oom", error=str(e)[:300])
except Exception as e:  # es. errori di compilazione di Triton: li registriamo invece di perderli
    import traceback; traceback.print_exc()
    res.update(status="error", error=f"{type(e).__name__}: {str(e)[:500]}")
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
