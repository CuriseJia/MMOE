import torch
from fvcore.nn import FlopCountAnalysis
from models.sit import SiT_models

device = "cuda"
resolution = 256
latent_size = resolution // 8

model = SiT_models["SiT-XL/2"](
    input_size=latent_size,
    num_classes=1000,
    use_cfg=True,
    learn_sigma=True,
    z_dims=[],
    encoder_depth=0,
    fused_attn=False,
    qk_norm=False,
).to(device).eval()

x = torch.randn(1, 4, latent_size, latent_size, device=device)
t = torch.ones(1, device=device)
y = torch.randint(0, 1000, (1,), device=device)

flops = FlopCountAnalysis(model, (x, t, y)).total()
print(f"{flops / 1e9:.2f} GFLOPs per forward")