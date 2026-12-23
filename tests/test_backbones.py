import pytest
import torch
import torch.nn.functional as F

timm = pytest.importorskip('timm')
from experiments import backbones as bb  # noqa: E402


@pytest.mark.parametrize('arch,ld', [('convnext_tiny_22k', .85), ('dinov2_base', .75), ('dinov2_base_378', .75), ('nano_288', .9)])
def test_layer_decay_covers_every_parameter_once_and_head_learns_fastest(arch, ld):
    m = bb.build(arch, pretrained=False, drop_path=0.2)
    gs = bb.param_groups(m, 1e-4, 0.05, ld)
    lr = {id(p): g['lr'] for g in gs for p in g['params']}
    want = [p for p in m.parameters() if p.requires_grad]
    assert sum(len(g['params']) for g in gs) == len(want) == len(lr)
    assert lr[id(m.net.get_classifier().weight)] == max(lr.values()) == pytest.approx(1e-4)
    first = next(p for p in m.parameters() if p.requires_grad and p.ndim == 4)      # patch / stem convolution
    assert lr[id(first)] == min(lr.values()) < 0.25 * max(lr.values())
    assert m.eval()(torch.zeros(1, 3, 288, 288)).shape == (1, 7)


def test_panderm_conversion_fills_everything_but_the_head():
    src = timm.create_model('vit_tiny_patch16_224', num_classes=7, init_values=0.1)
    sd = {}
    for k, v in src.state_dict().items():
        v = torch.randn_like(v)
        if k.endswith('qkv.bias'):
            q, _, w = v.chunk(3)
            sd['encoder.' + k.replace('qkv.bias', 'q_bias')], sd['encoder.' + k.replace('qkv.bias', 'v_bias')] = q, w
        elif not k.startswith(('head', 'pos_embed')):
            sd['encoder.' + k.replace('ls1.gamma', 'gamma_1').replace('ls2.gamma', 'gamma_2')] = v
    missing, unexpected = src.load_state_dict(bb.convert_panderm(sd, src), strict=False)
    assert not unexpected and set(missing) == {'head.weight', 'head.bias'}


def test_accumulated_loss_matches_full_batch():
    x, y, lp, pm, lam = torch.randn(8, 5), torch.rand(8, 7), torch.randn(8, 7), torch.randperm(8), .3
    net = torch.nn.Linear(5, 7)

    def grad(n):
        net.zero_grad()
        for c in torch.arange(8).chunk(n):
            z, q = net(x[c]), pm[c]
            a = -(y[c] * F.log_softmax(z + lp[c], 1)).sum()
            ((lam * a - (1 - lam) * (y[q] * F.log_softmax(z + lp[q], 1)).sum()) / 8).backward()
        return net.weight.grad.clone()
    assert torch.allclose(grad(1), grad(2), atol=1e-6)


def test_teacher_loads_saved_runs_and_refuses_panderm(tmp_path):
    import json
    from experiments.train_multi import Teacher
    m = bb.build('effb0_288', pretrained=False).eval()
    torch.save(m.state_dict(), tmp_path / 'best_ema.pth')
    (tmp_path / 'metrics.json').write_text(json.dumps({'config': {'arch': 'effb0_288'}}))
    x = torch.randn(2, 3, 384, 384)
    p = Teacher([str(tmp_path)] * 2, 'cpu')(x)
    assert torch.allclose(p, m(x).softmax(1), atol=1e-5)
    (tmp_path / 'metrics.json').write_text(json.dumps({'config': {'arch': 'panderm_large'}}))
    with pytest.raises(AssertionError, match='licence'):
        Teacher([str(tmp_path)], 'cpu')
