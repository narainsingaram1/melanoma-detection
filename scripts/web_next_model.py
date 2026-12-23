"""The website's ONNX graph for the distilled ConvNeXt-Nano.

  image [1,3,384,384] (ImageNet-normalised) -> probs [1,7], ood [1], cam [1,7,9,9]

* The training-time antialiased resize 384 -> 288 is linear and separable, so it is two matrix products.
* The head is average pool -> LayerNorm -> Linear, so Grad-CAM has a closed form: with z the normalised
  features, s their standard deviation and v = weight_c * gain,
  dy_c/dpooled = (v - mean(v) - z * mean(v * z)) / s, the same at every position.
* OOD score: pictures without content give faint, small features, which a plain Mahalanobis distance reads as
  typical. So the distance uses the normalised features z, and faint features (small s) count separately:
  ood = max(distance / distance_limit, s_floor / s); above 1 means rejected.
* Weights are stored as float16 and cast to float32 on load: half the download, float32 arithmetic.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def resize_matrix(n_in=384, n_out=288):
    eye = torch.eye(n_in, dtype=torch.float64)[None, None]                         # rows = one-hot columns
    return F.interpolate(eye, size=(n_in, n_out), mode='bilinear', antialias=True, align_corners=False)[0, 0].T.float()


class WebModel(nn.Module):
    def __init__(self, net, log_prior, temperature, means, precision, limit, s_floor):
        super().__init__()
        self.net, self.t, self.limit, self.s_floor = net, float(temperature), float(limit), float(s_floor)
        W = resize_matrix()
        self.register_buffer('W', W)
        self.register_buffer('Wt', W.T.clone())
        self.register_buffer('lp', torch.as_tensor(log_prior).float())
        self.register_buffer('means', torch.as_tensor(means).float())
        self.register_buffer('P', torch.as_tensor(precision).float())
        n, fc = net.head.norm, net.head.fc
        self.eps = n.eps
        for k, v in (('gain', n.weight), ('bias', n.bias), ('w', fc.weight), ('b', fc.bias)):
            self.register_buffer(k, v.detach().clone())
        self.register_buffer('v', (fc.weight * n.weight).detach().clone())          # [7, D]

    def forward(self, x):
        a = self.net.forward_features(torch.matmul(torch.matmul(self.W, x), self.Wt))
        f = a.mean((2, 3))
        c = f - f.mean(1, keepdim=True)
        s = torch.sqrt((c * c).mean(1, keepdim=True) + self.eps)
        z = c / s
        raw = (z * self.gain + self.bias) @ self.w.T + self.b
        probs = torch.softmax((raw + self.lp) / self.t, 1)
        d = z - self.means                                                          # batch of one
        dist = ((d @ self.P) * d).sum(1).min(0, keepdim=True).values
        ood = torch.maximum(dist / self.limit, self.s_floor / s[:, 0])
        g = (self.v - self.v.mean(1, keepdim=True) - z * (self.v * z).mean(1, keepdim=True)) / s
        cam = torch.matmul(g, a.flatten(2)).reshape(1, 7, a.shape[2], a.shape[3])
        return probs, ood, cam


def store_float16(path, keep=('P', 'means', 'W', 'Wt')):
    """Rewrite large float32 initialisers as float16 + Cast."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(path)
    casts, out = [], []
    for t in m.graph.initializer:
        a = numpy_helper.to_array(t)
        if t.data_type == TensorProto.FLOAT and a.size > 256 and t.name not in keep:
            assert np.abs(a).max() < 6e4
            out.append(numpy_helper.from_array(a.astype(np.float16), t.name + '_f16'))
            casts.append(helper.make_node('Cast', [t.name + '_f16'], [t.name], to=TensorProto.FLOAT, name='cast_' + t.name))
        else:
            out.append(t)
    del m.graph.initializer[:]
    m.graph.initializer.extend(out)
    nodes = casts + list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save_model(m, path, save_as_external_data=False)
