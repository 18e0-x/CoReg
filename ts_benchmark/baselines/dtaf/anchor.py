import torch.nn.functional as F
from ts_benchmark.baselines.dtaf.dtaf import DTAF as Adapter
from ts_benchmark.baselines.dtaf.model.DTAF_model import DTAF


class DTAFBackbone(DTAF):
    def forward_with_stables(self, x):
        return super().forward(x)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        return self.forward_with_stables(x_enc)[0]


def native_objective(model, x, target, config):
    output, stables = model.forward_with_stables(x)
    repeated, stables_r = model.forward_with_stables(x)
    loss = (0.5 * (F.l1_loss(output, target) + F.l1_loss(repeated, target))
            + config.r_dropout * F.mse_loss(output, repeated)
            + config.kl * (Adapter.klLoss(None, stables, config.sample_num)
                           + Adapter.klLoss(None, stables_r, config.sample_num)))
    return output, loss
