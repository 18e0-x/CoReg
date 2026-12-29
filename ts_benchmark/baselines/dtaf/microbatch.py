import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ts_benchmark.baselines.dtaf.anchor import DTAFBackbone, native_objective
from ts_benchmark.baselines.dtaf.dtaf import DTAF


def microbatched_objective(model, x, target, config, microbatch_size):
    if int(config.sample_num) != 0:
        raise ValueError('Exact sample-block reduction requires DTAF sample_num=0.')
    if (not isinstance(microbatch_size, int) or isinstance(microbatch_size, bool)
            or microbatch_size <= 0):
        raise ValueError('microbatch_size must be a positive integer.')
    if len(x) == 0 or len(x) != len(target):
        raise ValueError('Input and target must have matching nonempty batches.')
    outputs = []
    total_loss = x.new_zeros(())
    for start in range(0, len(x), microbatch_size):
        block_x = x[start:start + microbatch_size]
        block_y = target[start:start + microbatch_size]

        def objective(a, b):
            return native_objective(model, a, b, config)

        if torch.is_grad_enabled():
            prediction, loss = checkpoint(objective, block_x, block_y,
                use_reentrant=False, preserve_rng_state=True)
        else:
            prediction, loss = objective(block_x, block_y)
        outputs.append(prediction)
        total_loss = total_loss + loss * (len(block_x) / len(x))
    return torch.cat(outputs), total_loss


class MicrobatchDTAF(DTAF):
    def __init__(self, **kwargs):
        kwargs.setdefault('dtaf_microbatch_size', 4)
        super().__init__(**kwargs)
        block = self.config.dtaf_microbatch_size
        if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
            raise ValueError('dtaf_microbatch_size must be a positive integer.')
        if self.config.sample_num != 0:
            raise ValueError('DTAF microbatching requires sample_num=0.')

    def _init_model(self):
        return DTAFBackbone(self.config)

    def _process(self, input, target, input_mark, target_mark):
        target = target[:, -self.config.horizon:, :]
        output, loss = microbatched_objective(self.model, input, target, self.config,
                                              self.config.dtaf_microbatch_size)
        return {'output': output,
                'additional_loss': loss - F.l1_loss(output, target)}
