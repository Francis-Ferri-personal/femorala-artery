from torch import nn


class DeepSupervisionWrapper(nn.Module):
    def __init__(self, loss, weight_factors=None):
        """
        Wraps a loss function so that it can be applied to multiple outputs. Forward accepts an arbitrary number of
        inputs. Each input is expected to be a tuple/list. Each tuple/list must have the same length. The loss is then
        applied to each entry like this:
        l = w0 * loss(input0[0], input1[0], ...) +  w1 * loss(input0[1], input1[1], ...) + ...
        If weights are None, all w will be 1.
        """
        super(DeepSupervisionWrapper, self).__init__()
        assert any([x != 0 for x in weight_factors]), "At least one weight factor should be != 0.0"
        if weight_factors is not None:
            # Normalize weights to sum to 1 as per typical deep supervision practice, 
            # or keep them as scaling factors if requested. 
            # The user requested weights = np.array([1 / (2**i) ...])
            self.weight_factors = tuple(weight_factors)
        else:
            self.weight_factors = None
        self.loss = loss

    def forward(self, *args):
        # args[0] is list of preds, args[1] is list of targets
        assert all([isinstance(i, (tuple, list)) for i in args]), \
            f"all args must be either tuple or list, got {[type(i) for i in args]}"

        if self.weight_factors is None:
            weights = (1.0, ) * len(args[0])
        else:
            weights = self.weight_factors

        # Return weighted sum of losses
        # weight[i] * loss(pred[i], target[i])
        l = sum([weights[i] * self.loss(*inputs) for i, inputs in enumerate(zip(*args)) if weights[i] != 0.0])
        return l
