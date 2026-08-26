# Owner(s): ["module: inductor"]

import torch
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


class TestAutocastFallback(TestCase):
    """Tests for Inductor fallback operations executed under autocast (#194329)."""

    def test_autocast_fallback_op_backward_cuda(self):
        if not HAS_CUDA_AND_TRITON:
            self.skipTest("CUDA and triton are not available")

        from torch._inductor.lowering import make_fallback

        # Force aten.sum to be lowered as a fallback kernel
        make_fallback(torch.ops.aten.sum)

        class Model(torch.nn.Module):
            def __init__(self, in_features):
                super().__init__()
                self.weight_normed_linear = torch.nn.utils.parametrizations.weight_norm(
                    torch.nn.Linear(in_features, out_features=2)
                )
                self.linear = torch.nn.Linear(in_features=2, out_features=1)

            def forward(self, x):
                return self.linear(self.weight_normed_linear(x))

        def fn(m, x):
            with torch.amp.autocast(device_type="cuda", dtype=torch.half):
                loss = m(x).sum()
                loss.backward()
            return loss

        in_features = 1025
        m = Model(in_features).to("cuda")
        x = torch.randn(
            2, in_features, dtype=torch.half, requires_grad=True, device="cuda"
        )

        fn(m, x)
        ref_grads = [p.grad.clone() for p in m.parameters()]

        for dynamic in (False, True):
            for p in m.parameters():
                p.grad = None
            opt_fn = torch.compile(fn, dynamic=dynamic)
            opt_fn(m, x)
            act_grads = [p.grad.clone() for p in m.parameters()]
            self.assertEqual(ref_grads, act_grads)

    def test_autocast_fallback_op_backward_cpu(self):
        from torch._inductor.lowering import make_fallback

        make_fallback(torch.ops.aten.sum)

        class Model(torch.nn.Module):
            def __init__(self, in_features):
                super().__init__()
                self.linear = torch.nn.Linear(in_features, out_features=2)

            def forward(self, x):
                return self.linear(x)

        def fn(m, x):
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                loss = m(x).sum()
                loss.backward()
            return loss

        in_features = 1025
        m = Model(in_features).to("cpu")
        x = torch.randn(
            2, in_features, dtype=torch.bfloat16, requires_grad=True, device="cpu"
        )

        fn(m, x)
        ref_grads = [p.grad.clone() for p in m.parameters()]

        for dynamic in (False, True):
            for p in m.parameters():
                p.grad = None
            opt_fn = torch.compile(fn, dynamic=dynamic)
            opt_fn(m, x)
            act_grads = [p.grad.clone() for p in m.parameters()]
            self.assertEqual(ref_grads, act_grads)


if __name__ == "__main__":
    run_tests()
