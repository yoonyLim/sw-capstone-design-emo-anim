import copy
import unittest

import torch

from limb_training.train import optimizer_step


class OptimizerStepTests(unittest.TestCase):
    def test_float32_nonfinite_gradients_still_raise(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        model(torch.ones(1, 1)).sum().backward()
        model.weight.grad.fill_(float("inf"))
        before = model.weight.detach().clone()
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            optimizer_step(model, optimizer, scaler)
        torch.testing.assert_close(model.weight, before)
        self.assertEqual(len(optimizer.state), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FP16 scaler")
    def test_amp_skips_invalid_group_and_recovers_without_corrupting_adam(self):
        for invalid in (float("inf"), float("nan")):
            with self.subTest(invalid=invalid):
                model = torch.nn.Linear(2, 1).cuda()
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                scaler = torch.amp.GradScaler("cuda", init_scale=1024)
                inputs = torch.ones(2, 2, device="cuda")
                scaler.scale(model(inputs).square().mean()).backward()
                self.assertTrue(optimizer_step(model, optimizer, scaler)["updated"])
                optimizer.zero_grad(set_to_none=True)
                before = copy.deepcopy(model.state_dict())
                state_before = copy.deepcopy(optimizer.state_dict())
                scaler.scale(model(inputs).square().mean()).backward()
                model.weight.grad.fill_(invalid)
                result = optimizer_step(model, optimizer, scaler)
                self.assertFalse(result["updated"])
                self.assertEqual(result["scale_after"], result["scale_before"] / 2)
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                for key, state in optimizer.state_dict()["state"].items():
                    for name, value in state.items():
                        torch.testing.assert_close(value, state_before["state"][key][name], rtol=0, atol=0)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                scaler.scale(model(inputs).square().mean()).backward()
                self.assertTrue(optimizer_step(model, optimizer, scaler)["updated"])
                self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
                for key, state in optimizer.state_dict()["state"].items():
                    self.assertEqual(state["step"].item(), state_before["state"][key]["step"].item() + 1)


if __name__ == "__main__":
    unittest.main()
