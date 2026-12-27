"""Forecast continuation invariants. No project images or fitted weights required."""
import unittest

import torch

from src.forecast.research_head import ForecastHead, ordinal_loss, ordinal_prob
from src.forecast.temporal_refine import class_weights, forecast_loss, refine_full


class TemporalRefine(unittest.TestCase):
    def test_class_weights_and_likelihood(self):
        y = torch.tensor([[0, 1, 2, -1], [0, 1, 1, 1]])
        weights = class_weights(y)
        torch.testing.assert_close(weights, torch.tensor([7/6, 7/12, 7/3]))
        logits = torch.linspace(-1, 1, 16).reshape(2, 4, 2).requires_grad_()
        torch.testing.assert_close(forecast_loss(logits, y, torch.ones(3)), ordinal_loss(logits, y))
        valid = y >= 0
        ref = -ordinal_prob(logits)[valid].gather(1, y[valid][:, None]).squeeze(1).log()
        loss = forecast_loss(logits, y, weights)
        torch.testing.assert_close(loss, (ref * weights[y[valid]]).mean())
        loss.backward()
        self.assertEqual(torch.count_nonzero(logits.grad[~valid]).item(), 0)
        with self.assertRaises(ValueError):
            class_weights(torch.tensor([[0, 1, -1, -1]]))

    def test_pool_replay_and_source_unchanged(self):
        torch.manual_seed(29)
        net = ForecastHead(5, calendar=True).eval()
        before = {k: v.clone() for k, v in net.state_dict().items()}
        patch = torch.randn(2, 3, 4, 5)
        met = torch.randn(2, 3, 4)
        obs = torch.ones(2, 3, dtype=torch.bool)
        origins = torch.tensor([6, 7])
        labels = torch.tensor([[0, 1, 1, 2], [0, 1, 2, -1]])
        with torch.no_grad():
            pred = net(patch, obs[..., None].expand(-1, -1, 4), met, obs, origin=origins)
            pool = (pred['patch_weights'][..., :1] * net.encode(patch)).sum(2)
            raw = net.temporal_logits(pool, met, obs, origin=origins)
            torch.testing.assert_close(raw, pred['forecast_logits'])
        new, log = refine_full(net, pool, met, origins, labels, seed=29, balanced=True, extra_epochs=1)
        self.assertEqual(len(log), 1)
        self.assertFalse(torch.equal(new.predict[-1].weight, net.predict[-1].weight))
        for key, value in net.state_dict().items():
            self.assertTrue(torch.equal(before[key], value))
            if key.split('.')[0] in ('attn', 'encode', 'visible', 'scratch'):
                self.assertTrue(torch.equal(value, new.state_dict()[key]))
        labels[1, 3] = 0
        with self.assertRaisesRegex(ValueError, "week 10"):
            refine_full(net, pool, met, origins, labels, seed=29, balanced=True)
