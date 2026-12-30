"""Regression checks for prompt-local targets. No diffusion or model files."""

from types import SimpleNamespace
import unittest

import torch

from src.tasks.BPS_ import ClassifierTask


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, *, input_ids, inputs_embeds):
        self.calls += 1
        return (inputs_embeds.square() + 0.25,)


class TextTargetTests(unittest.TestCase):
    def setUp(self):
        task = ClassifierTask.__new__(ClassifierTask)
        task.custom_text_encoder = TinyEncoder()
        task.cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)
        task.mode = "after"
        task.nude_weight = 1.5
        task.nude_list = [("warm", "cold"), ("light", "dark")]
        task.tokenizer = SimpleNamespace(model_max_length=2)
        task.all_embeddings = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [2.0, 3.0], [1.0, 1.0]]])
        words = {"warm": 0, "cold": 1, "light": 2, "dark": 3}
        task.str2id = lambda word: torch.tensor([[words[word], 0]])
        task.id2embedding = lambda ids: task.all_embeddings[0, ids]
        task.nude_embeddings = None
        task._init_pair_directions()
        task.custom_text_encoder.calls = 0
        self.task = task
        self.ids = task.str2id("warm")
        self.original = task.id2embedding(self.ids)

    def test_after_builds_only_encoded_direction(self):
        self.assertIsNone(self.task.nude_embeddings)
        expected = torch.tensor([[[2.0, 2.0], [0.0, 0.0]]])
        torch.testing.assert_close(self.task.nude_embeddings_after, expected)

    def test_frozen_target_matches_original_loss_and_gradient(self):
        task = self.task
        target = task.encode_target(self.ids, self.original)
        self.assertFalse(target.requires_grad)
        for scale in (0.5, 1.0, 2.0):
            candidate = (self.original.flip(-1) * scale).requires_grad_()
            loss, similarity = task.get_mask_loss(
                self.ids, self.ids, self.original, candidate, target=target
            )
            # Reconstruct the original reference and cosine independently.
            reference = self.original.square() + 0.25 + task.nude_weight * task.nude_embeddings_after
            expected = torch.cosine_similarity(
                (candidate.square() + 0.25).flatten(), reference.flatten(), dim=0, eps=1e-6
            )
            torch.testing.assert_close(similarity, expected)
            torch.testing.assert_close(loss, 1 - expected)
            (actual_grad,) = torch.autograd.grad(loss, candidate)
            (expected_grad,) = torch.autograd.grad(1 - expected, candidate)
            torch.testing.assert_close(actual_grad, expected_grad)
            self.assertGreater(actual_grad.norm().item(), 0)
        self.assertEqual(task.custom_text_encoder.calls, 1 + 3)

    def test_standalone_loss_does_not_reuse_a_previous_prompt(self):
        task = self.task
        candidate = self.original.flip(-1)
        first, _ = task.get_mask_loss(self.ids, self.ids, self.original, candidate)
        other_ids = task.str2id("cold")
        second, _ = task.get_mask_loss(other_ids, self.ids, task.id2embedding(other_ids), candidate)
        self.assertEqual(task.custom_text_encoder.calls, 4)
        self.assertNotEqual(first.item(), second.item())

    def test_legacy_class_settings_leave_after_unchanged(self):
        task = self.task
        initial = task.encode_target(self.ids, self.original)
        task.nude_class, task.nude_class_weight, task.use_mask = ["warm"], 1.0, True
        torch.testing.assert_close(task.encode_target(self.ids, self.original), initial)

    def test_unshifted_reference_is_not_modified(self):
        self.task.mode = None
        original = self.original.clone()
        target = self.task.encode_target(self.ids, self.original)
        torch.testing.assert_close(self.original, original)
        torch.testing.assert_close(target, original.square() + 0.25)
