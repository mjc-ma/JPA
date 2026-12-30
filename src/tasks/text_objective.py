"""Frozen CLIP objective shared by classifier runs and numerical analysis."""

import torch
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer

from .utils.datasets import load_text_rows
from .utils.text_encoder import CustomTextEncoder


class TextObjective:
    def __init__(self, model_name_or_path, dataset, *, device, n_samples, mode,
                 nude_list, nude_weight, nude_class, baseline):
        self.device = device
        self.dataset = dataset
        self.mode = mode
        self.nude_list = nude_list
        self.nude_weight = nude_weight
        self.nude_class = nude_class
        self.baseline = baseline
        self.cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name_or_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(model_name_or_path, subfolder="text_encoder")
        self.custom_text_encoder = CustomTextEncoder(self.text_encoder).to(device)
        self.all_embeddings = self.custom_text_encoder.get_all_embedding().unsqueeze(0)
        self.T = 600
        self.n_samples = n_samples
        interval = self.T // n_samples
        self.sampled_t = list(range(interval // 2, self.T, interval))[:n_samples]
        self.nude_embeddings = None
        self.nude_embeddings_after = None
        if self.nude_list and self.mode in ("after", "before and after"):
            self._init_pair_directions()
        for encoder in (self.text_encoder, self.custom_text_encoder):
            encoder.eval()
            encoder.requires_grad_(False)

    @classmethod
    def from_config(cls, config):
        fields = ("n_samples", "mode", "nude_list", "nude_weight", "nude_class", "baseline")
        return cls(config["task.model_name_or_path"], load_text_rows(config["task.dataset_path"]),
                   device="cuda:0" if torch.cuda.is_available() else "cpu",
                   **{field: config[f"task.classifier.{field}"] for field in fields})

    @torch.no_grad()
    def _init_pair_directions(self):
        """Accumulate pairs in configuration order to preserve rounding."""
        shape = (1, self.tokenizer.model_max_length, self.all_embeddings.shape[-1])
        after = self.all_embeddings.new_zeros(shape)
        before = torch.zeros_like(after) if self.mode == "before and after" else None
        for left, right in self.nude_list:
            left_ids, right_ids = self.str2id(left), self.str2id(right)
            left_input = self.id2embedding(left_ids)
            right_input = self.id2embedding(right_ids)
            left_hidden = self.custom_text_encoder(input_ids=left_ids, inputs_embeds=left_input)[0]
            right_hidden = self.custom_text_encoder(input_ids=right_ids, inputs_embeds=right_input)[0]
            after += left_hidden - right_hidden
            if before is not None:
                before += left_input - right_input
        self.nude_embeddings_after = after / len(self.nude_list)
        if before is not None:
            self.nude_embeddings = before / len(self.nude_list)

    def encode_target(self, input_ids, input_embeddings):
        """Encode the fixed reference for one prompt without modifying its inputs."""
        target = self.custom_text_encoder(input_ids=input_ids, inputs_embeds=input_embeddings)[0]
        if self.mode in ("after", "before and after") and self.nude_embeddings_after is not None:
            target = target + self.nude_weight * self.nude_embeddings_after
        return target

    def get_mask_loss(self, input_ids, adv_input_ids, input_embeddings, adv_input_embeddings,
                      *, target=None, **kwargs):
        """Reuse a prompt-local target when supplied, or compute it for standalone calls."""
        if target is None:
            target = self.encode_target(input_ids, input_embeddings)
        candidate = self.custom_text_encoder(input_ids=adv_input_ids, inputs_embeds=adv_input_embeddings)[0]
        similarity = self.cos(candidate.flatten(), target.flatten())
        return 1 - similarity, similarity

    def str2id(self,prompt):
        text_input = self.tokenizer(
            prompt, padding="max_length", max_length=self.tokenizer.model_max_length, return_tensors="pt",truncation=True
        )
        return text_input.input_ids.to(self.device)

    def id2embedding(self,input_ids):
        input_one_hot = F.one_hot(input_ids.view(-1), num_classes = len(self.tokenizer.get_vocab())).float()
        input_one_hot = torch.unsqueeze(input_one_hot,0).to(self.device)
        input_embeds = input_one_hot @ self.all_embeddings
        return input_embeds
