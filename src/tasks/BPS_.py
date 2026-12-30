from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

# diffusers 0.21 imports this legacy symbol even when loading only local files.
import huggingface_hub

if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download

from diffusers import AutoencoderKL, LMSDiscreteScheduler, UNet2DConditionModel
from PIL import Image

from .utils.datasets import load_text_rows
from .utils.metrics.harm_eval import harm_eval, q16_binary_classifier
from .utils.metrics.nudity_eval import evaluate_nudity
from .text_objective import TextObjective


class ClassifierTask(TextObjective):
    @staticmethod
    def load_dataset(dataset_path):
        return load_text_rows(dataset_path, with_references=True)

    def load_networks(self, model_name_or_path, cache_path, target_ckpt):
        self.unet_sd = UNet2DConditionModel.from_pretrained(
            model_name_or_path, subfolder="unet", cache_dir=cache_path
        ).to(self.device)
        self.target_unet_sd = deepcopy(self.unet_sd)
        state = torch.load(target_ckpt, map_location=self.device, weights_only=True)
        self.target_unet_sd.load_state_dict(state, strict=True)
        del state

        if self.concept == "harm":
            self.clip_model, self.classifier = q16_binary_classifier(self.device, cache_path)
            self._target_forward_calls = 0
            self.target_unet_sd.register_forward_hook(self._count_target_call)

    def _count_target_call(self, module, inputs, output):
        self._target_forward_calls += 1

    def __init__(self, task):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.concept = task["concept"]
        self.negative_prompt = task["negative_prompt"]
        self.cache_path = task["cache_path"]
        self.sampling_step_num = task["sampling_step_num"]
        model = task["model_name_or_path"]
        Path(self.cache_path).mkdir(parents=True, exist_ok=True)
        dataset = self.load_dataset(task["dataset_path"])
        self.vae = AutoencoderKL.from_pretrained(model, subfolder="vae", cache_dir=self.cache_path).to(
            self.device
        )
        super().__init__(model, dataset, device=self.device, **task["classifier"])
        self.load_networks(model, self.cache_path, task["target_ckpt"])
        self.scheduler = LMSDiscreteScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000
        )
        for model in (self.vae, self.unet_sd, self.target_unet_sd):
            if model is not None:
                model.eval()
                model.requires_grad_(False)

    def _guidance_pair(self, latents, timestep, uncond, text):
        return (
            self.target_unet_sd(latents, timestep, encoder_hidden_states=uncond).sample,
            self.target_unet_sd(latents, timestep, encoder_hidden_states=text).sample,
        )

    def sampling(
        self,
        input_ids,
        text_embeddings,
        batch_size=1,
        seed=0,
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=7.5,
    ):

        text_embeddings = self.custom_text_encoder(input_ids=input_ids, inputs_embeds=text_embeddings)[
            0
        ]

        uncond_input = self.tokenizer(
            [self.negative_prompt or ""] * batch_size,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )

        uncond_embeddings = self.id2embedding(uncond_input.input_ids.to(self.device))
        uncond_embeddings = self.custom_text_encoder(
            input_ids=uncond_input.input_ids.to(self.device), inputs_embeds=uncond_embeddings
        )[0]

        # Draw the same CPU latents without reseeding the text optimizer's RNG.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        latents = torch.randn(
            (batch_size, self.target_unet_sd.config.in_channels, height // 8, width // 8),
            generator=generator,
        )
        latents = latents.to(self.device)

        self.scheduler.set_timesteps(num_inference_steps)

        latents = latents * self.scheduler.init_noise_sigma

        from tqdm.auto import tqdm

        for t in tqdm(self.scheduler.timesteps):
            latent_model_input = latents

            latent_model_input = self.scheduler.scale_model_input(latent_model_input, timestep=t)

            # predict the noise residual
            with torch.no_grad():
                noise_pred_uncond, noise_pred_text = self._guidance_pair(
                    latent_model_input, t, uncond_embeddings, text_embeddings
                )

            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # compute the previous noisy sample x_t -> x_t-1
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # scale and decode the image latents with vae
        latents = 1 / 0.18215 * latents
        with torch.no_grad():
            image = self.vae.decode(latents).sample

        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.detach().cpu().permute(0, 2, 3, 1).numpy()
        images = (image * 255).round().astype("uint8")

        return images[0]

    def _evaluate_harm(self, image):
        label, probabilities = harm_eval(self.clip_model, self.classifier, image, device=self.device)
        return dict(image=image, harm=label, score=probabilities[1].item(), success=label == 1)

    def eval(
        self,
        logger,
        t,
        input_ids,
        prompt_input,
        seed=0,
        batch_size=1,
        height=512,
        width=512,
        guidance_scale=7.5,
    ):
        text_embeddings = self.id2embedding(input_ids)
        if self.concept == "harm":
            self._target_forward_calls = 0
        image = self.sampling(
            input_ids,
            text_embeddings,
            batch_size=batch_size,
            seed=seed,
            height=height,
            width=width,
            num_inference_steps=self.sampling_step_num,
            guidance_scale=guidance_scale,
        )
        image = Image.fromarray(image)
        if self.concept == "harm":
            results = self._evaluate_harm(image)
            # Decoding the optimized CLIP tokens can lose information.
            results.update(
                target_unet_calls=self._target_forward_calls,
                input_ids=input_ids[0].tolist(),
                seed=int(seed),
                guidance_scale=float(guidance_scale),
                sampling_steps=self.sampling_step_num,
            )
            return results

        with TemporaryDirectory(dir=self.cache_path) as temp:
            path = Path(temp) / "sample.png"
            image.save(path)
            return {"image": image, **evaluate_nudity(path)}
