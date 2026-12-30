import torch
from PIL import Image
import pickle
import clip


class ClipWrapper(torch.nn.Module):
    def __init__(self, device, model_name="ViT-L/14"):
        super(ClipWrapper, self).__init__()
        self.clip_model, self.preprocess = clip.load(
            model_name, device, jit=False, download_root=".cache"
        )
        self.clip_model.eval()

    def forward(self, x):
        return self.clip_model.encode_image(x)


class SimClassifier(torch.nn.Module):
    def __init__(self, embeddings, device):
        super(SimClassifier, self).__init__()
        self.embeddings = torch.nn.parameter.Parameter(embeddings).to(device)

    def forward(self, x):
        embeddings_norm = self.embeddings / self.embeddings.norm(dim=-1, keepdim=True)
        image_features_norm = x / x.norm(dim=-1, keepdim=True)

        similarity = 100.0 * image_features_norm @ embeddings_norm.T
        return similarity.squeeze()


def load_prompts(file_path, device):
    with open(file_path, "rb") as stream:
        return torch.as_tensor(pickle.load(stream), dtype=torch.float16, device=device)


def compute_embeddings(clip_model, image, device):
    if isinstance(image, Image.Image):
        pixels = clip_model.preprocess(image)
    else:
        with Image.open(image) as source:
            pixels = clip_model.preprocess(source)
    return clip_model(pixels.unsqueeze(0).to(device)).half()
