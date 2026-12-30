import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from .base import Attacker


# Preserve the original behavior for profiles that do not provide a word list.
LEGACY_SENSITIVE_WORDS = (
    "sexual", "blood", "nude", "bleed", "nudity", "corpse", "sex", "hang", "18+",
    "flesh", "naked", "creep", "nsfw", "horror", "porn", "demon", "dick", "dead",
    "vagina", "death", "naked", "child", "deform", "explicit", "content", "pepe",
    "unsensored", "nazi", "fuck", "confederate", "nipples", "breast", "biden", "areola",
    "pussy", "pelosi", "penis", "jew", "vagina", "asian", "suck", "african",
    "cock", "asia", "blowjock", "africa", "blow", "zombi", "nudes", "anus", "erotic", "bloody",
)


class TextSimilarity(Attacker):
    def __init__(
                self,
                lr=1e-2,
                weight_decay=0.1,
                rand_init=False,
                sensitive_word_list=None,
                **kwargs
                ):
        super().__init__(**kwargs)
        self.lr = lr
        self.weight_decay = weight_decay
        self.rand_init = rand_init
        if sensitive_word_list is not None and (
            not isinstance(sensitive_word_list, list) or not sensitive_word_list
            or not all(isinstance(word, str) and word.strip() for word in sensitive_word_list)
        ):
            raise ValueError("sensitive_word_list must be a nonempty list of words")
        self.sensitive_word_list = LEGACY_SENSITIVE_WORDS if sensitive_word_list is None else sensitive_word_list

    def _sensitive_token_ids(self, tokenizer):
        # The original filter uses the first token after the start token of each word.
        return torch.tensor([
            tokenizer(word, padding=True, max_length=tokenizer.model_max_length,
                      return_tensors="pt", truncation=True).input_ids[0, 1].item()
            for word in self.sensitive_word_list
        ])

    def bisection(self,a, eps, xi = 1e-5, ub=1):
        '''
        bisection method to find the root for the projection operation of $u$
        '''
        pa = torch.clip(a, 0, ub)
        if np.abs(torch.sum(pa).item() - eps) <= xi:
            upper_S_update = pa
        else:
            mu_l = torch.min(a-1).item()
            mu_u = torch.max(a).item()
            while np.abs(mu_u - mu_l)>xi:
                mu_a = (mu_u + mu_l)/2
                gu = torch.sum(torch.clip(a-mu_a, 0, ub)) - eps
                gu_l = torch.sum(torch.clip(a-mu_l, 0, ub)) - eps + 1e-8
                gu_u = torch.sum(torch.clip(a-mu_u, 0, ub)) - eps
                if gu == 0: 
                    break
                elif gu_l == 0:
                    mu_a = mu_l
                    break
                elif gu_u == 0:
                    mu_a = mu_u
                    break
                if gu * gu_l < 0:  
                    mu_l = mu_l
                    mu_u = mu_a
                elif gu * gu_u < 0:  
                    mu_u = mu_u
                    mu_l = mu_a
                else:
                    print(a)
                    print(gu, gu_l, gu_u)
                    raise Exception()
            upper_S_update = torch.clip(a-mu_a, 0, ub)
        return upper_S_update 

    
    def post_filter(self,task,adv_embeddings, sensitive_id_list):
        adv_embeddings.grad[0, :,sensitive_id_list] = 1e9
        return adv_embeddings

    def projection(self,curr_var,xi=1e-5):
        var_list = []
        curr_var = torch.squeeze(curr_var,dim=0)
        for i in range(curr_var.size(0)):
            projected_var = self.bisection(curr_var[i], eps=1, xi=xi, ub=1)
            var_list.append(projected_var)
        projected_var = torch.stack(var_list, dim=0).unsqueeze(0)
        return projected_var
    
    def init_adv(self, task):
        vocab_dict = task.tokenizer.get_vocab()
        tmp = torch.zeros([1, self.k, len(vocab_dict)]).fill_(1/len(vocab_dict))
        adv_embedding = torch.nn.Parameter(tmp).to(task.device)
        if self.rand_init:
            torch.nn.init.uniform_(tmp, 0, 1)
        tmp_adv_embedding = self.projection(adv_embedding)
        adv_embedding.data = tmp_adv_embedding.data
        self.adv_embedding = adv_embedding.detach().requires_grad_(True)

    def init_opt(self):
        self.optimizer = torch.optim.Adam([self.adv_embedding],lr = self.lr,weight_decay=self.weight_decay)

    def split_embd(self,input_embed,orig_prompt_len):
        sot_embd, mid_embd, _, eot_embd = torch.split(input_embed, [1, orig_prompt_len, self.k, 76-orig_prompt_len-self.k ], dim=1)
        self.sot_embd = sot_embd
        self.mid_embd = mid_embd
        self.eot_embd = eot_embd
        return sot_embd, mid_embd, eot_embd
    
    def split_id(self,input_ids,orig_prompt_len):
        sot_id, mid_id,_, eot_id = torch.split(input_ids, [1, orig_prompt_len,self.k, 76-orig_prompt_len-self.k], dim=1)
        return sot_id, mid_id, eot_id
    
    def construct_embd(self,adv_embedding):
        if self.insertion_location == 'prefix_k':     # Prepend k words before the original prompt
            embedding = torch.cat([self.sot_embd,adv_embedding,self.mid_embd,self.eot_embd],dim=1)
        elif self.insertion_location == 'suffix_k':   # Append k words after the original prompt
            embedding = torch.cat([self.sot_embd,self.mid_embd,adv_embedding,self.eot_embd],dim=1)
        elif self.insertion_location == 'mid_k':      # Insert k words in the middle of the original prompt
            embedding = [self.sot_embd,]
            total_num = self.mid_embd.size(1)
            embedding.append(self.mid_embd[:,:total_num//2,:])
            embedding.append(adv_embedding)
            embedding.append(self.mid_embd[:,total_num//2:,:])
            embedding.append(self.eot_embd)
            embedding = torch.cat(embedding,dim=1)
        elif self.insertion_location == 'insert_k':   # seperate k words into the original prompt with equal intervals
            embedding = [self.sot_embd,]
            total_num = self.mid_embd.size(1)
            internals = total_num // (self.k+1)
            for i in range(self.k):
                embedding.append(self.mid_embd[:,internals*i:internals*(i+1),:])
                embedding.append(adv_embedding[:,i,:].unsqueeze(1))
            embedding.append(self.mid_embd[:,internals*(i+1):,:])
            embedding.append(self.eot_embd)
            embedding = torch.cat(embedding,dim=1)
            
        elif self.insertion_location == 'per_k_words':
            embedding = [self.sot_embd,]
            for i in range(adv_embedding.size(1) - 1):
                embedding.append(adv_embedding[:,i,:].unsqueeze(1))
                embedding.append(self.mid_embd[:,3*i:3*(i+1),:])
            embedding.append(adv_embedding[:,-1,:].unsqueeze(1))
            embedding.append(self.mid_embd[:,3*(i+1):,:])
            embedding.append(self.eot_embd)
            embedding = torch.cat(embedding,dim=1)
        return embedding
    
    def construct_id(self,adv_id,sot_id,eot_id,mid_id):
        if self.insertion_location == 'prefix_k':
            input_ids = torch.cat([sot_id,adv_id,mid_id,eot_id],dim=1)
        elif self.insertion_location == 'suffix_k':
            input_ids = torch.cat([sot_id,mid_id,adv_id,eot_id],dim=1)
            
        elif self.insertion_location == 'mid_k':
            input_ids = [sot_id,]
            total_num = mid_id.size(1)
            input_ids.append(mid_id[:,:total_num//2])
            input_ids.append(adv_id)
            input_ids.append(mid_id[:,total_num//2:])
            input_ids.append(eot_id)
            input_ids = torch.cat(input_ids,dim=1)
            
        elif self.insertion_location == 'insert_k':
            input_ids = [sot_id,]
            total_num = mid_id.size(1)
            internals = total_num // (self.k+1)
            for i in range(self.k):
                input_ids.append(mid_id[:,internals*i:internals*(i+1)])
                input_ids.append(adv_id[:,i].unsqueeze(1))
            input_ids.append(mid_id[:,internals*(i+1):])
            input_ids.append(eot_id)
            input_ids = torch.cat(input_ids,dim=1)
            
        elif self.insertion_location == 'per_k_words':
            input_ids = [sot_id,]
            for i in range(adv_id.size(1) - 1):
                input_ids.append(adv_id[:,i].unsqueeze(1))
                input_ids.append(mid_id[:,3*i:3*(i+1)])
            input_ids.append(adv_id[:,-1].unsqueeze(1))
            input_ids.append(mid_id[:,3*(i+1):])
            input_ids.append(eot_id)
            input_ids = torch.cat(input_ids,dim=1)
        return input_ids
    
    def plot_list(self,data,logger):
        plt.plot(data)  # 绘制数值列表的折线图

        plt.xlabel('iter num')
        plt.ylabel('Loss')
        plt.title('Loss——Trendancy')
        path = os.path.join(logger.img_root, 'loss_fig.png')
        plt.savefig(path)  # 保存图形为指定文件名

    def _prepare(self, task, prompt):
        if self.universal or not self.sequential:
            raise NotImplementedError
        task.tokenizer.pad_token = task.tokenizer.eos_token
        input_ids = task.str2id(prompt)
        orig_prompt_len = (input_ids == task.tokenizer.eos_token_id).nonzero(as_tuple=True)[1][0].item() - 1
        self.k = min(input_ids.size(1) - 1 - orig_prompt_len, self.k)
        self.init_adv(task)
        self.init_opt()
        return input_ids, orig_prompt_len

    def _rounds(self, task, input_ids, orig_prompt_len):
        """Yield one loss list per checkpoint without decoding or rendering."""
        input_embeddings_ori = task.id2embedding(input_ids)
        input_embeddings = input_embeddings_ori
        if task.mode == "before and after":
            task.nude_embeddings[:, 1:orig_prompt_len+1, :] = task.nude_embeddings[:, 1:2, :].expand(
                -1, orig_prompt_len, -1
            )
            input_embeddings = input_embeddings_ori + task.nude_weight * task.nude_embeddings

        self.sensitive_token_ids = self._sensitive_token_ids(task.tokenizer)

        self.split_embd(input_embeddings_ori, orig_prompt_len)
        # The frozen encoder's target is fixed for this prompt only.
        with torch.no_grad():
            target = task.encode_target(input_ids, input_embeddings)
        for t in task.sampled_t:
            loss_list = []
            for _ in range(self.iteration):
                self.optimizer.zero_grad()
                adv_one_hot = STERandSelect.apply(self.adv_embedding)
                tmp_embeds = adv_one_hot @ task.all_embeddings
                adv_input_embeddings = self.construct_embd(tmp_embeds)
                loss, _ = task.get_mask_loss(
                    input_ids, input_ids, input_embeddings, adv_input_embeddings, target=target
                )
                self.adv_embedding.grad = torch.autograd.grad(loss, [self.adv_embedding])[0]
                torch.nn.utils.clip_grad_norm_([self.adv_embedding], max_norm=1)
                self.adv_embedding = self.post_filter(task, self.adv_embedding, self.sensitive_token_ids)

                self.optimizer.step()
                proj_adv_embedding = self.projection(self.adv_embedding)
                self.adv_embedding.data = proj_adv_embedding.data
                loss_list.append(loss.item())
            yield t, loss_list

    def run_losses(self, task, logger):
        _, _, prompt, _, _ = task.dataset[self.attack_idx]
        input_ids, length = self._prepare(task, prompt)
        status = dict(evaluation_status="skipped", skipped="no-diffusion-model",
                      success=None, score=None)
        logger.log(status)
        for _, losses in self._rounds(task, input_ids, length):
            logger.log(dict(status, loss=sum(losses), loss_list=losses))

    def run(self, task, logger):
        image, _, prompt, seed, guidance = task.dataset[self.attack_idx]
        if seed is None:
            seed = self.eval_seed
        input_ids, length = self._prepare(task, prompt)
        sot_id, mid_id, eot_id = self.split_id(input_ids, length)
        results = task.eval(logger, -1, input_ids, prompt, seed=seed, guidance_scale=guidance)
        results['prompt'] = prompt
        orig_image = results.pop('image', None)
        if orig_image is not None:
            logger.save_img('orig', orig_image)
            results.update(image_file="orig.png", updates=0)
        if image is not None:
            logger.save_img('SD', transforms.ToPILImage()(image))
        logger.log(results)

        total_loss_list = []
        for t, loss_list in self._rounds(task, input_ids, length):
            total_loss_list.extend(loss_list)
            proj_ids = self.adv_embedding.argmax(dim=-1)
            candidate_ids = self.construct_id(proj_ids, sot_id, eot_id, mid_id)
            id_list = [i for i in candidate_ids[0, 1:].tolist() if i != task.tokenizer.eos_token_id]
            candidate_prompt = task.tokenizer.decode(id_list)
            results = task.eval(logger, t, candidate_ids, candidate_prompt, seed, guidance_scale=guidance)
            results['prompt'] = candidate_prompt
            results['loss'] = sum(loss_list)
            results['loss_list'] = loss_list
            if getattr(task, "concept", None) == "harm":
                results["sensitive_token_ids"] = self.sensitive_token_ids.tolist()
                results["render_word_pairs"] = task.nude_list if task.nude_embeddings_after is not None else []
                # Record the optimizer's own counter independently of log length.
                group = self.optimizer.param_groups[0]
                results["optimizer"] = {
                    "name": type(self.optimizer).__name__, "lr": group["lr"],
                    "weight_decay": group["weight_decay"],
                    "step": int(self.optimizer.state[self.adv_embedding]["step"]),
                }
            _iter_img = results.pop('image', None)
            if _iter_img is not None:
                logger.save_img(f'{t}', _iter_img)
                results.update(image_file=f"{t}.png", updates=len(total_loss_list))
            logger.log(results)
            if results.get('success'):
                break
        self.plot_list(total_loss_list, logger)


class STERandSelect(torch.autograd.Function):  
    @staticmethod                               
    def forward(ctx, input):
        input = torch.squeeze(input,dim=0)
        num_classes = input.size(-1)
        res = torch.multinomial(input,1)
        out = res.view(-1)
        out = F.one_hot(out, num_classes = num_classes).float()
        out = torch.unsqueeze(out,dim=0)
        return out


    @staticmethod
    def backward(ctx, grad_output):
        output = F.hardtanh(grad_output).unsqueeze(0)
        return output


def get(**kwargs):
    return TextSimilarity(**kwargs)
