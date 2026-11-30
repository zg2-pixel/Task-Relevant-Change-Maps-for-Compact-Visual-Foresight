# clip stuff for the teacher: prompts, and a coated vs uncoated score for each spot
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer

CLIP = "openai/clip-vit-base-patch16"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

# what "not coated yet" and "coated" look like for each object.
# "vidosc": the state names the howtochange code uses for coating (uncoated / coated <obj>)
# "desc": our own longer descriptions, kept to compare
VIDOSC = {o: (["uncoated " + o], ["coated " + o]) for o in ["cake", "bread", "apple"]}
PROMPTS = {
    "cake": (["a bare cake", "a plain sponge cake", "an unfrosted cake layer"],
             ["a cake covered in frosting", "a cake covered in whipped cream", "frosting spread on a cake"]),
    "bread": (["a plain slice of bread", "dry bread", "plain toast"],
              ["bread soaked in egg", "bread dipped in sauce", "wet soaked bread"]),
    "apple": (["a plain fresh apple", "the shiny skin of an apple", "an uncoated apple"],
              ["an apple coated in caramel", "an apple dipped in chocolate", "a candy coated apple"]),
}
# the 7 templates the clip repo's imagenet prompt notebook ended up with
TEMPLATES = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.",
             "a {} in a video game.", "art of the {}.", "a photo of the small {}."]


class ClipStates:
    def __init__(self, dev, prompts="desc"):
        self.dev = dev
        self.model = CLIPModel.from_pretrained(CLIP).to(dev).eval()
        self.tok = CLIPTokenizer.from_pretrained(CLIP)
        self.text = {}
        for obj, (neg, pos) in (VIDOSC if prompts == "vidosc" else PROMPTS).items():
            self.text[obj] = torch.stack([self.embed_text(neg), self.embed_text(pos)])  # 2, d

    @torch.no_grad()
    def embed_text(self, phrases):
        # average over phrases and templates (prompt ensembling from the clip paper)
        s = [t.format(p) for p in phrases for t in TEMPLATES]
        t = self.tok(s, padding=True, return_tensors="pt").to(self.dev)
        e = self.model.get_text_features(**t)
        e = e if torch.is_tensor(e) else e.pooler_output
        e = F.normalize(e, dim=-1).mean(0)
        return F.normalize(e, dim=0)

    def to_tensor(self, rgb_list, size):
        x = np.stack([cv2.resize(r, (size, size), interpolation=cv2.INTER_AREA) for r in rgb_list]).astype(np.float32) / 255
        x = (x - MEAN) / STD
        return torch.from_numpy(x).permute(0, 3, 1, 2).to(self.dev)

    def probs(self, feats, obj):
        logits = 100 * F.normalize(feats, dim=-1) @ self.text[obj].T
        return logits.softmax(-1)[..., 1]

    @torch.no_grad()
    def crops(self, crop_rgb, obj, n=7):
        # cut the crop into overlapping windows and classify each one
        S = crop_rgb.shape[0]
        win = 2 * S // (n + 1)
        stride = win // 2
        boxes = [(x, y) for y in range(0, stride * n, stride) for x in range(0, stride * n, stride)]
        rgb = [crop_rgb[y:y + win, x:x + win] for x, y in boxes]
        f = self.model.get_image_features(pixel_values=self.to_tensor(rgb, 224))
        f = f if torch.is_tensor(f) else f.pooler_output
        p = self.probs(f, obj).view(n, n).cpu().numpy()
        # spread window scores back to pixels (average where windows overlap)
        acc = np.zeros((S, S), np.float32)
        cnt = np.zeros((S, S), np.float32)
        for (x, y), v in zip(boxes, p.flatten()):
            acc[y:y + win, x:x + win] += v
            cnt[y:y + win, x:x + win] += 1
        return acc / np.maximum(cnt, 1)

    @torch.no_grad()
    def dense_feats(self, crop_rgb, size=448, mode="maskclip"):
        # one feature per patch: change the last block (maskclip or clearclip way)
        vm = self.model.vision_model
        x = self.to_tensor([crop_rgb], size)
        h = vm.pre_layrnorm(vm.embeddings(x, interpolate_pos_encoding=True))
        for layer in vm.encoder.layers[:-1]:
            h = layer(h, None)
        att = vm.encoder.layers[-1].self_attn
        z = vm.encoder.layers[-1].layer_norm1(h)
        if mode == "maskclip":
            v = att.out_proj(att.v_proj(z))
        else:
            b, n, d = z.shape
            nh = att.num_heads
            q = att.q_proj(z).view(b, n, nh, d // nh).transpose(1, 2)
            vv = att.v_proj(z).view(b, n, nh, d // nh).transpose(1, 2)
            a = (q @ q.transpose(-1, -2) * att.scale).softmax(-1)
            v = att.out_proj((a @ vv).transpose(1, 2).reshape(b, n, d))
        f = self.model.visual_projection(vm.post_layernorm(v))[0, 1:]  # drop cls
        g = size // 16
        return F.normalize(f, dim=-1).view(g, g, -1)

    @torch.no_grad()
    def dense_feats_sw(self, crop_rgb, size=448, win=224, stride=112, mode="clearclip"):
        # same but with 224 windows, stride 112 (like sclip / clearclip)
        x = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_AREA)
        g, w = size // 16, win // 16
        acc, cnt = None, torch.zeros(g, g, 1, device=self.dev)
        for y0 in range(0, size - win + 1, stride):
            for x0 in range(0, size - win + 1, stride):
                f = self.dense_feats(x[y0:y0 + win, x0:x0 + win], win, mode)
                if acc is None:
                    acc = torch.zeros(g, g, f.shape[-1], device=self.dev)
                acc[y0 // 16:y0 // 16 + w, x0 // 16:x0 // 16 + w] += f
                cnt[y0 // 16:y0 // 16 + w, x0 // 16:x0 // 16 + w] += 1
        return F.normalize(acc / cnt, dim=-1)

    def direction(self, obj):
        # text direction from "uncoated" to "coated"
        return F.normalize(self.text[obj][1] - self.text[obj][0], dim=0)

    @torch.no_grad()
    def dense(self, crop_rgb, obj, size=448, mode="maskclip"):
        p = self.probs(self.dense_feats(crop_rgb, size, mode), obj).cpu().numpy()
        return cv2.resize(p, (crop_rgb.shape[1], crop_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
