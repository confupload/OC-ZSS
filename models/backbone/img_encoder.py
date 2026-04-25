import math
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.nn import Dropout
from torch import nn
from mmseg.models.builder import BACKBONES
from functools import reduce
from operator import mul

from .model_utils import LayerNorm, Transformer
import dino.vision_transformer as vit


class UnNormalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image):
        image2 = torch.clone(image)
        for t, m, s in zip(image2, self.mean, self.std):
            t.mul_(s).add_(m)
        return image2


@BACKBONES.register_module()
class CLIPVisionTransformer(nn.Module):

    def __init__(self,
                 input_resolution=224,
                 patch_size=32,
                 width=768,
                 layers=12,
                 heads=12,
                 output_dim=512,
                 drop_path_rate=0.0,
                 out_indices=[3, 5, 7, 11],
                 pretrained=None,
                 get_embeddings=False,
                 num_tokens=20,
                 prompt_dim=512,
                 total_d_layer=11,
                 region_level_bridge_size=6,
                 **kwargs):
        super().__init__()
        self.pretrained = pretrained
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=3,
                               out_channels=width,
                               kernel_size=patch_size,
                               stride=patch_size,
                               bias=False)

        scale = width**-0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(
            (input_resolution // patch_size)**2 + 1, width))
        self.spatial_size = input_resolution // patch_size
        self.ln_pre = LayerNorm(width)
        self.get_embeddings = get_embeddings
        self.num_layers = layers

        ## Setting of visual prompt tuning
        self.num_tokens = num_tokens
        self.prompt_dim = prompt_dim
        self.total_d_layer = total_d_layer

        self.region_level_bridge_size = region_level_bridge_size

        self.region_level_bridge_hw = int(
            math.sqrt(self.region_level_bridge_size))
        self.region_level_bridge = nn.Parameter(torch.zeros(
            self.region_level_bridge_size, prompt_dim),
                                                requires_grad=True)

        self.dino = vit.dino_vitb16(pretrained=True)
        self.dino.eval()
        self.dino.half()
        for param in self.dino.parameters():
            param.requires_grad = True

        self.unnorm = UnNormalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        visual_mask = self.gen_attention_mask(stride=self.spatial_size //
                                             self.region_level_bridge_hw)
        self.nheads = heads
        self.transformer = Transformer(
            width,
            layers,
            heads,
            drop_path_rate=drop_path_rate,
            #attn_mask=visual_mask,
        )

        self.out_indices = out_indices

        if get_embeddings:
            self.ln_post = LayerNorm(width)
            self.proj = nn.Parameter(scale * torch.randn(width, output_dim))
        
        self.sampler = np.random.RandomState(1289)

        # Add the prompt parameters
        self._init_prompt(patch_size, self.num_tokens, self.prompt_dim,
                          self.total_d_layer)

    def gen_attention_mask(self, stride):
        # cls, vpt, image feature, region level bridge
        att_size = 1 + self.num_tokens + self.spatial_size**2 + self.region_level_bridge_size
        rlb_index = -self.region_level_bridge_size
        visual_mask = torch.zeros((att_size, att_size),
                                  requires_grad=False,
                                  dtype=torch.float32)
        visual_mask[:, rlb_index:] = float("-inf")
        visual_mask[rlb_index:, :] = float("-inf")
        # gen att_size * att_size index
        for i in range(self.region_level_bridge_hw):
            for j in range(self.region_level_bridge_hw):
                tmp_mask = torch.zeros((self.spatial_size, self.spatial_size),
                                       requires_grad=False)
                tmp_mask[i * stride:(i + 1) * stride,
                         j * stride:(j + 1) * stride] = 1

                idx = tmp_mask.flatten().nonzero() + self.num_tokens + 1
                visual_mask[rlb_index + i * self.region_level_bridge_hw + j,
                            idx] = 0

                visual_mask[idx, rlb_index + i * self.region_level_bridge_hw +
                            j] = 0

        for i in range(self.region_level_bridge_size):
            visual_mask[rlb_index + i, rlb_index + i] = 0

        # import cv2
        # cv2.imwrite('visual_mask.png', (visual_mask.numpy() + 1) * 255)

        return visual_mask

    def _init_prompt(self, patch, num_tokens, prompt_dim, total_d_layer):
        patch_size = []
        patch_size.append(patch)
        patch_size.append(patch)
        val = math.sqrt(
            6. / float(3 * reduce(mul, patch_size, 1) + prompt_dim))  # noqa

        if total_d_layer >= 0:
            self.prompt_embeddings = nn.Parameter(
                torch.zeros(1, num_tokens, prompt_dim))
            # xavier_uniform initialization
            nn.init.uniform_(self.prompt_embeddings.data, -val, val)

            if total_d_layer > 0:  # noqa
                self.deep_prompt_embeddings = nn.Parameter(
                    torch.zeros(total_d_layer, num_tokens, prompt_dim))
                # xavier_uniform initialization
                nn.init.uniform_(self.deep_prompt_embeddings.data, -val, val)

            self.prompt_proj = nn.Linear(prompt_dim, prompt_dim)
            nn.init.kaiming_normal_(self.prompt_proj.weight,
                                    a=0,
                                    mode='fan_out')
            self.prompt_norm = LayerNorm(prompt_dim, eps=1e-6)
            self.prompt_dropout = Dropout(0.1)

    def init_weights(self, pretrained=None):
        pretrained = pretrained or self.pretrained
        if isinstance(pretrained, str):
            checkpoint = torch.jit.load(
                pretrained, map_location='cpu').float().state_dict()

            state_dict = {}

            for k in checkpoint.keys():
                if k.startswith('visual.'):
                    new_k = k.replace('visual.', '')
                    state_dict[new_k] = checkpoint[k]

            if 'positional_embedding' in state_dict.keys():
                if self.positional_embedding.shape != state_dict[
                        'positional_embedding'].shape:
                    # (1025, 768)                      (197, 768)
                    print(
                        f'Resize the pos_embed shape from {state_dict["positional_embedding"].shape} to {self.positional_embedding.shape}'
                    )
                    cls_pos = state_dict["positional_embedding"][0:1, :]

                    spatial_pos = F.interpolate(
                        state_dict["positional_embedding"][
                            1:,
                        ].reshape(1, 14, 14, 768).permute(0, 3, 1, 2),
                        size=(self.spatial_size, self.spatial_size),
                        mode='bilinear')
                    spatial_pos = spatial_pos.reshape(
                        768,
                        self.spatial_size * self.spatial_size).permute(1, 0)
                    positional_embedding = torch.cat([cls_pos, spatial_pos],
                                                     dim=0)
                    state_dict['positional_embedding'] = positional_embedding
                    assert self.positional_embedding.shape == state_dict[
                        'positional_embedding'].shape

            u, w = self.load_state_dict(state_dict, False)
            print(u, w, 'are misaligned params in vision transformer')

            # init self.region_level_bridge by cls_token
            region_level_bridge_init = state_dict['class_embedding'].repeat(
                self.region_level_bridge_size, 1)

            self.region_level_bridge.data = region_level_bridge_init + cls_pos.repeat(
                self.region_level_bridge_size, 1)


    def generate_mask(self, feats, clust_num=16):
        B, n, c = feats.shape
        batch_labels = []
        visual_masks = []

        B, dc = feats.shape[0], feats.shape[-1]
        dh = dw = int(feats.shape[1] ** 0.5)

        # feats = feats.transpose(-1, -2).reshape(B, dc, dh, dw)
        # feats = F.interpolate(feats, self.spatial_size)
        # feats = feats.flatten(-2, -1).transpose(-2, -1)

        for b in range(B):

            att_size = 1 + self.num_tokens + self.spatial_size**2 + self.region_level_bridge_size
            rlb_index = -self.region_level_bridge_size
            visual_mask = torch.zeros((att_size, att_size),
                                    requires_grad=False,
                                    dtype=torch.float32)
            visual_mask[:, rlb_index:] = float("-inf")
            visual_mask[rlb_index:, :] = float("-inf")
            
            # Iteratively select farthest points as centers of background local regions
            all_centers = []
            first = True
            pts = feats[b]#torch.stack(torch.where(bg_mask_i), dim=1)     # [N, 2]
            for _ in range(clust_num):
                if first:
                    i = self.sampler.choice(pts.shape[0])
                    first = False
                else:
                    dist = pts.reshape(-1, 1, c) - torch.stack(all_centers, dim=0).reshape(1, -1, c)
                    # choose the farthest point
                    i = torch.argmax((dist ** 2).sum(-1).min(1)[0])
                    
                pt = pts[i]   # center y, x
                all_centers.append(pt)
            
            # Assign bg labels for bg pixels
            dist = pts.reshape(-1, 1, c) - torch.stack(all_centers, dim=0).reshape(1, -1, c)
            labels = torch.argmin((dist ** 2).sum(-1), dim=1)
            
            for i in range(clust_num):
                idx = (labels==i).nonzero() + self.num_tokens + 1
                visual_mask[rlb_index + i, idx] = 0
                visual_mask[idx, rlb_index + i] = 0
                visual_mask[rlb_index + i, rlb_index + i] = 0

            
            visual_masks.append(visual_mask)
            batch_labels.append(labels)
            
            # # Compute bg prototypes
            # one_feat = feats[b]  # [N, c]
            # for i in range(clust_num):
            #     proto = one_feat[labels == i].mean(0)    # [c]
            #     protos.append(proto)

            # #protos = [p.unsqueeze(0) for p in protos]
            # protos = torch.stack(protos, dim=0)   # [c, k]
            # batch_protos.append(protos)
        batch_labels = torch.stack(batch_labels, dim=0)  # [B, c, k]
        visual_masks = torch.stack(visual_masks, dim=0)
        visual_masks = visual_masks.unsqueeze(1).expand(-1, self.nheads, -1, -1)
        visual_masks = visual_masks.flatten(0, 1)
        
        return visual_masks, batch_labels
    
    
    def get_intermediate_layers(self, x, n=12):
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        
        features = []
        for i, blk in enumerate(self.transformer.resblocks):
            x = blk(x)
            if i < n:
                features.append(x.permute(1, 0, 2))
        
        return features
            

    def forward(self, x: torch.Tensor):

        imgs_norm = [self.norm(self.unnorm(x[i])) for i in range(len(x))]
        imgs_norm = torch.stack(imgs_norm, dim=0)

        imgs_norm = imgs_norm.half()
        
        with torch.no_grad():
            dino_feat = self.dino.get_intermediate_layers(imgs_norm, n=12)
            dino_feat = dino_feat[-1]
            dino_feat = dino_feat / dino_feat.norm(dim=-1, keepdim=True)
            attn_mask, clust_labels = self.generate_mask(dino_feat[:, 1:], self.region_level_bridge_size)

        x = self.conv1(x)
        B, C, H, W = x.shape
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([
            self.class_embedding.to(x.dtype) + torch.zeros(
                x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x
        ],
                      dim=1)

        pos = self.positional_embedding.to(x.dtype)
        cls_pos = pos[0, :] + self.class_embedding.to(x.dtype)
        spatial_pos = F.interpolate(pos[
            1:,
        ].reshape(1, self.spatial_size, self.spatial_size,
                  C).permute(0, 3, 1, 2),
                                    size=(H, W),
                                    mode='bilinear')
        spatial_pos = spatial_pos.reshape(1, C, H * W).permute(0, 2, 1)
        pos = torch.cat([cls_pos.reshape(1, 1, C), spatial_pos], dim=1)
        x = x + pos
        
        # with torch.no_grad():
        #     dino_feat = self.get_intermediate_layers(x, n=12)
        #     dino_feat = torch.cat(dino_feat, dim=0)
        #     dino_feat = dino_feat / dino_feat.norm(dim=-1, keepdim=True)
        #     attn_mask, clust_labels = self.generate_mask(dino_feat[:, 1:], self.region_level_bridge_size)

        # x concat self.region_level_bridge
        x = torch.cat([x, self.region_level_bridge.expand(B, -1, -1)], dim=1)

        x = self.ln_pre(x)

        if self.total_d_layer >= 0:
            # concat prompt
            x = torch.cat((x[:, :1, :],
                           self.prompt_dropout(
                               self.prompt_proj(self.prompt_embeddings).expand(
                                   B, -1, -1)), x[:, 1:, :]),
                          dim=1)

        x = x.permute(1, 0, 2)

        features = []
        outs = []
        if self.total_d_layer == 0:  #shallow
            for i, blk in enumerate(self.transformer.resblocks):
                x = blk(x, attn_mask=attn_mask)
                if len(self.out_indices) > 1:
                    if i in self.out_indices:
                        xp = x.permute(1, 0,
                                       2)[:, 1 + self.num_tokens:, :].permute(
                                           0, 2, 1).reshape(B, -1, H, W)
                        features.append(xp.contiguous())
        elif self.total_d_layer > 0:  # deep
            x, features = self.forward_deep_prompt(x, features, H, W, attn_mask=attn_mask)

        if self.get_embeddings:
            x = x.permute(1, 0, 2)
            x = self.ln_post(x)
            x = x @ self.proj

            global_embedding = x[:, 0]
            visual_embedding = x[:, 1 + self.num_tokens:-self.
                                 region_level_bridge_size].reshape(
                                     B, H, W, -1).permute(0, 3, 1, 2)
            region_level_bridge = x[:,
                                    -self.region_level_bridge_size:]

            if len(self.out_indices) == 1:
                visual_embedding = visual_embedding / visual_embedding.norm(
                    dim=1, keepdim=True)
                features.append(visual_embedding)

            outs.append(tuple(features))
            global_embedding = global_embedding / global_embedding.norm(
                dim=1, keepdim=True)
            outs.append(global_embedding)
            region_level_bridge = region_level_bridge / region_level_bridge.norm(
                dim=-1, keepdim=True)
            outs.append(region_level_bridge)
            outs.append(clust_labels)
        return outs

    def forward_deep_prompt(self,
                            embedding_output,
                            features,
                            H,
                            W,
                            out_last=False,
                            attn_mask=None):
        B = embedding_output.shape[1]

        for i in range(self.num_layers):
            if i == 0:
                hidden_states = self.transformer.resblocks[i](embedding_output, attn_mask=attn_mask)
            elif i <= self.deep_prompt_embeddings.shape[0]:
                deep_prompt_emb = self.prompt_dropout(
                    self.prompt_proj(
                        self.deep_prompt_embeddings[i - 1]).expand(
                            B, -1, -1)).permute(1, 0, 2)
                hidden_states = torch.cat(
                    (hidden_states[:1, :, :], deep_prompt_emb,
                     hidden_states[(1 + self.num_tokens):, :, :]),
                    dim=0)
                hidden_states = self.transformer.resblocks[i](hidden_states, attn_mask=attn_mask)
            else:
                hidden_states = torch.cat(
                    (hidden_states[:1, :, :],
                     hidden_states[(1 + self.num_tokens):, :, :]),
                    dim=0)
                hidden_states = self.transformer.resblocks[i](hidden_states, attn_mask=attn_mask)

            if len(self.out_indices) > 1:
                if i in self.out_indices:
                    xp = hidden_states.permute(
                        1, 0, 2)[:,
                                 (1 + self.num_tokens
                                  ):-self.region_level_bridge_size, :].permute(
                                      0, 2, 1).reshape(B, -1, H, W)
                    features.append(xp.contiguous())

            if i == (self.num_layers - 2):
                before_last_feats = self.prompt_norm(hidden_states)

        encoded = torch.concat(
            (self.prompt_norm(
                hidden_states[:-self.region_level_bridge_size, :, :]),
             hidden_states[-self.region_level_bridge_size:, :, :]),
            dim=0)
        if out_last:
            return before_last_feats
        else:
            return encoded, features




