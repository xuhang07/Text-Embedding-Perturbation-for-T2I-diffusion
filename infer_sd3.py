import torch
import os
from PIL import Image
from diffusers import DDIMScheduler, DDIMInverseScheduler
from utils.scheduling_ddpm import DDPMScheduler
from utils.pipeline_stable_diffusion_xl import StableDiffusionXLPipeline
from utils.pipeline_stable_diffusion import StableDiffusionPipeline
from utils.pipeline_stable_diffusion_3 import StableDiffusion3Pipeline
from functools import partial
import numpy as np
import argparse
import ImageReward as RM
import hpsv2
from diffusers import DPMSolverMultistepScheduler
from verifier import get_verifier
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from utils.resample import resample_latents
from utils.sde_flow import sde_step

def get_args():
    parser = argparse.ArgumentParser(description="args for TEP")

    parser.add_argument('--gamma_1', type=float, default=3.5, help='guidance for denoising process')
    parser.add_argument('--infer_step', type=int, default=20, help='total inference timestep T')
    parser.add_argument('--image_size', type=int, default=1024, help='The size (height and width) of the generated image.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed to determine the initial latent.')
    parser.add_argument('--device', type=str, default='cuda', help='Device where the model inference is performed.')
    parser.add_argument('--save_dir', type=str, default='./output', help='Path to save the generated images.')

    args = parser.parse_args()
    return args

#TODO user could change this list
with open("./prompts_open_image_pref_v1.txt", "r", encoding="utf-8") as f:
    prompt_list = [line.strip() for line in f if line.strip()]

prompt_list = prompt_list[:100]


def get_init_latents(random_seed):
    np.random.seed(int(random_seed))
    torch.manual_seed(int(random_seed))
    torch.cuda.manual_seed(int(random_seed))
    generator = torch.manual_seed(random_seed)
    start_latents = torch.randn(shape, generator=generator, dtype=dtype).to(device)
    return start_latents

def score_model(images,prompt,verifier_name,verifier):
    if verifier_name == 'IR':
        return verifier(prompt,images)
    elif verifier_name == 'HPS':
        return verifier(images,prompt)
    elif verifier_name == 'AS':
        def verifier_batch(images,prompt):
            score_list = [verifier(image) for image in images]
            return score_list
        return verifier_batch(images,prompt)
    elif verifier_name == 'CS':
        def verifier_batch(images,prompt):
            score_list = [verifier(image,prompt) for image in images]
            return score_list
        return verifier_batch(images,prompt)


if __name__ == '__main__':
    #load args
    args = get_args()
    os.makedirs(args.save_dir,exist_ok=True)

    #load model
    dtype = torch.float16
    pipe = StableDiffusion3Pipeline.from_pretrained('stabilityai/stable-diffusion-3.5-medium',torch_dtype = dtype,variant='fp16')
    device = torch.device(args.device)
    pipe = pipe.to(args.device)
    pipe.batch_num=8
    pipe.sde_step = sde_step


    
    


    batch_size = 4
    shape = (batch_size, 16, args.image_size // 8, args.image_size // 8)
    pipe.prompt_num = 4
    combination_list = []
    for method in ['bon','code','svdd','das']:
        for metric in ['AS','CS']:
            if method == 'bon':
                combination_list.append((method,metric,False,1,False,False,False))
                combination_list.append((method,metric,False,1,False,True,False))
            if method == 'code':
                combination_list.append((method,metric,True,4,False,False,False))
                combination_list.append((method,metric,True,4,False,True,True))
            if method == 'svdd':
                combination_list.append((method,metric,True,1,False,False,False))
                combination_list.append((method,metric,True,1,False,True,True))
            if method == 'das':
                combination_list.append((method,metric,True,1,True,False,False))
                combination_list.append((method,metric,True,1,True,True,True))
    for combination in combination_list:
        pipe.method, verifier_name ,pipe.select,pipe.block_size,pipe.resample,pipe.tep_first,pipe.tep_inside = combination
        if pipe.method == 'bon':
            pipe.batch_num = 16
            pipe.ode = False
        else:
            pipe.batch_num = 16
            pipe.ode = False
        
        if pipe.batch_num > batch_size*pipe.prompt_num:
            pipe.batch_num = batch_size*pipe.prompt_num
        if pipe.resample == True:
            pipe.resample_method = resample_latents
        score = 0
        score_list = []
        if pipe.tep_first == True:
            save_dir = os.path.join(args.save_dir, f'sd3_{pipe.method}_w_{verifier_name}')
        else:
            save_dir = os.path.join(args.save_dir, f'sd3_{pipe.method}_{verifier_name}')
        if os.path.exists(save_dir):
            continue
        else:
            os.makedirs(save_dir,exist_ok=True)
        verifier = get_verifier(verifier_name)
        reward_model = partial(score_model,verifier_name=verifier_name,verifier=verifier)
        pipe.verifier = reward_model

        for idx, prompt in enumerate(prompt_list):
            #  
            img_list = []
            shape = (batch_size, 16, args.image_size // 8, args.image_size // 8)
            init_latent = get_init_latents(idx)
            if pipe.method != 'bon':
                init_latent = torch.stack([latent for latent in init_latent for _ in range(pipe.prompt_num)],dim=0).to(device)
                shape = (batch_size*pipe.prompt_num, 16, args.image_size // 8, args.image_size // 8)
            prompts = [prompt]*shape[0]

            pipe.prompt = prompt
            # sd3 best parameters
            pipe.uncond_w = 1.0
            pipe.uncond_k = 0.00
            pipe.cond_w = 0.5
            pipe.cond_k = 0.001

            pipe.bf_eos_weight = 0.05

            pipe.weaken_ratio = 0.3
            pipe.weaken_ratio_delta = 0.01
            
            origin_imgs = pipe(prompt=prompts, height = 1024,width = 1024, guidance_scale = args.gamma_1,
                                        num_inference_steps=args.infer_step,latents=init_latent).images
            
            rewards = reward_model(origin_imgs,prompt)
            max_idx = np.argmax(np.array(rewards))
            origin_imgs[max_idx].save(os.path.join(save_dir,f'{idx}.png'))

            max_reward = np.max(np.array(rewards))
            score+=max_reward
            with open(os.path.join(save_dir, 'reward.txt'), 'a') as f:
                f.write(f'{score}\n')
            
            