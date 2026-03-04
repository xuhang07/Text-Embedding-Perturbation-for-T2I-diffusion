import torch
import os
from PIL import Image
from diffusers import DDIMScheduler, DDIMInverseScheduler,DDPMScheduler
# from utils.scheduling_ddpm import DDPMScheduler
from utils.pipeline_stable_diffusion_xl import StableDiffusionXLPipeline
from utils.pipeline_stable_diffusion import StableDiffusionPipeline
from functools import partial
import numpy as np
import argparse
import ImageReward as RM
import hpsv2
# import t2v_metrics
from diffusers import DPMSolverMultistepScheduler
from verifier import get_verifier
import torch.nn.functional as F

from transformers import CLIPProcessor, CLIPModel

def get_args():
    parser = argparse.ArgumentParser(description="args for TEP")

    parser.add_argument('--gamma_1', type=float, default=7.5, help='guidance for denoising process')
    parser.add_argument('--infer_step', type=int, default=20, help='total inference timestep T')
    parser.add_argument('--image_size', type=int, default=512, help='The size (height and width) of the generated image.')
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

def generate_neighbors(base_noise, threshold=0.95, num_neighbors=4):

    device = base_noise.device
    dtype = base_noise.dtype
    
    base_noise = base_noise.float()
    
    flat_noise = base_noise.flatten(1) 
    norm = torch.norm(flat_noise, dim=1, keepdim=True)  
    unit = flat_noise / norm.clamp_min(1e-6) 

    rand_vec = torch.randn(
        num_neighbors, 
        flat_noise.size(1), 
        device=device, 
        dtype=torch.float32
    )
    
    threshold_tensor = torch.tensor(threshold, device=device, dtype=torch.float32)
    sqrt_part = torch.sqrt(1 - threshold_tensor**2) 
    
    ortho = rand_vec - torch.matmul(rand_vec, unit.T) * unit 
    ortho = F.normalize(ortho, dim=1) 

    neighbors = norm * (threshold_tensor * unit + sqrt_part * ortho)
    neighbors = neighbors.view(-1, *base_noise.shape[1:]) 
    
    return torch.cat([base_noise, neighbors], dim=0).to(dtype=dtype)

if __name__ == '__main__':
    #load args
    args = get_args()
    os.makedirs(args.save_dir,exist_ok=True)
    os.makedirs('reward_list',exist_ok=True)
    assert args.lambda_step < args.infer_step

    #load model
    dtype = torch.float16
    # pipe = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=dtype,
    #                                                  variant='fp16',
    #                                                  safety_checker=None, requires_safety_checker=False)
    
    pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1-base", torch_dtype=dtype,
                                                     variant='fp16',
                                                     safety_checker=None, requires_safety_checker=False)
    device = torch.device(args.device)
    pipe = pipe.to(args.device)
    pipe.sde_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    pipe.ode_scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    
    pipe.sde_scheduler.set_timesteps(args.infer_step,device)
    pipe.ode_scheduler.set_timesteps(args.infer_step,device)
    pipe.batch_num=8


    verifier_name = 'CS'
    verifier = get_verifier(verifier_name)
    reward_model = partial(score_model,verifier_name=verifier_name,verifier=verifier)
    pipe.verifier = reward_model
    



    #initial latent x_{T}
    prompt_num=5
    pipe.prompt_num = 4
    score = 0
    score_list = []

    pipe.select = False
    pipe.block_size = 1
    pipe.resample = False
    pipe.tep_first = True
    pipe.tep_inside = False
    if pipe.select == True:
        pipe.scheduler = pipe.sde_scheduler
    else:
        pipe.scheduler = pipe.ode_scheduler
    
    search_num = 4

    for idx, prompt in enumerate(prompt_list):
        #  
        img_list = []
        os.makedirs(os.path.join(args.save_dir,f'{idx}'),exist_ok=True)
        max_rewards = -100
        search_round = 0
        is_improve = False
        while search_round <search_num:
            batch_size = 1
            shape = (batch_size, 4, args.image_size // 8, args.image_size // 8)
            print(is_improve)
            if is_improve == False:
                init_latent = get_init_latents(idx+search_round)
            else:
                init_latent = max_noise
            noise_pool = generate_neighbors(
                init_latent, 
                threshold=0.95,
                num_neighbors=4
            )

            prompts = [prompt]*noise_pool.shape[0]

            pipe.prompt = prompt
            pipe.uncond_w = 0.2
            pipe.uncond_k = 0.00
            pipe.cond_w = 0.2
            pipe.cond_k = 0.001
            pipe.bf_eos_weight = 0.0
            pipe.weaken_ratio = 0.3
            pipe.weaken_ratio_delta = 0.01

            
            origin_imgs = pipe(prompt=prompts, shape=shape, guidance_scale = args.gamma_1,
                                        num_inference_steps=args.infer_step,latents=noise_pool).images

            
            rewards = reward_model(origin_imgs,prompt)
            max_idx = np.argmax(np.array(rewards))
            is_improve = False
            if rewards[max_idx]>max_rewards:
                max_rewards = rewards[max_idx]
                max_noise = noise_pool[max_idx].unsqueeze(0)
                max_img = origin_imgs[max_idx]
                is_improve = True
            else:
                is_improve = False
            search_round += 1
            

        score+=max_rewards
        print(f'{idx}:{score}')
                

    print(score/len(prompt_list))
    print('The End!')
