import ImageReward as RM
from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip
import hpsv2
from torchmetrics.multimodal.clip_score import CLIPScore
import torch
import torchvision.transforms as T
from typing import List
from PIL import Image
def get_verifier(verifier_name):
    if verifier_name == 'IR':
        reward_model = RM.load('ImageReward.pt')
        return reward_model.score
    elif verifier_name == 'HPS':
        reward_model = hpsv2
        return reward_model.score
    elif verifier_name == 'AS':
        reward_model = AS_verifier()
        return reward_model.score
    elif verifier_name == 'CS':
        reward_model = CLIPScorer()
        return reward_model.score



class AS_verifier:
    def __init__(self):
        self.model, self.preprocessor = convert_v2_5_from_siglip(
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
        self.model = self.model.to(torch.bfloat16).cuda()
    
    def score(self,image):
        pixel_values = (
                self.preprocessor(images=image, return_tensors="pt")
                .pixel_values.to(torch.bfloat16)
                .cuda()
            )
            
        # Predict aesthetic score
        with torch.inference_mode():
            score = self.model(pixel_values).logits.squeeze().float().cpu().item()
        return score

class CLIPScorer:
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch16",
        device: str = 'cuda'
    ):

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.metric = CLIPScore(model_name_or_path=model_name).to(self.device)
        self.transform = T.Compose([
            T.Resize((224, 224)),  
            T.ToTensor(),         
        ])

    def score(
        self,
        pil_images: List[Image.Image],
        prompt: str
    ) -> List[float]:

        if not isinstance(pil_images, list):
            pil_images = [pil_images]
        

        images_tensor = torch.stack([
            self.transform(img.convert("RGB")) for img in pil_images
        ]).to(self.device)
        
        scores = self.metric(images_tensor, [prompt] * len(pil_images))
        
        return scores.cpu().item()