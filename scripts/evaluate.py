import argparse
import os
import torch
from PIL import Image
from torchvision import transforms

def load_images_from_dir(dir_path, size=(299, 299)):
    """
    Loads images from a directory, resizes them, and converts to uint8 tensors.
    torchmetrics FID expects shape (N, 3, H, W) and type uint8 (0-255).
    """
    images = []
    # FID standard resolution is 299x299.
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x * 255).byte()) # Convert float [0, 1] to uint8 [0, 255]
    ])
    
    valid_extensions = {".png", ".jpg", ".jpeg"}
    
    if not os.path.exists(dir_path):
        print(f"Warning: Directory {dir_path} does not exist.")
        return torch.empty((0, 3, *size), dtype=torch.uint8)

    for filename in sorted(os.listdir(dir_path)):
        if any(filename.lower().endswith(ext) for ext in valid_extensions):
            img_path = os.path.join(dir_path, filename)
            try:
                img = Image.open(img_path).convert("RGB")
                img_tensor = transform(img)
                images.append(img_tensor)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                
    if not images:
        return torch.empty((0, 3, *size), dtype=torch.uint8)
        
    return torch.stack(images)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Diffusion Model Outputs")
    parser.add_argument("--generated_dir", type=str, required=True, 
                        help="Directory containing your generated images.")
    parser.add_argument("--real_dir", type=str, default=None, 
                        help="Directory containing real training images (Required for FID).")
    parser.add_argument("--prompt", type=str, default=None, 
                        help="Text prompt used to generate the images (Required for CLIP Score).")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print(f"Loading generated images from {args.generated_dir}...")
    generated_images = load_images_from_dir(args.generated_dir)
    print(f"Loaded {len(generated_images)} generated images.")
    
    if len(generated_images) == 0:
        print("No generated images found! Exiting.")
        return

    # ---------------------------------------------------------
    # 1. Evaluate FID (Fréchet Inception Distance)
    # ---------------------------------------------------------
    if args.real_dir:
        print("\n" + "="*40)
        print("--- Calculating FID ---")
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
            print(f"Loading real images from {args.real_dir}...")
            real_images = load_images_from_dir(args.real_dir)
            print(f"Loaded {len(real_images)} real images.")
            
            if len(real_images) > 0:
                # feature=64 is faster for a quick test. For actual papers, standard is 2048.
                fid = FrechetInceptionDistance(feature=64).to(device) 
                
                print("Extracting features from real images...")
                fid.update(real_images.to(device), real=True)
                
                print("Extracting features from generated images...")
                fid.update(generated_images.to(device), real=False)
                
                print("Computing FID score (lower is better)...")
                score = fid.compute()
                print(f"-> FID Score: {score.item():.4f}")
            else:
                print("No real images found. Skipping FID.")
        except ImportError:
            print("Error: Please install torchmetrics: pip install torchmetrics[image]")
        except Exception as e:
            print(f"Error calculating FID: {e}")

    # ---------------------------------------------------------
    # 2. Evaluate CLIP Score
    # ---------------------------------------------------------
    if args.prompt:
        print("\n" + "="*40)
        print("--- Calculating CLIP Score ---")
        try:
            from torchmetrics.multimodal.clip_score import CLIPScore
            
            # This uses the standard OpenAI CLIP model
            clip_score_fn = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16").to(device)
            
            # Apply the same prompt to all generated images for this test
            prompts = [args.prompt] * len(generated_images) 
            
            print("Calculating CLIP score. (May download the CLIP model if not cached)...")
            score = clip_score_fn(generated_images.to(device), prompts)
            
            # For human readability, CLIP scores are often multiplied by 100
            print(f"-> Average CLIP Score for prompt '{args.prompt}': {score.item():.4f}")
            
        except ImportError:
             print("Error: Please install torchmetrics: pip install torchmetrics[image]")
        except Exception as e:
            print(f"Error calculating CLIP Score: {e}")

if __name__ == "__main__":
    main()
