import torch
import os
import gc
import uuid
import imageio
from diffusers import LTXPipeline

# Configuration
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "ltx")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")

_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        print("Loading LTX Pipeline (CPU mode)... This may take a while and consume memory.")
        # We load in bfloat16 to reduce memory usage from ~30GB to ~15GB, though 8GB RAM will still swap.
        # This is a constraint of the model. 
        model_path = MODEL_DIR if os.path.exists(MODEL_DIR) and len(os.listdir(MODEL_DIR)) > 0 else "Lightricks/LTX-Video"
        _pipeline = LTXPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
        )
        # Move to CPU explicitly
        _pipeline = _pipeline.to("cpu")
        
        # Memory optimization
        _pipeline.enable_attention_slicing()
        
        # VAE memory optimizations for higher resolutions/frame counts
        if hasattr(_pipeline, "vae"):
            _pipeline.vae.enable_tiling()
            _pipeline.vae.enable_slicing()
        
    return _pipeline

def generate_ltx_video(prompt: str) -> str:
    pipe = get_pipeline()
    print(f"Generating video for prompt: '{prompt}'")
    
    # For 12GB RAM, 256x256 is the safest resolution to avoid severe swapping.
    # 384x384+ causes the system to stall during weight loading or VAE initialization.
    num_frames = 81
    height = 256
    width = 256
    
    # Minimal inference steps for speed
    num_inference_steps = 20

    # Ensure output dir exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Run generation
    video_frames = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        output_type="pil"
    ).frames[0]
    
    # Assemble back into video
    filename = f"output_{str(uuid.uuid4())[:8]}.mp4"
    output_path = os.path.join(OUTPUT_DIR, filename)
    
    # Write frames
    # imageio expects numpy arrays
    import numpy as np
    writer = imageio.get_writer(output_path, fps=8)
    for frame in video_frames:
        writer.append_data(np.array(frame))
    writer.close()
    
    print(f"Saved video to {output_path}")
    
    # Free up memory
    gc.collect()
    
    # Return path relative to the project root
    return os.path.join("outputs", filename)
