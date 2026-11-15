"""Zero-shot prompts, exactly as used for the results in the paper.

The structured and unstructured prompts have the same content for every model, with
small model-specific differences in whitespace. PaliGemma 2 additionally requires its
task prefix "<image> answer en". The DeepSeek-VL structured prompt starts directly at
"Carefully analyze the image..." (without the first sentence).
"""

PROMPTS = {
    # Qwen2.5-VL-7B
    "qwen2_5_vl": {
        "structured": """You are an expert in visual forensics specialized in detecting AI-generated and manipulated images under real-world conditions (including compression and re-digitization artifacts).
Carefully analyze the image using the following criteria:

1. Texture and Fine Details
   - Look for unnatural smoothness, over-sharpening, or inconsistent noise.
   - Check for missing or distorted fine structures (edges, text, small objects).

2. Global Lighting and Physical Consistency
   - Verify consistent lighting direction across the entire scene.
   - Check shadows, reflections, and illumination coherence between objects.

3. Structural and Semantic Coherence
   - Analyze whether objects, people, and scene elements are physically and logically plausible.
   - Look for distorted shapes, impossible structures, or inconsistent geometry.

4. Background and Scene Integrity
   - Detect repeating patterns, warped regions, unnatural transitions, or blending artifacts.
   - Check text, signs, and detailed areas for corruption or inconsistency.

5. Robustness to Real-World Degradation
   - Consider whether artifacts could come from compression or re-capturing.
   - Distinguish between real degradation and synthetic generation artifacts.

6. Overall Realism
   - Evaluate whether the image looks like a natural photograph captured in the real world.

After analyzing the image internally, provide your judgment using only one word:
- Output REAL if the image is a natural photograph.
- Output FAKE if the image appears AI-generated.

Answer:""",
        "unstructured": """Look at this image and determine whether it is a real photograph or an AI-generated image. The image may contain any subject: people, animals, objects, landscapes, or urban scenes.
Consider any visual inconsistencies you notice and answer with only one word.
Do not explain your reasoning.
Do not output anything except the final classification.


Answer with REAL or FAKE only.""",
    },
    # InternVL-8B
    "internvl": {
        "structured": """You are an expert in visual forensics specialized in detecting AI-generated and manipulated images under real-world conditions (including compression and re-digitization artifacts).

Carefully analyze the image using the following criteria:

1. Texture and Fine Details
   - Look for unnatural smoothness, over-sharpening, or inconsistent noise.
   - Check for missing or distorted fine structures (edges, text, small objects).

2. Global Lighting and Physical Consistency
   - Verify consistent lighting direction across the entire scene.
   - Check shadows, reflections, and illumination coherence between objects.

3. Structural and Semantic Coherence
   - Analyze whether objects, people, and scene elements are physically and logically plausible.
   - Look for distorted shapes, impossible structures, or inconsistent geometry.

4. Background and Scene Integrity
   - Detect repeating patterns, warped regions, unnatural transitions, or blending artifacts.
   - Check text, signs, and detailed areas for corruption or inconsistency.

5. Robustness to Real-World Degradation
   - Consider whether artifacts could come from compression or re-capturing.
   - Distinguish between real degradation and synthetic generation artifacts.

6. Overall Realism
   - Evaluate whether the image looks like a natural photograph captured in the real world.

After reasoning internally, output ONLY one word:
- Output REAL if the image is a natural photograph.
- Output FAKE if the image appears AI-generated.

Answer:""",
        "unstructured": """Look at this image and determine whether it is a real photograph or an AI-generated image. The image may contain any subject: people, animals, objects, landscapes, or urban scenes.
Consider any visual inconsistencies you notice and answer with only one word.

Do not explain your reasoning.
Do not output anything except the final classification.

Answer with REAL or FAKE only.""",
    },
    # Pixtral-12B
    "pixtral": {
        "structured": """
You are an expert in visual forensics specialized in detecting AI-generated and manipulated images under real-world conditions (including compression and re-digitization artifacts).

Carefully analyze the image using the following criteria:

1. Texture and Fine Details
   - Look for unnatural smoothness, over-sharpening, or inconsistent noise.
   - Check for missing or distorted fine structures (edges, text, small objects).

2. Global Lighting and Physical Consistency
   - Verify consistent lighting direction across the entire scene.
   - Check shadows, reflections, and illumination coherence between objects.

3. Structural and Semantic Coherence
   - Analyze whether objects, people, and scene elements are physically and logically plausible.
   - Look for distorted shapes, impossible structures, or inconsistent geometry.

4. Background and Scene Integrity
   - Detect repeating patterns, warped regions, unnatural transitions, or blending artifacts.
   - Check text, signs, and detailed areas for corruption or inconsistency.

5. Robustness to Real-World Degradation
   - Consider whether artifacts could come from compression or re-capturing.
   - Distinguish between real degradation and synthetic generation artifacts.

6. Overall Realism
   - Evaluate whether the image looks like a natural photograph captured in the real world.

After reasoning internally, output ONLY one word:
 - Output REAL if the image is a natural photograph.
 - Output FAKE if the image appears AI-generated.

    Answer:""",
        "unstructured": """Look at this image and determine whether it is a real photograph or an AI-generated image. The image may contain any subject: people, animals, objects, landscapes, or urban scenes.
Consider any visual inconsistencies you notice and answer with only one word.
Do not explain your reasoning.
Do not output anything except the final classification.
Answer with REAL or FAKE only.""",
    },
    # LLaVA-OneVision-1.5-8B
    "llava_onevision": {
        "structured": """
You are an expert in visual forensics specialized in detecting AI-generated and manipulated images under real-world conditions (including compression and re-digitization artifacts).

Carefully analyze the image using the following criteria:

1. Texture and Fine Details
   - Look for unnatural smoothness, over-sharpening, or inconsistent noise.
   - Check for missing or distorted fine structures (edges, text, small objects).

2. Global Lighting and Physical Consistency
   - Verify consistent lighting direction across the entire scene.
   - Check shadows, reflections, and illumination coherence between objects.

3. Structural and Semantic Coherence
   - Analyze whether objects, people, and scene elements are physically and logically plausible.
   - Look for distorted shapes, impossible structures, or inconsistent geometry.
4. Background and Scene Integrity
 - Detect repeating patterns, warped regions, unnatural transitions, or blending artifacts.
 - Check text, signs, and detailed areas for corruption or inconsistency.

5. Robustness to Real-World Degradation
 - Consider whether artifacts could come from compression or re-capturing.
 - Distinguish between real degradation and synthetic generation artifacts.

6. Overall Realism
 - Evaluate whether the image looks like a natural photograph captured in the real world.

After reasoning internally, output ONLY one word:

 - Output REAL if the image is a natural photograph.
 - Output FAKE if the image appears AI-generated.

    Answer:""",
        "unstructured": """
Look at this image and determine whether it is a real photograph or an AI-generated image. The image may contain any subject: people, animals, objects, landscapes, or urban scenes.
Consider any visual inconsistencies you notice and answer with only one word.

Do not explain your reasoning.
Do not output anything except the final classification.

Answer with REAL or FAKE only.""",
    },
    # PaliGemma2-10B
    "paligemma2": {
        "structured": """<image> answer en 

You are an expert in visual forensics specialized in detecting AI-generated and manipulated images under real-world conditions (including compression and re-digitization artifacts).

Carefully analyze the image using the following criteria:

1. Texture and Fine Details
   - Look for unnatural smoothness, over-sharpening, or inconsistent noise.
   - Check for missing or distorted fine structures (edges, text, small objects).

2. Global Lighting and Physical Consistency
   - Verify consistent lighting direction across the entire scene.
   - Check shadows, reflections, and illumination coherence between objects.

3. Structural and Semantic Coherence
   - Analyze whether objects, people, and scene elements are physically and logically plausible.
   - Look for distorted shapes, impossible structures, or inconsistent geometry.

4. Background and Scene Integrity
   - Detect repeating patterns, warped regions, unnatural transitions, or blending artifacts.
   - Check text, signs, and detailed areas for corruption or inconsistency.

5. Robustness to Real-World Degradation
   - Consider whether artifacts could come from compression or re-capturing.
   - Distinguish between real degradation and synthetic generation artifacts.

6. Overall Realism
   - Evaluate whether the image looks like a natural photograph captured in the real world.

After reasoning internally, output ONLY one word:
- Output REAL if the image is a natural photograph.
- Output FAKE if the image appears AI-generated.

Answer:""",
        "unstructured": """<image> answer en Look at this image and determine whether it is a real photograph or an AI-generated image. The image may contain any subject: people, animals, objects, landscapes, or urban scenes.
Consider any visual inconsistencies you notice and answer with only one word.

Do not explain your reasoning.
Do not output anything except the final classification.

Answer with REAL or FAKE only.""",
    },
    # DeepSeek-VL-7B
    "deepseek_vl": {
        "structured": """Carefully analyze the image using the following criteria:

1. Texture and Fine Details
   - Look for unnatural smoothness, over-sharpening, or inconsistent noise.
   - Check for missing or distorted fine structures (edges, text, small objects).

2. Global Lighting and Physical Consistency
   - Verify consistent lighting direction across the entire scene.
   - Check shadows, reflections, and illumination coherence between objects.

3. Structural and Semantic Coherence
   - Analyze whether objects, people, and scene elements are physically and logically plausible.
   - Look for distorted shapes, impossible structures, or inconsistent geometry.

4. Background and Scene Integrity
   - Detect repeating patterns, warped regions, unnatural transitions, or blending artifacts.
   - Check text, signs, and detailed areas for corruption or inconsistency.

5. Robustness to Real-World Degradation
   - Consider whether artifacts could come from compression or re-capturing.
   - Distinguish between real degradation and synthetic generation artifacts.

6. Overall Realism
   - Evaluate whether the image looks like a natural photograph captured in the real world.

After analyzing the image internally, provide your judgment using only one word:
- Output REAL if the image is a natural photograph.
- Output FAKE if the image appears AI-generated.

Answer:""",
        "unstructured": """Look at this image and determine whether it is a real photograph or an AI-generated image. The image may contain any subject: people, animals, objects, landscapes, or urban scenes.
Consider any visual inconsistencies you notice and answer with only one word.
Do not explain your reasoning.
Do not output anything except the final classification.

Answer with REAL or FAKE only.""",
    },
}
