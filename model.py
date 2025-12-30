import base64
import os
from pathlib import Path
from google.generativeai import configure, GenerativeModel

# 1. Configure API
configure(api_key="YOUR_API_KEY")

# 2. Load images
def load_image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def upload_image(prompt_text="Enter image path: "):
    """Interactive image upload with validation."""
    while True:
        image_path = input(prompt_text).strip()
        
        # Check if file exists
        if not Path(image_path).exists():
            print(f"Error: File '{image_path}' not found.")
            continue
        
        # Check file extension
        valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
        if Path(image_path).suffix.lower() not in valid_extensions:
            print(f"Error: Unsupported format. Supported: {', '.join(valid_extensions)}")
            continue
        
        try:
            return load_image_base64(image_path)
        except Exception as e:
            print(f"Error loading image: {e}")

# 3. Choose input mode
print("=== Damage Detection System ===")
print("1. Upload images manually")
print("2. Use default images (wall_no_damage.jpg, wall_with_damage.jpg)")

choice = input("Select option (1 or 2): ").strip()

if choice == "1":
    print("\nUpload reference image (no damage):")
    image_no_damage = upload_image()
    print("\nUpload test image (potentially with damage):")
    image_with_damage = upload_image()
else:
    # Use default files
    image_no_damage = load_image_base64("wall_no_damage.jpg")
    image_with_damage = load_image_base64("wall_with_damage.jpg")

# 4. Use low-cost Nano Vision model
model = GenerativeModel(
    model_name="gemini-1.5-nano-vision"
)

# 5. Strong comparison prompt
prompt = """
You are an inspection assistant.

Image 1 is a reference image of a wall with NO damage.
Image 2 is a recent image of the SAME wall.

Task:
- Compare Image 2 against Image 1
- Identify ONLY NEW damage that appears in Image 2
- Ignore lighting changes, shadows, or camera angle differences

Damage types to detect:
- cracks
- holes
- peeling paint
- dampness stains

Return STRICT JSON only in this format:

{
  "damage_detected": boolean,
  "damages": [
    {
      "type": string,
      "location": string,
      "severity": "low | medium | high",
      "confidence": number (0.0 - 1.0)
    }
  ],
  "summary": string
}
"""

# 6. Send request
response = model.generate_content(
    [
        prompt,
        {
            "mime_type": "image/jpeg",
            "data": image_no_damage
        },
        {
            "mime_type": "image/jpeg",
            "data": image_with_damage
        }
    ],
    generation_config={
        "temperature": 0.1,
        "max_output_tokens": 512
    }
)

print(response.text)
