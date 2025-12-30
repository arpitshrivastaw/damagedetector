"""
Test script to verify Gemini API is working correctly for damage detection
"""
import base64
import json
from google.generativeai import configure, GenerativeModel
from pathlib import Path
import os

try:
    from config import GEMINI_API_KEY
except ImportError:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Configure API
configure(api_key=GEMINI_API_KEY)

# Initialize model
model = GenerativeModel(model_name="gemini-2.5-flash")

def load_image_base64(path):
    """Load image and convert to base64."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# Prompt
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

# Get image paths from user
print("=== Gemini Damage Detection Test ===")
reference_path = input("Enter path to reference image (no damage): ").strip()
test_path = input("Enter path to test image (check for damage): ").strip()

# Validate paths
if not Path(reference_path).exists():
    print(f"Error: Reference image not found at {reference_path}")
    exit(1)

if not Path(test_path).exists():
    print(f"Error: Test image not found at {test_path}")
    exit(1)

print("\nLoading images...")
reference_base64 = load_image_base64(reference_path)
test_base64 = load_image_base64(test_path)

print(f"Reference image size: {len(reference_base64)} characters")
print(f"Test image size: {len(test_base64)} characters")

# Detect mime type from extension
def get_mime_type(path):
    ext = Path(path).suffix.lower()
    mime_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.webp': 'image/webp',
        '.gif': 'image/gif'
    }
    return mime_types.get(ext, 'image/jpeg')

reference_mime = get_mime_type(reference_path)
test_mime = get_mime_type(test_path)

print(f"Reference MIME: {reference_mime}")
print(f"Test MIME: {test_mime}")

print("\nSending request to Gemini API...")
try:
    response = model.generate_content(
        [
            prompt,
            {
                "mime_type": reference_mime,
                "data": reference_base64
            },
            {
                "mime_type": test_mime,
                "data": test_base64
            }
        ],
        generation_config={
            "temperature": 0.1,
            "max_output_tokens": 1024
        }
    )
    
    print("\n" + "="*60)
    print("RESPONSE RECEIVED")
    print("="*60)
    
    # Check finish reason
    if hasattr(response, 'candidates') and response.candidates:
        print(f"Finish reason: {response.candidates[0].finish_reason}")
        print(f"Safety ratings: {response.candidates[0].safety_ratings}")
    
    # Get response text
    print(f"\nRaw response length: {len(response.text)}")
    print("\nRaw response:")
    print("-" * 60)
    print(response.text)
    print("-" * 60)
    
    # Try to parse JSON
    response_text = response.text.strip()
    
    # Extract JSON if wrapped in code blocks
    if "```json" in response_text:
        response_text = response_text.split("```json")[1].split("```")[0].strip()
    elif "```" in response_text:
        response_text = response_text.split("```")[1].split("```")[0].strip()
    
    print("\nExtracted JSON:")
    print("-" * 60)
    print(response_text)
    print("-" * 60)
    
    # Parse JSON
    result = json.loads(response_text)
    
    print("\n" + "="*60)
    print("PARSED RESULT")
    print("="*60)
    print(json.dumps(result, indent=2))
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Damage Detected: {result['damage_detected']}")
    if result['damage_detected'] and result['damages']:
        print(f"\nNumber of damages found: {len(result['damages'])}")
        for i, damage in enumerate(result['damages'], 1):
            print(f"\nDamage {i}:")
            print(f"  Type: {damage['type']}")
            print(f"  Location: {damage['location']}")
            print(f"  Severity: {damage['severity']}")
            print(f"  Confidence: {damage['confidence']}")
    print(f"\nSummary: {result['summary']}")
    
except json.JSONDecodeError as e:
    print(f"\n❌ JSON Parse Error: {e}")
    print(f"Failed to parse response as JSON")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("Test complete!")
print("="*60)
