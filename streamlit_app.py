"""
Streamlit GUI for Gemini Damage Detection
"""
import base64
import json
import streamlit as st
from google.generativeai import configure, GenerativeModel
from pathlib import Path
from PIL import Image
import io
import os

try:
    from config import GEMINI_API_KEY
except ImportError:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Configure page
st.set_page_config(
    page_title="Damage Detection System",
    page_icon="🔍",
    layout="wide"
)

# Configure API
configure(api_key=GEMINI_API_KEY)

# Initialize model
@st.cache_resource
def get_model():
    return GenerativeModel(model_name="gemini-2.5-flash")

model = get_model()

def load_image_base64(image_bytes):
    """Convert image bytes to base64."""
    return base64.b64encode(image_bytes).decode("utf-8")

def get_mime_type(filename):
    """Get MIME type from filename."""
    ext = Path(filename).suffix.lower()
    mime_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.webp': 'image/webp',
        '.gif': 'image/gif'
    }
    return mime_types.get(ext, 'image/jpeg')

def get_detection_prompt():
    """Return the damage detection prompt."""
    return """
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

def analyze_damage(reference_bytes, reference_filename, test_bytes, test_filename):
    """Analyze images for damage."""
    try:
        # Convert to base64
        reference_base64 = load_image_base64(reference_bytes)
        test_base64 = load_image_base64(test_bytes)
        
        # Get MIME types
        reference_mime = get_mime_type(reference_filename)
        test_mime = get_mime_type(test_filename)
        
        # Get prompt
        prompt = get_detection_prompt()
        
        # Send request to Gemini
        with st.spinner("🔍 Analyzing images with AI..."):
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
                    "max_output_tokens": 2048
                }
            )
        
        # Get response text
        response_text = response.text.strip()
        
        # Extract JSON if wrapped in code blocks
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        # Parse JSON
        result = json.loads(response_text)
        return result, None
        
    except json.JSONDecodeError as e:
        return None, f"Failed to parse AI response: {str(e)}"
    except Exception as e:
        return None, f"Error analyzing images: {str(e)}"

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .damage-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #ef4444;
        margin-bottom: 1rem;
    }
    .no-damage-card {
        background: #d1fae5;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #10b981;
        margin-bottom: 1rem;
    }
    .severity-high {
        background: #fee2e2;
        color: #991b1b;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.875rem;
    }
    .severity-medium {
        background: #fef3c7;
        color: #92400e;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.875rem;
    }
    .severity-low {
        background: #d1fae5;
        color: #065f46;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.875rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🔍 Damage Detection System</h1>
    <p>Compare images to detect structural damage using AI</p>
</div>
""", unsafe_allow_html=True)

# Create two columns for image upload
col1, col2 = st.columns(2)

with col1:
    st.subheader("📷 Reference Image")
    st.caption("Upload an image without damage")
    reference_image = st.file_uploader(
        "Choose reference image",
        type=['jpg', 'jpeg', 'png', 'webp', 'gif'],
        key="reference"
    )
    if reference_image:
        image = Image.open(reference_image)
        st.image(image, caption="Reference Image", use_container_width=True)

with col2:
    st.subheader("📷 Test Image")
    st.caption("Upload an image to check for damage")
    test_image = st.file_uploader(
        "Choose test image",
        type=['jpg', 'jpeg', 'png', 'webp', 'gif'],
        key="test"
    )
    if test_image:
        image = Image.open(test_image)
        st.image(image, caption="Test Image", use_container_width=True)

# Analyze button
st.markdown("---")
col_center = st.columns([1, 2, 1])
with col_center[1]:
    analyze_button = st.button(
        "🔍 Analyze for Damage",
        type="primary",
        disabled=not (reference_image and test_image),
        use_container_width=True
    )

# Results section
if analyze_button and reference_image and test_image:
    # Get bytes from uploaded files
    reference_bytes = reference_image.getvalue()
    test_bytes = test_image.getvalue()
    
    # Analyze
    result, error = analyze_damage(
        reference_bytes,
        reference_image.name,
        test_bytes,
        test_image.name
    )
    
    if error:
        st.error(f"❌ {error}")
    elif result:
        st.markdown("---")
        st.header("📊 Analysis Results")
        
        # Status badge
        if result['damage_detected']:
            st.markdown("""
            <div class="damage-card">
                <h2>⚠️ Damage Detected</h2>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="no-damage-card">
                <h2>✅ No Damage Found</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Summary
        st.subheader("📝 Summary")
        st.info(result.get('summary', 'No summary available'))
        
        # Damage details
        if result['damage_detected'] and result.get('damages'):
            st.subheader(f"🔍 Detected Damages ({len(result['damages'])})")
            
            for i, damage in enumerate(result['damages'], 1):
                with st.expander(f"Damage #{i}: {damage.get('type', 'Unknown').title()}", expanded=True):
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        st.markdown("**Type:**")
                        st.write(damage.get('type', 'Unknown'))
                        
                        st.markdown("**Location:**")
                        st.write(damage.get('location', 'Unknown'))
                    
                    with col_b:
                        st.markdown("**Severity:**")
                        severity = damage.get('severity', 'unknown').lower()
                        st.markdown(f'<span class="severity-{severity}">{severity.upper()}</span>', unsafe_allow_html=True)
                        
                        st.markdown("**Confidence:**")
                        confidence = damage.get('confidence', 0)
                        st.progress(confidence)
                        st.write(f"{confidence * 100:.1f}%")
        
        # Raw JSON (collapsible)
        with st.expander("📄 View Raw JSON Response"):
            st.json(result)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    Powered by Google Gemini AI • Built with Streamlit
</div>
""", unsafe_allow_html=True)
