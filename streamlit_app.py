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
    return """You are an expert inspection assistant with advanced spatial reasoning capabilities.

Image 1 is a reference image (may have existing damage).
Image 2 is a test image taken later (possibly from a different angle).

CRITICAL INSTRUCTIONS:
1. Identify if both images show the SAME room/location (even from different angles)
2. Analyze EVERYTHING visible in BOTH images:
   - Walls, ceiling, floor
   - ALL furniture (cabinets, wardrobes, tables, chairs, shelves, etc.)
   - ALL objects and items
3. Compare damage severity between Image 1 and Image 2
4. Calculate how much damage has increased or changed
5. Ignore lighting changes, shadows, or camera angle differences

DAMAGE DETECTION PRIORITIES (examine ALL of these):

HIGHEST PRIORITY - FURNITURE & OBJECTS:
- Broken furniture parts (doors, panels, shelves)
- Missing cabinet doors or components
- Damaged wardrobes, cupboards, cabinets
- Scratches, dents, chips on furniture surfaces
- Torn or damaged upholstery
- Broken drawers or handles
- Cracked wood or damaged surfaces
- Water damage or stains on furniture
- Structural damage to any furniture

WALLS & STRUCTURE:
- Cracks, holes, peeling paint
- Dampness stains, water damage
- Structural damage to walls

FOR EACH DAMAGE:
- Specify the exact object (e.g., "wooden cabinet", "wardrobe door", "wall", "table")
- Describe the specific damage clearly
- Mark as "furniture" or "wall" in the object field

CRITICAL: Return ONLY valid JSON with no additional text. Format:

{
  "same_location": true,
  "location_confidence": 0.95,
  "damage_detected": true,
  "reference_damage": {
    "has_damage": false,
    "description": "Furniture and walls appear intact",
    "severity_score": 0
  },
  "test_damage": {
    "has_damage": true,
    "description": "Wardrobe door broken, wall paint damaged",
    "severity_score": 7
  },
  "damage_increase": {
    "increased": true,
    "percentage_increase": 70,
    "severity_change": "Significant damage appeared",
    "description": "Major furniture damage: wardrobe door is broken/missing in test image"
  },
  "damages": [
    {
      "type": "broken door",
      "location": "wooden wardrobe right side",
      "severity": "high",
      "confidence": 0.95,
      "status": "new",
      "object": "furniture"
    },
    {
      "type": "scratch",
      "location": "table surface",
      "severity": "low",
      "confidence": 0.90,
      "status": "new",
      "object": "furniture"
    },
    {
      "type": "peeling paint",
      "location": "right wall near wardrobe",
      "severity": "medium",
      "confidence": 0.85,
      "status": "new",
      "object": "wall"
    }
  ],
  "summary": "Significant damage detected. The wooden wardrobe/cabinet on the right side has a broken or missing door panel in the test image. Wall paint also shows new damage near the wardrobe area."
}"""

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
                    "temperature": 0.2,
                    "max_output_tokens": 4096
                }
            )
        
        # Get response text
        response_text = response.text.strip()
        
        # Show raw response for debugging
        st.info("✅ Received AI response. Processing...")
        
        # Extract JSON if wrapped in code blocks
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        # Try to find JSON object boundaries
        import re
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            response_text = json_match.group(0)
        
        # Try to parse JSON
        try:
            result = json.loads(response_text)
        except json.JSONDecodeError as e:
            # Show debug info
            st.error("🐛 **JSON Parse Error**")
            st.code(response.text[:1500])  # Show first 1500 chars automatically
            st.caption(f"Parse error: {str(e)}")
            with st.expander("View full raw response"):
                st.code(response.text)
            return None, f"Failed to parse AI response. The AI returned invalid JSON format."
        
        return result, None
        
    except Exception as e:
        # Show raw response for debugging if available
        if 'response' in locals():
            with st.expander("🐛 Debug: Raw AI Response"):
                st.code(response.text[:2000])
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
    <p>Compare images to detect structural and furniture damage using AI</p>
</div>
""", unsafe_allow_html=True)

# Create two columns for image upload
col1, col2 = st.columns(2)

with col1:
    st.subheader("📷 Reference Image")
    st.caption("Upload the first/earlier image (may have existing damage)")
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
    st.caption("Upload the later image to compare (can be from different angle)")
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
        
        # Location verification
        if not result.get('same_location', True):
            st.warning(f"⚠️ **Warning:** Images may not be from the same location (Confidence: {result.get('location_confidence', 0)*100:.1f}%)")
        else:
            st.success(f"✅ **Same location confirmed** (Confidence: {result.get('location_confidence', 1)*100:.1f}%)")
        
        st.markdown("---")
        
        # Damage Comparison Section
        st.subheader("📈 Damage Comparison")
        
        col_ref, col_test, col_change = st.columns(3)
        
        with col_ref:
            st.markdown("**Reference Image**")
            ref_damage = result.get('reference_damage', {})
            if ref_damage.get('has_damage', False):
                st.metric(
                    "Severity Score",
                    f"{ref_damage.get('severity_score', 0)}/10",
                    delta=None
                )
                st.caption(ref_damage.get('description', 'Minor damage present'))
            else:
                st.metric("Severity Score", "0/10")
                st.caption("No damage detected")
        
        with col_test:
            st.markdown("**Test Image**")
            test_damage = result.get('test_damage', {})
            if test_damage.get('has_damage', False):
                st.metric(
                    "Severity Score",
                    f"{test_damage.get('severity_score', 0)}/10",
                    delta=None
                )
                st.caption(test_damage.get('description', 'Damage detected'))
            else:
                st.metric("Severity Score", "0/10")
                st.caption("No damage detected")
        
        with col_change:
            st.markdown("**Damage Change**")
            damage_increase = result.get('damage_increase', {})
            if damage_increase.get('increased', False):
                increase_pct = damage_increase.get('percentage_increase', 0)
                st.metric(
                    "Increase",
                    f"+{increase_pct:.1f}%",
                    delta=f"{damage_increase.get('severity_change', 'Worsened')}",
                    delta_color="inverse"
                )
                st.caption(damage_increase.get('description', 'Damage has increased'))
            else:
                st.metric("Change", "No increase")
                st.caption(damage_increase.get('description', 'Damage stable or improved'))
        
        st.markdown("---")
        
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
            st.subheader(f"🔍 Detailed Damage Analysis ({len(result['damages'])})")
            
            for i, damage in enumerate(result['damages'], 1):
                status = damage.get('status', 'unknown')
                status_emoji = {
                    'new': '🆕',
                    'worsened': '⚠️',
                    'unchanged': '➡️',
                    'improved': '✅'
                }.get(status, '❓')
                
                damage_type = damage.get('type', 'Unknown').title()
                damage_object = damage.get('object', 'wall')
                object_emoji = '🪑' if damage_object == 'furniture' else '🧱'
                
                with st.expander(f"{status_emoji} {object_emoji} Damage #{i}: {damage_type} on {damage_object.title()} [{status.upper()}]", expanded=True):
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        st.markdown("**Type:**")
                        st.write(damage.get('type', 'Unknown'))
                        
                        st.markdown("**Object:**")
                        st.write(damage.get('object', 'wall').title())
                        
                        st.markdown("**Location:**")
                        st.write(damage.get('location', 'Unknown'))
                        
                        st.markdown("**Status:**")
                        st.write(f"{status_emoji} {status.upper()}")
                    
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
