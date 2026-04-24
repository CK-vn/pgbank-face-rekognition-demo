import json
from typing import Any, Dict

from services.rekognition_service import aws_client


DEFAULT_BEDROCK_PROMPT = (
    "You are a KYC visual analysis assistant. Analyze the provided selfie and ID portrait.\n"
    "Return strict JSON only with this schema:\n"
    "{\n"
    '  "gender": "Male|Female|Unknown",\n'
    '  "liveness_assessment": {\n'
    '    "result": "live|spoof_suspected|unknown",\n'
    '    "confidence": "High|Medium|Low",\n'
    '    "reason": "short explanation"\n'
    "  },\n"
    '  "image_quality": {\n'
    '    "issues": ["blur|occlusion|lighting|angle|none"],\n'
    '    "notes": "short explanation"\n'
    "  },\n"
    '  "same_person_confidence": 0\n'
    "}\n"
    "Requirements:\n"
    "1) Gender: Detect the gender of the person (Male/Female/Unknown).\n"
    "2) Liveness Assessment: Assess whether this appears to be a genuine live photograph of a real person, "
    "or spoofed image (photo of photo, screen capture, printed image, digitally manipulated). "
    "Provide confidence High/Medium/Low.\n"
    "3) Image Quality: Note issues that could affect face verification accuracy (blur, occlusion, lighting, angle)."
)


def bedrock_validate_faces(
    id_bytes: bytes,
    selfie_bytes: bytes,
    model_id: str,
    region: str,
    prompt: str = DEFAULT_BEDROCK_PROMPT,
) -> Dict[str, Any]:
    runtime = aws_client("bedrock-runtime", region)
    def image_format(image_bytes: bytes) -> str:
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return "png"
        if image_bytes.startswith(b"\xff\xd8\xff"):
            return "jpeg"
        if image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
            return "gif"
        if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
            return "webp"
        return "jpeg"

    def single_image_inference(image_bytes: bytes, image_label: str) -> Dict[str, Any]:
        response = runtime.converse(
            modelId=model_id,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "text": (
                                f"{prompt}\n\n"
                                f"Important: Analyze only the {image_label}. "
                                "Do not compare with any other image."
                            )
                        },
                        {
                            "image": {
                                "format": image_format(image_bytes),
                                "source": {"bytes": image_bytes},
                            }
                        },
                    ],
                }
            ],
            inferenceConfig={
                "maxTokens": 600,
                "temperature": 0,
            },
        )
        content = response.get("output", {}).get("message", {}).get("content", [])
        text_blocks = [block.get("text", "") for block in content if "text" in block]
        raw_text = "\n".join(text_blocks).strip()
        if not raw_text:
            return {"raw_response": content, "parse_error": "Model returned no text block"}
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            return {"raw_response": raw_text, "parse_error": "Model did not return JSON"}

    return {
        "inference_mode": "separate_per_image",
        "source_image_result": single_image_inference(id_bytes, "source image"),
        "target_image_result": single_image_inference(selfie_bytes, "target image"),
    }
