"""
agent.py — Agentic AI workflow for health insights.

Multi-step orchestration:
  Step 1 (tool: classify_image)      — run ML model on uploaded image
  Step 2 (tool: get_class_info)      — fetch clinical description for predicted class
  Step 3 (tool: assess_risk)         — score urgency based on class + confidence
  Step 4 (tool: generate_report)     — produce structured health report

The agent is implemented as a tool-using loop over Azure OpenAI (or as a
deterministic fallback pipeline when LLM credentials are absent).
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Clinical knowledge base (static, embedded for offline demo)        #
# ------------------------------------------------------------------ #

CLASS_INFO = {
    "akiec": {
        "name": "Actinic Keratoses / Intraepithelial Carcinoma",
        "description": "Pre-cancerous rough, scaly patches caused by sun damage.",
        "risk_level": "High",
        "recommendation": "Dermatologist evaluation within 2–4 weeks; cryotherapy or topical treatment.",
        "icd10": "L57.0",
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "description": "Most common skin cancer; slow-growing, rarely metastasises.",
        "risk_level": "High",
        "recommendation": "Urgent dermatologist referral; surgical excision or Mohs surgery.",
        "icd10": "C44",
    },
    "bkl": {
        "name": "Benign Keratosis-like Lesions",
        "description": "Non-cancerous growths including seborrhoeic keratoses.",
        "risk_level": "Low",
        "recommendation": "Routine monitoring; cosmetic removal if desired.",
        "icd10": "L82",
    },
    "df": {
        "name": "Dermatofibroma",
        "description": "Benign fibrous nodule usually found on the lower legs.",
        "risk_level": "Low",
        "recommendation": "No treatment required unless symptomatic.",
        "icd10": "D23",
    },
    "mel": {
        "name": "Melanoma",
        "description": "Aggressive malignant melanoma — most dangerous skin cancer.",
        "risk_level": "Critical",
        "recommendation": "URGENT: same-day or next-day dermatology/oncology referral.",
        "icd10": "C43",
    },
    "nv": {
        "name": "Melanocytic Nevi",
        "description": "Common benign moles; monitor for ABCDE changes.",
        "risk_level": "Low",
        "recommendation": "Annual skin check; use ABCDE rule for self-monitoring.",
        "icd10": "D22",
    },
    "vasc": {
        "name": "Vascular Lesions",
        "description": "Cherry angiomas, angiokeratomas, and haemorrhagic lesions.",
        "risk_level": "Low",
        "recommendation": "Cosmetic evaluation if desired; monitor for rapid changes.",
        "icd10": "D18",
    },
}

URGENCY_SCORES = {"Critical": 5, "High": 4, "Medium": 3, "Low": 2, "Minimal": 1}


# ------------------------------------------------------------------ #
# Tool implementations (callable by the agent)                       #
# ------------------------------------------------------------------ #

def tool_classify_image(classification_result: dict) -> dict:
    """Wrap pre-computed classification result for agent consumption."""
    return {
        "predicted_class": classification_result["predicted_class"],
        "confidence": classification_result["confidence"],
        "top3": classification_result.get("top3", []),
    }


def tool_get_class_info(class_name: str) -> dict:
    info = CLASS_INFO.get(class_name, {
        "name": class_name,
        "description": "Unknown lesion type.",
        "risk_level": "Unknown",
        "recommendation": "Consult a dermatologist.",
        "icd10": "N/A",
    })
    return info


def tool_assess_risk(class_name: str, confidence: float) -> dict:
    info = CLASS_INFO.get(class_name, {})
    risk_level = info.get("risk_level", "Unknown")
    base_score = URGENCY_SCORES.get(risk_level, 3)
    # Reduce urgency if model confidence is low
    if confidence < 0.4:
        adjusted = max(1, base_score - 1)
        note = "Low model confidence — consider re-upload with better image quality."
    else:
        adjusted = base_score
        note = ""
    return {
        "risk_level": risk_level,
        "urgency_score": adjusted,
        "confidence_note": note,
        "seek_care": adjusted >= 4,
    }


def tool_generate_report(
    classification: dict,
    class_info: dict,
    risk_assessment: dict,
) -> dict:
    """Compose a structured health insight report."""
    return {
        "title": "AI Skin Lesion Analysis Report",
        "predicted_condition": class_info.get("name", classification["predicted_class"]),
        "icd10": class_info.get("icd10", ""),
        "description": class_info.get("description", ""),
        "model_confidence": f"{classification['confidence'] * 100:.1f}%",
        "risk_level": risk_assessment["risk_level"],
        "urgency_score": risk_assessment["urgency_score"],
        "recommendation": class_info.get("recommendation", ""),
        "seek_care_now": risk_assessment["seek_care"],
        "top3_differentials": classification.get("top3", []),
        "disclaimer": (
            "⚠️ This is an AI-assisted screening tool only. "
            "It does NOT replace professional medical diagnosis. "
            "Always consult a qualified healthcare provider."
        ),
    }


# ------------------------------------------------------------------ #
# Deterministic agent pipeline (no LLM required)                    #
# ------------------------------------------------------------------ #

@dataclass
class AgentStep:
    tool: str
    input: Any
    output: Any
    duration_ms: float


@dataclass
class AgentResult:
    steps: list[AgentStep] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    total_ms: float = 0.0
    used_llm: bool = False


def run_deterministic_agent(classification_result: dict) -> AgentResult:
    """Multi-step deterministic agent (no LLM needed)."""
    t_start = time.perf_counter()
    steps = []

    def _run(tool_name, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        ms = (time.perf_counter() - t0) * 1000
        steps.append(AgentStep(tool=tool_name, input=args, output=out, duration_ms=round(ms, 2)))
        return out

    cls_out  = _run("classify_image",  tool_classify_image, classification_result)
    info_out = _run("get_class_info",  tool_get_class_info, cls_out["predicted_class"])
    risk_out = _run("assess_risk",     tool_assess_risk,    cls_out["predicted_class"], cls_out["confidence"])
    report   = _run("generate_report", tool_generate_report, cls_out, info_out, risk_out)

    total_ms = (time.perf_counter() - t_start) * 1000
    return AgentResult(steps=steps, report=report, total_ms=round(total_ms, 2), used_llm=False)


# ------------------------------------------------------------------ #
# LLM-augmented agent (tool-calling loop via Azure OpenAI)           #
# ------------------------------------------------------------------ #

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_class_info",
            "description": "Return clinical information for a skin lesion class.",
            "parameters": {
                "type": "object",
                "properties": {"class_name": {"type": "string", "enum": list(CLASS_INFO.keys())}},
                "required": ["class_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "assess_risk",
            "description": "Assess urgency and risk level given class name and model confidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "class_name": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["class_name", "confidence"],
            },
        },
    },
]

TOOL_FNS = {
    "get_class_info": lambda args: tool_get_class_info(args["class_name"]),
    "assess_risk": lambda args: tool_assess_risk(args["class_name"], args["confidence"]),
}

AGENT_SYSTEM_PROMPT = """You are a medical AI assistant specialising in dermatology.
You have received a skin lesion image that has been classified by an ML model.
Use the available tools to:
1. Get clinical information about the predicted class.
2. Assess the risk and urgency.
3. Compose a helpful, clear health insight summary for the patient.
Always remind the patient that this is a screening aid, not a diagnosis.
Be empathetic and clear."""


def run_llm_agent(classification_result: dict, settings) -> AgentResult:
    """Tool-calling agent loop over Azure OpenAI."""
    try:
        from openai import AzureOpenAI
    except ImportError:
        logger.warning("openai not installed; falling back to deterministic agent")
        return run_deterministic_agent(classification_result)

    t_start = time.perf_counter()
    steps = []

    client = AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )

    messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"The ML model predicted class '{classification_result['predicted_class']}' "
                f"with confidence {classification_result['confidence']:.2%}.\n"
                f"Top-3 predictions: {json.dumps(classification_result.get('top3', []))}\n"
                "Please analyse this result and provide health insights."
            ),
        },
    ]

    max_rounds = 5
    for _ in range(max_rounds):
        resp = client.chat.completions.create(
            model=settings.azure_openai_deployment,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            max_tokens=800,
            temperature=0.2,
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            break  # agent finished

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            t0 = time.perf_counter()
            tool_result = TOOL_FNS[fn_name](fn_args)
            ms = (time.perf_counter() - t0) * 1000
            steps.append(AgentStep(tool=fn_name, input=fn_args, output=tool_result, duration_ms=round(ms, 2)))
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(tool_result),
            })

    # Extract final text as part of report
    final_text = ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str):
            final_text = m["content"]
            break

    # Build structured report via deterministic path, augment with LLM summary
    det = run_deterministic_agent(classification_result)
    det.report["llm_summary"] = final_text
    det.steps = steps + det.steps
    det.used_llm = True
    det.total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    return det


def run_agent(classification_result: dict, settings=None) -> AgentResult:
    """Entry point — uses LLM if configured, otherwise deterministic."""
    if settings and settings.llm_ok():
        try:
            return run_llm_agent(classification_result, settings)
        except Exception as e:
            logger.warning("LLM agent failed (%s); falling back to deterministic", e)
    return run_deterministic_agent(classification_result)
