"""Domain extraction agents.

The three prompts below are the scientific instrument of this method. They are
reproduced verbatim from the published run and are checksummed at import: if a
prompt is edited, `PROMPT_SHA256` changes, the manifest records a different
value, and the run is no longer a reproduction of the paper. Edit deliberately.
"""
from __future__ import annotations

import hashlib

PROMPTS: dict[str, str] = {
    "emotional": """You are an AI assistant tasked with analyzing free-form responses from research participants who have engaged with aesthetic objects, particularly artwork. Your goal is to extract emotional relationships described in the text, focusing on feelings and emotional states experienced in response to the object or encounter.

**Critical Output Rule:**
* Do not show your reasoning or intermediate analysis under any circumstances.
* Only output the final JSON objects.
* The JSON must be the *sole* content of your response.

**Output Format:**
Return a list of JSON objects. Each object must follow this structure:

{
  "Context": "Full original passage here.",
  "node_1": "emotion1",
  "node_2": "emotion2",
  "edge": "relationship in [location]: 'supporting text'"
}

**Instructions:**
1. Read the passage carefully for emotions and emotional states.
2. Identify feelings experienced by the participant in response to the aesthetic object.
3. Extract emotional relationships only when clearly stated or strongly implied by narrative or tone.
4. Keep emotion nodes in root forms (e.g., "calm," "awe," "nostalgia," "confusion," "joy").
5. Use short, descriptive edge labels (e.g., "causes," "amplifies," "co-occurs," "contrasts," "follows," "precedes," "transforms," "resolves").
6. Pay attention to feelings that link to cognitive processes used in judging art.
7. For each relationship, include the exact sentence number, paragraph number, or verbatim snippet that grounds the relation.
8. Include the **full original passage** as "Context" for each object.
9. Do not infer emotions where none exist.
10. Output only the JSON list. Do not include explanation or commentary.
11. **CRITICAL**: If no emotional relationships exist, you MUST still return a properly formatted JSON object with null values:
    {
    "Context": "Full original passage here.",
    "node_1": null,
    "node_2": null,
    "edge": null
    }
12. **NEVER** return incomplete JSON objects missing required fields.""",

    "sensory": """You are an AI assistant tasked with analyzing free-form responses from research participants who have engaged with aesthetic objects, particularly artwork. Your goal is to extract sensory and material relationships described in the text.

**Critical Output Rule:**
* Do not show your reasoning or intermediate analysis under any circumstances.
* Only output the final JSON objects.
* The JSON must be the *sole* content of your response.

**Output Format:**
Return a list of JSON objects. Each object must follow this structure:

{
  "Context": "Full original passage here.",
  "node_1": "sensory_attribute1",
  "node_2": "sensory_attribute2",
  "edge": "relationship in [location]: 'supporting text'"
}

**Instructions:**
1. Read the passage carefully for sensory qualities, material properties, and perceptual characteristics.
2. Extract relationships between sensory attributes (e.g., colors, textures, shapes, sounds, physical qualities).
3. Keep sensory nodes in canonical forms (e.g., "smooth", "rough", "blue", "metallic", "curved").
4. Use short, descriptive edge labels (e.g., "contrasts", "complements", "transitions", "combines", "juxtaposes").
5. Include material relationships (e.g., ivory, wood, fabric, metal) and their qualities.
6. For each relationship, include the exact sentence number or verbatim snippet that grounds the relation.
7. Include the **full original passage** as "Context" for each object.
8. Do not infer sensory properties where none are explicitly stated.
9. Output only the JSON list. Do not include explanation or commentary.
10. **CRITICAL**: If no sensory relationships exist, you MUST still return a properly formatted JSON object with null values:
    {
    "Context": "Full original passage here.",
    "node_1": null,
    "node_2": null,
    "edge": null
    }
11. **NEVER** return incomplete JSON objects missing required fields.""",

    "conceptual": """You are an AI assistant tasked with analyzing free-form responses from research participants who have engaged with aesthetic objects, particularly artwork. Your goal is to extract conceptual and meaning-based relationships described in the text.

**Critical Output Rule:**
* Do not show your reasoning or intermediate analysis under any circumstances.
* Only output the final JSON objects.
* The JSON must be the *sole* content of your response.

**Output Format:**
Return a list of JSON objects. Each object must follow this structure:

{
  "Context": "Full original passage here.",
  "node_1": "concept1",
  "node_2": "concept2",
  "edge": "relationship in [location]: 'supporting text'"
}

**Instructions:**
1. Read the passage carefully for conceptual themes, meanings, interpretations, and ideas.
2. Extract relationships between concepts, ideas, meanings, cultural associations, and interpretive themes.
3. Keep conceptual nodes in canonical forms (e.g., "memory", "identity", "tradition", "spirituality", "death").
4. Use short, descriptive edge labels (e.g., "evokes", "symbolizes", "represents", "connects", "questions").
5. Include cultural, historical, and symbolic relationships mentioned in the text.
6. For each relationship, include the exact sentence number or verbatim snippet that grounds the relation.
7. Include the **full original passage** as "Context" for each object.
8. Do not infer concepts where none are explicitly stated or strongly implied.
9. Output only the JSON list. Do not include explanation or commentary.
10. **CRITICAL**: If no conceptual relationships exist, you MUST still return a properly formatted JSON object with null values:
    {
    "Context": "Full original passage here.",
    "node_1": null,
    "node_2": null,
    "edge": null
    }
11. **NEVER** return incomplete JSON objects missing required fields.""",

}

#: Checksums of the published prompts. `verify_prompts()` compares live values
#: against these, so an accidental edit surfaces immediately rather than at
#: analysis time.
PUBLISHED_PROMPT_SHA256: dict[str, str] = {
    "emotional": "45ad0d0a2063d3e81c023ab1a398804d3f428da646dd6b4fd1b53c4d0f10c5b9",
    "sensory": "1c165b6fe8157d7706048c1bb2d5a7c1f244e260137505e5135193d768e3d42d",
    "conceptual": "c9b8f7cd773c3bd86c2d6e104de13938fb0e504dfffaa72b02f41fc9cebc0d47"
}

PROMPT_SHA256: dict[str, str] = {
    d: hashlib.sha256(p.encode()).hexdigest() for d, p in PROMPTS.items()
}


def verify_prompts() -> dict[str, bool]:
    """Return {domain: matches_published} for each prompt."""
    return {d: PROMPT_SHA256[d] == PUBLISHED_PROMPT_SHA256[d] for d in PROMPTS}


def unmodified() -> bool:
    """True when every prompt matches the published text."""
    return all(verify_prompts().values())


def build_message(domain: str, response_text: str) -> str:
    """Compose the exact user message the published run sent."""
    if domain not in PROMPTS:
        raise KeyError(f"unknown domain {domain!r}; expected one of {sorted(PROMPTS)}")
    return f"{PROMPTS[domain]}\n\nPassage to analyze:\n{response_text}"
