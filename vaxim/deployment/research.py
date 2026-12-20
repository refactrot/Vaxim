"""Opt-in live outbreak research using Gemini Google Search grounding."""

from __future__ import annotations

from google import genai
from google.genai import types
from dotenv import load_dotenv
from vaxim.network import resilient_call

from .models import DeploymentRequest, EpidemiologyBrief, EvidenceSource


class GeminiGroundedResearcher:
    """Fetch cited epidemiology context through Gemini's Google Search tool.

    This is a convenient development adapter. Replace it with an MCP-backed
    researcher when your application has a configured public-health search MCP.
    """

    def __init__(self, model: str = "gemini-3.6-flash") -> None:
        load_dotenv()
        self.client = genai.Client()
        self.model = model

    def __call__(self, request: DeploymentRequest) -> EpidemiologyBrief:
        assert request.city and request.state and request.outbreak
        prompt = f"""Research the current {request.outbreak} outbreak in {request.city}, {request.state}, USA.
Search for official public-health sources first (local/state health department, CDC), then peer-reviewed sources if needed.
Return JSON matching the provided schema. State uncertainty plainly; do not invent local case counts or transmission parameters.
"""
        def invoke() -> dict:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    response_mime_type="application/json",
                    response_json_schema=EpidemiologyBrief.model_json_schema(),
                ),
            )
            if not response.text:
                raise RuntimeError("Grounded search returned no text")
            brief = EpidemiologyBrief.model_validate_json(response.text)
            # Trust API grounding metadata for links, rather than links invented
            # in the model's JSON text before saving the validated response.
            sources: list[EvidenceSource] = []
            candidates = getattr(response, "candidates", None) or []
            metadata = getattr(candidates[0], "grounding_metadata", None) if candidates else None
            for chunk in getattr(metadata, "grounding_chunks", None) or []:
                web = getattr(chunk, "web", None)
                url = getattr(web, "uri", None)
                title = getattr(web, "title", None)
                if url and url not in {source.url for source in sources}:
                    sources.append(EvidenceSource(title=title or url, url=url))
            if not sources:
                raise RuntimeError("Grounded search returned no verifiable source URLs")
            return brief.model_copy(update={"sources": sources}).model_dump(mode="json")

        result = resilient_call(
            service="research", operation="grounded-brief",
            fingerprint={"city": request.city, "state": request.state, "outbreak": request.outbreak, "model": self.model},
            providers=(("gemini-grounded", invoke),),
            validate=lambda value: EpidemiologyBrief.model_validate(value).model_dump(mode="json"),
            cache=False,
        )
        return EpidemiologyBrief.model_validate(result.value)
