import os
import json
from openai import OpenAI

class Agent:
    def __init__(self):
        # Support ANY OpenAI compatible API (Groq, OpenRouter, Together, OpenAI)
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        api_key = os.environ.get("OPENAI_API_KEY")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = os.environ.get("OPENAI_MODEL_NAME", "gpt-4o-mini")
        
    def process_ticket(self, issue: str, subject: str, company: str, context_chunks: list):
        context_text = "\n\n---\n\n".join([f"Source: {c['source']}\nContent: {c['text']}" for c in context_chunks])
        
        sys_prompt = f"""You are a multi-domain Support Triage Agent for HackerRank, Claude, and Visa.
Your task is to analyze a support ticket and classify it based ONLY on the provided context.
You MUST output your response as a valid JSON object with the following exact keys:
"status", "product_area", "response", "justification", "request_type"

RULES:
1. You must use ONLY the provided context to understand policies and answers. Do NOT hallucinate policies or make up information.
2. If the issue is high-risk, sensitive (fraud, PII), or out-of-scope/unsupported by the context, you must decide to "escalate" (status: "escalated").
3. Determine the `request_type` exactly as one of: `product_issue`, `feature_request`, `bug`, `invalid`.
4. Identify the `product_area` based on the product/feature discussed (e.g. `billing`, `account`, `assessments`, `general_support`).
5. Write a helpful `response`. If the ticket is invalid or out of scope, politely mention that you cannot assist and are escalating/rejecting.
6. Write a `justification` explaining why you chose the status and request_type based on the context.

COMPANY: {company}
SUBJECT: {subject}
ISSUE: {issue}

CONTEXT RETRIEVED:
{context_text}
"""
        class FallbackObj:
            status = "escalated"
            product_area = "unknown"
            response = "I am sorry, this is out of scope from my capabilities or an error occurred."
            justification = "Error processing ticket"
            request_type = "invalid"

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "Analyze the ticket and provide the structured JSON response."}
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            result = json.loads(completion.choices[0].message.content)
            
            # Simple wrapper to match expected output attributes
            class ResponseObj:
                pass
            obj = ResponseObj()
            obj.status = result.get("status", "escalated")
            obj.product_area = result.get("product_area", "unknown")
            obj.response = result.get("response", "I am sorry, this is out of scope from my capabilities.")
            obj.justification = result.get("justification", "Extracted from JSON")
            obj.request_type = result.get("request_type", "invalid")
            return obj
            
        except Exception as e:
            fallback = FallbackObj()
            fallback.justification = f"Error processing ticket: {str(e)}"
            return fallback
