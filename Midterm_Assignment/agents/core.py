"""Gemini agents use structured decisions; offline replay is explicitly not AI."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AgentTeam:
    def __init__(self, mode, out):
        self.mode = mode
        self.out = out
        self.model = None
        if mode == 'gemini':
            from dotenv import load_dotenv
            load_dotenv(ROOT / '.env')
            key = os.getenv('GEMINI_API_KEY')
            self.model = os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')
            if not key:
                raise RuntimeError('Set GEMINI_API_KEY in .env; no silent offline fallback.')
            from google import genai
            self.client = genai.Client(api_key=key)

    def ask(self, role, skill, evidence, choices, fallback, task):
        path = ROOT / 'skills' / skill / 'SKILL.md'
        text = path.read_text()
        prompt = (f'You are the {role} agent in a bounded data science team.\n'
                  f'Apply this skill:\n{text}\nTask: {task}\n'
                  'Use only supplied evidence. Never invent metrics. You may not change the fixed split, '
                  'metric, threshold, or safety contract. No execution of generated code. '
                  f'Choose exactly one action from {json.dumps(choices)}. Return JSON with action and '
                  'rationale (concise observable justification).\nEvidence:\n' + json.dumps(evidence, default=str))
        if self.mode == 'gemini':
            response = self.client.models.generate_content(model=self.model, contents=prompt,
                config={'response_mime_type': 'application/json', 'temperature': 0.1,
                        'response_schema': {'type':'OBJECT','properties':{
                            'action':{'type':'STRING','enum':choices},'rationale':{'type':'STRING'}},
                            'required':['action','rationale']}})
            decision = json.loads(response.text)
        else:
            decision = {'action':fallback, 'rationale':'Deterministic offline reference policy; not a Gemini response.'}
        if not isinstance(decision,dict) or decision.get('action') not in choices or not isinstance(decision.get('rationale'),str):
            raise ValueError(f'Invalid decision from {role}; stopped before next stage.')
        record = {'role':role, 'skill':str(path.relative_to(ROOT)), 'skill_sha256':hashlib.sha256(text.encode()).hexdigest(),
                  'mode':self.mode,'model':self.model,'evidence':evidence,'allowed_actions':choices,'decision':decision}
        with (self.out/'agent_trace.jsonl').open('a') as f:
            f.write(json.dumps(record,default=str)+'\n')
        print(f'[{role}] {decision["action"]}: {decision["rationale"]}', flush=True)
        return decision
