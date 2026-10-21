"""Voice Command NLU Processor for parsing spoken text into structured intents."""
import re
import os
import json
from typing import Dict, Any
from backend.utils.logger import get_logger

logger = get_logger("CommandProcessor")

class CommandProcessor:
    """Parses spoken text queries into structured command intents."""
    def __init__(self):
        self.gemini_model = None
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                self.gemini_model = genai.GenerativeModel('gemini-1.5-flash')
                logger.info("Gemini NLP initialized for multilingual support.")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini API: {e}")

    def parse_command(self, text: str) -> Dict[str, Any]:
        """Convert natural text into intent dictionary."""
        if not text:
            return {"intent": "unknown", "raw_text": ""}

        if self.gemini_model:
            try:
                prompt = f"""
                You are an NLP processor for a navigation app for visually impaired users.
                The user can speak in any language (e.g., Tamil, English, etc).
                Extract the intent from the following user utterance: "{text}"
                
                Possible intents:
                - navigate: When the user wants to go to a destination. Also extract "destination".
                - start_navigation: When the user wants to start/begin.
                - stop_navigation: When the user wants to stop/cancel/end.
                - pause_navigation: When the user wants to pause.
                - resume_navigation: When the user wants to resume.
                - query_location: When the user asks where they are.
                - repeat_instruction: When the user asks to repeat.
                - query_ahead: When the user asks what's in front of them.
                - query_distance: When the user asks how far to destination.
                - unknown: For anything else.

                Return ONLY a JSON object in this format: {{"intent": "intent_name", "destination": "destination_name_in_english"}}
                Make sure the destination is translated to English if provided in another language. Do not output anything else besides the JSON object.
                """
                response = self.gemini_model.generate_content(prompt)
                res_text = response.text.strip().removeprefix('```json').removesuffix('```').strip()
                intent_data = json.loads(res_text)
                intent_data["raw_text"] = text
                logger.info(f"Gemini parsed intent: {intent_data}")
                return intent_data
            except Exception as e:
                logger.error(f"Gemini parsing failed: {e}. Falling back to regex.")

        clean = text.strip().lower()

        # 1. Destination Navigation Intent
        # Patterns: "navigate to X", "go to X", "take me to X", "direct me to X"
        nav_match = re.search(r"(?:navigate|go|take me|direct me)\s+(?:to\s+)?(.+)", clean)
        if nav_match:
            dest = nav_match.group(1).strip()
            # Remove filler words
            dest = re.sub(r"^(the|a|an)\s+", "", dest)
            return {
                "intent": "navigate",
                "destination": dest,
                "raw_text": text
            }

        # 2. Control Intents
        if "start navigation" in clean or "start route" in clean or "start" == clean:
            return {"intent": "start_navigation", "raw_text": text}
        elif "stop navigation" in clean or "end navigation" in clean or "stop" == clean or "cancel" == clean:
            return {"intent": "stop_navigation", "raw_text": text}
        elif "pause navigation" in clean or "pause" in clean:
            return {"intent": "pause_navigation", "raw_text": text}
        elif "resume navigation" in clean or "resume" in clean:
            return {"intent": "resume_navigation", "raw_text": text}

        # 3. Telemetry Queries
        elif "where am i" in clean or "my location" in clean:
            return {"intent": "query_location", "raw_text": text}
        elif "repeat" in clean or "say again" in clean:
            return {"intent": "repeat_instruction", "raw_text": text}
        elif "what's ahead" in clean or "what is ahead" in clean or "ahead" in clean:
            return {"intent": "query_ahead", "raw_text": text}
        elif "how far" in clean or "distance to destination" in clean:
            return {"intent": "query_distance", "raw_text": text}

        # Fallback keyword match if destination spoken alone (e.g., "railway station")
        if len(clean) > 3 and not any(w in clean for w in ["what", "how", "where", "yes", "no"]):
            return {
                "intent": "navigate",
                "destination": clean,
                "raw_text": text
            }

        return {
            "intent": "unknown",
            "raw_text": text
        }
