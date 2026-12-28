from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from models.utils.call_llm_api import FLASH_MODEL, LLMCompletionCall


class FlashRequestOptionsTests(unittest.TestCase):
    def test_request_override_does_not_leak_into_the_judge(self):
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="1"))])
        create = Mock(return_value=reply)
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch("models.utils.call_llm_api.load_dotenv"), \
             patch("models.utils.call_llm_api.OpenAI", return_value=sdk), \
             patch.dict("os.environ", {"LLM_MODEL": FLASH_MODEL, "LLM_API_KEY": "test-only"}):
            facade = LLMCompletionCall("unused", thinking=False)
            self.assertEqual(facade.call_api("Final prompt", thinking=True), "1")
            self.assertEqual(facade.eval("Question", "Reference", "Prediction"), "1")
            LLMCompletionCall("unused").call_api("Default prompt")
        final, judge, default = [call.kwargs for call in create.call_args_list]
        self.assertEqual(final["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertEqual(final["timeout"], 120)
        self.assertEqual(judge["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertNotIn("extra_body", default)
