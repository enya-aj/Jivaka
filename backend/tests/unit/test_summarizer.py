from jivaka.ingestion.summarizer import MAX_SUMMARY_CHARS, LLMDocumentSummarizer


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.prompts = response, error, []

    def generate_json(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.response


def test_summarize_returns_trimmed_summary_and_prompts_with_name_and_terms():
    client = FakeClient({"summary": "  Covers kidney donation.  "})
    result = LLMDocumentSummarizer(client).summarize("guide.pdf", "Some excerpt text", ["kidney", "dialysis"])

    assert result == "Covers kidney donation."
    assert "guide.pdf" in client.prompts[0]
    assert "kidney, dialysis" in client.prompts[0]
    assert "Some excerpt text" in client.prompts[0]


def test_summarize_caps_length():
    client = FakeClient({"summary": "x" * (MAX_SUMMARY_CHARS + 500)})
    assert len(LLMDocumentSummarizer(client).summarize("a", "text", [])) == MAX_SUMMARY_CHARS


def test_summarize_returns_none_on_llm_error_instead_of_raising():
    client = FakeClient(error=RuntimeError("ollama down"))
    assert LLMDocumentSummarizer(client).summarize("a", "text", []) is None


def test_summarize_returns_none_for_malformed_or_empty_output():
    assert LLMDocumentSummarizer(FakeClient({"nope": 1})).summarize("a", "text", []) is None
    assert LLMDocumentSummarizer(FakeClient(["not", "a", "dict"])).summarize("a", "text", []) is None


def test_summarize_skips_llm_call_for_empty_excerpt():
    client = FakeClient({"summary": "never used"})
    assert LLMDocumentSummarizer(client).summarize("a", "   ", []) is None
    assert client.prompts == []
